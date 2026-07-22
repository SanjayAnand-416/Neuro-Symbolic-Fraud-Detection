"""
HYDRA-MuleNet Fusion & Calibration
====================================
Meta-learner that combines OOF predictions from all five branches,
trains a LightGBM stacker, and applies the best calibration method
(identity / isotonic / Platt / temperature / gamma sharpening).
"""

import os
import pickle
import logging
import warnings
import numpy as np
import lightgbm as lgb
from itertools import combinations
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize_scalar

logger = logging.getLogger(__name__)

ARTIFACT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "artifacts", "models", "fusion"
)


class FusionCalibration:
    """
    Final fusion layer -- stacks branch predictions, trains a
    LightGBM meta-learner, and calibrates output probabilities.
    """

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.n_folds = self.config.get("n_folds", 5)

        self.lgb_params = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "n_estimators": 600,
            "learning_rate": 0.015,
            "num_leaves": 31,
            "max_depth": 6,
            "min_child_samples": 50,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "is_unbalance": True,
            "verbose": -1,
        }
        self.lgb_params.update(self.config.get("lgb_params", {}))

        self.calibrator_ = None
        self.best_threshold_ = None
        self.calibration_method_ = None

        logger.info("FusionCalibration initialised")

    # ==================================================================
    # Feature construction
    # ==================================================================
    @staticmethod
    def build_fusion_features(
        branch_oofs_dict: dict[str, np.ndarray],
        branch_tests_dict: dict[str, np.ndarray],
        behavior_scores_train: np.ndarray,
        behavior_scores_test: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Build the ~27-feature fusion matrix for train and test.

        Features
        --------
        1.  Raw probabilities from each branch         (5)
        2.  Rank-normalised probabilities              (5)
        3.  Pairwise |branch_i - branch_j|             (10)
        4.  max, min, std, mean, range of branches     (5)
        5.  behavior_max, behavior_count               (2)
                                                  Total ~27

        Parameters
        ----------
        branch_oofs_dict  : {'A': (N_trn,), 'B': ..., 'E': ...}
        branch_tests_dict : {'A': (N_tst,), ...}
        behavior_scores_train : (N_trn, 13)
        behavior_scores_test  : (N_tst, 13)

        Returns
        -------
        fusion_X_train : (N_trn, ~27)
        fusion_X_test  : (N_tst, ~27)
        """
        branch_keys = sorted(branch_oofs_dict.keys())[:5]
        n_trn = len(branch_oofs_dict[branch_keys[0]])
        n_tst = len(branch_tests_dict[branch_keys[0]])

        oofs = np.stack([branch_oofs_dict[k] for k in branch_keys], axis=1)   # (N_trn, 5)
        tests = np.stack([branch_tests_dict[k] for k in branch_keys], axis=1) # (N_tst, 5)

        train_feats = []
        test_feats = []

        # --- 1. Raw probabilities ---
        train_feats.append(oofs)
        test_feats.append(tests)

        # --- 2. Rank-normalised probabilities ---
        # The test distribution must never influence train features.  Fit an
        # empirical CDF on train scores and use it to transform test scores.
        train_ranks = np.empty_like(oofs, dtype=np.float64)
        test_ranks = np.empty_like(tests, dtype=np.float64)
        for col in range(oofs.shape[1]):
            train_ranks[:, col] = _rankdata(oofs[:, col]) / len(oofs)
            test_ranks[:, col] = _empirical_cdf(oofs[:, col], tests[:, col])
        train_feats.append(train_ranks)
        test_feats.append(test_ranks)

        # --- 3. Pairwise absolute differences ---
        trn_pairs, tst_pairs = [], []
        for i, j in combinations(range(len(branch_keys)), 2):
            trn_pairs.append(np.abs(oofs[:, i] - oofs[:, j]))
            tst_pairs.append(np.abs(tests[:, i] - tests[:, j]))
        train_feats.append(np.column_stack(trn_pairs))
        test_feats.append(np.column_stack(tst_pairs))

        # --- 4. Summary statistics ---
        for arr, dest in [(oofs, train_feats), (tests, test_feats)]:
            dest.append(np.max(arr, axis=1, keepdims=True))
            dest.append(np.min(arr, axis=1, keepdims=True))
            dest.append(np.std(arr, axis=1, keepdims=True))
            dest.append(np.mean(arr, axis=1, keepdims=True))
            dest.append((np.max(arr, axis=1) - np.min(arr, axis=1)).reshape(-1, 1))

        # --- 5. Behavior features ---
        train_feats.append(np.max(behavior_scores_train, axis=1, keepdims=True))
        train_feats.append(np.sum(behavior_scores_train > 0.5, axis=1, keepdims=True).astype(np.float64))
        test_feats.append(np.max(behavior_scores_test, axis=1, keepdims=True))
        test_feats.append(np.sum(behavior_scores_test > 0.5, axis=1, keepdims=True).astype(np.float64))

        fusion_X_train = np.hstack(train_feats)
        fusion_X_test = np.hstack(test_feats)

        logger.info(
            "Fusion features  |  train %s  test %s",
            fusion_X_train.shape, fusion_X_test.shape,
        )

        return fusion_X_train, fusion_X_test

    # ==================================================================
    # Training
    # ==================================================================
    def train_cv(
        self,
        fusion_X_train: np.ndarray,
        y_train: np.ndarray,
        fold_assignments: np.ndarray,
        fusion_X_test: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        LightGBM meta-learner with 5-fold CV.

        Returns
        -------
        oof_preds  : (N_train,)
        test_preds : (N_test,)
        """
        os.makedirs(ARTIFACT_DIR, exist_ok=True)

        n_train = fusion_X_train.shape[0]
        n_test = fusion_X_test.shape[0]

        oof_preds = np.zeros(n_train, dtype=np.float64)
        test_preds_accum = np.zeros(n_test, dtype=np.float64)

        unique_folds = sorted(np.unique(fold_assignments))

        for fold_i in unique_folds:
            logger.info("===== Fusion Meta  |  Fold %d / %d =====", fold_i + 1, self.n_folds)
            trn_idx = np.where(fold_assignments != fold_i)[0]
            val_idx = np.where(fold_assignments == fold_i)[0]

            model = lgb.LGBMClassifier(**self.lgb_params)
            model.fit(
                fusion_X_train[trn_idx], y_train[trn_idx],
                eval_set=[(fusion_X_train[val_idx], y_train[val_idx])],
                callbacks=[
                    lgb.early_stopping(stopping_rounds=50, verbose=False),
                    lgb.log_evaluation(period=0),
                ],
            )

            val_pred = model.predict_proba(fusion_X_train[val_idx])[:, 1]
            test_pred = model.predict_proba(fusion_X_test)[:, 1]

            auc = roc_auc_score(y_train[val_idx], val_pred)
            logger.info("  Fusion fold %d AUC=%.5f", fold_i, auc)

            oof_preds[val_idx] = val_pred
            test_preds_accum += test_pred

            path = os.path.join(ARTIFACT_DIR, f"fold_{fold_i}_meta.pkl")
            with open(path, "wb") as f:
                pickle.dump(model, f)

        test_preds = test_preds_accum / self.n_folds

        overall_auc = roc_auc_score(y_train, oof_preds)
        logger.info("Fusion Meta  |  Overall OOF AUC = %.5f", overall_auc)

        return oof_preds, test_preds

    # ==================================================================
    # Calibration
    # ==================================================================
    def calibrate(
        self,
        oof_preds: np.ndarray,
        y_train: np.ndarray,
        test_preds: np.ndarray,
        fold_assignments: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float, str]:
        """
        Try five calibration methods, pick the best, and apply.

        Methods
        -------
        1. Identity (no change)
        2. Isotonic regression
        3. Platt scaling (logistic regression)
        4. Temperature scaling (optimise T to maximise F1 stability)
        5. Gamma sharpening: p^g / (p^g + (1-p)^g)

        Selection score:
            0.30 * AUC + 1.00 * best_F1 + 0.25 * (1 - threshold_std)
            - 0.50 * threshold_iqr_across_folds

        Returns
        -------
        calibrated_oof, calibrated_test, best_threshold, calibration_method
        """
        methods = {}

        # ----- 1. Identity -----
        methods["identity"] = _IdentityCalibrator()

        # ----- 2. Isotonic -----
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
        iso.fit(oof_preds, y_train)
        methods["isotonic"] = iso

        # ----- 3. Platt scaling -----
        platt = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            platt.fit(oof_preds.reshape(-1, 1), y_train)
        methods["platt"] = _PlattWrapper(platt)

        # ----- 4. Temperature scaling -----
        best_T = self._optimize_temperature(oof_preds, y_train)
        methods["temperature"] = _TemperatureCalibrator(best_T)

        # ----- 5. Gamma sharpening -----
        best_gamma = self._optimize_gamma(oof_preds, y_train)
        methods["gamma"] = _GammaCalibrator(best_gamma)

        # ----- Evaluate each method -----
        best_score = -np.inf
        best_method = "identity"
        best_cal = None

        # Determine fold-level thresholds for stability measurement
        if fold_assignments is None:
            fold_assignments = np.zeros(len(y_train), dtype=int)
        unique_folds = sorted(np.unique(fold_assignments))

        for name, calibrator in methods.items():
            cal_oof = _apply_calibrator(calibrator, oof_preds)

            auc = roc_auc_score(y_train, cal_oof)
            best_f1, global_thresh = _best_f1_threshold(cal_oof, y_train)

            # Threshold stability across folds
            fold_thresholds = []
            for fi in unique_folds:
                fi_idx = np.where(fold_assignments == fi)[0]
                if len(fi_idx) > 0 and y_train[fi_idx].sum() > 0:
                    _, ft = _best_f1_threshold(cal_oof[fi_idx], y_train[fi_idx])
                    fold_thresholds.append(ft)
            if len(fold_thresholds) >= 2:
                threshold_std = np.std(fold_thresholds)
                threshold_iqr = np.percentile(fold_thresholds, 75) - np.percentile(fold_thresholds, 25)
            else:
                threshold_std = 0.0
                threshold_iqr = 0.0

            score = (
                0.30 * auc
                + 1.00 * best_f1
                + 0.25 * (1.0 - threshold_std)
                - 0.50 * threshold_iqr
            )

            logger.info(
                "  Calibration %-12s  AUC=%.5f  F1=%.5f  thresh=%.3f  "
                "std=%.4f  iqr=%.4f  score=%.5f",
                name, auc, best_f1, global_thresh,
                threshold_std, threshold_iqr, score,
            )

            if score > best_score:
                best_score = score
                best_method = name
                best_cal = calibrator

        logger.info("  Best calibration method: %s (score=%.5f)", best_method, best_score)

        # Apply best calibrator
        calibrated_oof = _apply_calibrator(best_cal, oof_preds)
        calibrated_test = _apply_calibrator(best_cal, test_preds)
        best_threshold = self.find_stable_threshold(calibrated_oof, y_train)

        self.calibrator_ = best_cal
        self.best_threshold_ = best_threshold
        self.calibration_method_ = best_method

        # Save calibrator
        with open(os.path.join(ARTIFACT_DIR, "calibrator.pkl"), "wb") as f:
            pickle.dump(best_cal, f)

        logger.info(
            "Fusion calibrated  |  method=%s  threshold=%.4f",
            best_method, best_threshold,
        )

        return calibrated_oof, calibrated_test, best_threshold, best_method

    # ==================================================================
    # Stable threshold search
    # ==================================================================
    @staticmethod
    def find_stable_threshold(
        oof_preds: np.ndarray,
        y_train: np.ndarray,
        n_thresholds: int = 100,
        plateau_tol: float = 0.005,
    ) -> float:
        """
        Sweep thresholds, find the F1 plateau (within tol of max),
        and return the median threshold in that plateau.
        """
        thresholds = np.linspace(0.01, 0.99, n_thresholds)
        f1s = np.zeros(n_thresholds)

        for i, t in enumerate(thresholds):
            preds_bin = (oof_preds >= t).astype(int)
            if preds_bin.sum() == 0 or preds_bin.sum() == len(preds_bin):
                f1s[i] = 0.0
            else:
                f1s[i] = f1_score(y_train, preds_bin)

        max_f1 = np.max(f1s)
        plateau_mask = f1s >= (max_f1 - plateau_tol)
        plateau_thresholds = thresholds[plateau_mask]

        if len(plateau_thresholds) == 0:
            best_thresh = thresholds[np.argmax(f1s)]
        else:
            best_thresh = float(np.median(plateau_thresholds))

        logger.info(
            "Stable threshold  |  max_F1=%.5f  plateau_size=%d  threshold=%.4f",
            max_f1, int(plateau_mask.sum()), best_thresh,
        )

        return best_thresh

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _optimize_temperature(preds: np.ndarray, y: np.ndarray) -> float:
        """Find temperature T in [0.1, 5.0] that maximises F1."""

        def neg_f1(T):
            # Apply temperature to logits
            logits = np.log(np.clip(preds, 1e-8, 1 - 1e-8))
            scaled = 1.0 / (1.0 + np.exp(-logits / T))
            _, best_f1 = _best_f1_threshold(scaled, y)
            return -best_f1  # minimise negative

        result = minimize_scalar(neg_f1, bounds=(0.1, 5.0), method="bounded")
        T_opt = result.x
        logger.debug("Temperature optimised: T=%.4f", T_opt)
        return float(T_opt)

    @staticmethod
    def _optimize_gamma(preds: np.ndarray, y: np.ndarray) -> float:
        """Find gamma in [0.2, 2.0] for gamma sharpening."""

        def neg_f1(gamma):
            p = np.clip(preds, 1e-8, 1 - 1e-8)
            sharp = p ** gamma / (p ** gamma + (1 - p) ** gamma)
            _, best_f1 = _best_f1_threshold(sharp, y)
            return -best_f1

        result = minimize_scalar(neg_f1, bounds=(0.2, 2.0), method="bounded")
        gamma_opt = result.x
        logger.debug("Gamma optimised: gamma=%.4f", gamma_opt)
        return float(gamma_opt)


# ======================================================================
# Calibrator wrappers (picklable)
# ======================================================================
class _IdentityCalibrator:
    """No-op calibrator."""
    def predict(self, x):
        return x


class _PlattWrapper:
    """Wraps sklearn LogisticRegression for the calibrator interface."""
    def __init__(self, lr):
        self.lr = lr

    def predict(self, x):
        return self.lr.predict_proba(x.reshape(-1, 1))[:, 1]


class _TemperatureCalibrator:
    """Applies temperature scaling to logits."""
    def __init__(self, T: float):
        self.T = T

    def predict(self, x):
        logits = np.log(np.clip(x, 1e-8, 1 - 1e-8))
        return 1.0 / (1.0 + np.exp(-logits / self.T))


class _GammaCalibrator:
    """Gamma sharpening: p^g / (p^g + (1-p)^g)."""
    def __init__(self, gamma: float):
        self.gamma = gamma

    def predict(self, x):
        p = np.clip(x, 1e-8, 1 - 1e-8)
        pg = p ** self.gamma
        return pg / (pg + (1 - p) ** self.gamma)


# ======================================================================
# Utility functions
# ======================================================================
def _apply_calibrator(calibrator, preds: np.ndarray) -> np.ndarray:
    """Apply a calibrator object that has .predict() or .transform()."""
    if hasattr(calibrator, "predict"):
        return np.asarray(calibrator.predict(preds)).ravel()
    elif hasattr(calibrator, "transform"):
        return np.asarray(calibrator.transform(preds)).ravel()
    return preds


def _best_f1_threshold(
    preds: np.ndarray, y: np.ndarray, n_thresholds: int = 100
) -> tuple[float, float]:
    """Return (best_f1, threshold) over a sweep."""
    thresholds = np.linspace(0.01, 0.99, n_thresholds)
    best_f1 = 0.0
    best_t = 0.5
    for t in thresholds:
        pbin = (preds >= t).astype(int)
        if pbin.sum() == 0 or pbin.sum() == len(pbin):
            continue
        f = f1_score(y, pbin)
        if f > best_f1:
            best_f1 = f
            best_t = t
    return best_f1, best_t


def _rankdata(arr: np.ndarray) -> np.ndarray:
    """Simple rank (average ties) without importing scipy."""
    order = arr.argsort()
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(arr) + 1, dtype=np.float64)
    # Handle ties by averaging
    sorted_arr = arr[order]
    i = 0
    while i < len(sorted_arr):
        j = i
        while j < len(sorted_arr) and sorted_arr[j] == sorted_arr[i]:
            j += 1
        avg_rank = np.mean(np.arange(i + 1, j + 1, dtype=np.float64))
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    return ranks


def _empirical_cdf(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Map *values* through a train-only empirical CDF in [0, 1]."""
    reference = np.sort(np.asarray(reference, dtype=np.float64))
    values = np.asarray(values, dtype=np.float64)
    if len(reference) == 0:
        raise ValueError("reference scores must not be empty")
    return np.searchsorted(reference, values, side="right") / len(reference)
