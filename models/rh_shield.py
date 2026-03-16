"""
HYDRA-MuleNet Branch E: RH Shield (Reverse-Honeypot Denoiser)
===============================================================
Detects suspected mislabelled positives by measuring multi-branch
disagreement, behaviour-score mismatch, confident-negative signals,
and graph isolation.  Applies soft-label smoothing, adaptive sample
weighting, and ensemble denoising before training a final LightGBM
on augmented features.
"""

import os
import pickle
import logging
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)

ARTIFACT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "artifacts", "models", "rh_shield"
)


class RHShield:
    """
    Branch E -- Reverse-Honeypot Shield.

    Takes OOF predictions from branches A-D, computes per-sample
    suspicion scores, and trains a denoised meta-model.
    """

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.n_folds = self.config.get("n_folds", 5)

        self.lgb_params = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "n_estimators": 600,
            "learning_rate": 0.02,
            "num_leaves": 63,
            "max_depth": 7,
            "min_child_samples": 50,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "scale_pos_weight": 35.0,
            "verbose": -1,
        }
        self.lgb_params.update(self.config.get("lgb_params", {}))

        logger.info("RHShield initialised")

    # ==================================================================
    # Suspicion scoring
    # ==================================================================
    @staticmethod
    def compute_rh_suspicion(
        oof_A: np.ndarray,
        oof_B: np.ndarray,
        oof_C: np.ndarray,
        oof_D: np.ndarray,
        y_train: np.ndarray,
        behavior_scores: np.ndarray,
    ) -> np.ndarray:
        """
        Compute reverse-honeypot suspicion score for each training sample.

        Parameters
        ----------
        oof_A .. oof_D    : (N,) OOF predictions from branches A-D.
        y_train           : (N,) binary labels.
        behavior_scores   : (N, 13) behavior match scores.

        Returns
        -------
        rh_suspicion : (N,) in [0, 1].  Non-zero only for labelled positives.
        """
        n = len(y_train)
        rh_suspicion = np.zeros(n, dtype=np.float64)

        stacked = np.stack([oof_A, oof_B, oof_C, oof_D], axis=1)  # (N, 4)

        for i in range(n):
            if y_train[i] <= 0:
                continue

            # Signal 1: multi-branch disagreement
            signal_1 = 1.0 - np.max(stacked[i])

            # Signal 2: no behaviour match
            signal_2 = 1.0 - np.max(behavior_scores[i])

            # Signal 3: confident negative (all branches say < 0.10 on average)
            mean_oof = np.mean(stacked[i])
            signal_3 = 1.0 if mean_oof < 0.10 else 0.0

            # Signal 4: graph isolation
            signal_4 = 1.0 - oof_D[i]

            rh_suspicion[i] = (
                0.35 * signal_1
                + 0.25 * signal_2
                + 0.20 * signal_3
                + 0.20 * signal_4
            )

        logger.info(
            "RH suspicion  |  positives=%d  mean_suspicion=%.4f  "
            "high_suspicion(>0.5)=%d",
            int(y_train.sum()),
            rh_suspicion[y_train > 0].mean() if y_train.sum() > 0 else 0,
            int(np.sum((rh_suspicion > 0.5) & (y_train > 0))),
        )

        return rh_suspicion

    # ==================================================================
    # Denoising strategies
    # ==================================================================
    @staticmethod
    def apply_rh_strategies(
        X_train: np.ndarray,
        y_train: np.ndarray,
        rh_suspicion: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Apply label-denoising strategies and return adjusted labels + weights.

        Strategy 1 -- Soft labels:
            y_smoothed = y * (1 - 0.5 * rh_suspicion)

        Strategy 2 -- Adaptive weights:
            For suspicious positives (rh_suspicion > 0.5):
                w = 1 - 0.7 * max(0, rh_suspicion - 0.5) / 0.5
            For others: w = 1.0

        Strategy 5 -- Ensemble denoising:
            Train 3 LGBMs with different seeds; flip labels where ALL 3
            predict < 0.05.

        Returns
        -------
        y_smoothed     : (N,)  soft labels after strategy 1.
        sample_weights : (N,)  adaptive weights after strategy 2.
        flip_mask      : (N,)  boolean mask of flipped labels (strategy 5).
        """
        n = len(y_train)

        # --- Strategy 1: soft labels ---
        y_smoothed = y_train.astype(np.float64).copy()
        pos_mask = y_train > 0
        y_smoothed[pos_mask] = y_train[pos_mask] * (1.0 - 0.5 * rh_suspicion[pos_mask])

        # --- Strategy 2: adaptive weights ---
        if sample_weight is None:
            sample_weight = np.ones(n, dtype=np.float64)
        else:
            sample_weight = sample_weight.copy()

        suspicious = (rh_suspicion > 0.5) & pos_mask
        excess = np.clip(rh_suspicion[suspicious] - 0.5, 0, None) / 0.5
        sample_weight[suspicious] = 1.0 - 0.7 * excess

        # --- Strategy 5: ensemble denoising ---
        flip_mask = np.zeros(n, dtype=bool)
        try:
            seeds = [42, 123, 456]
            ensemble_preds = np.zeros((n, len(seeds)), dtype=np.float64)
            lgb_params_denoise = dict(
                objective="binary", metric="auc", boosting_type="gbdt",
                n_estimators=300, learning_rate=0.05, num_leaves=31,
                max_depth=5, subsample=0.8, colsample_bytree=0.8,
                scale_pos_weight=35.0, verbose=-1,
            )
            for si, seed in enumerate(seeds):
                params = {**lgb_params_denoise, "random_state": seed}
                m = lgb.LGBMClassifier(**params)
                m.fit(X_train, y_train)
                ensemble_preds[:, si] = m.predict_proba(X_train)[:, 1]

            # Flip positives where ALL 3 predict < 0.05
            all_below = np.all(ensemble_preds < 0.05, axis=1)
            flip_mask = all_below & pos_mask
            y_smoothed[flip_mask] = 0.0
            sample_weight[flip_mask] = 1.0  # normal weight for flipped

            logger.info(
                "Strategy 5 (ensemble denoising)  |  flipped %d / %d positives",
                int(flip_mask.sum()), int(pos_mask.sum()),
            )
        except Exception as e:
            logger.warning("Ensemble denoising failed (%s), skipping strategy 5.", e)

        return y_smoothed, sample_weight, flip_mask

    # ==================================================================
    # Main training entry point
    # ==================================================================
    def train_cv(
        self,
        X_all_features: np.ndarray,
        y_train: np.ndarray,
        fold_assignments: np.ndarray,
        X_test: np.ndarray,
        branch_oofs: dict[str, np.ndarray],
        behavior_scores: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Parameters
        ----------
        X_all_features  : (N_train, F) base feature matrix.
        y_train         : (N_train,) binary labels.
        fold_assignments: (N_train,) fold ids.
        X_test          : (N_test, F) base feature matrix for test.
        branch_oofs     : dict with keys 'A', 'B', 'C', 'D', each (N_train,).
        behavior_scores : (N_train, 13) behavior match scores.

        Returns
        -------
        oof_preds          : (N_train,)
        test_preds         : (N_test,)
        rh_suspicion_scores: (N_train,)
        """
        os.makedirs(ARTIFACT_DIR, exist_ok=True)

        n_train = X_all_features.shape[0]
        n_test = X_test.shape[0]

        # 1. Compute suspicion scores
        rh_suspicion = self.compute_rh_suspicion(
            branch_oofs["A"], branch_oofs["B"],
            branch_oofs["C"], branch_oofs["D"],
            y_train, behavior_scores,
        )

        # 2. Apply denoising strategies
        y_smoothed, sample_weights, flip_mask = self.apply_rh_strategies(
            X_all_features, y_train, rh_suspicion,
        )

        # 3. Build augmented features with branch disagreement signals
        X_train_aug = self._augment_features(X_all_features, branch_oofs, rh_suspicion)

        # For test, we need branch test predictions -- use zeros as placeholder
        # (in practice, the caller should supply them via branch_oofs with test keys)
        branch_test_oofs = {}
        for key in ["A", "B", "C", "D"]:
            test_key = f"{key}_test"
            if test_key in branch_oofs:
                branch_test_oofs[key] = branch_oofs[test_key]
            else:
                branch_test_oofs[key] = np.full(n_test, 0.5)

        rh_test = np.zeros(n_test)  # no suspicion on test
        X_test_aug = self._augment_features(X_test, branch_test_oofs, rh_test)

        # 4. Train LightGBM with soft labels + adaptive weights
        oof_preds = np.zeros(n_train, dtype=np.float64)
        test_preds_accum = np.zeros(n_test, dtype=np.float64)

        unique_folds = sorted(np.unique(fold_assignments))
        for fold_i in unique_folds:
            logger.info("===== RH Shield  |  Fold %d / %d =====", fold_i + 1, self.n_folds)
            trn_idx = np.where(fold_assignments != fold_i)[0]
            val_idx = np.where(fold_assignments == fold_i)[0]

            # Use binary labels for eval, soft labels for training
            model = lgb.LGBMRegressor(
                objective="binary",
                metric="auc",
                boosting_type="gbdt",
                n_estimators=self.lgb_params["n_estimators"],
                learning_rate=self.lgb_params["learning_rate"],
                num_leaves=self.lgb_params["num_leaves"],
                max_depth=self.lgb_params["max_depth"],
                min_child_samples=self.lgb_params["min_child_samples"],
                subsample=self.lgb_params["subsample"],
                colsample_bytree=self.lgb_params["colsample_bytree"],
                reg_alpha=self.lgb_params["reg_alpha"],
                reg_lambda=self.lgb_params["reg_lambda"],
                verbose=-1,
            )

            model.fit(
                X_train_aug[trn_idx], y_smoothed[trn_idx],
                sample_weight=sample_weights[trn_idx],
                eval_set=[(X_train_aug[val_idx], y_train[val_idx])],
                callbacks=[
                    lgb.early_stopping(stopping_rounds=50, verbose=False),
                    lgb.log_evaluation(period=0),
                ],
            )

            val_pred = model.predict(X_train_aug[val_idx])
            val_pred = np.clip(val_pred, 0, 1)
            test_pred = np.clip(model.predict(X_test_aug), 0, 1)

            auc = roc_auc_score(y_train[val_idx], val_pred)
            logger.info("  RH Shield fold %d AUC=%.5f", fold_i, auc)

            oof_preds[val_idx] = val_pred
            test_preds_accum += test_pred

            path = os.path.join(ARTIFACT_DIR, f"fold_{fold_i}_lgb.pkl")
            with open(path, "wb") as f:
                pickle.dump(model, f)

        test_preds = test_preds_accum / self.n_folds

        overall_auc = roc_auc_score(y_train, oof_preds)
        logger.info("RH Shield  |  Overall OOF AUC = %.5f", overall_auc)

        return oof_preds, test_preds, rh_suspicion

    # ------------------------------------------------------------------
    # Feature augmentation
    # ------------------------------------------------------------------
    @staticmethod
    def _augment_features(
        X_base: np.ndarray,
        branch_oofs: dict[str, np.ndarray],
        rh_suspicion: np.ndarray,
    ) -> np.ndarray:
        """
        Concatenate base features with branch-disagreement signals.

        Added features:
        - Pairwise absolute differences between branches (6)
        - Max branch pred, min branch pred, std of branch preds,
          mean of branch preds (4)
        - rh_suspicion score (1)
        Total: 11 extra columns.
        """
        keys = sorted(branch_oofs.keys())[:4]  # A, B, C, D
        oofs = np.stack([branch_oofs[k] for k in keys], axis=1)  # (N, 4)

        extra = []

        # Pairwise absolute differences: C(4,2) = 6
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                extra.append(np.abs(oofs[:, i] - oofs[:, j]))

        # Summary stats
        extra.append(np.max(oofs, axis=1))
        extra.append(np.min(oofs, axis=1))
        extra.append(np.std(oofs, axis=1))
        extra.append(np.mean(oofs, axis=1))

        # RH suspicion
        extra.append(rh_suspicion)

        extra_arr = np.column_stack(extra)  # (N, 11)

        return np.hstack([X_base, extra_arr])
