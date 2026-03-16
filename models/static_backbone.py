"""
HYDRA-MuleNet Branch A: Static Backbone
========================================
LightGBM + XGBoost + CatBoost ensemble on static tabular features.
5-fold CV with OOF predictions and averaged test predictions.
Graceful fallback to LGB-only if XGBoost or CatBoost are unavailable.
"""

import os
import pickle
import logging
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

# Optional imports with graceful fallback
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from catboost import CatBoostClassifier, Pool
    HAS_CB = True
except ImportError:
    HAS_CB = False

logger = logging.getLogger(__name__)

ARTIFACT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "artifacts", "models", "static"
)


class StaticBackbone:
    """
    Branch A -- boosted-tree ensemble on static (non-temporal) features.

    Blend weights (when all three are available):
        0.5 * LightGBM  +  0.3 * XGBoost  +  0.2 * CatBoost

    Falls back to LightGBM-only when XGBoost / CatBoost cannot be imported.
    """

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.n_folds = self.config.get("n_folds", 5)

        # ---------- LightGBM hyperparams ----------
        self.lgb_params = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "n_estimators": 900,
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

        # ---------- XGBoost hyperparams ----------
        self.xgb_params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "n_estimators": 420,
            "learning_rate": 0.03,
            "max_depth": 6,
            "min_child_weight": 50,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "scale_pos_weight": 35.0,
            "verbosity": 0,
            "tree_method": "hist",
        }

        # ---------- CatBoost hyperparams ----------
        self.cb_params = {
            "iterations": 420,
            "learning_rate": 0.03,
            "depth": 6,
            "l2_leaf_reg": 5.0,
            "auto_class_weights": "Balanced",
            "verbose": 0,
        }

        # Blend weights
        if HAS_XGB and HAS_CB:
            self.w_lgb, self.w_xgb, self.w_cb = 0.5, 0.3, 0.2
        elif HAS_XGB:
            self.w_lgb, self.w_xgb, self.w_cb = 0.6, 0.4, 0.0
        elif HAS_CB:
            self.w_lgb, self.w_xgb, self.w_cb = 0.7, 0.0, 0.3
        else:
            self.w_lgb, self.w_xgb, self.w_cb = 1.0, 0.0, 0.0

        # Override from config if present
        self.lgb_params.update(self.config.get("lgb_params", {}))
        self.xgb_params.update(self.config.get("xgb_params", {}))
        self.cb_params.update(self.config.get("cb_params", {}))

        logger.info(
            "StaticBackbone initialised  |  XGB=%s  CB=%s  weights=(%.1f, %.1f, %.1f)",
            HAS_XGB, HAS_CB, self.w_lgb, self.w_xgb, self.w_cb,
        )

    # ------------------------------------------------------------------
    # Main training entry point
    # ------------------------------------------------------------------
    def train_cv(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        fold_assignments: np.ndarray,
        X_test: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Parameters
        ----------
        X_train : (N_train, F) feature matrix for training set.
        y_train : (N_train,) binary labels.
        fold_assignments : (N_train,) integer fold ids in [0 .. n_folds-1].
        X_test  : (N_test, F)  feature matrix for test set.

        Returns
        -------
        oof_preds          : (N_train,) out-of-fold predictions.
        test_preds         : (N_test,)  averaged test predictions.
        feature_importances: (F,)       gain-based importances from LightGBM.
        """
        os.makedirs(ARTIFACT_DIR, exist_ok=True)

        n_train = X_train.shape[0]
        n_test = X_test.shape[0]
        n_features = X_train.shape[1]

        oof_preds = np.zeros(n_train, dtype=np.float64)
        test_preds_accum = np.zeros(n_test, dtype=np.float64)
        feat_imp_accum = np.zeros(n_features, dtype=np.float64)

        unique_folds = sorted(np.unique(fold_assignments))
        assert len(unique_folds) == self.n_folds, (
            f"Expected {self.n_folds} folds, got {len(unique_folds)}"
        )

        for fold_i in unique_folds:
            logger.info("===== Static Backbone  |  Fold %d / %d =====", fold_i + 1, self.n_folds)
            trn_idx = np.where(fold_assignments != fold_i)[0]
            val_idx = np.where(fold_assignments == fold_i)[0]

            X_trn, y_trn = X_train[trn_idx], y_train[trn_idx]
            X_val, y_val = X_train[val_idx], y_train[val_idx]

            # ---- LightGBM ----
            lgb_model = lgb.LGBMClassifier(**self.lgb_params)
            lgb_model.fit(
                X_trn, y_trn,
                eval_set=[(X_val, y_val)],
                callbacks=[
                    lgb.early_stopping(stopping_rounds=50, verbose=False),
                    lgb.log_evaluation(period=0),
                ],
            )
            lgb_val_pred = lgb_model.predict_proba(X_val)[:, 1]
            lgb_test_pred = lgb_model.predict_proba(X_test)[:, 1]
            lgb_auc = roc_auc_score(y_val, lgb_val_pred)
            logger.info("  LGB fold %d AUC=%.5f  best_iter=%d", fold_i, lgb_auc, lgb_model.best_iteration_)

            feat_imp_accum += lgb_model.feature_importances_.astype(np.float64)

            _save_model(lgb_model, fold_i, "lgb")

            # ---- XGBoost ----
            if HAS_XGB:
                xgb_model = xgb.XGBClassifier(**self.xgb_params)
                xgb_model.fit(
                    X_trn, y_trn,
                    eval_set=[(X_val, y_val)],
                    early_stopping_rounds=50,
                    verbose=False,
                )
                xgb_val_pred = xgb_model.predict_proba(X_val)[:, 1]
                xgb_test_pred = xgb_model.predict_proba(X_test)[:, 1]
                xgb_auc = roc_auc_score(y_val, xgb_val_pred)
                logger.info("  XGB fold %d AUC=%.5f  best_iter=%d", fold_i, xgb_auc, xgb_model.best_iteration)
                _save_model(xgb_model, fold_i, "xgb")
            else:
                xgb_val_pred = np.zeros_like(lgb_val_pred)
                xgb_test_pred = np.zeros_like(lgb_test_pred)

            # ---- CatBoost ----
            if HAS_CB:
                cb_model = CatBoostClassifier(**self.cb_params)
                cb_model.fit(
                    Pool(X_trn, y_trn),
                    eval_set=Pool(X_val, y_val),
                    early_stopping_rounds=50,
                )
                cb_val_pred = cb_model.predict_proba(X_val)[:, 1]
                cb_test_pred = cb_model.predict_proba(X_test)[:, 1]
                cb_auc = roc_auc_score(y_val, cb_val_pred)
                logger.info("  CB  fold %d AUC=%.5f  best_iter=%d", fold_i, cb_auc, cb_model.best_iteration_)
                _save_model(cb_model, fold_i, "cb")
            else:
                cb_val_pred = np.zeros_like(lgb_val_pred)
                cb_test_pred = np.zeros_like(lgb_test_pred)

            # ---- Blend ----
            blended_val = (
                self.w_lgb * lgb_val_pred
                + self.w_xgb * xgb_val_pred
                + self.w_cb * cb_val_pred
            )
            blended_test = (
                self.w_lgb * lgb_test_pred
                + self.w_xgb * xgb_test_pred
                + self.w_cb * cb_test_pred
            )

            blend_auc = roc_auc_score(y_val, blended_val)
            logger.info("  BLEND fold %d AUC=%.5f", fold_i, blend_auc)

            oof_preds[val_idx] = blended_val
            test_preds_accum += blended_test

        # Average test predictions across folds
        test_preds = test_preds_accum / self.n_folds
        feature_importances = feat_imp_accum / self.n_folds

        overall_auc = roc_auc_score(y_train, oof_preds)
        logger.info("Static Backbone  |  Overall OOF AUC = %.5f", overall_auc)

        return oof_preds, test_preds, feature_importances


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def _save_model(model, fold_i: int, tag: str) -> None:
    """Persist a single fold model to disk via pickle."""
    path = os.path.join(ARTIFACT_DIR, f"fold_{fold_i}_{tag}.pkl")
    with open(path, "wb") as f:
        pickle.dump(model, f)
    logger.debug("  Saved %s", path)
