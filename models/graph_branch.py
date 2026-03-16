"""
HYDRA-MuleNet Branch D: Graph Branch
======================================
LightGBM on pre-computed graph-level features (degree centrality,
PageRank, community embeddings, etc.).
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
    "artifacts", "models", "graph"
)


class GraphBranch:
    """
    Branch D -- boosted-tree model on graph-derived features.

    Expects pre-computed node-level features (degree, PageRank,
    community id, ego-graph stats, etc.) as a flat feature matrix.
    """

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.n_folds = self.config.get("n_folds", 5)

        self.lgb_params = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "n_estimators": 600,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "max_depth": 5,
            "min_child_samples": 50,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "scale_pos_weight": 35.0,
            "verbose": -1,
        }
        self.lgb_params.update(self.config.get("lgb_params", {}))

        logger.info("GraphBranch initialised")

    # ------------------------------------------------------------------
    # Main training entry point
    # ------------------------------------------------------------------
    def train_cv(
        self,
        X_graph: np.ndarray,
        y_train: np.ndarray,
        fold_assignments: np.ndarray,
        X_graph_test: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Parameters
        ----------
        X_graph        : (N_train, G)  graph feature matrix.
        y_train        : (N_train,)    binary labels.
        fold_assignments: (N_train,)   fold ids.
        X_graph_test   : (N_test, G)   graph feature matrix for test.

        Returns
        -------
        oof_preds  : (N_train,)
        test_preds : (N_test,)
        """
        os.makedirs(ARTIFACT_DIR, exist_ok=True)

        n_train = X_graph.shape[0]
        n_test = X_graph_test.shape[0]

        oof_preds = np.zeros(n_train, dtype=np.float64)
        test_preds_accum = np.zeros(n_test, dtype=np.float64)

        unique_folds = sorted(np.unique(fold_assignments))
        assert len(unique_folds) == self.n_folds, (
            f"Expected {self.n_folds} folds, got {len(unique_folds)}"
        )

        for fold_i in unique_folds:
            logger.info("===== Graph Branch  |  Fold %d / %d =====", fold_i + 1, self.n_folds)
            trn_idx = np.where(fold_assignments != fold_i)[0]
            val_idx = np.where(fold_assignments == fold_i)[0]

            X_trn, y_trn = X_graph[trn_idx], y_train[trn_idx]
            X_val, y_val = X_graph[val_idx], y_train[val_idx]

            model = lgb.LGBMClassifier(**self.lgb_params)
            model.fit(
                X_trn, y_trn,
                eval_set=[(X_val, y_val)],
                callbacks=[
                    lgb.early_stopping(stopping_rounds=50, verbose=False),
                    lgb.log_evaluation(period=0),
                ],
            )

            val_pred = model.predict_proba(X_val)[:, 1]
            test_pred = model.predict_proba(X_graph_test)[:, 1]

            auc = roc_auc_score(y_val, val_pred)
            logger.info(
                "  Graph fold %d AUC=%.5f  best_iter=%d",
                fold_i, auc, model.best_iteration_,
            )

            oof_preds[val_idx] = val_pred
            test_preds_accum += test_pred

            # Persist model
            path = os.path.join(ARTIFACT_DIR, f"fold_{fold_i}_lgb.pkl")
            with open(path, "wb") as f:
                pickle.dump(model, f)
            logger.debug("  Saved %s", path)

        test_preds = test_preds_accum / self.n_folds

        overall_auc = roc_auc_score(y_train, oof_preds)
        logger.info("Graph Branch  |  Overall OOF AUC = %.5f", overall_auc)

        return oof_preds, test_preds
