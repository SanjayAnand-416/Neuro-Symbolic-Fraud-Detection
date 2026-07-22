"""
HYDRA-MuleNet -- Robustness Evaluator
=======================================
Slice-level performance analysis and RBI Regulatory Health (RH) proxy
metrics for audit readiness.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    from sklearn.metrics import roc_auc_score

    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False

from .metrics import MetricsComputer

_mc = MetricsComputer()


class RobustnessEvaluator:
    """Slice-level metrics and RH proxy computation."""

    def adversarial_validation(
        self, train_features: pd.DataFrame, test_features: pd.DataFrame, n_estimators: int = 200
    ) -> Dict[str, Any]:
        """Detect train/test drift using an OOF classifier, never in-sample AUC."""
        if not _HAS_SKLEARN:
            raise ImportError("scikit-learn is required for adversarial validation")
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.model_selection import StratifiedKFold, cross_val_predict

        cols = sorted(set(train_features.columns).intersection(test_features.columns))
        if not cols:
            raise ValueError("train and test features have no shared columns")
        X = pd.concat([train_features[cols], test_features[cols]], ignore_index=True)
        X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0)
        y = np.r_[np.zeros(len(train_features)), np.ones(len(test_features))]
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        model = HistGradientBoostingClassifier(max_iter=n_estimators, max_depth=3, random_state=42)
        pred = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        model.fit(X, y)
        return {
            "oof_auc": float(roc_auc_score(y, pred)),
            "n_features": len(cols),
            "feature_importance_available": False,
            "warning": "Investigate drift when OOF AUC exceeds 0.60.",
        }

    def leave_one_group_out(
        self, y_true: np.ndarray, y_score: np.ndarray, groups: pd.Series
    ) -> pd.DataFrame:
        """Report held-out-group score quality; groups with one class are skipped."""
        rows = []
        for group in sorted(groups.dropna().unique(), key=str):
            mask = groups.to_numpy() == group
            if mask.sum() < 2 or len(np.unique(y_true[mask])) < 2:
                continue
            rows.append({"group": str(group), "n_samples": int(mask.sum()),
                         "auc": float(roc_auc_score(y_true[mask], y_score[mask]))})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Slice metrics
    # ------------------------------------------------------------------
    def compute_slice_metrics(
        self,
        y_true: np.ndarray,
        y_score: np.ndarray,
        master_df: pd.DataFrame,
        slices: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Per-slice AUC and best-F1 across demographic / product cohorts.

        Parameters
        ----------
        y_true : array-like, shape (n,)
        y_score : array-like, shape (n,)
        master_df : DataFrame
            Must be aligned (same index) with y_true / y_score.
        slices : list of str
            Column names in *master_df* to slice by.

        Returns
        -------
        DataFrame
            slice_col, slice_val, n_samples, n_positive, auc, best_f1
        """
        if slices is None:
            slices = [
                "gender",
                "branch_type",
                "product_family",
                "scheme_code",
                "account_status",
                "rural_branch",
            ]

        y_true = np.asarray(y_true, dtype=np.float64)
        y_score = np.asarray(y_score, dtype=np.float64)

        rows: List[Dict[str, Any]] = []

        for col in slices:
            if col not in master_df.columns:
                logger.warning("Slice column '%s' not in master_df -- skipped.", col)
                continue

            values = master_df[col].values
            for uval in sorted(master_df[col].dropna().unique(), key=str):
                mask = values == uval
                n_samples = int(mask.sum())
                n_positive = int(y_true[mask].sum())

                if n_samples < 10 or n_positive < 1 or n_positive == n_samples:
                    auc_val = float("nan")
                    f1_val = float("nan")
                else:
                    metrics = _mc.compute_all(y_true[mask], y_score[mask])
                    auc_val = metrics.get("auc", float("nan"))
                    f1_val = metrics.get("best_f1", float("nan"))

                rows.append(
                    {
                        "slice_col": col,
                        "slice_val": str(uval),
                        "n_samples": n_samples,
                        "n_positive": n_positive,
                        "auc": auc_val,
                        "best_f1": f1_val,
                    }
                )

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # RH proxy metrics (7 regulatory-health proxies)
    # ------------------------------------------------------------------
    def compute_rh_proxies(
        self,
        y_true: np.ndarray,
        y_score: np.ndarray,
        branch_oofs: Dict[str, np.ndarray],
        behavior_scores: np.ndarray,
        master_df: pd.DataFrame,
    ) -> Dict[str, float]:
        """Seven regulatory-health proxy metrics.

        Parameters
        ----------
        y_true : array-like, shape (n,)
        y_score : array-like, shape (n,)  -- fused ensemble scores
        branch_oofs : dict
            ``{branch_name: oof_scores}`` each shape (n,)
        behavior_scores : array-like, shape (n,)
        master_df : DataFrame
            Must contain ``customer_id`` if multi-account consistency
            is to be assessed.

        Returns
        -------
        dict with 7 proxy values
        """
        y_true = np.asarray(y_true, dtype=np.float64)
        y_score = np.asarray(y_score, dtype=np.float64)
        behavior_scores = np.asarray(behavior_scores, dtype=np.float64)

        positives = y_true == 1
        n_pos = int(positives.sum())

        results: Dict[str, float] = {}

        # --- 1. Multi-branch consensus ---
        # % of positives where max(branch_oofs) < 0.10
        if branch_oofs and n_pos > 0:
            stacked = np.column_stack(
                [np.asarray(v, dtype=np.float64) for v in branch_oofs.values()]
            )
            max_oof = stacked.max(axis=1)
            low_consensus = (max_oof[positives] < 0.10).sum()
            results["multi_branch_consensus_low_pct"] = float(
                low_consensus / n_pos
            )
        else:
            results["multi_branch_consensus_low_pct"] = float("nan")

        # --- 2. Behavior coverage ---
        if n_pos > 0:
            high_behavior = (behavior_scores[positives] > 0.5).sum()
            results["behavior_coverage_pct"] = float(high_behavior / n_pos)
        else:
            results["behavior_coverage_pct"] = float("nan")

        # --- 3. Label flip count ---
        # Positives that would flip with ensemble denoising (score < 0.20)
        if n_pos > 0:
            flips = int((y_score[positives] < 0.20).sum())
            results["label_flip_count"] = flips
        else:
            results["label_flip_count"] = 0

        # --- 4. Worst-group AUC gap ---
        slice_df = self.compute_slice_metrics(
            y_true,
            y_score,
            master_df,
            slices=["gender", "branch_type", "product_family"],
        )
        valid_aucs = slice_df["auc"].dropna()
        if len(valid_aucs) >= 2:
            results["worst_group_auc_gap"] = float(
                valid_aucs.max() - valid_aucs.min()
            )
        else:
            results["worst_group_auc_gap"] = float("nan")

        # --- 5. Customer consistency ---
        if "customer_id" in master_df.columns and n_pos > 0:
            df_tmp = master_df.copy()
            df_tmp["_y_true"] = y_true
            df_tmp["_y_pred"] = (y_score >= 0.5).astype(int)
            multi = df_tmp.groupby("customer_id").filter(lambda g: len(g) > 1)
            if len(multi) > 0:
                consistency = multi.groupby("customer_id").apply(
                    lambda g: (g["_y_true"].nunique() > 1) or (g["_y_pred"].nunique() > 1),
                    include_groups=False,
                )
                results["customer_inconsistency_pct"] = float(
                    consistency.sum() / max(len(consistency), 1)
                )
            else:
                results["customer_inconsistency_pct"] = 0.0
        else:
            results["customer_inconsistency_pct"] = float("nan")

        # --- 6. Threshold sensitivity ---
        overall = _mc.compute_all(y_true, y_score)
        best_thr = overall.get("best_threshold", 0.5)
        best_f1 = overall.get("best_f1", 0.0)

        def _f1_at_thr(thr: float) -> float:
            pred = (y_score >= thr).astype(int)
            tp = ((pred == 1) & (y_true == 1)).sum()
            fp = ((pred == 1) & (y_true == 0)).sum()
            fn = ((pred == 0) & (y_true == 1)).sum()
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            return 2 * prec * rec / max(prec + rec, 1e-12)

        f1_lo = _f1_at_thr(max(0.01, best_thr - 0.05))
        f1_hi = _f1_at_thr(min(0.99, best_thr + 0.05))
        results["threshold_sensitivity"] = float(
            best_f1 - min(f1_lo, f1_hi)
        )

        # --- 7. Hard-negative FP rate ---
        negatives = y_true == 0
        n_neg = int(negatives.sum())
        if n_neg >= 500:
            neg_scores = y_score[negatives]
            top500_mask = neg_scores >= np.sort(neg_scores)[-500]
            top500_count = int(top500_mask.sum())
            # FP rate = fraction predicted positive among top-500 negatives
            top500_indices = np.where(negatives)[0][
                np.argsort(neg_scores)[-500:]
            ]
            best_thr_val = best_thr
            fp_in_top500 = int((y_score[top500_indices] >= best_thr_val).sum())
            results["hard_negative_fp_rate"] = float(fp_in_top500 / 500)
        else:
            results["hard_negative_fp_rate"] = float("nan")

        return results

    # ------------------------------------------------------------------
    # Worst-group report
    # ------------------------------------------------------------------
    def worst_group_report(
        self, slice_metrics_df: pd.DataFrame
    ) -> Dict[str, Any]:
        """Identify worst-performing cohort, gaps, and recommendations.

        Returns
        -------
        dict
            worst_slice_col, worst_slice_val, worst_auc, worst_f1,
            auc_gap, f1_gap, recommendations (list of str)
        """
        df = slice_metrics_df.dropna(subset=["auc", "best_f1"])
        if df.empty:
            return {
                "worst_slice_col": None,
                "worst_slice_val": None,
                "worst_auc": float("nan"),
                "worst_f1": float("nan"),
                "auc_gap": float("nan"),
                "f1_gap": float("nan"),
                "recommendations": ["Insufficient data for worst-group analysis."],
            }

        worst_idx = df["auc"].idxmin()
        worst = df.loc[worst_idx]

        best_auc = df["auc"].max()
        best_f1 = df["best_f1"].max()

        recommendations: List[str] = []
        auc_gap = best_auc - worst["auc"]
        f1_gap = best_f1 - worst["best_f1"]

        if auc_gap > 0.10:
            recommendations.append(
                f"AUC gap of {auc_gap:.3f} exceeds 0.10 -- "
                f"consider up-sampling the '{worst['slice_val']}' cohort "
                f"or adding cohort-specific features."
            )
        if f1_gap > 0.15:
            recommendations.append(
                f"F1 gap of {f1_gap:.3f} exceeds 0.15 -- "
                f"review threshold calibration for '{worst['slice_val']}'."
            )
        if worst["n_positive"] < 20:
            recommendations.append(
                f"Only {worst['n_positive']} positives in worst group -- "
                f"metrics may be unreliable."
            )
        if not recommendations:
            recommendations.append("No significant performance gaps detected.")

        return {
            "worst_slice_col": worst["slice_col"],
            "worst_slice_val": worst["slice_val"],
            "worst_auc": float(worst["auc"]),
            "worst_f1": float(worst["best_f1"]),
            "auc_gap": float(auc_gap),
            "f1_gap": float(f1_gap),
            "recommendations": recommendations,
        }
