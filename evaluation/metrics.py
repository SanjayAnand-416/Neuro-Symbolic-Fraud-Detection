"""
HYDRA-MuleNet -- Metrics Computer
===================================
Core classification and temporal-window evaluation metrics used across
training, validation, and final reporting.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Optional sklearn imports (graceful fallback for lightweight envs)
try:
    from sklearn.metrics import (
        auc as _auc,
        precision_recall_curve,
        roc_auc_score,
        roc_curve,
    )

    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False
    logger.warning("scikit-learn not available -- MetricsComputer will be limited.")


class MetricsComputer:
    """Compute classification and temporal-localisation metrics."""

    # ------------------------------------------------------------------
    # Classification metrics
    # ------------------------------------------------------------------
    def compute_all(
        self,
        y_true: np.ndarray,
        y_score: np.ndarray,
        prefix: str = "",
    ) -> Dict[str, float]:
        """AUC-ROC, PR-AUC, best F1, and associated precision/recall.

        Parameters
        ----------
        y_true : array-like, shape (n,)
            Binary ground-truth labels.
        y_score : array-like, shape (n,)
            Predicted probabilities / scores.
        prefix : str
            Optional prefix for dictionary keys (e.g. ``"branch1_"``).

        Returns
        -------
        dict with keys:
            {prefix}auc, {prefix}pr_auc, {prefix}best_f1,
            {prefix}best_threshold, {prefix}precision, {prefix}recall
        """
        y_true = np.asarray(y_true, dtype=np.float64)
        y_score = np.asarray(y_score, dtype=np.float64)

        result: Dict[str, float] = {}

        if not _HAS_SKLEARN:
            logger.error("sklearn required for compute_all")
            return result

        # Guard: need both classes present
        if len(np.unique(y_true)) < 2:
            logger.warning("Only one class in y_true -- metrics undefined.")
            result[f"{prefix}auc"] = float("nan")
            result[f"{prefix}pr_auc"] = float("nan")
            result[f"{prefix}best_f1"] = float("nan")
            result[f"{prefix}best_threshold"] = float("nan")
            result[f"{prefix}precision"] = float("nan")
            result[f"{prefix}recall"] = float("nan")
            return result

        # AUC-ROC
        result[f"{prefix}auc"] = float(roc_auc_score(y_true, y_score))

        # PR-AUC
        prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_score)
        result[f"{prefix}pr_auc"] = float(_auc(rec_curve, prec_curve))

        # Threshold sweep for best F1
        sweep_df = self.threshold_sweep(y_true, y_score, n_thresholds=100)
        best_row = sweep_df.loc[sweep_df["f1"].idxmax()]
        result[f"{prefix}best_f1"] = float(best_row["f1"])
        result[f"{prefix}best_threshold"] = float(best_row["threshold"])
        result[f"{prefix}precision"] = float(best_row["precision"])
        result[f"{prefix}recall"] = float(best_row["recall"])

        return result

    # ------------------------------------------------------------------
    # Threshold sweep
    # ------------------------------------------------------------------
    @staticmethod
    def threshold_sweep(
        y_true: np.ndarray,
        y_score: np.ndarray,
        n_thresholds: int = 100,
    ) -> pd.DataFrame:
        """Sweep thresholds from 0.01 to 0.99.

        Returns
        -------
        pd.DataFrame
            Columns: threshold, f1, precision, recall, tp, fp, fn, tn
        """
        y_true = np.asarray(y_true, dtype=np.float64)
        y_score = np.asarray(y_score, dtype=np.float64)

        thresholds = np.linspace(0.01, 0.99, n_thresholds)
        rows: List[Dict[str, Any]] = []

        for thr in thresholds:
            pred = (y_score >= thr).astype(int)
            tp = int(np.sum((pred == 1) & (y_true == 1)))
            fp = int(np.sum((pred == 1) & (y_true == 0)))
            fn = int(np.sum((pred == 0) & (y_true == 1)))
            tn = int(np.sum((pred == 0) & (y_true == 0)))

            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = (
                2 * precision * recall / max(precision + recall, 1e-12)
            )

            rows.append(
                {
                    "threshold": float(thr),
                    "f1": f1,
                    "precision": precision,
                    "recall": recall,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "tn": tn,
                }
            )

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Temporal IoU for window localisation
    # ------------------------------------------------------------------
    @staticmethod
    def compute_temporal_iou(
        pred_windows: Dict[str, Tuple[int, int]],
        true_windows: Dict[str, Tuple[int, int]],
    ) -> Dict[str, float]:
        """Compute temporal Intersection-over-Union for each account.

        Parameters
        ----------
        pred_windows : dict
            ``{account_id: (start_idx, end_idx)}``
        true_windows : dict
            ``{account_id: (start_idx, end_idx)}``

        Returns
        -------
        dict with keys: mean_iou, median_iou, coverage
        """
        ious: List[float] = []
        matched = 0

        for acct_id, (ts, te) in true_windows.items():
            if acct_id not in pred_windows:
                continue
            ps, pe = pred_windows[acct_id]
            matched += 1

            inter_start = max(ts, ps)
            inter_end = min(te, pe)
            intersection = max(0, inter_end - inter_start + 1)

            union_start = min(ts, ps)
            union_end = max(te, pe)
            union = max(1, union_end - union_start + 1)

            ious.append(intersection / union)

        n_true_pos = len(true_windows)
        coverage = matched / max(n_true_pos, 1)

        return {
            "mean_iou": float(np.mean(ious)) if ious else 0.0,
            "median_iou": float(np.median(ious)) if ious else 0.0,
            "coverage": float(coverage),
        }

    # ------------------------------------------------------------------
    # Window proxy metrics (when only flag dates are available)
    # ------------------------------------------------------------------
    @staticmethod
    def compute_window_proxy(
        pred_windows_df: pd.DataFrame,
        flag_dates_df: pd.DataFrame,
    ) -> Dict[str, float]:
        """Proxy quality metrics for predicted windows.

        Parameters
        ----------
        pred_windows_df : DataFrame
            Columns: account_id, window_start (date), window_end (date)
        flag_dates_df : DataFrame
            Columns: account_id, mule_flag_date (date)

        Returns
        -------
        dict with keys: containment_rate, median_window_len,
                        p90_window_len, max_window_len
        """
        pred = pred_windows_df.copy()
        flags = flag_dates_df.copy()

        # Ensure dates
        for col in ["window_start", "window_end"]:
            pred[col] = pd.to_datetime(pred[col])
        flags["mule_flag_date"] = pd.to_datetime(flags["mule_flag_date"])

        merged = pred.merge(flags, on="account_id", how="inner")
        if merged.empty:
            return {
                "containment_rate": 0.0,
                "median_window_len": 0.0,
                "p90_window_len": 0.0,
                "max_window_len": 0.0,
            }

        # Containment: flag_date within window or within 30 days of window
        within_window = (
            (merged["mule_flag_date"] >= merged["window_start"])
            & (merged["mule_flag_date"] <= merged["window_end"])
        )
        near_window = (
            (merged["mule_flag_date"] >= merged["window_start"] - pd.Timedelta(days=30))
            & (merged["mule_flag_date"] <= merged["window_end"] + pd.Timedelta(days=30))
        )
        containment_rate = float(
            (within_window | near_window).sum() / max(len(merged), 1)
        )

        # Window length stats
        window_lens = (pred["window_end"] - pred["window_start"]).dt.days + 1

        return {
            "containment_rate": containment_rate,
            "median_window_len": float(window_lens.median()),
            "p90_window_len": float(window_lens.quantile(0.90)),
            "max_window_len": float(window_lens.max()),
        }
