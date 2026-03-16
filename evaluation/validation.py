"""
HYDRA-MuleNet -- Validation Strategy
======================================
Per-fold and overall evaluation helpers for classification branches,
including threshold stability and calibration diagnostics.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    from sklearn.metrics import brier_score_loss, roc_auc_score

    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False

# Local import (same package)
from .metrics import MetricsComputer

_mc = MetricsComputer()


class ValidationStrategy:
    """Cross-fold validation reporting and calibration analysis."""

    # ------------------------------------------------------------------
    # Per-fold + overall evaluation for a single branch
    # ------------------------------------------------------------------
    def evaluate_branch(
        self,
        y_true: np.ndarray,
        y_score: np.ndarray,
        fold_assignments: np.ndarray,
        branch_name: str = "branch",
    ) -> Dict[str, Any]:
        """Compute per-fold and overall AUC / F1 plus threshold stability.

        Parameters
        ----------
        y_true : array-like, shape (n,)
        y_score : array-like, shape (n,)
        fold_assignments : array-like, shape (n,)
            Integer fold id for each sample.
        branch_name : str

        Returns
        -------
        dict
            branch, overall_auc, overall_f1, per_fold (list of dicts),
            threshold_iqr
        """
        y_true = np.asarray(y_true, dtype=np.float64)
        y_score = np.asarray(y_score, dtype=np.float64)
        fold_assignments = np.asarray(fold_assignments)

        folds = sorted(np.unique(fold_assignments))

        per_fold: List[Dict[str, Any]] = []
        best_thresholds: List[float] = []

        for fold_id in folds:
            mask = fold_assignments == fold_id
            if mask.sum() == 0 or len(np.unique(y_true[mask])) < 2:
                continue

            fold_metrics = _mc.compute_all(
                y_true[mask], y_score[mask], prefix=""
            )
            fold_metrics["fold"] = fold_id
            per_fold.append(fold_metrics)
            if not np.isnan(fold_metrics.get("best_threshold", float("nan"))):
                best_thresholds.append(fold_metrics["best_threshold"])

        # Overall
        overall = _mc.compute_all(y_true, y_score, prefix="")

        # Threshold stability = IQR of per-fold best thresholds
        if len(best_thresholds) >= 2:
            threshold_iqr = float(
                np.percentile(best_thresholds, 75)
                - np.percentile(best_thresholds, 25)
            )
        else:
            threshold_iqr = float("nan")

        return {
            "branch": branch_name,
            "overall_auc": overall.get("auc", float("nan")),
            "overall_f1": overall.get("best_f1", float("nan")),
            "overall_best_threshold": overall.get("best_threshold", float("nan")),
            "per_fold": per_fold,
            "threshold_iqr": threshold_iqr,
        }

    # ------------------------------------------------------------------
    # Calibration analysis
    # ------------------------------------------------------------------
    def evaluate_calibration(
        self,
        y_true: np.ndarray,
        y_score: np.ndarray,
        n_bins: int = 10,
    ) -> Dict[str, Any]:
        """Reliability-diagram data, Brier score, and ECE.

        Parameters
        ----------
        y_true : array-like
        y_score : array-like
        n_bins : int
            Number of equal-width bins for the reliability diagram.

        Returns
        -------
        dict
            brier_score, ece, bins (list of dicts with predicted_mean,
            actual_fraction, count)
        """
        y_true = np.asarray(y_true, dtype=np.float64)
        y_score = np.asarray(y_score, dtype=np.float64)

        # Brier score
        if _HAS_SKLEARN:
            brier = float(brier_score_loss(y_true, y_score))
        else:
            brier = float(np.mean((y_true - y_score) ** 2))

        # Reliability diagram bins
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
        bins_data: List[Dict[str, Any]] = []
        total_ece = 0.0
        total_samples = len(y_true)

        for i in range(n_bins):
            lo, hi = bin_edges[i], bin_edges[i + 1]
            if i < n_bins - 1:
                mask = (y_score >= lo) & (y_score < hi)
            else:
                mask = (y_score >= lo) & (y_score <= hi)

            count = int(mask.sum())
            if count == 0:
                bins_data.append(
                    {
                        "bin_lo": float(lo),
                        "bin_hi": float(hi),
                        "predicted_mean": float((lo + hi) / 2),
                        "actual_fraction": 0.0,
                        "count": 0,
                    }
                )
                continue

            pred_mean = float(y_score[mask].mean())
            actual_frac = float(y_true[mask].mean())
            bins_data.append(
                {
                    "bin_lo": float(lo),
                    "bin_hi": float(hi),
                    "predicted_mean": pred_mean,
                    "actual_fraction": actual_frac,
                    "count": count,
                }
            )
            total_ece += (count / total_samples) * abs(actual_frac - pred_mean)

        return {
            "brier_score": brier,
            "ece": float(total_ece),
            "bins": bins_data,
        }
