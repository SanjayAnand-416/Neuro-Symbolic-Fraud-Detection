"""
HYDRA-MuleNet -- Multi-Objective Optimiser
============================================
Randomised search over branch weights, classification / window
thresholds, curve fusion weights, and interval decoder parameters.

Objective = AUC + best_F1 + 1.5 * temporal_IoU
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    from sklearn.metrics import roc_auc_score

    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False

from ..evaluation.metrics import MetricsComputer
from ..localization.curves import SuspiciousnessCurveGenerator
from ..localization.interval_decoder import IntervalDecoder

_mc = MetricsComputer()
_cg = SuspiciousnessCurveGenerator()
_id = IntervalDecoder()


def _random_simplex(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a point uniformly on the (n-1)-simplex."""
    vals = rng.uniform(0, 1, size=n)
    vals /= vals.sum()
    return vals


class MultiObjectiveOptimizer:
    """Randomised multi-objective search for HYDRA-MuleNet hyper-params."""

    def optimize(
        self,
        oof_preds_dict: Dict[str, np.ndarray],
        y_train: np.ndarray,
        fold_assignments: np.ndarray,
        curves_dict: Dict[str, Dict[str, np.ndarray]],
        flag_dates: Optional[pd.DataFrame] = None,
        master_df: Optional[pd.DataFrame] = None,
        n_iterations: int = 50,
        seed: int = 42,
    ) -> Tuple[Dict[str, Any], float]:
        """Run randomised search.

        Parameters
        ----------
        oof_preds_dict : dict
            ``{branch_name: oof_scores}`` each shape (n,).
            Expected keys (up to 5 branches): e.g.
            ``['gbm', 'daily_neural', 'event_neural', 'start', 'end']``
        y_train : array-like, shape (n,)
        fold_assignments : array-like, shape (n,)
        curves_dict : dict
            ``{account_id: {'heuristic': arr, 'daily_neural': arr, ...}}``
        flag_dates : DataFrame or None
            Columns: account_id, mule_flag_date
        master_df : DataFrame or None
        n_iterations : int
        seed : int

        Returns
        -------
        (best_params, best_objective)
        """
        rng = np.random.default_rng(seed)
        y_train = np.asarray(y_train, dtype=np.float64)
        fold_assignments = np.asarray(fold_assignments)

        branch_names = sorted(oof_preds_dict.keys())
        n_branches = len(branch_names)
        branch_arrays = np.column_stack(
            [np.asarray(oof_preds_dict[b], dtype=np.float64) for b in branch_names]
        )

        best_objective = -np.inf
        best_params: Dict[str, Any] = {}

        for iteration in range(n_iterations):
            # ----- Sample hyper-parameters -----
            branch_weights = _random_simplex(n_branches, rng)
            classification_threshold = rng.uniform(0.05, 0.95)
            window_threshold = rng.uniform(0.05, 0.95)
            curve_weights_raw = _random_simplex(4, rng)  # heuristic, daily, event, start
            min_window = int(rng.integers(2, 8))
            max_window = int(rng.integers(14, 46))
            gap_merge = int(rng.integers(3, 11))
            smoothing_window = int(rng.integers(5, 12))
            if smoothing_window % 2 == 0:
                smoothing_window += 1

            # ----- 1. Blend OOF preds -----
            blended = branch_arrays @ branch_weights

            # ----- 2. Classification metrics -----
            if not _HAS_SKLEARN or len(np.unique(y_train)) < 2:
                continue

            try:
                auc_val = float(roc_auc_score(y_train, blended))
            except Exception:
                continue

            sweep = _mc.threshold_sweep(y_train, blended, n_thresholds=50)
            best_f1 = float(sweep["f1"].max())

            # ----- 3. Generate windows & compute real Temporal IoU -----
            temporal_ious: List[float] = []
            account_ids = list(curves_dict.keys())
            sample_size = min(100, len(account_ids))
            sampled_ids = rng.choice(
                account_ids, size=sample_size, replace=False
            ) if len(account_ids) > 0 else []

            # Build flag_date lookup for IoU computation
            flag_date_map: Dict[str, int] = {}
            if flag_dates is not None and len(flag_dates) > 0:
                for _, row in flag_dates.iterrows():
                    aid = row.get("account_id")
                    fd = row.get("mule_flag_date")
                    if aid is not None and fd is not None and not pd.isna(fd):
                        flag_date_map[str(aid)] = int(fd) if isinstance(fd, (int, float)) else -1

            for acct_id in sampled_ids:
                acct_curves = curves_dict[acct_id]
                heuristic = acct_curves.get("heuristic")
                daily_neural = acct_curves.get("daily_neural")
                event_neural = acct_curves.get("event_neural")
                start_probs = acct_curves.get("start")
                end_probs = acct_curves.get("end")

                curve_weight_map = {
                    "heuristic": float(curve_weights_raw[0]),
                    "daily_neural": float(curve_weights_raw[1]),
                    "event_neural": float(curve_weights_raw[2]),
                    "start": float(curve_weights_raw[3]),
                    "end": 0.0,
                }

                try:
                    fused = _cg.fuse_curves(
                        heuristic=heuristic,
                        daily_neural=daily_neural,
                        event_neural=event_neural,
                        start_probs=start_probs,
                        end_probs=end_probs,
                        weights=curve_weight_map,
                    )
                except ValueError:
                    continue

                smoothed = _cg.smooth_curve(fused, window=smoothing_window)

                start_idx, end_idx, score, conf = _id.decode(
                    smoothed,
                    start_probs=start_probs,
                    end_probs=end_probs,
                    min_window=min_window,
                    max_window=max_window,
                    gap_merge_days=gap_merge,
                    confidence_threshold=window_threshold,
                )

                # Compute real Temporal IoU against ground truth if available
                acct_key = str(acct_id)
                if acct_key in flag_date_map and flag_date_map[acct_key] >= 0:
                    fd = flag_date_map[acct_key]
                    # Ground truth window: [flag_date - 14, flag_date]
                    true_start = max(0, fd - 14)
                    true_end = fd
                    # Span IoU
                    inter_start = max(start_idx, true_start)
                    inter_end = min(end_idx, true_end)
                    intersection = max(0, inter_end - inter_start + 1)
                    union = max(end_idx, true_end) - min(start_idx, true_start) + 1
                    iou = intersection / max(union, 1)
                    temporal_ious.append(iou)
                elif conf > 0:
                    # Fallback: use score * confidence as proxy
                    temporal_ious.append(score * conf)

            mean_iou = float(np.mean(temporal_ious)) if temporal_ious else 0.0

            # ----- 4. Composite objective (IoU weighted at 1.5x) -----
            objective = auc_val + best_f1 + 1.5 * mean_iou

            if objective > best_objective:
                best_objective = objective
                best_params = {
                    "branch_weights": {
                        name: float(w) for name, w in zip(branch_names, branch_weights)
                    },
                    "classification_threshold": float(classification_threshold),
                    "window_threshold": float(window_threshold),
                    "curve_weights": {
                        "heuristic": float(curve_weights_raw[0]),
                        "daily_neural": float(curve_weights_raw[1]),
                        "event_neural": float(curve_weights_raw[2]),
                        "start": float(curve_weights_raw[3]),
                    },
                    "min_window": min_window,
                    "max_window": max_window,
                    "gap_merge": gap_merge,
                    "smoothing_window": smoothing_window,
                    "objective": float(objective),
                    "auc": float(auc_val),
                    "best_f1": float(best_f1),
                    "pseudo_iou": float(mean_iou),
                    "iteration": iteration,
                }
                logger.info(
                    "Iteration %d: new best objective=%.4f "
                    "(AUC=%.4f, F1=%.4f, pIoU=%.4f)",
                    iteration,
                    objective,
                    auc_val,
                    best_f1,
                    mean_iou,
                )

        logger.info(
            "Optimisation complete. Best objective=%.4f at iteration %d",
            best_objective,
            best_params.get("iteration", -1),
        )
        return best_params, float(best_objective)
