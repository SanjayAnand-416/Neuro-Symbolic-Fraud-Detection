"""
HYDRA-MuleNet -- Suspiciousness Curve Generator
================================================
Generates daily suspiciousness curves for each account by fusing
heuristic signals with neural branch outputs, then smoothing the result
with a Savitzky-Golay (or fallback rolling-mean) filter.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional scipy import with graceful fallback
# ---------------------------------------------------------------------------
try:
    from scipy.signal import savgol_filter as _savgol_filter

    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False
    logger.warning(
        "scipy not available -- smooth_curve will fall back to rolling mean."
    )


class SuspiciousnessCurveGenerator:
    """Build, fuse, and smooth daily suspiciousness curves."""

    # Default fusion weights (must sum to 1.0)
    DEFAULT_WEIGHTS: Dict[str, float] = {
        "heuristic": 0.08,
        "daily_neural": 0.50,
        "event_neural": 0.22,
        # Boundary probabilities are consumed by IntervalDecoder; adding them
        # to a day-level suspiciousness curve changes their meaning.
        "start": 0.0,
        "end": 0.0,
    }

    # ------------------------------------------------------------------
    # 1. Heuristic curve from aggregated daily transaction data
    # ------------------------------------------------------------------
    def build_heuristic_curve(
        self,
        txn_agg_daily_df: pd.DataFrame,
        account_id: str,
        lookback_days: int = 120,
    ) -> np.ndarray:
        """Return a ``(lookback_days,)`` heuristic suspiciousness curve.

        Expected columns in *txn_agg_daily_df* (one row per account-day):
            account_id, day_idx,
            txn_count, amount, near_50k_rate, round_rate,
            new_cp_rate, night_rate

        Each feature is min-max normalised over the account's lookback
        window before the weighted combination.
        """
        acct = txn_agg_daily_df[
            txn_agg_daily_df["account_id"] == account_id
        ].copy()

        curve = np.zeros(lookback_days, dtype=np.float64)
        if acct.empty:
            return curve

        # Ensure day_idx is integer and within range
        acct = acct[acct["day_idx"].between(0, lookback_days - 1)]

        # Helper: safe min-max normalisation
        def _norm(series: pd.Series) -> pd.Series:
            mn, mx = series.min(), series.max()
            if mx - mn < 1e-12:
                return pd.Series(np.zeros(len(series)), index=series.index)
            return (series - mn) / (mx - mn)

        txn_count_norm = _norm(acct["txn_count"])
        amount_norm = _norm(acct["amount"])
        near_50k_rate = acct.get("near_50k_rate", pd.Series(0.0, index=acct.index))
        round_rate = acct.get("round_rate", pd.Series(0.0, index=acct.index))
        new_cp_rate = acct.get("new_cp_rate", pd.Series(0.0, index=acct.index))
        night_rate = acct.get("night_rate", pd.Series(0.0, index=acct.index))

        combined = (
            0.30 * txn_count_norm
            + 0.20 * amount_norm
            + 0.15 * near_50k_rate
            + 0.15 * round_rate
            + 0.10 * new_cp_rate
            + 0.10 * night_rate
        )

        day_indices = acct["day_idx"].astype(int).values
        curve[day_indices] = combined.values

        # Normalise to [0, 1]
        mn, mx = curve.min(), curve.max()
        if mx - mn > 1e-12:
            curve = (curve - mn) / (mx - mn)

        return curve

    # ------------------------------------------------------------------
    # 2. Fuse multiple curves with weight redistribution
    # ------------------------------------------------------------------
    def fuse_curves(
        self,
        heuristic: Optional[np.ndarray] = None,
        daily_neural: Optional[np.ndarray] = None,
        event_neural: Optional[np.ndarray] = None,
        start_probs: Optional[np.ndarray] = None,
        end_probs: Optional[np.ndarray] = None,
        weights: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        """Weighted fusion of available curves.

        If a curve is ``None`` (branch failed / unavailable) its weight
        is redistributed proportionally among the remaining curves.

        Returns
        -------
        np.ndarray
            Fused curve of shape ``(lookback_days,)`` in [0, 1].
        """
        base_weights = dict(weights or self.DEFAULT_WEIGHTS)

        named_curves: Dict[str, Optional[np.ndarray]] = {
            "heuristic": heuristic,
            "daily_neural": daily_neural,
            "event_neural": event_neural,
            "start": start_probs,
            "end": end_probs,
        }

        # Determine which curves are available
        available: Dict[str, np.ndarray] = {}
        missing_weight = 0.0
        for key, arr in named_curves.items():
            if arr is not None:
                available[key] = np.asarray(arr, dtype=np.float64)
            else:
                missing_weight += base_weights.get(key, 0.0)

        if not available:
            raise ValueError("All curves are None -- at least one is required.")

        # Redistribute missing weight proportionally
        total_available_weight = sum(base_weights[k] for k in available)
        if total_available_weight < 1e-12:
            # Fallback: equal weights
            adjusted = {k: 1.0 / len(available) for k in available}
        else:
            scale = 1.0 / total_available_weight
            adjusted = {k: base_weights[k] * scale for k in available}

        # Determine output length (use max length among available curves)
        length = max(c.shape[0] for c in available.values())

        fused = np.zeros(length, dtype=np.float64)
        for key, arr in available.items():
            padded = np.zeros(length, dtype=np.float64)
            padded[: len(arr)] = arr
            fused += adjusted[key] * padded

        # Clip to [0, 1]
        np.clip(fused, 0.0, 1.0, out=fused)
        return fused

    # ------------------------------------------------------------------
    # 3. Smooth the curve
    # ------------------------------------------------------------------
    def smooth_curve(
        self,
        curve: np.ndarray,
        window: int = 7,
        polyorder: int = 2,
    ) -> np.ndarray:
        """Apply Savitzky-Golay (or rolling-mean fallback) smoothing.

        Parameters
        ----------
        curve : array-like, shape (T,)
        window : int
            Smoothing window size (must be odd for Savitzky-Golay).
        polyorder : int
            Polynomial order for Savitzky-Golay.

        Returns
        -------
        np.ndarray
            Smoothed curve clipped to [0, 1].
        """
        curve = np.asarray(curve, dtype=np.float64).copy()

        # Ensure window is odd and not larger than the curve length
        if window % 2 == 0:
            window += 1
        window = min(window, len(curve))
        if window % 2 == 0:
            window = max(window - 1, 1)

        if window < 3 or len(curve) < window:
            # Too short to smooth
            return np.clip(curve, 0.0, 1.0)

        if _HAS_SCIPY:
            order = min(polyorder, window - 1)
            smoothed = _savgol_filter(curve, window_length=window, polyorder=order)
        else:
            # Simple rolling mean fallback
            kernel = np.ones(window) / window
            # Use 'same' mode and handle edges with reflect padding
            pad_width = window // 2
            padded = np.pad(curve, pad_width, mode="reflect")
            smoothed = np.convolve(padded, kernel, mode="valid")

        return np.clip(smoothed, 0.0, 1.0)
