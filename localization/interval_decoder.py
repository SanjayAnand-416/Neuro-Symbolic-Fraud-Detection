"""
HYDRA-MuleNet -- Interval Decoder
==================================
5-stage pipeline that converts a daily suspiciousness curve into
concrete (start, end) mule-activity intervals.

Stages
------
1. Threshold-based segmentation
2. DP-based optimal interval search (prefix-sum accelerated)
3. Multi-interval detection & merging
4. Boundary refinement via start/end probability peaks
5. Plausibility constraints enforcement
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class IntervalDecoder:
    """Decode a suspiciousness curve into (start, end) intervals."""

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def decode(
        self,
        curve: np.ndarray,
        start_probs: Optional[np.ndarray] = None,
        end_probs: Optional[np.ndarray] = None,
        min_window: int = 3,
        max_window: int = 35,
        duration_penalty: float = 0.03,
        gap_merge_days: int = 5,
        confidence_threshold: float = 0.3,
    ) -> Tuple[int, int, float, float]:
        """Run the full 5-stage decode pipeline.

        Parameters
        ----------
        curve : np.ndarray, shape (T,)
            Daily suspiciousness values in [0, 1].
        start_probs, end_probs : optional arrays of same length
            Neural branch outputs indicating boundary likelihoods.
        min_window, max_window : int
            Allowed interval lengths (inclusive).
        duration_penalty : float
            Penalty per extra day beyond ``min_window``.
        gap_merge_days : int
            Maximum gap for merging neighbouring intervals.
        confidence_threshold : float
            Minimum curve value for a day to be considered suspicious.

        Returns
        -------
        (start_day_idx, end_day_idx, score, confidence)
        """
        curve = np.asarray(curve, dtype=np.float64)
        T = len(curve)

        if T == 0:
            return (0, 0, 0.0, 0.0)

        # Stage 1 -- threshold segmentation
        segments = self._stage1_segment(curve, confidence_threshold)

        # Stage 2 -- DP-based optimal interval search
        best_start, best_end, best_score = self._stage2_dp_search(
            curve,
            start_probs=start_probs,
            end_probs=end_probs,
            min_window=min_window,
            max_window=max_window,
            duration_penalty=duration_penalty,
        )

        # Stage 3 -- multi-interval detection & merging
        best_start, best_end = self._stage3_merge(
            curve,
            segments,
            best_start,
            best_end,
            gap_merge_days=gap_merge_days,
            confidence_threshold=confidence_threshold,
        )

        # Stage 4 -- boundary refinement
        best_start, best_end = self._stage4_refine(
            best_start, best_end, start_probs, end_probs, T
        )

        # Stage 4b -- gradient-based boundary sharpening
        best_start, best_end = self._stage4b_gradient_sharpen(
            curve, best_start, best_end
        )

        # Stage 5 -- plausibility constraints
        best_start, best_end = self._stage5_plausibility(
            curve, best_start, best_end, min_window, max_window
        )

        # Compute final score & confidence
        length = best_end - best_start + 1
        interval_vals = curve[best_start : best_end + 1]
        score = float(np.sum(interval_vals)) / max(length, 1)
        confidence = float(np.mean(interval_vals > confidence_threshold))

        return (int(best_start), int(best_end), float(score), float(confidence))

    # ------------------------------------------------------------------
    # Stage 1: threshold segmentation
    # ------------------------------------------------------------------
    @staticmethod
    def _stage1_segment(
        curve: np.ndarray, threshold: float
    ) -> List[Tuple[int, int]]:
        """Find contiguous regions above *threshold*."""
        above = curve > threshold
        segments: List[Tuple[int, int]] = []
        start: Optional[int] = None
        for i, val in enumerate(above):
            if val and start is None:
                start = i
            elif not val and start is not None:
                segments.append((start, i - 1))
                start = None
        if start is not None:
            segments.append((start, len(curve) - 1))
        return segments

    # ------------------------------------------------------------------
    # Stage 2: DP / prefix-sum optimal interval search
    # ------------------------------------------------------------------
    def _stage2_dp_search(
        self,
        curve: np.ndarray,
        start_probs: Optional[np.ndarray],
        end_probs: Optional[np.ndarray],
        min_window: int,
        max_window: int,
        duration_penalty: float,
    ) -> Tuple[int, int, float]:
        T = len(curve)

        # Prefix sums for O(1) range queries
        prefix = np.zeros(T + 1, dtype=np.float64)
        np.cumsum(curve, out=prefix[1:])

        def _range_sum(s: int, e: int) -> float:
            return prefix[e + 1] - prefix[s]

        # Examine every feasible start.  The former top-20 peak shortcut
        # missed gradual-onset windows and was not needed at this scale
        # (O(T * max_window), with T normally 120).
        candidate_starts = range(T)

        best_score = -np.inf
        best_start, best_end = 0, min(min_window - 1, T - 1)

        for s in candidate_starts:
            e_lo = s + min_window - 1
            e_hi = min(s + max_window - 1, T - 1)
            if e_lo > T - 1:
                continue
            for e in range(e_lo, e_hi + 1):
                length = e - s + 1
                mean_val = _range_sum(s, e) / length
                pen = duration_penalty * max(0, length - min_window)
                score = mean_val - pen

                if start_probs is not None:
                    score += 0.30 * start_probs[s]
                if end_probs is not None:
                    score += 0.30 * end_probs[e]

                if score > best_score:
                    best_score = score
                    best_start, best_end = s, e

        return best_start, best_end, best_score

    # ------------------------------------------------------------------
    # Stage 3: multi-interval detection & merging
    # ------------------------------------------------------------------
    @staticmethod
    def _stage3_merge(
        curve: np.ndarray,
        segments: List[Tuple[int, int]],
        best_start: int,
        best_end: int,
        gap_merge_days: int,
        confidence_threshold: float,
    ) -> Tuple[int, int]:
        # Identify segments outside the current best interval
        outside_segments = [
            (s, e) for s, e in segments
            if e < best_start or s > best_end
        ]

        for s, e in outside_segments:
            seg_score = float(np.mean(curve[s : e + 1]))
            if seg_score < confidence_threshold:
                continue

            # Check gap distance
            if e < best_start:
                gap = best_start - e - 1
            else:
                gap = s - best_end - 1

            if gap <= gap_merge_days:
                # Merge
                best_start = min(best_start, s)
                best_end = max(best_end, e)
            else:
                # Keep whichever has higher mean curve value
                current_mean = float(np.mean(curve[best_start : best_end + 1]))
                if seg_score > current_mean:
                    best_start, best_end = s, e

        return best_start, best_end

    # ------------------------------------------------------------------
    # Stage 4: boundary refinement with start/end probability peaks
    # ------------------------------------------------------------------
    @staticmethod
    def _stage4_refine(
        start: int,
        end: int,
        start_probs: Optional[np.ndarray],
        end_probs: Optional[np.ndarray],
        T: int,
    ) -> Tuple[int, int]:
        radius = 5

        if start_probs is not None:
            lo = max(0, start - radius)
            hi = min(T - 1, start + radius)
            window = start_probs[lo : hi + 1]
            start = lo + int(np.argmax(window))

        if end_probs is not None:
            lo = max(0, end - radius)
            hi = min(T - 1, end + radius)
            window = end_probs[lo : hi + 1]
            end = lo + int(np.argmax(window))

        # Ensure start <= end
        if start > end:
            start, end = end, start

        return start, end

    # ------------------------------------------------------------------
    # Stage 4b: gradient-based boundary sharpening
    # ------------------------------------------------------------------
    @staticmethod
    def _stage4b_gradient_sharpen(
        curve: np.ndarray,
        start: int,
        end: int,
        radius: int = 2,
    ) -> Tuple[int, int]:
        """Shift boundaries to align with curve gradient peaks.

        The start boundary should align with a positive gradient
        (activity onset) and the end boundary with a negative gradient
        (activity cessation).
        """
        T = len(curve)
        if T < 5:
            return start, end

        grad = np.gradient(curve)

        # Shift start toward strongest positive gradient within ±radius
        lo = max(0, start - radius)
        hi = min(T - 1, start + radius)
        if hi > lo:
            window = grad[lo: hi + 1]
            best_offset = int(np.argmax(window))
            candidate = lo + best_offset
            # Only accept if the gradient is actually positive
            if grad[candidate] > 0:
                start = candidate

        # Shift end toward strongest negative gradient within ±radius
        lo = max(0, end - radius)
        hi = min(T - 1, end + radius)
        if hi > lo:
            window = grad[lo: hi + 1]
            best_offset = int(np.argmin(window))
            candidate = lo + best_offset
            # Only accept if the gradient is actually negative
            if grad[candidate] < 0:
                end = candidate

        if start > end:
            start, end = end, start

        return start, end

    # ------------------------------------------------------------------
    # Stage 5: plausibility constraints
    # ------------------------------------------------------------------
    @staticmethod
    def _stage5_plausibility(
        curve: np.ndarray,
        start: int,
        end: int,
        min_window: int,
        max_window: int,
    ) -> Tuple[int, int]:
        T = len(curve)
        length = end - start + 1

        # Expand symmetrically if too short
        if length < min_window:
            deficit = min_window - length
            expand_left = deficit // 2
            expand_right = deficit - expand_left
            start = max(0, start - expand_left)
            end = min(T - 1, end + expand_right)
            # Re-check after clamping
            length = end - start + 1
            if length < min_window:
                # Try expanding the other direction
                if start == 0:
                    end = min(T - 1, start + min_window - 1)
                else:
                    start = max(0, end - min_window + 1)

        # Shrink from the side with lower curve values if too long
        length = end - start + 1
        while length > max_window and start < end:
            left_val = curve[start]
            right_val = curve[end]
            if left_val <= right_val:
                start += 1
            else:
                end -= 1
            length = end - start + 1

        return int(start), int(end)

    # ------------------------------------------------------------------
    # Timestamp conversion helper
    # ------------------------------------------------------------------
    @staticmethod
    def convert_to_timestamps(
        start_idx: int,
        end_idx: int,
        reference_date: str,
        lookback_days: int,
    ) -> Tuple[str, str]:
        """Convert day indices back to ISO-8601 date strings.

        Parameters
        ----------
        start_idx, end_idx : int
            Day indices within the lookback window (0 = oldest day).
        reference_date : str
            ISO date string for the last day in the window.
        lookback_days : int
            Total length of the lookback window.

        Returns
        -------
        (start_date_iso, end_date_iso)
        """
        ref = datetime.fromisoformat(reference_date)
        # index ``lookback_days - 1`` is the reference day itself.
        start_date = ref - timedelta(days=(lookback_days - 1) - start_idx)
        end_date = ref - timedelta(days=(lookback_days - 1) - end_idx)
        return start_date.isoformat()[:10], end_date.isoformat()[:10]
