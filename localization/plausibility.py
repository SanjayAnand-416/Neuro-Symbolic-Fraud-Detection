"""
HYDRA-MuleNet -- Plausibility Filter
=====================================
Applies domain-driven duration priors to predicted mule-activity
intervals so that every window falls within behaviourally reasonable
bounds.
"""

from __future__ import annotations

import logging
from typing import Dict, Tuple

logger = logging.getLogger(__name__)


class PlausibilityFilter:
    """Enforce domain-informed duration priors on activity windows."""

    # (min_days, max_days) per dominant behavioural archetype
    # Covers all 7 RH proxy behavior types plus extras
    DURATION_PRIORS: Dict[str, Tuple[int, int]] = {
        "default": (3, 35),
        "rapid_pass_through": (1, 14),
        "dormant_activation": (3, 30),
        "structuring": (7, 45),
        "salary_cycle": (3, 10),
        "fan_in_fan_out": (3, 21),
        "geographic_anomaly": (3, 28),
        "new_account_high_value": (2, 21),
        "income_mismatch": (5, 35),
    }

    def apply(
        self,
        start_idx: int,
        end_idx: int,
        dominant_behavior: str = "default",
        curve_length: int | None = None,
    ) -> Tuple[int, int]:
        """Enforce duration priors, expanding or shrinking as needed.

        Parameters
        ----------
        start_idx, end_idx : int
            Current interval boundaries (inclusive).
        dominant_behavior : str
            Key into ``DURATION_PRIORS``.
        curve_length : int or None
            Total number of days in the curve (for clamping).  If
            ``None`` no upper-bound clamping is applied.

        Returns
        -------
        (adjusted_start, adjusted_end)
        """
        prior = self.DURATION_PRIORS.get(
            dominant_behavior, self.DURATION_PRIORS["default"]
        )
        min_days, max_days = prior

        length = end_idx - start_idx + 1

        # --- Expand if too short ---
        if length < min_days:
            deficit = min_days - length
            expand_left = deficit // 2
            expand_right = deficit - expand_left
            start_idx -= expand_left
            end_idx += expand_right

        # --- Shrink if too long ---
        if (end_idx - start_idx + 1) > max_days:
            excess = (end_idx - start_idx + 1) - max_days
            shrink_left = excess // 2
            shrink_right = excess - shrink_left
            start_idx += shrink_left
            end_idx -= shrink_right

        # --- Clamp to valid range ---
        start_idx = max(0, start_idx)
        if curve_length is not None:
            end_idx = min(curve_length - 1, end_idx)

        # Final sanity: ensure start <= end
        if start_idx > end_idx:
            mid = (start_idx + end_idx) // 2
            start_idx = mid
            end_idx = mid

        logger.debug(
            "Plausibility(%s): adjusted to [%d, %d] (len=%d, prior=%s)",
            dominant_behavior,
            start_idx,
            end_idx,
            end_idx - start_idx + 1,
            prior,
        )
        return int(start_idx), int(end_idx)
