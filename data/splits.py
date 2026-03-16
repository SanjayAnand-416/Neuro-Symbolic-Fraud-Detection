"""
HYDRA-MuleNet Leakage-Safe Splitting
======================================
Produces stratified, group-aware (customer_id) cross-validation folds
that prevent customer-level data leakage between train and validation.
"""

import os
import logging
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_PATH = Path("/Users/tejeshwarcdr/Desktop/IIT_Delhi/IIT_Delhi")
ARTIFACTS_DIR = BASE_PATH / "hydra_mulenet" / "artifacts"
CACHE_DIR = ARTIFACTS_DIR / "cache"


class LeakageSafeSplitter:
    """
    Creates cross-validation fold assignments that are:
        1. Stratified on the target (is_mule) to preserve class balance.
        2. Grouped by customer_id so that all accounts belonging to the
           same customer fall into the same fold (prevents leakage).
    """

    def __init__(self, base_path: Optional[Path] = None):
        self.base_path = base_path or BASE_PATH
        self.artifacts_dir = self.base_path / "hydra_mulenet" / "artifacts"
        self.cache_dir = self.artifacts_dir / "cache"

    # ------------------------------------------------------------------
    # Fold construction
    # ------------------------------------------------------------------
    def build_folds(
        self,
        master_df: pd.DataFrame,
        n_folds: int = 5,
        seed: int = 42,
    ) -> pd.DataFrame:
        """
        Build stratified-group k-fold assignments for the training set.

        Parameters
        ----------
        master_df : pd.DataFrame
            Must contain at least: account_id, customer_id, is_mule, is_train.
        n_folds : int
            Number of folds (default 5).
        seed : int
            Random seed for reproducibility.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns [account_id, fold] saved to
            ``artifacts/cache/fold_assignments.parquet``.
        """
        logger.info(
            "Building %d leakage-safe folds (seed=%d) ...", n_folds, seed
        )

        # ---- Filter to training rows only ----
        train_mask = master_df["is_train"] == 1
        train_df = master_df.loc[train_mask, ["account_id", "customer_id", "is_mule"]].copy()
        train_df = train_df.reset_index(drop=True)

        logger.info("Training rows: %d", len(train_df))

        # ---- Ensure is_mule is integer (binary) ----
        train_df["is_mule"] = (
            pd.to_numeric(train_df["is_mule"], errors="coerce")
            .fillna(0)
            .astype(int)
        )

        # ---- Handle null / missing customer_id ----
        # Assign a unique synthetic group to each account whose customer_id
        # is null so that it does not accidentally group with others.
        null_mask = train_df["customer_id"].isna()
        n_null = null_mask.sum()
        if n_null > 0:
            logger.info(
                "Assigning unique group ids to %d accounts with null customer_id.",
                n_null,
            )
            synthetic_ids = [
                f"__synth_{uuid.uuid4().hex[:12]}" for _ in range(n_null)
            ]
            train_df.loc[null_mask, "customer_id"] = synthetic_ids

        # ---- Convert customer_id to integer codes for sklearn ----
        group_codes, _uniques = pd.factorize(train_df["customer_id"])
        groups = group_codes.astype(int)
        y = train_df["is_mule"].values

        # ---- StratifiedGroupKFold ----
        sgkf = StratifiedGroupKFold(
            n_splits=n_folds, shuffle=True, random_state=seed
        )

        fold_assignments = np.full(len(train_df), -1, dtype=int)
        for fold_idx, (_train_idx, val_idx) in enumerate(
            sgkf.split(X=train_df, y=y, groups=groups)
        ):
            fold_assignments[val_idx] = fold_idx

        train_df["fold"] = fold_assignments

        # ---- Validate: every row got a fold ----
        assert (train_df["fold"] >= 0).all(), "Some rows were not assigned a fold!"

        # ---- Log fold statistics ----
        for f in range(n_folds):
            fold_mask = train_df["fold"] == f
            fold_size = fold_mask.sum()
            fold_pos = train_df.loc[fold_mask, "is_mule"].sum()
            fold_rate = fold_pos / max(fold_size, 1)
            n_groups = train_df.loc[fold_mask, "customer_id"].nunique()
            logger.info(
                "  Fold %d: %d rows, %d positives (%.4f), %d unique customers",
                f, fold_size, fold_pos, fold_rate, n_groups,
            )

        # ---- Check no customer leaks across folds ----
        customer_fold_map = train_df.groupby("customer_id")["fold"].nunique()
        leaked = (customer_fold_map > 1).sum()
        if leaked > 0:
            logger.warning(
                "Customer leakage detected: %d customers appear in >1 fold!",
                leaked,
            )
        else:
            logger.info("No customer leakage across folds.")

        # ---- Persist ----
        result_df = train_df[["account_id", "fold"]].copy()

        os.makedirs(self.cache_dir, exist_ok=True)
        out_path = self.cache_dir / "fold_assignments.parquet"
        result_df.to_parquet(out_path, index=False, engine="pyarrow")
        logger.info("Fold assignments saved -> %s (%d rows)", out_path, len(result_df))

        return result_df


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )

    # Load the cached master table
    master_path = CACHE_DIR / "master_account.parquet"
    if not master_path.exists():
        print(
            f"Master table not found at {master_path}.\n"
            "Run canonical.py first to build it."
        )
        raise SystemExit(1)

    master_df = pd.read_parquet(master_path)
    splitter = LeakageSafeSplitter()
    folds = splitter.build_folds(master_df, n_folds=5, seed=42)
    print(f"\nFold assignment shape: {folds.shape}")
    print(folds["fold"].value_counts().sort_index())
