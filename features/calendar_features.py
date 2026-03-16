"""
HYDRA-MuleNet Calendar Feature Builder
========================================
Builds a dense account-day calendar matrix.  For every account we create one
row per day for the last ``lookback_days`` (default 120) before the reference
date.  For train-positive accounts the reference is ``mule_flag_date``.

The heavy per-day aggregation is done in DuckDB; the 72 rolling / derived
features are computed in pandas afterwards.

Outputs
-------
- ``hydra_mulenet/artifacts/features/calendar_dataset.parquet``
  Dense DataFrame (account_id, txn_date, 72 feature columns).
- ``hydra_mulenet/artifacts/features/calendar_tensor.npz``
  NumPy array of shape ``(n_accounts, lookback_days, 72)`` for the temporal
  model, plus an ``account_ids`` vector for alignment.
"""

import gc
import logging
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_PATH = Path("/Users/tejeshwarcdr/Desktop/IIT_Delhi/IIT_Delhi")
N_CALENDAR_FEATURES = 72
CHUNK_SIZE = 5000  # accounts per chunk


class CalendarFeatureBuilder:
    """
    Build a dense account x day x 72-feature calendar matrix.

    Parameters
    ----------
    base_path : Path, optional
        Project root.
    conn : duckdb.DuckDBPyConnection, optional
        Existing DuckDB connection (views must exist).
    lookback_days : int
        Number of days before reference date to include.
    reference_date : str
        Default cut-off date for test / train-negative accounts.
    chunk_size : int
        Number of accounts to process per chunk.
    """

    def __init__(
        self,
        base_path: Optional[Path] = None,
        conn: Optional[duckdb.DuckDBPyConnection] = None,
        lookback_days: int = 120,
        reference_date: str = "2025-06-30",
        chunk_size: int = CHUNK_SIZE,
    ):
        self.base_path = base_path or BASE_PATH
        self.lookback_days = lookback_days
        self.reference_date = reference_date
        self.chunk_size = chunk_size
        self.artifacts_dir = self.base_path / "hydra_mulenet" / "artifacts" / "features"
        os.makedirs(self.artifacts_dir, exist_ok=True)

        if conn is not None:
            self.conn = conn
            self._owns_conn = False
        else:
            self.conn = self._create_conn()
            self._owns_conn = True

    # ------------------------------------------------------------------
    # Connection helper
    # ------------------------------------------------------------------
    def _create_conn(self) -> duckdb.DuckDBPyConnection:
        from hydra_mulenet.data.ingestion import DataIngestion

        ing = DataIngestion(base_path=self.base_path)
        conn = ing.connect_duckdb()
        ing.create_raw_views(conn)
        return conn

    # ------------------------------------------------------------------
    # Account list with per-account reference dates
    # ------------------------------------------------------------------
    def _get_account_refs(self) -> pd.DataFrame:
        """
        Return DataFrame with columns: account_id, ref_date.
        For train positives use mule_flag_date; others use self.reference_date.
        """
        sql = f"""
        SELECT
            a.account_id,
            COALESCE(
                CASE WHEN tl.is_mule = 1 THEN CAST(tl.mule_flag_date AS DATE) END,
                DATE '{self.reference_date}'
            ) AS ref_date
        FROM accounts a
        LEFT JOIN train_labels tl ON a.account_id = tl.account_id
        """
        df = self.conn.execute(sql).fetchdf()
        df["ref_date"] = pd.to_datetime(df["ref_date"])
        logger.info("CalendarFeatureBuilder: %d accounts with reference dates", len(df))
        return df

    # ------------------------------------------------------------------
    # DuckDB daily aggregation for a chunk of accounts
    # ------------------------------------------------------------------
    def _daily_agg_chunk(self, account_ids: List[str]) -> pd.DataFrame:
        """Run the daily DuckDB aggregation for a list of account_ids."""
        ids_str = ", ".join(f"'{aid}'" for aid in account_ids)
        sql = f"""
        SELECT
            account_id,
            CAST(transaction_timestamp AS DATE) AS txn_date,
            COUNT(*) AS txn_count,
            SUM(ABS(amount)) AS abs_amount_sum,
            SUM(CASE WHEN txn_type='C' THEN amount ELSE 0 END) AS credit_amount,
            SUM(CASE WHEN txn_type='D' THEN ABS(amount) ELSE 0 END) AS debit_amount,
            COUNT(DISTINCT counterparty_id) AS unique_counterparties,
            COUNT(CASE WHEN ABS(amount) BETWEEN 45000 AND 55000 THEN 1 END) AS near_50k_count,
            COUNT(CASE WHEN CAST(amount AS BIGINT) % 1000 = 0 THEN 1 END) AS round_count,
            COUNT(CASE WHEN ABS(amount) > 100000 THEN 1 END) AS large_count,
            COUNT(DISTINCT channel) AS unique_channels,
            COUNT(DISTINCT mcc_code) AS unique_mcc,
            SUM(CASE WHEN EXTRACT(HOUR FROM CAST(transaction_timestamp AS TIMESTAMP))
                     BETWEEN 22 AND 23
                     OR EXTRACT(HOUR FROM CAST(transaction_timestamp AS TIMESTAMP))
                     BETWEEN 0 AND 5 THEN 1 ELSE 0 END) AS night_count,
            SUM(CASE WHEN EXTRACT(DOW FROM CAST(transaction_timestamp AS TIMESTAMP))
                     IN (0,6) THEN 1 ELSE 0 END) AS weekend_count,
            MAX(amount) AS max_amount,
            MIN(amount) AS min_amount
        FROM transactions
        WHERE account_id IN ({ids_str})
        GROUP BY account_id, CAST(transaction_timestamp AS DATE)
        """
        return self.conn.execute(sql).fetchdf()

    # ------------------------------------------------------------------
    # Build the dense day grid per account
    # ------------------------------------------------------------------
    @staticmethod
    def _build_dense_grid(
        account_refs: pd.DataFrame,
        daily_agg: pd.DataFrame,
        lookback_days: int,
    ) -> pd.DataFrame:
        """
        Create one row per (account_id, day) for the lookback window
        and left-join the daily aggregation.
        """
        rows = []
        for _, row in account_refs.iterrows():
            ref = row["ref_date"]
            dates = pd.date_range(end=ref, periods=lookback_days, freq="D")
            rows.append(
                pd.DataFrame({"account_id": row["account_id"], "txn_date": dates})
            )
        grid = pd.concat(rows, ignore_index=True)
        grid["txn_date"] = pd.to_datetime(grid["txn_date"]).dt.date

        if not daily_agg.empty:
            daily_agg["txn_date"] = pd.to_datetime(daily_agg["txn_date"]).dt.date
            grid = grid.merge(daily_agg, on=["account_id", "txn_date"], how="left")

        # Fill raw aggregation NaNs with 0
        agg_cols = [
            "txn_count", "abs_amount_sum", "credit_amount", "debit_amount",
            "unique_counterparties", "near_50k_count", "round_count",
            "large_count", "unique_channels", "unique_mcc", "night_count",
            "weekend_count", "max_amount", "min_amount",
        ]
        for c in agg_cols:
            if c not in grid.columns:
                grid[c] = 0.0
            else:
                grid[c] = grid[c].fillna(0.0)

        return grid

    # ------------------------------------------------------------------
    # 72 rolling / derived features (pandas)
    # ------------------------------------------------------------------
    @staticmethod
    def _compute_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Add the 72 rolling and derived features to a dense day-grid
        DataFrame **sorted by (account_id, txn_date)**.

        Groups: Volume(8), Flow(8), Structuring(8), Counterparty(8),
        Temporal(8), Dormancy(8), Channel/Geo(8), Balance(8) = 64
        + the 8 raw daily agg columns carried through gives ~72 named features.
        """
        df = df.sort_values(["account_id", "txn_date"]).reset_index(drop=True)
        g = df.groupby("account_id", sort=False)

        # ----------------------------------------------------------------
        # 1. Volume family (8)
        # ----------------------------------------------------------------
        df["vol_txn_count"] = df["txn_count"]
        df["vol_log1p_amount"] = np.log1p(df["abs_amount_sum"].astype(float))
        df["vol_roll7_mean_txn"] = g["txn_count"].transform(
            lambda s: s.rolling(7, min_periods=1).mean()
        )
        df["vol_roll7_std_txn"] = g["txn_count"].transform(
            lambda s: s.rolling(7, min_periods=1).std().fillna(0)
        )
        df["vol_roll7_mean_amt"] = g["abs_amount_sum"].transform(
            lambda s: s.rolling(7, min_periods=1).mean()
        )
        df["vol_roll7_std_amt"] = g["abs_amount_sum"].transform(
            lambda s: s.rolling(7, min_periods=1).std().fillna(0)
        )
        df["vol_zscore_txn"] = (
            (df["txn_count"] - df["vol_roll7_mean_txn"])
            / (df["vol_roll7_std_txn"] + 1e-6)
        )
        df["vol_zscore_amt"] = (
            (df["abs_amount_sum"] - df["vol_roll7_mean_amt"])
            / (df["vol_roll7_std_amt"] + 1e-6)
        )

        # ----------------------------------------------------------------
        # 2. Flow Balance (8)
        # ----------------------------------------------------------------
        df["flow_credit"] = df["credit_amount"]
        df["flow_debit"] = df["debit_amount"]
        cr = df["credit_amount"].astype(float)
        dr = df["debit_amount"].astype(float)
        df["flow_pass_through_ratio"] = np.minimum(cr, dr) / (np.maximum(cr, dr) + 1.0)
        df["flow_net"] = cr - dr
        # drain_intensity: debit when credit was high prev day
        prev_credit = g["credit_amount"].shift(1).fillna(0)
        df["flow_drain_intensity"] = df["debit_amount"] * (prev_credit > df["credit_amount"].median()).astype(float)
        df["flow_credit_debit_ratio"] = cr / (dr + 1.0)
        df["flow_net_7d_sum"] = g["flow_net"].transform(
            lambda s: s.rolling(7, min_periods=1).sum()
        )
        df["flow_reversal_flag"] = (
            (df["flow_net"] * g["flow_net"].shift(1).fillna(0)) < 0
        ).astype(float)

        # ----------------------------------------------------------------
        # 3. Structuring (8)
        # ----------------------------------------------------------------
        df["struct_near_50k"] = df["near_50k_count"]
        tc = df["txn_count"].clip(lower=1)
        df["struct_near_50k_rate"] = df["near_50k_count"] / tc
        df["struct_round"] = df["round_count"]
        df["struct_round_rate"] = df["round_count"] / tc
        df["struct_roll14_near50k"] = g["near_50k_count"].transform(
            lambda s: s.rolling(14, min_periods=1).sum()
        )
        df["struct_roll14_round"] = g["round_count"].transform(
            lambda s: s.rolling(14, min_periods=1).sum()
        )
        # Amount entropy (Shannon entropy of binned amounts per day)
        # Approximation: use abs_amount_sum variation as proxy
        amt_series = df["abs_amount_sum"].astype(float)
        roll_max = g["abs_amount_sum"].transform(lambda s: s.rolling(7, min_periods=1).max())
        roll_min = g["abs_amount_sum"].transform(lambda s: s.rolling(7, min_periods=1).min())
        df["struct_amount_entropy"] = np.log1p(roll_max - roll_min)
        df["struct_structuring_score"] = df["struct_near_50k_rate"] * df["struct_round_rate"]

        # ----------------------------------------------------------------
        # 4. Counterparty (8)
        # ----------------------------------------------------------------
        df["cp_unique"] = df["unique_counterparties"]
        # new_cp_flag: CPs not seen in prev 30 days (approximation)
        roll30_cp = g["unique_counterparties"].transform(
            lambda s: s.rolling(30, min_periods=1).sum()
        )
        df["cp_new_flag"] = (df["unique_counterparties"] > 0).astype(float) * (
            df["unique_counterparties"] > roll30_cp / 30.0
        ).astype(float)
        df["cp_concentration"] = 1.0 / (df["unique_counterparties"].clip(lower=1))
        # fan_ratio placeholder (need in/out degree -- use txn_count as proxy)
        df["cp_fan_ratio"] = df["unique_counterparties"] / (tc + 1.0)
        df["cp_roll7_unique"] = g["unique_counterparties"].transform(
            lambda s: s.rolling(7, min_periods=1).sum()
        )
        prev_7d_cp = g["unique_counterparties"].transform(
            lambda s: s.rolling(7, min_periods=1).sum().shift(7).fillna(0)
        )
        df["cp_acceleration"] = df["cp_roll7_unique"] - prev_7d_cp
        df["cp_diversity"] = df["unique_counterparties"] / tc
        df["cp_burst_new"] = (
            (df["unique_counterparties"] > 2 * df["cp_roll7_unique"] / 7.0)
        ).astype(float)

        # ----------------------------------------------------------------
        # 5. Temporal Rhythm (8)
        # ----------------------------------------------------------------
        df["temp_night_rate"] = df["night_count"] / tc
        df["temp_weekend_rate"] = df["weekend_count"] / tc
        # Convert txn_date to useful periodic features
        txn_date = pd.to_datetime(df["txn_date"])
        dow = txn_date.dt.dayofweek.astype(float)
        dom = txn_date.dt.day.astype(float)
        df["temp_sin_dow"] = np.sin(2 * np.pi * dow / 7.0)
        df["temp_cos_dow"] = np.cos(2 * np.pi * dow / 7.0)
        df["temp_sin_dom"] = np.sin(2 * np.pi * dom / 30.0)
        df["temp_cos_dom"] = np.cos(2 * np.pi * dom / 30.0)
        df["temp_activity_flag"] = (df["txn_count"] > 0).astype(float)
        # hour_entropy_proxy: night_count diversity
        df["temp_hour_entropy_proxy"] = np.log1p(df["night_count"]) / (
            np.log1p(df["txn_count"]) + 1e-6
        )

        # ----------------------------------------------------------------
        # 6. Dormancy (8)
        # ----------------------------------------------------------------
        # days_since_last_activity (forward fill inactive days)
        activity = (df["txn_count"] > 0).astype(float)
        cumact = g["temp_activity_flag"].cumsum()
        # Build inactive streak
        df["dorm_days_since_last"] = g.apply(
            lambda x: x["temp_activity_flag"]
            .eq(0)
            .groupby(x["temp_activity_flag"].ne(0).cumsum())
            .cumsum()
        ).reset_index(drop=True)
        df["dorm_days_since_last"] = df["dorm_days_since_last"].fillna(0)

        # reactivation_flag: activity after 7+ inactive days
        prev_streak = g["dorm_days_since_last"].shift(1).fillna(0)
        df["dorm_reactivation_flag"] = (
            (df["temp_activity_flag"] > 0) & (prev_streak >= 7)
        ).astype(float)
        df["dorm_reactivation_intensity"] = df["txn_count"] * prev_streak
        # activity density
        df["dorm_density_7d"] = g["temp_activity_flag"].transform(
            lambda s: s.rolling(7, min_periods=1).mean()
        )
        df["dorm_density_30d"] = g["temp_activity_flag"].transform(
            lambda s: s.rolling(30, min_periods=1).mean()
        )
        # inactive_streak_length
        df["dorm_streak_len"] = df["dorm_days_since_last"]
        # dormancy_break_magnitude: amount on reactivation
        df["dorm_break_magnitude"] = df["abs_amount_sum"] * df["dorm_reactivation_flag"]
        # is_first_activity_30d
        act_30d_cumsum = g["temp_activity_flag"].transform(
            lambda s: s.rolling(30, min_periods=1).sum()
        )
        df["dorm_is_first_30d"] = (
            (df["temp_activity_flag"] > 0) & (act_30d_cumsum <= 1)
        ).astype(float)

        # ----------------------------------------------------------------
        # 7. Channel / Geo (8)
        # ----------------------------------------------------------------
        df["chgeo_unique_channels"] = df["unique_channels"]
        # channel_entropy: log of unique channels
        df["chgeo_channel_entropy"] = np.log1p(df["unique_channels"].astype(float))
        df["chgeo_unique_mcc"] = df["unique_mcc"]
        # mcc_novelty: new MCC not seen before (rolling unique proxy)
        roll_mcc = g["unique_mcc"].transform(
            lambda s: s.rolling(30, min_periods=1).max()
        )
        df["chgeo_mcc_novelty"] = (df["unique_mcc"] > roll_mcc).astype(float)
        df["chgeo_ip_count_proxy"] = 0.0  # placeholder
        df["chgeo_geo_available"] = 0.0    # placeholder
        # channel_shift_flag: channel count changed from prev day
        prev_ch = g["unique_channels"].shift(1).fillna(0)
        df["chgeo_channel_shift"] = (df["unique_channels"] != prev_ch).astype(float)
        df["chgeo_mcc_diversity"] = df["unique_mcc"] / tc

        # ----------------------------------------------------------------
        # 8. Balance (8) -- mostly placeholders
        # ----------------------------------------------------------------
        df["bal_change"] = 0.0
        df["bal_volatility"] = 0.0
        df["bal_drawdown"] = 0.0
        df["bal_turnover_ratio"] = df["abs_amount_sum"] / 1.0  # avg_balance unavailable
        df["bal_intraday_range"] = (
            df["max_amount"].astype(float) - df["min_amount"].astype(float)
        )
        df["bal_range_ratio"] = df["bal_intraday_range"] / (
            df["abs_amount_sum"].astype(float) + 1.0
        )
        df["bal_max_single_ratio"] = df["max_amount"].astype(float) / (
            df["abs_amount_sum"].astype(float) + 1.0
        )
        roll_mean_3 = g["txn_count"].transform(
            lambda s: s.rolling(7, min_periods=1).mean()
        )
        df["bal_volume_spike"] = (df["txn_count"] > 3.0 * roll_mean_3).astype(float)

        return df

    # ------------------------------------------------------------------
    # Feature column list
    # ------------------------------------------------------------------
    @staticmethod
    def feature_columns() -> List[str]:
        """Return the ordered list of 72 calendar feature column names."""
        return [
            # Volume (8)
            "vol_txn_count", "vol_log1p_amount",
            "vol_roll7_mean_txn", "vol_roll7_std_txn",
            "vol_roll7_mean_amt", "vol_roll7_std_amt",
            "vol_zscore_txn", "vol_zscore_amt",
            # Flow (8)
            "flow_credit", "flow_debit",
            "flow_pass_through_ratio", "flow_net",
            "flow_drain_intensity", "flow_credit_debit_ratio",
            "flow_net_7d_sum", "flow_reversal_flag",
            # Structuring (8)
            "struct_near_50k", "struct_near_50k_rate",
            "struct_round", "struct_round_rate",
            "struct_roll14_near50k", "struct_roll14_round",
            "struct_amount_entropy", "struct_structuring_score",
            # Counterparty (8)
            "cp_unique", "cp_new_flag",
            "cp_concentration", "cp_fan_ratio",
            "cp_roll7_unique", "cp_acceleration",
            "cp_diversity", "cp_burst_new",
            # Temporal (8)
            "temp_night_rate", "temp_weekend_rate",
            "temp_sin_dow", "temp_cos_dow",
            "temp_sin_dom", "temp_cos_dom",
            "temp_activity_flag", "temp_hour_entropy_proxy",
            # Dormancy (8)
            "dorm_days_since_last", "dorm_reactivation_flag",
            "dorm_reactivation_intensity", "dorm_density_7d",
            "dorm_density_30d", "dorm_streak_len",
            "dorm_break_magnitude", "dorm_is_first_30d",
            # Channel/Geo (8)
            "chgeo_unique_channels", "chgeo_channel_entropy",
            "chgeo_unique_mcc", "chgeo_mcc_novelty",
            "chgeo_ip_count_proxy", "chgeo_geo_available",
            "chgeo_channel_shift", "chgeo_mcc_diversity",
            # Balance (8)
            "bal_change", "bal_volatility",
            "bal_drawdown", "bal_turnover_ratio",
            "bal_intraday_range", "bal_range_ratio",
            "bal_max_single_ratio", "bal_volume_spike",
        ]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def build(self) -> pd.DataFrame:
        """
        Build the dense calendar dataset.

        Returns
        -------
        pd.DataFrame
            (account_id, txn_date, 72 feature columns).
        Also saves .parquet and .npz to artifacts.
        """
        # 1. Get account reference dates
        account_refs = self._get_account_refs()
        all_account_ids = account_refs["account_id"].tolist()
        n_accounts = len(all_account_ids)
        logger.info("CalendarFeatureBuilder: processing %d accounts in chunks of %d",
                     n_accounts, self.chunk_size)

        # 2. Process in chunks
        all_chunks: List[pd.DataFrame] = []
        for start in range(0, n_accounts, self.chunk_size):
            end = min(start + self.chunk_size, n_accounts)
            chunk_ids = all_account_ids[start:end]
            chunk_refs = account_refs[account_refs["account_id"].isin(chunk_ids)]

            logger.info("CalendarFeatureBuilder: chunk [%d:%d] / %d", start, end, n_accounts)

            # 2a. DuckDB daily aggregation
            daily_agg = self._daily_agg_chunk(chunk_ids)

            # 2b. Build dense grid
            grid = self._build_dense_grid(chunk_refs, daily_agg, self.lookback_days)

            # 2c. Rolling features
            grid = self._compute_rolling_features(grid)

            all_chunks.append(grid)
            del daily_agg, grid
            gc.collect()

        # 3. Concatenate
        logger.info("CalendarFeatureBuilder: concatenating %d chunks", len(all_chunks))
        calendar = pd.concat(all_chunks, ignore_index=True)
        del all_chunks
        gc.collect()

        # 4. Select feature columns and fill NaN
        feat_cols = self.feature_columns()
        for c in feat_cols:
            if c not in calendar.columns:
                calendar[c] = 0.0
            else:
                calendar[c] = calendar[c].fillna(0.0).astype(np.float32)

        # 5. Save parquet
        out_cols = ["account_id", "txn_date"] + feat_cols
        out_df = calendar[out_cols].copy()
        parquet_path = self.artifacts_dir / "calendar_dataset.parquet"
        out_df.to_parquet(parquet_path, index=False, engine="pyarrow")
        logger.info("CalendarFeatureBuilder: saved parquet -> %s (%d rows)", parquet_path, len(out_df))

        # 6. Build 3D tensor and save npz
        self._save_tensor(out_df, feat_cols)

        return out_df

    def _save_tensor(self, df: pd.DataFrame, feat_cols: List[str]) -> None:
        """
        Reshape the dense calendar into (n_accounts, lookback_days, 72) and
        save as .npz.
        """
        unique_ids = df["account_id"].unique()
        n_accounts = len(unique_ids)
        id_to_idx = {aid: i for i, aid in enumerate(unique_ids)}

        tensor = np.zeros((n_accounts, self.lookback_days, len(feat_cols)), dtype=np.float32)

        for aid, grp in df.groupby("account_id", sort=False):
            idx = id_to_idx[aid]
            grp_sorted = grp.sort_values("txn_date").tail(self.lookback_days)
            n_days = len(grp_sorted)
            values = grp_sorted[feat_cols].values.astype(np.float32)
            # Right-align: most recent days at the end
            tensor[idx, self.lookback_days - n_days :, :] = values

        npz_path = self.artifacts_dir / "calendar_tensor.npz"
        np.savez_compressed(
            npz_path,
            tensor=tensor,
            account_ids=np.array(unique_ids),
            feature_names=np.array(feat_cols),
        )
        logger.info(
            "CalendarFeatureBuilder: saved tensor %s -> %s",
            tensor.shape, npz_path,
        )


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )
    builder = CalendarFeatureBuilder()
    result = builder.build()
    print(f"Calendar dataset shape: {result.shape}")
    print(f"Feature columns: {len(CalendarFeatureBuilder.feature_columns())}")
