"""
HYDRA-MuleNet Event Feature Builder
=====================================
Builds per-event (per-transaction) feature sequences for each account.
For every account, the last ``max_events`` (default 200) transactions are
kept, ordered by timestamp, and 28 per-event features are computed.

Outputs
-------
- ``hydra_mulenet/artifacts/features/event_dataset.npz``
  Padded sequences as numpy array of shape ``(n_accounts, max_events, 28)``.
  Accounts with fewer than ``max_events`` transactions are left-padded with
  zeros.  Also stores ``account_ids``, ``labels``, ``feature_names``.
- ``hydra_mulenet/artifacts/features/event_account_ids.parquet``
  Alignment DataFrame: account_id in the same order as the tensor axis-0.
"""

import gc
import logging
import math
import os
from pathlib import Path
from typing import Dict, List, Optional

import duckdb
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_PATH = Path("/Users/tejeshwarcdr/Desktop/IIT_Delhi/IIT_Delhi")
N_EVENT_FEATURES = 28
CHUNK_SIZE = 5000
DEFAULT_MAX_EVENTS = 200

# Top channels / MCCs for label encoding
TOP_N_CHANNELS = 8
TOP_N_MCC = 20


class EventFeatureBuilder:
    """
    Build event-level feature sequences for a GRU / Transformer event encoder.

    Parameters
    ----------
    base_path : Path, optional
    conn : duckdb.DuckDBPyConnection, optional
    max_events : int
        Maximum number of events (transactions) per account.
    chunk_size : int
        Number of accounts per processing chunk.
    reference_date : str
        Cut-off date.
    """

    FEATURE_NAMES: List[str] = [
        "amount",
        "log1p_amount",
        "is_credit",
        "is_debit",
        "channel_encoded",
        "mcc_bucket",
        "inter_arrival_secs",
        "log_inter_arrival",
        "amount_zscore",
        "is_round",
        "is_near_50k",
        "is_large",
        "counterparty_frequency",
        "counterparty_is_new",
        "hour_sin",
        "hour_cos",
        "day_sin",
        "day_cos",
        "cumulative_daily_amount",
        "daily_rank",
        "balance_after",
        "balance_change_pct",
        "amount_vs_mean_ratio",
        "sequence_position",
        "gap_flag",
        "is_weekend",
        "is_night",
        "burst_flag",
    ]

    def __init__(
        self,
        base_path: Optional[Path] = None,
        conn: Optional[duckdb.DuckDBPyConnection] = None,
        max_events: int = DEFAULT_MAX_EVENTS,
        chunk_size: int = CHUNK_SIZE,
        reference_date: str = "2025-06-30",
    ):
        self.base_path = base_path or BASE_PATH
        self.max_events = max_events
        self.chunk_size = chunk_size
        self.reference_date = reference_date
        self.artifacts_dir = self.base_path / "hydra_mulenet" / "artifacts" / "features"
        os.makedirs(self.artifacts_dir, exist_ok=True)

        if conn is not None:
            self.conn = conn
            self._owns_conn = False
        else:
            self.conn = self._create_conn()
            self._owns_conn = True

        # Will be populated during build
        self._channel_map: Dict[str, int] = {}
        self._mcc_map: Dict[str, int] = {}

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
    # Pre-compute label maps for channels and MCCs
    # ------------------------------------------------------------------
    def _build_label_maps(self) -> None:
        """Compute the top-N channel and MCC code mappings."""
        # Top channels
        ch_df = self.conn.execute(f"""
            SELECT channel, COUNT(*) AS cnt
            FROM transactions
            WHERE channel IS NOT NULL
            GROUP BY channel
            ORDER BY cnt DESC
            LIMIT {TOP_N_CHANNELS}
        """).fetchdf()
        self._channel_map = {
            ch: i + 1 for i, ch in enumerate(ch_df["channel"].tolist())
        }
        logger.info("EventFeatureBuilder: top %d channels mapped", len(self._channel_map))

        # Top MCCs
        mcc_df = self.conn.execute(f"""
            SELECT mcc_code, COUNT(*) AS cnt
            FROM transactions
            WHERE mcc_code IS NOT NULL
            GROUP BY mcc_code
            ORDER BY cnt DESC
            LIMIT {TOP_N_MCC}
        """).fetchdf()
        self._mcc_map = {
            str(mcc): i + 1 for i, mcc in enumerate(mcc_df["mcc_code"].tolist())
        }
        logger.info("EventFeatureBuilder: top %d MCCs mapped", len(self._mcc_map))

    # ------------------------------------------------------------------
    # Account list
    # ------------------------------------------------------------------
    def _get_all_account_ids(self) -> List[str]:
        sql = "SELECT DISTINCT account_id FROM accounts ORDER BY account_id"
        return self.conn.execute(sql).fetchdf()["account_id"].tolist()

    # ------------------------------------------------------------------
    # Fetch raw events for a chunk
    # ------------------------------------------------------------------
    def _fetch_events_chunk(self, account_ids: List[str]) -> pd.DataFrame:
        """
        Retrieve the last `max_events` transactions per account via DuckDB,
        joined with transactions_additional for balance_after.
        """
        ids_str = ", ".join(f"'{aid}'" for aid in account_ids)
        sql = f"""
        WITH ranked AS (
            SELECT
                t.transaction_id,
                t.account_id,
                t.transaction_timestamp,
                t.amount,
                t.txn_type,
                t.channel,
                t.mcc_code,
                t.counterparty_id,
                ROW_NUMBER() OVER (
                    PARTITION BY t.account_id
                    ORDER BY t.transaction_timestamp DESC
                ) AS rn
            FROM transactions t
            WHERE t.account_id IN ({ids_str})
        )
        SELECT
            r.transaction_id,
            r.account_id,
            CAST(r.transaction_timestamp AS TIMESTAMP) AS ts,
            r.amount,
            r.txn_type,
            r.channel,
            CAST(r.mcc_code AS VARCHAR) AS mcc_code,
            r.counterparty_id,
            ta.balance_after_transaction AS balance_after
        FROM ranked r
        LEFT JOIN transactions_additional ta
            ON r.transaction_id = ta.transaction_id
        WHERE r.rn <= {self.max_events}
        ORDER BY r.account_id, r.transaction_timestamp ASC
        """
        return self.conn.execute(sql).fetchdf()

    # ------------------------------------------------------------------
    # Per-event feature engineering (pandas vectorised)
    # ------------------------------------------------------------------
    def _compute_event_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Given a DataFrame of raw events (already ordered by account_id, ts),
        compute the 28 per-event features.
        """
        df = df.sort_values(["account_id", "ts"]).reset_index(drop=True)

        # Basic amount features
        df["amount_raw"] = df["amount"].astype(float)
        abs_amt = df["amount_raw"].abs()
        df["amount"] = abs_amt
        df["log1p_amount"] = np.log1p(abs_amt)
        df["is_credit"] = (df["txn_type"] == "C").astype(float)
        df["is_debit"] = (df["txn_type"] == "D").astype(float)

        # Channel encoded
        df["channel_encoded"] = df["channel"].map(self._channel_map).fillna(0).astype(float)

        # MCC bucket
        df["mcc_code_str"] = df["mcc_code"].astype(str)
        df["mcc_bucket"] = df["mcc_code_str"].map(self._mcc_map).fillna(0).astype(float)

        # Inter-arrival
        g = df.groupby("account_id", sort=False)
        df["prev_ts"] = g["ts"].shift(1)
        df["inter_arrival_secs"] = (
            (df["ts"] - df["prev_ts"]).dt.total_seconds().fillna(0).clip(lower=0)
        )
        df["log_inter_arrival"] = np.log1p(df["inter_arrival_secs"])

        # Amount z-score per account
        acct_stats = g["amount"].agg(["mean", "std"]).rename(
            columns={"mean": "acct_mean", "std": "acct_std"}
        )
        acct_stats["acct_std"] = acct_stats["acct_std"].fillna(1).clip(lower=1e-6)
        df = df.merge(acct_stats, left_on="account_id", right_index=True, how="left")
        df["amount_zscore"] = (df["amount"] - df["acct_mean"]) / df["acct_std"]

        # Structuring flags
        df["is_round"] = (df["amount_raw"].astype("int64") % 1000 == 0).astype(float)
        df["is_near_50k"] = (
            (abs_amt >= 45000) & (abs_amt <= 55000)
        ).astype(float)
        df["is_large"] = (abs_amt > 100000).astype(float)

        # Counterparty frequency and novelty
        cp_freq = g["counterparty_id"].transform(
            lambda s: s.map(s.value_counts()).fillna(0)
        )
        df["counterparty_frequency"] = cp_freq.astype(float)

        # counterparty_is_new: first occurrence for this account
        df["_cp_cumcount"] = g.apply(
            lambda x: x.groupby("counterparty_id").cumcount()
        ).reset_index(drop=True)
        df["counterparty_is_new"] = (df["_cp_cumcount"] == 0).astype(float)

        # Temporal cyclical
        hour = df["ts"].dt.hour.astype(float)
        dow = df["ts"].dt.dayofweek.astype(float)
        df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
        df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
        df["day_sin"] = np.sin(2 * np.pi * dow / 7.0)
        df["day_cos"] = np.cos(2 * np.pi * dow / 7.0)

        # Cumulative daily amount
        df["_txn_date"] = df["ts"].dt.date
        df["cumulative_daily_amount"] = g.apply(
            lambda x: x.groupby("_txn_date")["amount"].cumsum()
        ).reset_index(drop=True).astype(float)

        # Daily rank
        df["daily_rank"] = g.apply(
            lambda x: x.groupby("_txn_date").cumcount() + 1
        ).reset_index(drop=True).astype(float)

        # Balance after
        df["balance_after"] = pd.to_numeric(
            df["balance_after"], errors="coerce"
        ).fillna(0).astype(float)

        # Balance change pct
        prev_bal = g["balance_after"].shift(1).fillna(0)
        df["balance_change_pct"] = np.where(
            prev_bal.abs() > 1e-6,
            df["balance_after"] / prev_bal - 1.0,
            0.0,
        )
        df["balance_change_pct"] = df["balance_change_pct"].clip(-10, 10).fillna(0)

        # Amount vs mean ratio
        df["amount_vs_mean_ratio"] = df["amount"] / (df["acct_mean"] + 1.0)

        # Sequence position (normalised 0-1)
        df["_pos"] = g.cumcount()
        df["_total"] = g["amount"].transform("count")
        df["sequence_position"] = df["_pos"].astype(float) / (df["_total"].astype(float).clip(lower=1))

        # Gap flag (inter-arrival > 7 days)
        df["gap_flag"] = (df["inter_arrival_secs"] > 7 * 86400).astype(float)

        # Weekend / Night
        df["is_weekend"] = (dow >= 5).astype(float)  # Saturday=5, Sunday=6
        df["is_night"] = (
            (hour >= 22) | (hour <= 5)
        ).astype(float)

        # Burst flag (inter-arrival < 60 seconds)
        df["burst_flag"] = (
            (df["inter_arrival_secs"] > 0) & (df["inter_arrival_secs"] < 60)
        ).astype(float)

        return df

    # ------------------------------------------------------------------
    # Build padded tensor
    # ------------------------------------------------------------------
    def _build_tensor(
        self, df: pd.DataFrame, account_order: List[str]
    ) -> np.ndarray:
        """
        Convert the DataFrame into a (n_accounts, max_events, 28) tensor.
        Left-pad with zeros for accounts with fewer events.
        """
        n_accounts = len(account_order)
        n_feats = len(self.FEATURE_NAMES)
        tensor = np.zeros((n_accounts, self.max_events, n_feats), dtype=np.float32)
        id_to_idx = {aid: i for i, aid in enumerate(account_order)}

        for aid, grp in df.groupby("account_id", sort=False):
            if aid not in id_to_idx:
                continue
            idx = id_to_idx[aid]
            grp_sorted = grp.sort_values("ts").tail(self.max_events)
            values = grp_sorted[self.FEATURE_NAMES].values.astype(np.float32)
            n_events = len(values)
            # Left-pad: most recent at the right
            tensor[idx, self.max_events - n_events :, :] = values

        return tensor

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def build(self) -> np.ndarray:
        """
        Build event sequences for all accounts.

        Returns
        -------
        np.ndarray
            Shape (n_accounts, max_events, 28).
        """
        # Pre-compute label maps
        self._build_label_maps()

        # Get all accounts
        all_ids = self._get_all_account_ids()
        n_accounts = len(all_ids)
        logger.info("EventFeatureBuilder: %d accounts, chunk_size=%d", n_accounts, self.chunk_size)

        # Get labels for metadata
        labels_df = self.conn.execute("""
            SELECT a.account_id,
                   COALESCE(tl.is_mule, -1) AS is_mule
            FROM accounts a
            LEFT JOIN train_labels tl ON a.account_id = tl.account_id
        """).fetchdf()
        label_map = dict(zip(labels_df["account_id"], labels_df["is_mule"]))

        # Process in chunks
        all_dfs: List[pd.DataFrame] = []
        for start in range(0, n_accounts, self.chunk_size):
            end = min(start + self.chunk_size, n_accounts)
            chunk_ids = all_ids[start:end]
            logger.info("EventFeatureBuilder: chunk [%d:%d] / %d", start, end, n_accounts)

            raw = self._fetch_events_chunk(chunk_ids)
            if raw.empty:
                logger.warning("EventFeatureBuilder: no events for chunk [%d:%d]", start, end)
                continue

            featured = self._compute_event_features(raw)
            # Keep only the columns we need
            keep_cols = ["account_id", "ts"] + self.FEATURE_NAMES
            existing = [c for c in keep_cols if c in featured.columns]
            all_dfs.append(featured[existing].copy())
            del raw, featured
            gc.collect()

        if not all_dfs:
            logger.error("EventFeatureBuilder: no event data produced")
            tensor = np.zeros((n_accounts, self.max_events, N_EVENT_FEATURES), dtype=np.float32)
        else:
            events_df = pd.concat(all_dfs, ignore_index=True)
            del all_dfs
            gc.collect()

            # Fill any remaining NaN
            for c in self.FEATURE_NAMES:
                if c in events_df.columns:
                    events_df[c] = events_df[c].fillna(0).astype(np.float32)
                else:
                    events_df[c] = np.float32(0)

            # Build tensor
            tensor = self._build_tensor(events_df, all_ids)
            del events_df
            gc.collect()

        # Labels array
        labels = np.array([label_map.get(aid, -1) for aid in all_ids], dtype=np.int8)

        # Save npz
        npz_path = self.artifacts_dir / "event_dataset.npz"
        np.savez_compressed(
            npz_path,
            sequences=tensor,
            account_ids=np.array(all_ids),
            labels=labels,
            feature_names=np.array(self.FEATURE_NAMES),
        )
        logger.info("EventFeatureBuilder: saved tensor %s -> %s", tensor.shape, npz_path)

        # Save account ordering
        id_df = pd.DataFrame({"account_id": all_ids, "is_mule": labels})
        id_path = self.artifacts_dir / "event_account_ids.parquet"
        id_df.to_parquet(id_path, index=False, engine="pyarrow")
        logger.info("EventFeatureBuilder: saved account ordering -> %s", id_path)

        return tensor


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )
    builder = EventFeatureBuilder()
    tensor = builder.build()
    print(f"Event tensor shape: {tensor.shape}")
    print(f"Non-zero fraction: {(tensor != 0).mean():.4f}")
