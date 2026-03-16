"""
HYDRA-MuleNet Static Feature Builder
======================================
Produces a single wide DataFrame (150+ numeric features) per account by
combining:
  - Master-view features (accounts, accounts-additional, customers,
    demographics, branch, product_details)
  - Transaction aggregate features (DuckDB)
  - Behaviour-signal scores (from ``behavior_signals`` module)

All features are numeric after label-encoding and NaN imputation.
Output is saved to ``hydra_mulenet/artifacts/features/static_dataset.parquet``.
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_PATH = Path("/Users/tejeshwarcdr/Desktop/IIT_Delhi/IIT_Delhi")

# Columns to label-encode
CATEGORICAL_COLS = [
    "product_family",
    "scheme_code",
    "branch_type",
    "gender",
    "account_status",
]


class StaticFeatureBuilder:
    """
    Build a static (one-row-per-account) feature matrix with 150+ columns.

    Parameters
    ----------
    base_path : Path, optional
        Project root. Defaults to the hard-coded ``BASE_PATH``.
    conn : duckdb.DuckDBPyConnection, optional
        Reuse an existing DuckDB connection (views must already exist).
    reference_date : str
        Reference / cut-off date for age and recency calculations.
    """

    def __init__(
        self,
        base_path: Optional[Path] = None,
        conn: Optional[duckdb.DuckDBPyConnection] = None,
        reference_date: str = "2025-06-30",
    ):
        self.base_path = Path(base_path) if base_path else BASE_PATH
        self.reference_date = reference_date
        self.artifacts_dir = self.base_path / "hydra_mulenet" / "artifacts" / "features"
        os.makedirs(self.artifacts_dir, exist_ok=True)

        if conn is not None:
            self.conn = conn
            self._owns_conn = False
        else:
            self.conn = self._create_conn()
            self._owns_conn = True

        self._label_encoders: Dict[str, LabelEncoder] = {}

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
    # Master view features
    # ------------------------------------------------------------------
    def _build_master_df(self) -> pd.DataFrame:
        """
        Join accounts + accounts_additional + customers + demographics +
        branch + product_details into one wide master DataFrame.
        """
        sql = f"""
        SELECT
            a.account_id,
            a.account_status,
            a.product_code,
            a.currency_code,
            a.account_opening_date,
            a.branch_code,
            a.branch_pin,
            a.avg_balance,
            a.product_family,
            a.nomination_flag,
            a.cheque_allowed,
            a.cheque_availed,
            a.num_chequebooks,
            a.last_mobile_update_date,
            a.kyc_compliant,
            a.last_kyc_date,
            a.rural_branch,
            a.monthly_avg_balance,
            a.quarterly_avg_balance,
            a.daily_avg_balance,
            a.freeze_date,
            a.unfreeze_date,
            -- accounts_additional
            aa.scheme_code,
            -- customer info
            c.customer_id,
            c.date_of_birth,
            c.relationship_start_date,
            -- demographics
            d.gender,
            d.address_last_update_date,
            d.joint_account_flag,
            d.nri_flag,
            -- branch
            b.branch_pin_code,
            b.branch_city,
            b.branch_state,
            b.branch_employee_count,
            b.branch_turnover,
            b.branch_asset_size,
            b.branch_type,
            -- product details
            p.loan_sum,
            p.loan_count,
            p.cc_sum,
            p.cc_count,
            p.od_sum,
            p.od_count,
            p.ka_sum,
            p.ka_count,
            p.sa_sum,
            p.sa_count,
            -- derived date features
            DATE '{self.reference_date}' - CAST(a.account_opening_date AS DATE)
                AS account_age_days,
            DATE '{self.reference_date}' - CAST(c.date_of_birth AS DATE)
                AS customer_age_days,
            DATE '{self.reference_date}' - CAST(c.relationship_start_date AS DATE)
                AS relationship_age_days,
            DATE '{self.reference_date}' - CAST(a.last_mobile_update_date AS DATE)
                AS days_since_mobile_update,
            DATE '{self.reference_date}' - CAST(a.last_kyc_date AS DATE)
                AS days_since_kyc,
            DATE '{self.reference_date}' - CAST(d.address_last_update_date AS DATE)
                AS days_since_address_update,
            -- flags as ints
            CASE WHEN a.freeze_date IS NOT NULL AND a.unfreeze_date IS NULL THEN 1 ELSE 0 END
                AS is_frozen,
            CASE WHEN a.freeze_date IS NOT NULL THEN 1 ELSE 0 END
                AS ever_frozen,
            CASE WHEN a.branch_pin != b.branch_pin_code THEN 1 ELSE 0 END
                AS pin_mismatch_flag
        FROM accounts a
        LEFT JOIN accounts_additional aa ON a.account_id = aa.account_id
        LEFT JOIN customer_account_linkage cal ON a.account_id = cal.account_id
        LEFT JOIN customers c ON cal.customer_id = c.customer_id
        LEFT JOIN demographics d ON cal.customer_id = d.customer_id
        LEFT JOIN branch b ON a.branch_code = b.branch_code
        LEFT JOIN product_details p ON cal.customer_id = p.customer_id
        """
        logger.info("StaticFeatureBuilder: building master view via DuckDB join")
        df = self.conn.execute(sql).fetchdf()
        logger.info("StaticFeatureBuilder: master view has %d rows x %d cols", *df.shape)
        return df

    # ------------------------------------------------------------------
    # Transaction aggregate features
    # ------------------------------------------------------------------
    def _build_txn_agg(self) -> pd.DataFrame:
        """Compute ~80 transaction aggregate features per account via DuckDB."""
        sql = f"""
        WITH base AS (
            SELECT
                t.account_id,
                t.amount,
                ABS(t.amount)                                            AS abs_amount,
                t.txn_type,
                t.channel,
                t.mcc_code,
                t.counterparty_id,
                CAST(t.transaction_timestamp AS TIMESTAMP)               AS ts,
                CAST(t.transaction_timestamp AS DATE)                    AS txn_date,
                EXTRACT(HOUR FROM CAST(t.transaction_timestamp AS TIMESTAMP)) AS txn_hour,
                EXTRACT(DOW  FROM CAST(t.transaction_timestamp AS TIMESTAMP)) AS txn_dow,
                EXTRACT(DAY  FROM CAST(t.transaction_timestamp AS DATE))      AS txn_day_of_month
            FROM transactions t
        ),
        per_account AS (
            SELECT
                account_id,
                -- Volume
                COUNT(*)                                               AS txn_count,
                SUM(abs_amount)                                        AS total_abs_amount,
                AVG(abs_amount)                                        AS avg_abs_amount,
                STDDEV_POP(abs_amount)                                 AS std_abs_amount,
                MEDIAN(abs_amount)                                     AS median_abs_amount,
                MAX(abs_amount)                                        AS max_abs_amount,
                MIN(abs_amount)                                        AS min_abs_amount,
                PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY abs_amount) AS q25_abs_amount,
                PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY abs_amount) AS q75_abs_amount,
                PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY abs_amount) AS q95_abs_amount,
                -- Credit / Debit splits
                SUM(CASE WHEN txn_type = 'C' THEN amount ELSE 0 END)   AS total_credit,
                SUM(CASE WHEN txn_type = 'D' THEN abs_amount ELSE 0 END) AS total_debit,
                COUNT(CASE WHEN txn_type = 'C' THEN 1 END)            AS credit_count,
                COUNT(CASE WHEN txn_type = 'D' THEN 1 END)            AS debit_count,
                -- Pass-through
                LEAST(
                    SUM(CASE WHEN txn_type = 'C' THEN amount ELSE 0 END),
                    SUM(CASE WHEN txn_type = 'D' THEN abs_amount ELSE 0 END)
                ) / GREATEST(
                    GREATEST(
                        SUM(CASE WHEN txn_type = 'C' THEN amount ELSE 0 END),
                        SUM(CASE WHEN txn_type = 'D' THEN abs_amount ELSE 0 END)
                    ), 1
                ) AS pass_through_ratio,
                -- Counterparty
                COUNT(DISTINCT counterparty_id)                        AS unique_counterparties,
                COUNT(DISTINCT CASE WHEN txn_type='C' THEN counterparty_id END) AS fan_in,
                COUNT(DISTINCT CASE WHEN txn_type='D' THEN counterparty_id END) AS fan_out,
                -- Channel
                COUNT(DISTINCT channel)                                AS unique_channels,
                -- MCC
                COUNT(DISTINCT mcc_code)                               AS unique_mcc,
                -- Temporal
                COUNT(DISTINCT txn_date)                               AS active_days,
                MIN(txn_date)                                          AS first_txn_date,
                MAX(txn_date)                                          AS last_txn_date,
                DATE '{self.reference_date}' - MAX(txn_date)           AS days_since_last_txn,
                DATE '{self.reference_date}' - MIN(txn_date)           AS days_since_first_txn,
                -- Night / Weekend
                COUNT(CASE WHEN txn_hour BETWEEN 22 AND 23
                           OR   txn_hour BETWEEN 0 AND 5 THEN 1 END)  AS night_txn_count,
                COUNT(CASE WHEN txn_dow IN (0, 6) THEN 1 END)         AS weekend_txn_count,
                -- Structuring
                COUNT(CASE WHEN abs_amount BETWEEN 45000 AND 55000 THEN 1 END) AS near_50k_count,
                COUNT(CASE WHEN CAST(amount AS BIGINT) % 1000 = 0 THEN 1 END)  AS round_count,
                COUNT(CASE WHEN abs_amount > 100000 THEN 1 END)        AS large_txn_count,
                -- Hour distribution
                AVG(txn_hour)                                          AS avg_txn_hour,
                STDDEV_POP(txn_hour)                                   AS std_txn_hour,
                -- Amount CV
                COALESCE(
                    STDDEV_POP(abs_amount) / GREATEST(AVG(abs_amount), 1), 0
                ) AS amount_cv
            FROM base
            GROUP BY account_id
        ),
        -- Monthly aggregation for trend features
        monthly AS (
            SELECT
                account_id,
                DATE_TRUNC('month', txn_date)       AS month,
                COUNT(*)                             AS m_txn_count,
                SUM(abs_amount)                      AS m_total,
                COUNT(DISTINCT counterparty_id)      AS m_unique_cp
            FROM base
            GROUP BY account_id, DATE_TRUNC('month', txn_date)
        ),
        monthly_stats AS (
            SELECT
                account_id,
                COUNT(*)                             AS n_active_months,
                AVG(m_txn_count)                     AS avg_monthly_txn,
                STDDEV_POP(m_txn_count)              AS std_monthly_txn,
                MAX(m_txn_count)                     AS max_monthly_txn,
                AVG(m_total)                         AS avg_monthly_amount,
                STDDEV_POP(m_total)                  AS std_monthly_amount,
                MAX(m_total)                         AS max_monthly_amount,
                AVG(m_unique_cp)                     AS avg_monthly_cp,
                MAX(m_unique_cp)                     AS max_monthly_cp
            FROM monthly
            GROUP BY account_id
        ),
        -- Weekly aggregation
        weekly AS (
            SELECT
                account_id,
                DATE_TRUNC('week', txn_date)         AS week,
                COUNT(*)                             AS w_txn_count,
                SUM(abs_amount)                      AS w_total
            FROM base
            GROUP BY account_id, DATE_TRUNC('week', txn_date)
        ),
        weekly_stats AS (
            SELECT
                account_id,
                AVG(w_txn_count)                     AS avg_weekly_txn,
                STDDEV_POP(w_txn_count)              AS std_weekly_txn,
                MAX(w_txn_count)                     AS max_weekly_txn,
                AVG(w_total)                         AS avg_weekly_amount,
                MAX(w_total)                         AS max_weekly_amount
            FROM weekly
            GROUP BY account_id
        ),
        -- Recent vs historical (last 30 days vs rest)
        recency AS (
            SELECT
                account_id,
                SUM(CASE WHEN txn_date >= DATE '{self.reference_date}' - INTERVAL '30 days'
                         THEN 1 ELSE 0 END)          AS txn_last_30d,
                SUM(CASE WHEN txn_date >= DATE '{self.reference_date}' - INTERVAL '30 days'
                         THEN abs_amount ELSE 0 END)  AS amount_last_30d,
                SUM(CASE WHEN txn_date >= DATE '{self.reference_date}' - INTERVAL '7 days'
                         THEN 1 ELSE 0 END)           AS txn_last_7d,
                SUM(CASE WHEN txn_date >= DATE '{self.reference_date}' - INTERVAL '7 days'
                         THEN abs_amount ELSE 0 END)  AS amount_last_7d,
                SUM(CASE WHEN txn_date >= DATE '{self.reference_date}' - INTERVAL '90 days'
                         THEN 1 ELSE 0 END)           AS txn_last_90d,
                SUM(CASE WHEN txn_date >= DATE '{self.reference_date}' - INTERVAL '90 days'
                         THEN abs_amount ELSE 0 END)  AS amount_last_90d,
                COUNT(DISTINCT CASE WHEN txn_date >= DATE '{self.reference_date}' - INTERVAL '30 days'
                              THEN counterparty_id END) AS cp_last_30d,
                COUNT(DISTINCT CASE WHEN txn_date >= DATE '{self.reference_date}' - INTERVAL '90 days'
                              THEN counterparty_id END) AS cp_last_90d
            FROM base
            GROUP BY account_id
        ),
        -- Top channel share
        channel_ranked AS (
            SELECT account_id, channel, COUNT(*) AS ch_cnt,
                   ROW_NUMBER() OVER (PARTITION BY account_id ORDER BY COUNT(*) DESC) AS rn
            FROM base
            GROUP BY account_id, channel
        ),
        top_channel AS (
            SELECT account_id, ch_cnt AS top_channel_count
            FROM channel_ranked WHERE rn = 1
        ),
        -- Inter-arrival stats
        inter_arrival AS (
            SELECT account_id,
                   AVG(gap_secs)    AS avg_inter_arrival_secs,
                   STDDEV_POP(gap_secs) AS std_inter_arrival_secs,
                   MIN(gap_secs)    AS min_inter_arrival_secs,
                   MAX(gap_secs)    AS max_inter_arrival_secs
            FROM (
                SELECT account_id,
                       EXTRACT(EPOCH FROM
                           ts - LAG(ts) OVER (PARTITION BY account_id ORDER BY ts)
                       ) AS gap_secs
                FROM base
            ) sub
            WHERE gap_secs IS NOT NULL
            GROUP BY account_id
        )
        SELECT
            pa.*,
            ms.n_active_months,
            ms.avg_monthly_txn, ms.std_monthly_txn, ms.max_monthly_txn,
            ms.avg_monthly_amount, ms.std_monthly_amount, ms.max_monthly_amount,
            ms.avg_monthly_cp, ms.max_monthly_cp,
            ws.avg_weekly_txn, ws.std_weekly_txn, ws.max_weekly_txn,
            ws.avg_weekly_amount, ws.max_weekly_amount,
            rc.txn_last_30d, rc.amount_last_30d,
            rc.txn_last_7d, rc.amount_last_7d,
            rc.txn_last_90d, rc.amount_last_90d,
            rc.cp_last_30d, rc.cp_last_90d,
            tc.top_channel_count,
            ia.avg_inter_arrival_secs, ia.std_inter_arrival_secs,
            ia.min_inter_arrival_secs, ia.max_inter_arrival_secs,
            -- Derived ratios
            pa.txn_count * 1.0 / GREATEST(pa.active_days, 1)      AS txn_per_day,
            pa.total_abs_amount / GREATEST(pa.active_days, 1)      AS amount_per_day,
            pa.unique_counterparties * 1.0 / GREATEST(pa.txn_count, 1) AS cp_per_txn,
            pa.night_txn_count * 1.0 / GREATEST(pa.txn_count, 1)  AS night_rate,
            pa.weekend_txn_count * 1.0 / GREATEST(pa.txn_count, 1) AS weekend_rate,
            pa.near_50k_count * 1.0 / GREATEST(pa.txn_count, 1)   AS near_50k_rate,
            pa.round_count * 1.0 / GREATEST(pa.txn_count, 1)      AS round_rate,
            pa.large_txn_count * 1.0 / GREATEST(pa.txn_count, 1)  AS large_txn_rate,
            pa.credit_count * 1.0 / GREATEST(pa.txn_count, 1)     AS credit_ratio,
            pa.total_credit - pa.total_debit                       AS net_flow,
            GREATEST(pa.fan_in, pa.fan_out) * 1.0
                / GREATEST(LEAST(pa.fan_in, pa.fan_out) + 1, 1)   AS fan_asymmetry,
            tc.top_channel_count * 1.0 / GREATEST(pa.txn_count, 1) AS top_channel_share,
            rc.txn_last_30d * 1.0 / GREATEST(pa.txn_count, 1)     AS recency_txn_ratio,
            rc.amount_last_30d * 1.0 / GREATEST(pa.total_abs_amount, 1) AS recency_amt_ratio,
            rc.txn_last_7d * 1.0 / GREATEST(rc.txn_last_30d, 1)   AS velocity_7d_vs_30d,
            LN(1 + pa.total_abs_amount)                            AS log1p_total_amount,
            LN(1 + pa.max_abs_amount)                              AS log1p_max_amount,
            LN(1 + pa.txn_count)                                   AS log1p_txn_count,
            pa.max_abs_amount / GREATEST(pa.total_abs_amount, 1)   AS max_amount_share,
            (pa.q75_abs_amount - pa.q25_abs_amount) / GREATEST(pa.median_abs_amount, 1)
                                                                    AS iqr_median_ratio
        FROM per_account pa
        LEFT JOIN monthly_stats ms ON pa.account_id = ms.account_id
        LEFT JOIN weekly_stats ws  ON pa.account_id = ws.account_id
        LEFT JOIN recency rc       ON pa.account_id = rc.account_id
        LEFT JOIN top_channel tc   ON pa.account_id = tc.account_id
        LEFT JOIN inter_arrival ia ON pa.account_id = ia.account_id
        """
        logger.info("StaticFeatureBuilder: computing transaction aggregates via DuckDB")
        df = self.conn.execute(sql).fetchdf()
        logger.info("StaticFeatureBuilder: txn aggregates -> %d rows x %d cols", *df.shape)
        return df

    # ------------------------------------------------------------------
    # Labels + split markers
    # ------------------------------------------------------------------
    def _get_labels_and_split(self) -> pd.DataFrame:
        """Return account_id, is_mule (NaN for test), is_train flag."""
        sql = """
        SELECT
            a.account_id,
            tl.is_mule,
            CASE WHEN tl.account_id IS NOT NULL THEN 1 ELSE 0 END AS is_train
        FROM accounts a
        LEFT JOIN train_labels tl ON a.account_id = tl.account_id
        """
        return self.conn.execute(sql).fetchdf()

    # ------------------------------------------------------------------
    # NaN filling
    # ------------------------------------------------------------------
    @staticmethod
    def _fill_nan(df: pd.DataFrame) -> pd.DataFrame:
        """Fill NaN: median for numeric, mode for object/category columns."""
        for col in df.columns:
            if col == "account_id":
                continue
            if df[col].dtype in ("object", "category"):
                mode_val = df[col].mode()
                fill = mode_val.iloc[0] if len(mode_val) > 0 else "UNKNOWN"
                df[col] = df[col].fillna(fill)
            else:
                median_val = df[col].median()
                if pd.isna(median_val):
                    median_val = 0
                df[col] = df[col].fillna(median_val)
        return df

    # ------------------------------------------------------------------
    # Label encoding
    # ------------------------------------------------------------------
    def _label_encode(self, df: pd.DataFrame) -> pd.DataFrame:
        """Label-encode categorical columns, storing encoders for reuse."""
        for col in CATEGORICAL_COLS:
            if col not in df.columns:
                continue
            df[col] = df[col].astype(str)
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            self._label_encoders[col] = le
        return df

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def build(
        self,
        master_df: Optional[pd.DataFrame] = None,
        txn_agg_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Build the full static feature matrix.

        Parameters
        ----------
        master_df : DataFrame, optional
            Pre-computed master view. If None, built internally.
        txn_agg_df : DataFrame, optional
            Pre-computed transaction aggregates. If None, built internally.

        Returns
        -------
        DataFrame
            ``account_id`` + all numeric features + ``is_mule`` + ``is_train``.
        """
        # 1. Master view
        if master_df is None:
            master_df = self._build_master_df()

        # 2. Transaction aggregates
        if txn_agg_df is None:
            txn_agg_df = self._build_txn_agg()

        # 3. Merge master + txn agg
        logger.info("StaticFeatureBuilder: merging master + txn aggregates")
        merged = master_df.merge(txn_agg_df, on="account_id", how="left", suffixes=("", "_txn"))

        # 4. Behaviour signals
        logger.info("StaticFeatureBuilder: computing behaviour signals")
        from hydra_mulenet.features.behavior_signals import BehaviorSignalBuilder

        bsb = BehaviorSignalBuilder(
            base_path=self.base_path,
            conn=self.conn,
            reference_date=self.reference_date,
        )
        behavior_df = bsb.build()
        merged = merged.merge(behavior_df, on="account_id", how="left")

        # 5. Labels + split
        labels_df = self._get_labels_and_split()
        merged = merged.merge(labels_df, on="account_id", how="left")

        # 6. Drop non-numeric / ID columns (except account_id, is_mule, is_train)
        drop_cols = [
            "account_opening_date",
            "date_of_birth",
            "relationship_start_date",
            "last_mobile_update_date",
            "last_kyc_date",
            "address_last_update_date",
            "freeze_date",
            "unfreeze_date",
            "first_txn_date",
            "last_txn_date",
            "customer_id",
            "branch_code",
            "branch_pin_code",
            "branch_city",
            "branch_state",
            "product_code",
            "currency_code",
        ]
        for c in drop_cols:
            if c in merged.columns:
                merged.drop(columns=[c], inplace=True)

        # 7. Label-encode categoricals
        merged = self._label_encode(merged)

        # 8. Fill NaN
        merged = self._fill_nan(merged)

        # 9. Ensure all feature columns are numeric
        meta_cols = {"account_id", "is_mule", "is_train"}
        for col in merged.columns:
            if col in meta_cols:
                continue
            if merged[col].dtype == "object":
                try:
                    merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0)
                except Exception:
                    merged[col] = 0

        # 10. Add cross-feature interactions for extra signal
        if "pass_through_ratio" in merged.columns and "fan_asymmetry" in merged.columns:
            merged["pt_x_fan_asym"] = merged["pass_through_ratio"] * merged["fan_asymmetry"]
        if "night_rate" in merged.columns and "txn_per_day" in merged.columns:
            merged["night_velocity"] = merged["night_rate"] * merged["txn_per_day"]
        if "near_50k_rate" in merged.columns and "round_rate" in merged.columns:
            merged["structuring_interaction"] = merged["near_50k_rate"] * merged["round_rate"]
        if "recency_txn_ratio" in merged.columns and "amount_cv" in merged.columns:
            merged["recency_x_cv"] = merged["recency_txn_ratio"] * merged["amount_cv"]
        if "dormant_activation" in merged.columns and "rapid_pass_through" in merged.columns:
            merged["dormant_x_passthru"] = (
                merged["dormant_activation"] * merged["rapid_pass_through"]
            )
        if "log1p_total_amount" in merged.columns and "account_age_days" in merged.columns:
            merged["amount_per_age"] = (
                merged["log1p_total_amount"]
                / (merged["account_age_days"].clip(lower=1))
            )

        # 11. Persist
        out_path = self.artifacts_dir / "static_dataset.parquet"
        merged.to_parquet(out_path, index=False, engine="pyarrow")
        n_features = len([c for c in merged.columns if c not in meta_cols])
        logger.info(
            "StaticFeatureBuilder: saved %d accounts x %d features -> %s",
            len(merged), n_features, out_path,
        )
        return merged


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )
    builder = StaticFeatureBuilder()
    result = builder.build()
    print(f"Static dataset shape: {result.shape}")
    feat_cols = [c for c in result.columns if c not in {"account_id", "is_mule", "is_train"}]
    print(f"Number of features: {len(feat_cols)}")
    print(result[feat_cols].describe().T.head(20))
