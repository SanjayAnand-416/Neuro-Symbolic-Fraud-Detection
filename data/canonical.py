"""
HYDRA-MuleNet Canonical Data Model
====================================
Joins all raw tables into a unified master account view, engineers
static features, and computes per-account transaction aggregates
with proper leakage guards (mule_flag_date cutoff for positives).
"""

import os
import logging
from pathlib import Path
from typing import Optional

import duckdb
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_PATH = Path("/Users/tejeshwarcdr/Desktop/IIT_Delhi/IIT_Delhi")
RAW_DIR = BASE_PATH / "data" / "raw"
ARTIFACTS_DIR = BASE_PATH / "hydra_mulenet" / "artifacts"
CACHE_DIR = ARTIFACTS_DIR / "cache"

REFERENCE_DATE = "2025-06-30"

# Columns from train_labels that must NOT leak into features
LABEL_LEAK_COLS = ["mule_flag_date", "alert_reason", "flagged_by_branch"]


class CanonicalDataModel:
    """
    Builds the master account-level table and transaction aggregates
    used by all downstream modelling stages.
    """

    def __init__(self, base_path: Optional[Path] = None):
        self.base_path = base_path or BASE_PATH
        self.raw_dir = self.base_path / "data" / "raw"
        self.artifacts_dir = self.base_path / "hydra_mulenet" / "artifacts"
        self.cache_dir = self.artifacts_dir / "cache"

    # ------------------------------------------------------------------
    # Master view
    # ------------------------------------------------------------------
    def build_master_view(
        self, conn: duckdb.DuckDBPyConnection
    ) -> pd.DataFrame:
        """
        JOIN every raw table into a single master account-level DataFrame,
        engineer static features, and persist to parquet.

        The join graph:
            accounts
              LEFT JOIN customer_account_linkage  ON account_id
              LEFT JOIN customers                 ON customer_id
              LEFT JOIN demographics              ON customer_id
              LEFT JOIN product_details           ON customer_id
              LEFT JOIN branch                    ON branch_code
              LEFT JOIN accounts_additional       ON account_id
              LEFT JOIN train_labels              ON account_id
              LEFT JOIN test_accounts             ON account_id
        """
        logger.info("Building master account view ...")

        master_query = f"""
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

            /* customer_account_linkage */
            cal.customer_id,

            /* customers */
            c.date_of_birth,
            c.relationship_start_date,

            /* accounts_additional */
            aa.scheme_code,

            /* demographics */
            d.name,
            d.gender,
            d.address_last_update_date,
            d.address,
            d.phone_number,
            d.passbook_last_update_date,
            d.joint_account_flag,
            d.nri_flag,

            /* product details */
            pd.loan_sum,   pd.loan_count,
            pd.cc_sum,     pd.cc_count,
            pd.od_sum,     pd.od_count,
            pd.ka_sum,     pd.ka_count,
            pd.sa_sum,     pd.sa_count,

            /* branch */
            br.branch_address,
            br.branch_pin_code,
            br.branch_city,
            br.branch_state,
            br.branch_employee_count,
            br.branch_turnover,
            br.branch_asset_size,
            br.branch_type,

            /* labels  (train only) */
            tl.is_mule,
            tl.mule_flag_date,

            /* train / test flags */
            CASE WHEN tl.account_id IS NOT NULL THEN 1 ELSE 0 END AS is_train,
            CASE WHEN te.account_id IS NOT NULL THEN 1 ELSE 0 END AS is_test

        FROM accounts a
        LEFT JOIN customer_account_linkage cal
            ON a.account_id = cal.account_id
        LEFT JOIN customers c
            ON cal.customer_id = c.customer_id
        LEFT JOIN demographics d
            ON cal.customer_id = d.customer_id
        LEFT JOIN product_details pd
            ON cal.customer_id = pd.customer_id
        LEFT JOIN branch br
            ON a.branch_code = br.branch_code
        LEFT JOIN accounts_additional aa
            ON a.account_id = aa.account_id
        LEFT JOIN train_labels tl
            ON a.account_id = tl.account_id
        LEFT JOIN test_accounts te
            ON a.account_id = te.account_id
        ;
        """

        master_df = conn.execute(master_query).fetchdf()
        logger.info(
            "Master join complete: %d rows, %d columns.",
            len(master_df), len(master_df.columns),
        )

        # ---- Feature engineering (static / account-level) ----
        ref = pd.Timestamp(REFERENCE_DATE)

        # Helper: safe date diff in days
        def _days_since(col: str) -> pd.Series:
            dt = pd.to_datetime(master_df[col], errors="coerce")
            return (ref - dt).dt.days

        master_df["account_age_days"] = _days_since("account_opening_date")

        dob = pd.to_datetime(master_df["date_of_birth"], errors="coerce")
        master_df["customer_age_years"] = (ref - dob).dt.days / 365.25

        master_df["relationship_tenure_days"] = _days_since(
            "relationship_start_date"
        )
        master_df["days_since_mobile_update"] = _days_since(
            "last_mobile_update_date"
        )
        master_df["days_since_kyc"] = _days_since("last_kyc_date")

        # freeze_duration & was_frozen
        freeze = pd.to_datetime(master_df["freeze_date"], errors="coerce")
        unfreeze = pd.to_datetime(master_df["unfreeze_date"], errors="coerce")
        freeze_dur = (unfreeze - freeze).dt.days
        master_df["freeze_duration"] = freeze_dur.where(
            freeze.notna() & unfreeze.notna(), other=np.nan
        )
        master_df["was_frozen"] = freeze.notna().astype(int)

        # Product aggregates
        count_cols = ["loan_count", "cc_count", "od_count", "ka_count", "sa_count"]
        sum_cols = ["loan_sum", "cc_sum", "od_sum", "ka_sum", "sa_sum"]

        for c in count_cols + sum_cols:
            master_df[c] = pd.to_numeric(master_df[c], errors="coerce").fillna(0)

        master_df["product_count"] = master_df[count_cols].sum(axis=1)
        master_df["total_product_value"] = master_df[sum_cols].sum(axis=1)

        # Branch size bucket (quintiles)
        emp = pd.to_numeric(
            master_df["branch_employee_count"], errors="coerce"
        )
        master_df["branch_size_bucket"] = pd.qcut(
            emp, q=5, labels=False, duplicates="drop"
        )

        # ---- Grab columns we need from customers.parquet dynamically ----
        # (PAN, Aadhaar, passport, mobile, internet, ATM, demat, cc, fastag,
        #  customer_pin, permanent_pin may exist; include if present)
        try:
            cust_cols_raw = conn.execute("DESCRIBE customers;").fetchall()
            cust_col_names = [r[0] for r in cust_cols_raw]
            extra_cust_cols = [
                c for c in cust_col_names
                if c not in ("customer_id", "date_of_birth", "relationship_start_date")
            ]
            if extra_cust_cols:
                select_extra = ", ".join(f'c."{col}"' for col in extra_cust_cols)
                extra_query = f"""
                    SELECT cal.account_id, {select_extra}
                    FROM customer_account_linkage cal
                    LEFT JOIN customers c ON cal.customer_id = c.customer_id
                """
                extra_df = conn.execute(extra_query).fetchdf()
                for col in extra_cust_cols:
                    if col not in master_df.columns:
                        master_df = master_df.merge(
                            extra_df[["account_id", col]],
                            on="account_id",
                            how="left",
                        )
                logger.info(
                    "Appended %d extra customer columns.", len(extra_cust_cols)
                )
        except Exception as exc:
            logger.warning("Could not fetch extra customer columns: %s", exc)

        # ---- Drop leakage columns ----
        drop_cols = [c for c in LABEL_LEAK_COLS if c in master_df.columns]
        # Keep mule_flag_date temporarily in a side series for txn cutoff
        mule_flag_dates = None
        if "mule_flag_date" in master_df.columns:
            mule_flag_dates = master_df[["account_id", "mule_flag_date"]].copy()
        master_df.drop(columns=drop_cols, inplace=True, errors="ignore")

        # ---- Persist ----
        os.makedirs(self.cache_dir, exist_ok=True)
        master_path = self.cache_dir / "master_account.parquet"
        master_df.to_parquet(master_path, index=False, engine="pyarrow")
        logger.info("Master account table saved -> %s (%d rows)", master_path, len(master_df))

        # Save mule_flag_dates side-car for txn cutoff
        if mule_flag_dates is not None:
            flag_path = self.cache_dir / "mule_flag_dates.parquet"
            mule_flag_dates.to_parquet(flag_path, index=False, engine="pyarrow")
            logger.info("Mule-flag-date side-car saved -> %s", flag_path)

        return master_df

    # ------------------------------------------------------------------
    # Transaction aggregates
    # ------------------------------------------------------------------
    def build_transaction_aggregates(
        self,
        conn: duckdb.DuckDBPyConnection,
        master_df: pd.DataFrame,
        batch_size: int = 10_000,
    ) -> pd.DataFrame:
        """
        Compute rich per-account transaction aggregates via DuckDB.

        For train-positive accounts (is_mule=1) we apply a cutoff at
        mule_flag_date so that features only reflect pre-flagging behaviour.
        Processing is done in account-id batches of ``batch_size``.
        """
        logger.info("Building transaction aggregates ...")

        # Load mule_flag_dates side-car
        flag_path = self.cache_dir / "mule_flag_dates.parquet"
        if flag_path.exists():
            mule_flags = pd.read_parquet(flag_path)
            mule_flags["mule_flag_date"] = pd.to_datetime(
                mule_flags["mule_flag_date"], errors="coerce"
            )
        else:
            mule_flags = pd.DataFrame(columns=["account_id", "mule_flag_date"])

        flag_map = dict(
            zip(mule_flags["account_id"], mule_flags["mule_flag_date"])
        )

        all_accounts = master_df["account_id"].unique()
        n_accounts = len(all_accounts)
        logger.info("Total accounts to aggregate: %d", n_accounts)

        agg_frames = []

        for start in range(0, n_accounts, batch_size):
            batch_ids = all_accounts[start : start + batch_size].tolist()
            batch_num = start // batch_size + 1
            logger.info(
                "Processing batch %d  (accounts %d-%d of %d) ...",
                batch_num, start + 1, min(start + batch_size, n_accounts),
                n_accounts,
            )

            # Determine per-account cutoff timestamps
            # For mule accounts use mule_flag_date; for others use reference date
            cutoff_cases = []
            for aid in batch_ids:
                flag_dt = flag_map.get(aid)
                if pd.notna(flag_dt):
                    cutoff_cases.append(
                        f"WHEN account_id = '{aid}' "
                        f"THEN TIMESTAMP '{flag_dt.strftime('%Y-%m-%d %H:%M:%S')}'"
                    )
            cutoff_expr = (
                "CASE "
                + " ".join(cutoff_cases)
                + f" ELSE TIMESTAMP '{REFERENCE_DATE} 23:59:59' END"
                if cutoff_cases
                else f"TIMESTAMP '{REFERENCE_DATE} 23:59:59'"
            )

            # Register batch account IDs as a temp table
            batch_df = pd.DataFrame({"account_id": batch_ids})
            conn.register("_batch_ids", batch_df)

            agg_query = f"""
            WITH filtered AS (
                SELECT
                    t.account_id,
                    t.transaction_timestamp,
                    t.amount,
                    t.txn_type,
                    t.counterparty_id,
                    t.mcc_code,
                    t.channel
                FROM transactions t
                INNER JOIN _batch_ids b ON t.account_id = b.account_id
                WHERE t.transaction_timestamp <= (
                    {cutoff_expr}
                )
            ),
            base AS (
                SELECT
                    account_id,

                    /* counts and amounts */
                    COUNT(*)                                              AS total_txn_count,
                    COALESCE(SUM(amount), 0)                              AS total_amount,
                    AVG(amount)                                           AS avg_amount,
                    STDDEV_POP(amount)                                    AS std_amount,
                    MEDIAN(amount)                                        AS median_amount,

                    /* credit / debit split */
                    SUM(CASE WHEN txn_type = 'C' THEN 1 ELSE 0 END)      AS credit_count,
                    SUM(CASE WHEN txn_type = 'D' THEN 1 ELSE 0 END)      AS debit_count,
                    COALESCE(SUM(CASE WHEN txn_type = 'C' THEN amount ELSE 0 END), 0) AS credit_amount,
                    COALESCE(SUM(CASE WHEN txn_type = 'D' THEN amount ELSE 0 END), 0) AS debit_amount,

                    /* diversity */
                    COUNT(DISTINCT counterparty_id)                       AS n_counterparties,
                    COUNT(DISTINCT mcc_code)                              AS n_mcc,
                    COUNT(DISTINCT channel)                               AS n_channels,

                    /* suspicious-amount ratios */
                    SUM(CASE WHEN ABS(amount) BETWEEN 45000 AND 55000
                             THEN 1 ELSE 0 END)::DOUBLE / COUNT(*)       AS near_50k_pct,
                    SUM(CASE WHEN CAST(amount AS BIGINT) % 1000 = 0
                             THEN 1 ELSE 0 END)::DOUBLE / COUNT(*)       AS round_amount_pct,
                    SUM(CASE WHEN ABS(amount) > 100000
                             THEN 1 ELSE 0 END)::DOUBLE / COUNT(*)       AS large_txn_pct,

                    /* temporal */
                    COUNT(DISTINCT CAST(transaction_timestamp AS DATE))   AS active_days,
                    DATEDIFF('day',
                        MIN(CAST(transaction_timestamp AS DATE)),
                        MAX(CAST(transaction_timestamp AS DATE))
                    ) + 1                                                 AS active_span_days,

                    SUM(CASE WHEN EXTRACT(HOUR FROM transaction_timestamp) >= 22
                              OR EXTRACT(HOUR FROM transaction_timestamp) < 6
                             THEN 1 ELSE 0 END)::DOUBLE / COUNT(*)       AS night_txn_pct,
                    SUM(CASE WHEN EXTRACT(DOW FROM transaction_timestamp) IN (0, 6)
                             THEN 1 ELSE 0 END)::DOUBLE / COUNT(*)       AS weekend_txn_pct,

                    /* extremes */
                    MAX(ABS(amount))                                       AS max_single_amount

                FROM filtered
                GROUP BY account_id
            ),
            daily_stats AS (
                SELECT
                    account_id,
                    CAST(transaction_timestamp AS DATE)                   AS txn_date,
                    COUNT(*)                                              AS daily_count,
                    SUM(amount)                                           AS daily_amount
                FROM filtered
                GROUP BY account_id, CAST(transaction_timestamp AS DATE)
            ),
            daily_agg AS (
                SELECT
                    account_id,
                    MAX(daily_count)                                      AS max_daily_count,
                    MAX(daily_amount)                                     AS max_daily_amount
                FROM daily_stats
                GROUP BY account_id
            ),
            interarrivals AS (
                SELECT
                    account_id,
                    EPOCH(
                        transaction_timestamp
                        - LAG(transaction_timestamp) OVER (
                            PARTITION BY account_id
                            ORDER BY transaction_timestamp
                          )
                    )                                                     AS ia_seconds
                FROM filtered
            ),
            ia_agg AS (
                SELECT
                    account_id,
                    AVG(ia_seconds)                                       AS interarrival_mean,
                    STDDEV_POP(ia_seconds)                                AS interarrival_std,
                    MIN(ia_seconds)                                       AS interarrival_min
                FROM interarrivals
                WHERE ia_seconds IS NOT NULL
                GROUP BY account_id
            )
            SELECT
                b.account_id,
                COALESCE(base.total_txn_count, 0)                        AS total_txn_count,
                COALESCE(base.total_amount, 0)                           AS total_amount,
                base.avg_amount,
                base.std_amount,
                base.median_amount,
                COALESCE(base.credit_count, 0)                           AS credit_count,
                COALESCE(base.debit_count, 0)                            AS debit_count,
                COALESCE(base.credit_amount, 0)                          AS credit_amount,
                COALESCE(base.debit_amount, 0)                           AS debit_amount,
                COALESCE(base.n_counterparties, 0)                       AS n_counterparties,
                COALESCE(base.n_mcc, 0)                                  AS n_mcc,
                COALESCE(base.n_channels, 0)                             AS n_channels,

                /* pass-through ratio */
                CASE WHEN GREATEST(base.credit_amount, base.debit_amount) > 0
                     THEN LEAST(base.credit_amount, base.debit_amount)::DOUBLE
                          / GREATEST(base.credit_amount, base.debit_amount)
                     ELSE 0 END                                          AS pass_through_ratio,

                COALESCE(base.near_50k_pct, 0)                          AS near_50k_pct,
                COALESCE(base.round_amount_pct, 0)                      AS round_amount_pct,
                COALESCE(base.large_txn_pct, 0)                         AS large_txn_pct,

                COALESCE(base.active_days, 0)                            AS active_days,
                COALESCE(base.active_span_days, 1)                       AS active_span_days,
                CASE WHEN base.active_span_days > 0
                     THEN base.total_txn_count::DOUBLE / base.active_span_days
                     ELSE 0 END                                          AS txn_per_day,

                COALESCE(base.night_txn_pct, 0)                         AS night_txn_pct,
                COALESCE(base.weekend_txn_pct, 0)                       AS weekend_txn_pct,

                COALESCE(da.max_daily_count, 0)                         AS max_daily_count,
                COALESCE(da.max_daily_amount, 0)                        AS max_daily_amount,
                COALESCE(base.max_single_amount, 0)                     AS max_single_amount,

                /* coefficient of variation */
                CASE WHEN base.avg_amount IS NOT NULL AND base.avg_amount != 0
                     THEN base.std_amount / base.avg_amount
                     ELSE 0 END                                          AS amount_cv,

                ia.interarrival_mean,
                ia.interarrival_std,
                ia.interarrival_min,

                /* credit-debit ratio */
                base.credit_count::DOUBLE / (base.debit_count + 1)       AS credit_debit_ratio

            FROM _batch_ids b
            LEFT JOIN base     ON b.account_id = base.account_id
            LEFT JOIN daily_agg da ON b.account_id = da.account_id
            LEFT JOIN ia_agg   ia ON b.account_id = ia.account_id
            ;
            """

            batch_result = conn.execute(agg_query).fetchdf()
            agg_frames.append(batch_result)
            conn.unregister("_batch_ids")

        txn_agg_df = pd.concat(agg_frames, ignore_index=True)
        logger.info(
            "Transaction aggregates complete: %d rows, %d columns.",
            len(txn_agg_df), len(txn_agg_df.columns),
        )

        # ---- Persist ----
        os.makedirs(self.cache_dir, exist_ok=True)
        agg_path = self.cache_dir / "transaction_aggregates.parquet"
        txn_agg_df.to_parquet(agg_path, index=False, engine="pyarrow")
        logger.info("Transaction aggregates saved -> %s", agg_path)

        return txn_agg_df

    # ------------------------------------------------------------------
    # Convenience: full pipeline
    # ------------------------------------------------------------------
    def run(self, conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
        """Build master view + transaction aggregates, merge, and persist."""
        master_df = self.build_master_view(conn)
        txn_agg_df = self.build_transaction_aggregates(conn, master_df)

        # Merge
        full_df = master_df.merge(txn_agg_df, on="account_id", how="left")

        # Persist final merged dataset
        final_path = self.cache_dir / "full_feature_set.parquet"
        full_df.to_parquet(final_path, index=False, engine="pyarrow")
        logger.info(
            "Full feature set saved -> %s (%d rows, %d cols)",
            final_path, len(full_df), len(full_df.columns),
        )
        return full_df


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )
    from hydra_mulenet.data.ingestion import DataIngestion

    ing = DataIngestion()
    conn = ing.connect_duckdb()
    ing.create_raw_views(conn)

    cdm = CanonicalDataModel()
    full_df = cdm.run(conn)
    print(f"\nFinal shape: {full_df.shape}")
    print(full_df.head())
