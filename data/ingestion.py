"""
HYDRA-MuleNet Data Ingestion Layer
===================================
Connects to raw parquet data via DuckDB, creates views, validates schemas,
and produces an audit report of the raw dataset.
"""

import os
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import duckdb

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_PATH = Path("/Users/tejeshwarcdr/Desktop/IIT_Delhi/IIT_Delhi")
RAW_DIR = BASE_PATH / "data" / "raw"
ARTIFACTS_DIR = BASE_PATH / "hydra_mulenet" / "artifacts"

# Expected schemas: table_name -> list of expected columns
EXPECTED_SCHEMAS: Dict[str, list] = {
    "accounts": [
        "account_id", "account_status", "product_code", "currency_code",
        "account_opening_date", "branch_code", "branch_pin", "avg_balance",
        "product_family", "nomination_flag", "cheque_allowed", "cheque_availed",
        "num_chequebooks", "last_mobile_update_date", "kyc_compliant",
        "last_kyc_date", "rural_branch", "monthly_avg_balance",
        "quarterly_avg_balance", "daily_avg_balance", "freeze_date",
        "unfreeze_date",
    ],
    "accounts_additional": [
        "account_id", "scheme_code",
    ],
    "customers": [
        "customer_id", "date_of_birth", "relationship_start_date",
    ],
    "demographics": [
        "customer_id", "name", "gender", "address_last_update_date",
        "address", "phone_number", "passbook_last_update_date",
        "joint_account_flag", "nri_flag",
    ],
    "product_details": [
        "customer_id", "loan_sum", "loan_count", "cc_sum", "cc_count",
        "od_sum", "od_count", "ka_sum", "ka_count", "sa_sum", "sa_count",
    ],
    "customer_account_linkage": [
        "customer_id", "account_id",
    ],
    "branch": [
        "branch_code", "branch_address", "branch_pin_code", "branch_city",
        "branch_state", "branch_employee_count", "branch_turnover",
        "branch_asset_size", "branch_type",
    ],
    "train_labels": [
        "account_id", "is_mule", "mule_flag_date", "alert_reason",
        "flagged_by_branch",
    ],
    "test_accounts": [
        "account_id",
    ],
    "transactions": [
        "transaction_id", "account_id", "transaction_timestamp",
        "mcc_code", "channel", "amount", "txn_type", "counterparty_id",
    ],
    "transactions_additional": [
        "transaction_id", "mnemonic_code", "latitude", "longitude",
        "ip_address", "balance_after_transaction", "part_transaction_type",
        "atm_deposit_channel_code", "transaction_sub_type",
    ],
}


class DataIngestion:
    """
    Manages DuckDB connections, raw-data views, schema validation,
    and data-quality auditing for the HYDRA-MuleNet pipeline.
    """

    def __init__(self, base_path: Optional[Path] = None):
        self.base_path = base_path or BASE_PATH
        self.raw_dir = self.base_path / "data" / "raw"
        self.artifacts_dir = self.base_path / "hydra_mulenet" / "artifacts"
        self.conn: Optional[duckdb.DuckDBPyConnection] = None

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------
    def connect_duckdb(self) -> duckdb.DuckDBPyConnection:
        """Create an in-memory DuckDB connection tuned for this workload."""
        conn = duckdb.connect(database=":memory:")
        conn.execute("SET threads = 4;")
        conn.execute("SET memory_limit = '8GB';")
        conn.execute("SET enable_progress_bar = false;")
        self.conn = conn
        logger.info("DuckDB connection established (4 threads, 8 GB memory).")
        return conn

    # ------------------------------------------------------------------
    # Raw views
    # ------------------------------------------------------------------
    def create_raw_views(self, conn: duckdb.DuckDBPyConnection) -> None:
        """
        Create DuckDB views that sit on top of every raw parquet source.
        For transactions and transactions_additional we use glob patterns
        to cover all batch/part files.
        """
        raw = str(self.raw_dir)

        # ---------- single-file tables ----------
        single_tables = {
            "accounts":                 "accounts.parquet",
            "accounts_additional":      "accounts-additional.parquet",
            "customers":                "customers.parquet",
            "demographics":             "demographics.parquet",
            "product_details":          "product_details.parquet",
            "customer_account_linkage": "customer_account_linkage.parquet",
            "branch":                   "branch.parquet",
            "train_labels":             "train_labels.parquet",
            "test_accounts":            "test_accounts.parquet",
        }
        for view_name, filename in single_tables.items():
            path = os.path.join(raw, filename)
            conn.execute(
                f"CREATE OR REPLACE VIEW {view_name} AS "
                f"SELECT * FROM read_parquet('{path}');"
            )
            logger.info("View created: %s -> %s", view_name, filename)

        # ---------- multi-file tables (glob) ----------
        txn_glob = os.path.join(raw, "transactions", "batch-*", "part_*.parquet")
        conn.execute(
            f"CREATE OR REPLACE VIEW transactions AS "
            f"SELECT * FROM read_parquet('{txn_glob}', union_by_name=true);"
        )
        logger.info("View created: transactions -> %s", txn_glob)

        txn_add_glob = os.path.join(
            raw, "transactions_additional", "batch-*", "part_*.parquet"
        )
        conn.execute(
            f"CREATE OR REPLACE VIEW transactions_additional AS "
            f"SELECT * FROM read_parquet('{txn_add_glob}', union_by_name=true);"
        )
        logger.info(
            "View created: transactions_additional -> %s", txn_add_glob
        )

        logger.info("All raw views created successfully.")

    # ------------------------------------------------------------------
    # Schema validation
    # ------------------------------------------------------------------
    def validate_schemas(
        self, conn: duckdb.DuckDBPyConnection
    ) -> Dict[str, Any]:
        """
        Validate that every expected column exists in each view,
        report row counts and per-column null rates.

        Returns a dict keyed by table name with sub-keys:
            - row_count (int)
            - missing_columns (list[str])
            - null_rates (dict[str, float])
        """
        results: Dict[str, Any] = {}

        for table, expected_cols in EXPECTED_SCHEMAS.items():
            info: Dict[str, Any] = {}

            # Row count
            row_count = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM {table};"
            ).fetchone()[0]
            info["row_count"] = row_count

            # Actual columns
            actual_cols_rows = conn.execute(
                f"DESCRIBE {table};"
            ).fetchall()
            actual_cols = [r[0] for r in actual_cols_rows]

            # Missing columns
            missing = [c for c in expected_cols if c not in actual_cols]
            info["missing_columns"] = missing
            if missing:
                logger.warning(
                    "Table '%s' missing expected columns: %s", table, missing
                )

            # Null rates for expected columns that exist
            null_rates: Dict[str, float] = {}
            if row_count > 0:
                cols_present = [c for c in expected_cols if c in actual_cols]
                if cols_present:
                    null_exprs = ", ".join(
                        f"SUM(CASE WHEN \"{c}\" IS NULL THEN 1 ELSE 0 END)::DOUBLE "
                        f"/ {row_count} AS \"{c}_null_rate\""
                        for c in cols_present
                    )
                    null_row = conn.execute(
                        f"SELECT {null_exprs} FROM {table};"
                    ).fetchone()
                    for idx, c in enumerate(cols_present):
                        null_rates[c] = round(null_row[idx], 6)
            info["null_rates"] = null_rates

            results[table] = info
            logger.info(
                "Validated '%s': %d rows, %d missing cols.",
                table, row_count, len(missing),
            )

        return results

    # ------------------------------------------------------------------
    # Audit
    # ------------------------------------------------------------------
    def audit_data(
        self, conn: duckdb.DuckDBPyConnection
    ) -> Dict[str, Any]:
        """
        Compute comprehensive audit statistics over the raw dataset.

        Checks performed:
            1. Total accounts
            2. Train / test split sizes
            3. Positive (is_mule=1) rate in training set
            4. Total transaction count and timestamp range
            5. Duplicate primary keys in core tables
            6. Overlap between train and test customer_ids
        """
        audit: Dict[str, Any] = {}

        # 1. Total accounts
        audit["total_accounts"] = conn.execute(
            "SELECT COUNT(*) FROM accounts;"
        ).fetchone()[0]

        # 2. Train / test split
        audit["train_count"] = conn.execute(
            "SELECT COUNT(*) FROM train_labels;"
        ).fetchone()[0]
        audit["test_count"] = conn.execute(
            "SELECT COUNT(*) FROM test_accounts;"
        ).fetchone()[0]

        # 3. Positive rate
        pos_count = conn.execute(
            "SELECT SUM(CAST(is_mule AS INT)) FROM train_labels;"
        ).fetchone()[0]
        audit["train_positive_count"] = int(pos_count) if pos_count else 0
        audit["train_positive_rate"] = round(
            audit["train_positive_count"] / max(audit["train_count"], 1), 6
        )

        # 4. Transaction count and timestamp range
        audit["transaction_count"] = conn.execute(
            "SELECT COUNT(*) FROM transactions;"
        ).fetchone()[0]

        ts_range = conn.execute(
            "SELECT MIN(transaction_timestamp), MAX(transaction_timestamp) "
            "FROM transactions;"
        ).fetchone()
        audit["txn_timestamp_min"] = str(ts_range[0])
        audit["txn_timestamp_max"] = str(ts_range[1])

        # 5. Duplicate primary keys
        dup_checks = {
            "accounts":       ("account_id",      "accounts"),
            "customers":      ("customer_id",     "customers"),
            "train_labels":   ("account_id",      "train_labels"),
            "test_accounts":  ("account_id",      "test_accounts"),
            "transactions":   ("transaction_id",  "transactions"),
        }
        dup_results: Dict[str, int] = {}
        for label, (pk, tbl) in dup_checks.items():
            total = conn.execute(f"SELECT COUNT(*) FROM {tbl};").fetchone()[0]
            distinct = conn.execute(
                f"SELECT COUNT(DISTINCT {pk}) FROM {tbl};"
            ).fetchone()[0]
            dup_results[label] = total - distinct
        audit["duplicate_keys"] = dup_results

        # 6. Overlap between train and test customer_ids
        overlap = conn.execute("""
            SELECT COUNT(DISTINCT cal_train.customer_id)
            FROM customer_account_linkage cal_train
            JOIN train_labels tl ON cal_train.account_id = tl.account_id
            JOIN (
                SELECT DISTINCT cal_test.customer_id
                FROM customer_account_linkage cal_test
                JOIN test_accounts ta ON cal_test.account_id = ta.account_id
            ) test_custs
            ON cal_train.customer_id = test_custs.customer_id;
        """).fetchone()[0]
        audit["train_test_customer_overlap"] = overlap

        # 7. Transactions additional count
        audit["transactions_additional_count"] = conn.execute(
            "SELECT COUNT(*) FROM transactions_additional;"
        ).fetchone()[0]

        # ---- Write audit report to artifacts ----
        report_dir = self.artifacts_dir / "reports"
        os.makedirs(report_dir, exist_ok=True)
        report_path = report_dir / "data_audit_report.txt"
        with open(report_path, "w") as f:
            f.write("HYDRA-MuleNet  Data Audit Report\n")
            f.write("=" * 60 + "\n\n")
            for k, v in audit.items():
                if isinstance(v, dict):
                    f.write(f"{k}:\n")
                    for sk, sv in v.items():
                        f.write(f"    {sk}: {sv}\n")
                else:
                    f.write(f"{k}: {v}\n")
        logger.info("Audit report written to %s", report_path)

        return audit

    # ------------------------------------------------------------------
    # Convenience: full pipeline
    # ------------------------------------------------------------------
    def run(self) -> Dict[str, Any]:
        """Execute the complete ingestion pipeline and return audit results."""
        conn = self.connect_duckdb()
        self.create_raw_views(conn)
        schema_report = self.validate_schemas(conn)
        audit_report = self.audit_data(conn)
        return {
            "schema_validation": schema_report,
            "audit": audit_report,
        }


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )
    ingestion = DataIngestion()
    results = ingestion.run()

    print("\n===  AUDIT SUMMARY  ===")
    for key, val in results["audit"].items():
        print(f"  {key}: {val}")
