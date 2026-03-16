#!/usr/bin/env python3
"""
Feature Generation Script for HYDRA-MuleNet v2 Pipeline
========================================================
Generates all cached feature parquets needed by run_pipeline.py:
  1. Static features (~150 cols) — includes behavior scores internally
  2. Graph features (~42 cols)
  3. Balance features from transactions_additional (~10 cols)
  4. Customer KYC flags (~11 cols)

Run: python hydra_mulenet/generate_features.py
Expected time: ~20-40 minutes total (DuckDB + NetworkX)
"""

import logging
import os
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
log = logging.getLogger("feature_gen")

BASE_PATH = Path("/Users/tejeshwarcdr/Desktop/IIT_Delhi/IIT_Delhi")
RAW_DIR = BASE_PATH / "data" / "raw"
FEATURES_DIR = BASE_PATH / "hydra_mulenet" / "artifacts" / "features"
os.makedirs(FEATURES_DIR, exist_ok=True)

# Add project to path
sys.path.insert(0, str(BASE_PATH))


def create_duckdb_connection():
    """Create DuckDB connection with all raw views."""
    from hydra_mulenet.data.ingestion import DataIngestion
    ing = DataIngestion(base_path=BASE_PATH)
    conn = ing.connect_duckdb()
    ing.create_raw_views(conn)
    log.info("DuckDB connection established with all views")
    return conn


def get_all_account_ids(conn):
    """Get all 160K account IDs."""
    df = conn.execute("SELECT account_id FROM accounts").fetchdf()
    return df["account_id"].tolist()


# =====================================================================
# Step 1: Static features (includes behavior scores)
# =====================================================================
def generate_static_features(conn):
    """Generate static_dataset.parquet (~150 features) and behavior_scores.parquet."""
    out_path = FEATURES_DIR / "static_dataset.parquet"
    if out_path.exists():
        log.info(f"SKIP: {out_path} already exists")
        return

    log.info("=" * 60)
    log.info("Generating STATIC FEATURES (~150 cols via DuckDB)")
    log.info("This includes behavior scores internally")
    log.info("=" * 60)

    t0 = time.time()
    from hydra_mulenet.features.static_features import StaticFeatureBuilder
    builder = StaticFeatureBuilder(base_path=BASE_PATH, conn=conn)
    result = builder.build()
    elapsed = time.time() - t0

    log.info(f"Static features done: {result.shape} in {elapsed:.1f}s")
    log.info(f"Saved to {out_path}")


# =====================================================================
# Step 2: Graph features
# =====================================================================
def generate_graph_features(conn):
    """Generate graph_dataset.parquet (~42 features via DuckDB + NetworkX)."""
    out_path = FEATURES_DIR / "graph_dataset.parquet"
    if out_path.exists():
        log.info(f"SKIP: {out_path} already exists")
        return

    log.info("=" * 60)
    log.info("Generating GRAPH FEATURES (~42 cols via DuckDB + NetworkX)")
    log.info("=" * 60)

    t0 = time.time()
    account_ids = get_all_account_ids(conn)

    from hydra_mulenet.features.graph_features import GraphFeatureBuilder
    builder = GraphFeatureBuilder(
        base_path=str(BASE_PATH),
        config={"graph_betweenness_k": 200},  # Reduce for speed
    )
    result = builder.build(conn, account_ids)
    elapsed = time.time() - t0

    log.info(f"Graph features done: {result.shape} in {elapsed:.1f}s")


# =====================================================================
# Step 3: Balance features from transactions_additional
# =====================================================================
def generate_balance_features(conn):
    """Generate balance_features.parquet (~10 features from transactions_additional)."""
    out_path = FEATURES_DIR / "balance_features.parquet"
    if out_path.exists():
        log.info(f"SKIP: {out_path} already exists")
        return

    log.info("=" * 60)
    log.info("Generating BALANCE FEATURES from transactions_additional")
    log.info("=" * 60)

    t0 = time.time()
    sql = """
    WITH bal AS (
        SELECT
            t.account_id,
            ta.balance_after_transaction,
            ta.mnemonic_code,
            ta.transaction_sub_type
        FROM transactions t
        JOIN transactions_additional ta ON t.transaction_id = ta.transaction_id
    ),
    bal_agg AS (
        SELECT
            account_id,
            AVG(balance_after_transaction)       AS avg_balance_after_txn,
            STDDEV_POP(balance_after_transaction) AS std_balance_after_txn,
            MIN(balance_after_transaction)        AS min_balance_after_txn,
            MAX(balance_after_transaction)        AS max_balance_after_txn,
            MAX(balance_after_transaction) - MIN(balance_after_transaction)
                                                  AS balance_range,
            COUNT(DISTINCT mnemonic_code)         AS mnemonic_diversity,
            COUNT(DISTINCT transaction_sub_type)  AS sub_type_diversity,
            COUNT(CASE WHEN balance_after_transaction < 1000 THEN 1 END)
                                                  AS near_zero_balance_count,
            COUNT(*)                              AS total_txn_with_balance
        FROM bal
        WHERE balance_after_transaction IS NOT NULL
        GROUP BY account_id
    )
    SELECT
        account_id,
        avg_balance_after_txn,
        std_balance_after_txn,
        min_balance_after_txn,
        max_balance_after_txn,
        balance_range,
        mnemonic_diversity,
        sub_type_diversity,
        near_zero_balance_count,
        std_balance_after_txn / GREATEST(NULLIF(max_balance_after_txn, 0), 1)
            AS balance_cv,
        balance_range / GREATEST(NULLIF(max_balance_after_txn, 0), 1)
            AS drawdown_ratio,
        near_zero_balance_count * 1.0 / GREATEST(total_txn_with_balance, 1)
            AS near_zero_pct
    FROM bal_agg
    """

    try:
        result = conn.execute(sql).fetchdf()
        result.to_parquet(out_path, index=False)
        elapsed = time.time() - t0
        log.info(f"Balance features done: {result.shape} in {elapsed:.1f}s")
        log.info(f"Saved to {out_path}")
    except Exception as e:
        log.error(f"Balance features failed: {e}")
        log.info("Continuing without balance features...")


# =====================================================================
# Step 4: Customer KYC flags
# =====================================================================
def generate_kyc_flags():
    """Generate kyc_flags.parquet (~11 features from customers.parquet)."""
    out_path = FEATURES_DIR / "kyc_flags.parquet"
    if out_path.exists():
        log.info(f"SKIP: {out_path} already exists")
        return

    log.info("=" * 60)
    log.info("Generating CUSTOMER KYC FLAGS")
    log.info("=" * 60)

    t0 = time.time()
    customers = pd.read_parquet(RAW_DIR / "customers.parquet")
    linkage = pd.read_parquet(RAW_DIR / "customer_account_linkage.parquet")

    flag_cols = [
        "pan_available", "aadhaar_available", "passport_available",
        "mobile_banking_flag", "internet_banking_flag", "atm_card_flag",
        "demat_flag", "credit_card_flag", "fastag_flag",
    ]

    cust = customers[["customer_id"] + flag_cols].copy()
    for col in flag_cols:
        cust[col] = (cust[col].astype(str).str.upper() == "Y").astype(int)

    cust = cust.merge(linkage[["customer_id", "account_id"]], on="customer_id", how="inner")
    cust.drop(columns=["customer_id"], inplace=True)

    # Composite scores
    digital_flags = ["mobile_banking_flag", "internet_banking_flag",
                     "atm_card_flag", "credit_card_flag", "fastag_flag"]
    kyc_doc_flags = ["pan_available", "aadhaar_available", "passport_available"]

    cust["digital_banking_score"] = cust[digital_flags].sum(axis=1)
    cust["kyc_doc_score"] = cust[kyc_doc_flags].sum(axis=1)

    cust.to_parquet(out_path, index=False)
    elapsed = time.time() - t0
    log.info(f"KYC flags done: {cust.shape} in {elapsed:.1f}s")
    log.info(f"Saved to {out_path}")


# =====================================================================
# Main
# =====================================================================
def main():
    t_total = time.time()

    # Step 4 first (no DuckDB needed, instant)
    generate_kyc_flags()

    # Create shared DuckDB connection
    conn = create_duckdb_connection()

    # Steps 1-3 (DuckDB-dependent)
    generate_static_features(conn)
    generate_graph_features(conn)
    generate_balance_features(conn)

    elapsed = time.time() - t_total
    log.info("=" * 60)
    log.info(f"ALL FEATURES GENERATED in {elapsed / 60:.1f} minutes")
    log.info("=" * 60)

    # Summary
    for f in sorted(FEATURES_DIR.glob("*.parquet")):
        try:
            df = pd.read_parquet(f)
            log.info(f"  {f.name}: {df.shape[0]} rows x {df.shape[1]} cols")
        except Exception:
            pass


if __name__ == "__main__":
    main()
