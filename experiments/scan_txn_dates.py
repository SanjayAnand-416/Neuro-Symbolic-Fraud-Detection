#!/usr/bin/env python3
"""
Incremental transaction scanner: extract per-account first/last transaction dates.
Processes one parquet part file at a time to avoid disk I/O timeouts.
"""
import os
import time
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path("/Users/tejeshwarcdr/Desktop/IIT_Delhi/IIT_Delhi")
TXN_DIR = BASE_DIR / "data" / "raw" / "transactions"
CACHE_PATH = BASE_DIR / "hydra_mulenet" / "artifacts" / "cache" / "account_txn_dates.parquet"

def log(msg):
    print(f"[TXN-SCAN] {msg}", flush=True)

def scan_all_transactions():
    """Process all transaction files one-by-one, extracting per-account min/max timestamps."""
    log("Starting incremental transaction scan...")

    # Collect all part files
    part_files = []
    for batch_dir in sorted(TXN_DIR.iterdir()):
        if batch_dir.is_dir() and batch_dir.name.startswith('batch-'):
            for pf in sorted(batch_dir.iterdir()):
                if pf.suffix == '.parquet':
                    part_files.append(pf)

    log(f"Found {len(part_files)} part files across {len(list(TXN_DIR.iterdir()))} batches")

    # Accumulate per-account min/max timestamps
    # Use dict for speed: account_id -> [min_ts, max_ts, count]
    account_stats = {}

    t0 = time.time()
    for i, pf in enumerate(part_files):
        try:
            df = pd.read_parquet(pf, columns=['account_id', 'transaction_timestamp'])
            df['transaction_timestamp'] = pd.to_datetime(df['transaction_timestamp'], errors='coerce')

            # Group by account and get min/max
            agg = df.groupby('account_id')['transaction_timestamp'].agg(['min', 'max', 'count'])

            for aid, row in agg.iterrows():
                if aid in account_stats:
                    existing = account_stats[aid]
                    if row['min'] < existing[0]:
                        existing[0] = row['min']
                    if row['max'] > existing[1]:
                        existing[1] = row['max']
                    existing[2] += row['count']
                else:
                    account_stats[aid] = [row['min'], row['max'], int(row['count'])]

            if (i + 1) % 50 == 0:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                remaining = (len(part_files) - i - 1) / rate
                log(f"  Processed {i+1}/{len(part_files)} files ({elapsed:.0f}s elapsed, ~{remaining:.0f}s remaining, {len(account_stats)} accounts)")

        except Exception as e:
            log(f"  ERROR on {pf.name}: {e}")
            continue

    elapsed = time.time() - t0
    log(f"Scan complete: {len(part_files)} files in {elapsed:.1f}s, {len(account_stats)} unique accounts")

    # Convert to DataFrame
    records = []
    for aid, (min_ts, max_ts, count) in account_stats.items():
        records.append({
            'account_id': aid,
            'first_txn_date': min_ts,
            'last_txn_date': max_ts,
            'txn_count': count,
        })

    result = pd.DataFrame(records)
    result.to_parquet(CACHE_PATH, index=False)
    log(f"Saved to {CACHE_PATH}")

    # Statistics
    log(f"First txn date range: [{result['first_txn_date'].min()}, {result['first_txn_date'].max()}]")
    log(f"Last txn date range: [{result['last_txn_date'].min()}, {result['last_txn_date'].max()}]")
    log(f"Txn count range: [{result['txn_count'].min()}, {result['txn_count'].max()}]")
    log(f"Median first txn: {result['first_txn_date'].median()}")
    log(f"Median last txn: {result['last_txn_date'].median()}")

    return result

if __name__ == "__main__":
    scan_all_transactions()
