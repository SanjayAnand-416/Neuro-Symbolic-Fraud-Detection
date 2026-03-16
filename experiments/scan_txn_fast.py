#!/usr/bin/env python3
"""Scan transactions incrementally, save per-account first/last dates."""
import pandas as pd
import numpy as np
import time
from pathlib import Path

TXN_DIR = Path("/Users/tejeshwarcdr/Desktop/IIT_Delhi/IIT_Delhi/data/raw/transactions")
CACHE = Path("/Users/tejeshwarcdr/Desktop/IIT_Delhi/IIT_Delhi/hydra_mulenet/artifacts/cache/account_txn_dates.parquet")

part_files = sorted([pf for bd in sorted(TXN_DIR.iterdir())
                     if bd.is_dir() and bd.name.startswith('batch-')
                     for pf in sorted(bd.iterdir()) if pf.suffix == '.parquet'])
print(f'Found {len(part_files)} files', flush=True)

account_stats = {}
t0 = time.time()
failed = 0

for i, pf in enumerate(part_files):
    try:
        df = pd.read_parquet(pf, columns=['account_id', 'transaction_timestamp'])
        df['ts'] = pd.to_datetime(df['transaction_timestamp'], errors='coerce')
        agg = df.groupby('account_id')['ts'].agg(['min', 'max', 'count'])
        for aid, row in agg.iterrows():
            if aid in account_stats:
                ex = account_stats[aid]
                if row['min'] < ex[0]: ex[0] = row['min']
                if row['max'] > ex[1]: ex[1] = row['max']
                ex[2] += row['count']
            else:
                account_stats[aid] = [row['min'], row['max'], int(row['count'])]
    except Exception as e:
        failed += 1
        if failed <= 3:
            print(f'  ERROR {pf.name}: {e}', flush=True)

    if (i + 1) % 100 == 0:
        elapsed = time.time() - t0
        print(f'  {i+1}/{len(part_files)} ({elapsed:.0f}s, {len(account_stats)} accts, {failed} err)', flush=True)

elapsed = time.time() - t0
print(f'Done: {len(part_files)} files in {elapsed:.0f}s, {len(account_stats)} accts, {failed} errors', flush=True)

records = [{'account_id': aid, 'first_txn_date': s[0], 'last_txn_date': s[1], 'txn_count': s[2]}
           for aid, s in account_stats.items()]
result = pd.DataFrame(records)
result.to_parquet(str(CACHE), index=False)
print(f'Saved to {CACHE}', flush=True)
print(f'First txn: [{result["first_txn_date"].min()}, {result["first_txn_date"].max()}]', flush=True)
print(f'Last txn: [{result["last_txn_date"].min()}, {result["last_txn_date"].max()}]', flush=True)
