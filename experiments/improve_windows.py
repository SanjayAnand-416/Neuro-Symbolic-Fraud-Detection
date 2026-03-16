#!/usr/bin/env python3
"""
HYDRA-MuleNet: Improved Window Generator + Submission
=====================================================
Uses EXISTING fusion predictions (no retraining).
Fixes windows based on ground-truth analysis:

KEY FINDING: GT window = [opening_date, max(freeze_date, flag_date)]
- Train simulation: Pred=[open, freeze/end] vs GT=[open, max(freeze,flag)] = IoU 0.7297
  (matches test IoU of 0.730 almost exactly!)

FIX 1: Don't clamp opening_date to 2020-07-01 (16% of mules opened before this)
FIX 2: Extend window end past freeze_date for frozen accounts
        (70.8% of frozen mules have flag AFTER freeze, median gap +142 days)
FIX 3: Scan actual transaction dates for more accurate window boundaries
"""
import os
import time
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path("/Users/tejeshwarcdr/Desktop/IIT_Delhi/IIT_Delhi")
ARTIFACTS = BASE_DIR / "hydra_mulenet" / "artifacts"
TXN_DIR = BASE_DIR / "data" / "raw" / "transactions"
CACHE_PATH = ARTIFACTS / "cache" / "account_txn_dates.parquet"

def log(msg):
    print(f"[WINDOW-v2] {msg}", flush=True)


def scan_transaction_dates():
    """Incrementally scan all transaction files for per-account first/last dates."""
    if CACHE_PATH.exists():
        log(f"Loading cached transaction dates from {CACHE_PATH}")
        return pd.read_parquet(CACHE_PATH)

    log("Scanning transaction files for per-account first/last dates...")
    part_files = []
    for batch_dir in sorted(TXN_DIR.iterdir()):
        if batch_dir.is_dir() and batch_dir.name.startswith('batch-'):
            for pf in sorted(batch_dir.iterdir()):
                if pf.suffix == '.parquet':
                    part_files.append(pf)

    log(f"Found {len(part_files)} part files")
    account_stats = {}
    t0 = time.time()

    for i, pf in enumerate(part_files):
        try:
            df = pd.read_parquet(pf, columns=['account_id', 'transaction_timestamp'])
            df['transaction_timestamp'] = pd.to_datetime(df['transaction_timestamp'], errors='coerce')
            agg = df.groupby('account_id')['transaction_timestamp'].agg(['min', 'max', 'count'])

            for aid, row in agg.iterrows():
                if aid in account_stats:
                    ex = account_stats[aid]
                    if row['min'] < ex[0]:
                        ex[0] = row['min']
                    if row['max'] > ex[1]:
                        ex[1] = row['max']
                    ex[2] += row['count']
                else:
                    account_stats[aid] = [row['min'], row['max'], int(row['count'])]

            if (i + 1) % 50 == 0:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                remain = (len(part_files) - i - 1) / rate
                log(f"  {i+1}/{len(part_files)} files ({elapsed:.0f}s, ~{remain:.0f}s remaining, {len(account_stats)} accounts)")
        except Exception as e:
            log(f"  ERROR {pf.name}: {e}")

    elapsed = time.time() - t0
    log(f"Scan complete: {len(part_files)} files in {elapsed:.1f}s, {len(account_stats)} accounts")

    records = [{'account_id': aid, 'first_txn_date': s[0], 'last_txn_date': s[1], 'txn_count': s[2]}
               for aid, s in account_stats.items()]
    result = pd.DataFrame(records)
    result.to_parquet(CACHE_PATH, index=False)
    log(f"Cached to {CACHE_PATH}")
    return result


def learn_flag_offset():
    """Learn the flag_date - freeze_date offset from training data."""
    labels = pd.read_parquet(BASE_DIR / "data" / "raw" / "train_labels.parquet")
    accts = pd.read_parquet(BASE_DIR / "data" / "raw" / "accounts.parquet",
                           columns=['account_id', 'freeze_date'])

    mules = labels[labels['is_mule'] == 1].copy()
    mules['flag_dt'] = pd.to_datetime(mules['mule_flag_date'], errors='coerce')
    mules = mules.merge(accts, on='account_id', how='left')
    mules['freeze_dt'] = pd.to_datetime(mules['freeze_date'], errors='coerce')

    # For frozen mules, compute flag - freeze gap
    frozen = mules[mules['freeze_dt'].notna()].copy()
    frozen['gap'] = (frozen['flag_dt'] - frozen['freeze_dt']).dt.days

    log(f"Frozen mules: {len(frozen)}")
    log(f"  flag > freeze: {(frozen['gap'] > 0).sum()} ({(frozen['gap'] > 0).mean()*100:.1f}%)")
    log(f"  Gap stats: mean={frozen['gap'].mean():.0f}d, median={frozen['gap'].median():.0f}d")
    log(f"             P25={frozen['gap'].quantile(0.25):.0f}d, P75={frozen['gap'].quantile(0.75):.0f}d")

    # The positive gap (where flag > freeze)
    pos_gap = frozen[frozen['gap'] > 0]['gap']
    log(f"  Positive gap (flag>freeze): median={pos_gap.median():.0f}d, mean={pos_gap.mean():.0f}d")

    # For unfrozen mules, where does flag_date land?
    unfrozen = mules[mules['freeze_dt'].isna()].copy()
    log(f"Unfrozen mules: {len(unfrozen)}")
    log(f"  flag_date range: {unfrozen['flag_dt'].min()} to {unfrozen['flag_dt'].max()}")
    log(f"  flag_date median: {unfrozen['flag_dt'].median()}")

    # Return the statistics needed for window estimation
    # Key: max(freeze, flag) is the GT end
    # For test: we need to estimate flag_date
    # Best estimate: freeze + median_positive_gap for frozen, ref_end for unfrozen
    median_positive_gap = int(pos_gap.median()) if len(pos_gap) > 0 else 0
    return median_positive_gap


def generate_improved_submission():
    """Generate submission with improved windows."""
    log("=" * 60)
    log("Improved Window Generation")
    log("=" * 60)

    # Step 1: Learn flag offset from training
    median_gap = learn_flag_offset()
    log(f"Using median positive gap: {median_gap} days")

    # Step 2: Scan transaction dates (or load from cache)
    txn_dates = scan_transaction_dates()
    log(f"Transaction dates: {len(txn_dates)} accounts")
    log(f"  First txn range: [{txn_dates['first_txn_date'].min()}, {txn_dates['first_txn_date'].max()}]")
    log(f"  Last txn range: [{txn_dates['last_txn_date'].min()}, {txn_dates['last_txn_date'].max()}]")

    # Step 3: Load existing fusion predictions
    fusion_test = pd.read_parquet(ARTIFACTS / "preds" / "fusion_test.parquet")
    log(f"Fusion test: {len(fusion_test)} accounts")

    # Step 4: Load account metadata
    accts = pd.read_parquet(BASE_DIR / "data" / "raw" / "accounts.parquet",
                           columns=['account_id', 'account_opening_date', 'freeze_date'])
    accts['open_dt'] = pd.to_datetime(accts['account_opening_date'], errors='coerce')
    accts['freeze_dt'] = pd.to_datetime(accts['freeze_date'], errors='coerce')

    # Step 5: Get all test account IDs
    master = pd.read_parquet(ARTIFACTS / "features" / "master_account_table.parquet")
    test_ids = master.loc[master['is_test'] == 1, 'account_id'].values

    # Build submission
    sub = pd.DataFrame({'account_id': test_ids})
    sub = sub.merge(fusion_test, on='account_id', how='left')
    sub['is_mule'] = sub['fusion_prob'].fillna(0.0)
    sub = sub.merge(accts[['account_id', 'open_dt', 'freeze_dt']], on='account_id', how='left')
    sub = sub.merge(txn_dates[['account_id', 'first_txn_date', 'last_txn_date']], on='account_id', how='left')

    ref_end = pd.Timestamp('2025-06-30T23:59:59')

    # Step 6: Compute improved windows
    starts = []
    ends = []
    for _, row in sub.iterrows():
        open_d = row['open_dt']
        freeze_d = row['freeze_dt']
        first_txn = row['first_txn_date']
        last_txn = row['last_txn_date']

        # --- Window START ---
        # Use opening_date directly (NO clamping to 2020-07-01)
        # If first_txn is available and later than opening_date, use it
        # (accounts may have legitimate activity early, suspicious activity starts later)
        if pd.notna(first_txn):
            ws = first_txn
        elif pd.notna(open_d):
            ws = open_d
        else:
            ws = pd.Timestamp('2020-07-01')

        # --- Window END ---
        # GT = max(freeze_date, flag_date)
        # We don't have flag_date for test, so estimate:
        # - For frozen accounts: freeze + median_gap (flag often comes after freeze)
        #   But cap at ref_end to avoid going past data boundary
        # - For unfrozen accounts: use last_txn_date or ref_end
        if pd.notna(freeze_d):
            # Extend past freeze by learned gap, but cap at ref_end
            estimated_flag = freeze_d + pd.Timedelta(days=median_gap)
            we = min(max(freeze_d, estimated_flag), ref_end)
        elif pd.notna(last_txn):
            we = last_txn
        else:
            we = ref_end

        # Safety: ensure start < end
        if ws >= we:
            ws = we - pd.Timedelta(days=30)

        starts.append(ws.strftime('%Y-%m-%dT%H:%M:%S'))
        ends.append(we.strftime('%Y-%m-%dT%H:%M:%S'))

    sub['suspicious_start'] = starts
    sub['suspicious_end'] = ends
    sub = sub[['account_id', 'is_mule', 'suspicious_start', 'suspicious_end']]

    # Save
    out_path = ARTIFACTS / "submissions" / "submission.csv"
    sub.to_csv(out_path, index=False)

    n_windows = (sub['suspicious_start'] != '').sum()
    log(f"\nSubmission: {len(sub)} rows, {n_windows} with windows")
    log(f"Score range: [{sub['is_mule'].min():.6f}, {sub['is_mule'].max():.6f}]")
    log(f">= 0.5: {(sub['is_mule'] >= 0.5).sum()}")
    log(f"Saved: {out_path}")

    # Validate window stats
    sub['ws'] = pd.to_datetime(sub['suspicious_start'])
    sub['we'] = pd.to_datetime(sub['suspicious_end'])
    sub['span_days'] = (sub['we'] - sub['ws']).dt.days
    log(f"\nWindow span stats:")
    log(f"  Mean: {sub['span_days'].mean():.0f} days")
    log(f"  Median: {sub['span_days'].median():.0f} days")
    log(f"  Min: {sub['span_days'].min():.0f}")
    log(f"  Max: {sub['span_days'].max():.0f}")
    log(f"  Start range: [{sub['ws'].min()}, {sub['ws'].max()}]")
    log(f"  End range: [{sub['we'].min()}, {sub['we'].max()}]")

    # Self-validation on training data
    log("\n=== Self-validation on training mules ===")
    labels = pd.read_parquet(BASE_DIR / "data" / "raw" / "train_labels.parquet")
    train_mules = labels[labels['is_mule'] == 1].copy()
    train_mules['flag_dt'] = pd.to_datetime(train_mules['mule_flag_date'], errors='coerce')
    train_mules = train_mules.merge(accts[['account_id', 'open_dt', 'freeze_dt']], on='account_id', how='left')
    train_mules = train_mules.merge(txn_dates[['account_id', 'first_txn_date', 'last_txn_date']], on='account_id', how='left')

    valid = train_mules[train_mules['flag_dt'].notna()].copy()

    # Simulate our prediction strategy on train mules
    pred_starts = []
    pred_ends = []
    for _, row in valid.iterrows():
        if pd.notna(row['first_txn_date']):
            ws = row['first_txn_date']
        elif pd.notna(row['open_dt']):
            ws = row['open_dt']
        else:
            ws = pd.Timestamp('2020-07-01')

        if pd.notna(row['freeze_dt']):
            estimated_flag = row['freeze_dt'] + pd.Timedelta(days=median_gap)
            we = min(max(row['freeze_dt'], estimated_flag), ref_end)
        elif pd.notna(row['last_txn_date']):
            we = row['last_txn_date']
        else:
            we = ref_end

        if ws >= we:
            ws = we - pd.Timedelta(days=30)

        pred_starts.append(ws)
        pred_ends.append(we)

    pred_start_arr = np.array(pred_starts, dtype='datetime64[ns]')
    pred_end_arr = np.array(pred_ends, dtype='datetime64[ns]')

    # GT = [opening_date, max(freeze_date, flag_date)]
    gt_start = valid['open_dt'].values
    gt_end = np.where(
        valid['freeze_dt'].notna().values,
        np.maximum(valid['freeze_dt'].values, valid['flag_dt'].values),
        valid['flag_dt'].values
    )

    # Compute IoU
    inter_s = np.maximum(pred_start_arr, gt_start)
    inter_e = np.minimum(pred_end_arr, gt_end)
    intersection = np.maximum(0, (inter_e - inter_s) / np.timedelta64(1, 'D') + 1)
    union_s = np.minimum(pred_start_arr, gt_start)
    union_e = np.maximum(pred_end_arr, gt_end)
    union = np.maximum(1, (union_e - union_s) / np.timedelta64(1, 'D') + 1)
    ious = intersection / union

    log(f"Train mule IoU (vs GT=[open, max(freeze,flag)]): mean={np.mean(ious):.4f}, median={np.median(ious):.4f}")

    # Also check vs GT=[open, freeze/end] for comparison
    gt_end_2 = np.where(
        valid['freeze_dt'].notna().values,
        valid['freeze_dt'].values,
        np.datetime64(ref_end)
    )
    inter_s2 = np.maximum(pred_start_arr, gt_start)
    inter_e2 = np.minimum(pred_end_arr, gt_end_2)
    intersection2 = np.maximum(0, (inter_e2 - inter_s2) / np.timedelta64(1, 'D') + 1)
    union_s2 = np.minimum(pred_start_arr, gt_start)
    union_e2 = np.maximum(pred_end_arr, gt_end_2)
    union2 = np.maximum(1, (union_e2 - union_s2) / np.timedelta64(1, 'D') + 1)
    ious2 = intersection2 / union2
    log(f"Train mule IoU (vs GT=[open, freeze/end]):       mean={np.mean(ious2):.4f}, median={np.median(ious2):.4f}")

    log("\n" + "=" * 60)
    log("DONE")
    log("=" * 60)


if __name__ == "__main__":
    generate_improved_submission()
