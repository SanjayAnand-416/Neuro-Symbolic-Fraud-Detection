#!/usr/bin/env python3
"""Fix submission windows: unclamped start + freeze/ref_end end."""
import pandas as pd
import numpy as np

BASE = 'hydra_mulenet/artifacts'

fusion_test = pd.read_parquet(f'{BASE}/preds/fusion_test.parquet')
master = pd.read_parquet(f'{BASE}/features/master_account_table.parquet')
accts = pd.read_parquet('data/raw/accounts.parquet',
                       columns=['account_id', 'account_opening_date', 'freeze_date'])
accts['open_dt'] = pd.to_datetime(accts['account_opening_date'], errors='coerce')
accts['freeze_dt'] = pd.to_datetime(accts['freeze_date'], errors='coerce')

test_ids = master.loc[master['is_test'] == 1, 'account_id'].values

sub = pd.DataFrame({'account_id': test_ids})
sub = sub.merge(fusion_test, on='account_id', how='left')
sub['is_mule'] = sub['fusion_prob'].fillna(0.0)
sub = sub.merge(accts[['account_id', 'open_dt', 'freeze_dt']], on='account_id', how='left')

ref_end = pd.Timestamp('2025-06-30T23:59:59')

starts, ends = [], []
for _, row in sub.iterrows():
    # START: opening_date, NO clamping to 2020-07-01
    if pd.notna(row['open_dt']):
        ws = row['open_dt']
    else:
        ws = pd.Timestamp('2020-07-01')

    # END: freeze_date for frozen, ref_end for unfrozen (original strategy that gave 0.730)
    if pd.notna(row['freeze_dt']):
        we = row['freeze_dt']
    else:
        we = ref_end

    if ws >= we:
        ws = we - pd.Timedelta(days=30)

    starts.append(ws.strftime('%Y-%m-%dT%H:%M:%S'))
    ends.append(we.strftime('%Y-%m-%dT%H:%M:%S'))

sub['suspicious_start'] = starts
sub['suspicious_end'] = ends
sub = sub[['account_id', 'is_mule', 'suspicious_start', 'suspicious_end']]

out_path = f'{BASE}/submissions/submission.csv'
sub.to_csv(out_path, index=False)

print(f'Submission: {len(sub)} rows')
print(f'Score range: [{sub["is_mule"].min():.6f}, {sub["is_mule"].max():.6f}]')
print(f'>= 0.5: {(sub["is_mule"] >= 0.5).sum()}')
print(f'Windows: {(sub["suspicious_start"] != "").sum()}')
print(f'Saved: {out_path}')
