#!/usr/bin/env python3
"""Quick submission regenerator with improved windows. No transaction scan needed."""
import pandas as pd, numpy as np
from pathlib import Path

ARTIFACTS = Path("/Users/tejeshwarcdr/Desktop/IIT_Delhi/IIT_Delhi/hydra_mulenet/artifacts")
BASE = Path("/Users/tejeshwarcdr/Desktop/IIT_Delhi/IIT_Delhi")

print("[1/5] Loading fusion predictions...", flush=True)
fusion_test = pd.read_parquet(ARTIFACTS / "preds" / "fusion_test.parquet")

print("[2/5] Loading account metadata...", flush=True)
accts = pd.read_parquet(BASE / "data" / "raw" / "accounts.parquet",
                       columns=["account_id", "account_opening_date", "freeze_date"])
accts["open_dt"] = pd.to_datetime(accts["account_opening_date"], errors="coerce")
accts["freeze_dt"] = pd.to_datetime(accts["freeze_date"], errors="coerce")

print("[3/5] Learning flag offset...", flush=True)
master = pd.read_parquet(ARTIFACTS / "features" / "master_account_table.parquet")
test_ids = master.loc[master["is_test"] == 1, "account_id"].values
labels = pd.read_parquet(BASE / "data" / "raw" / "train_labels.parquet")
mules = labels[labels["is_mule"] == 1].copy()
mules["flag_dt"] = pd.to_datetime(mules["mule_flag_date"], errors="coerce")
mules = mules.merge(accts[["account_id", "freeze_dt"]], on="account_id", how="left")
fm = mules[mules["freeze_dt"].notna()].copy()
fm["gap"] = (fm["flag_dt"] - fm["freeze_dt"]).dt.days
mg = int(fm[fm["gap"] > 0]["gap"].median())
print(f"  Median positive flag-freeze gap: {mg} days", flush=True)

print("[4/5] Building submission...", flush=True)
sub = pd.DataFrame({"account_id": test_ids})
sub = sub.merge(fusion_test, on="account_id", how="left")
sub["is_mule"] = sub["fusion_prob"].fillna(0.0)
sub = sub.merge(accts[["account_id", "open_dt", "freeze_dt"]], on="account_id", how="left")

ref_end = pd.Timestamp("2025-06-30T23:59:59")
starts = []
ends = []
for _, r in sub.iterrows():
    ws = r["open_dt"] if pd.notna(r["open_dt"]) else pd.Timestamp("2020-07-01")
    if pd.notna(r["freeze_dt"]):
        we = min(r["freeze_dt"] + pd.Timedelta(days=mg), ref_end)
    else:
        we = ref_end
    if ws >= we:
        ws = we - pd.Timedelta(days=30)
    starts.append(ws.strftime("%Y-%m-%dT%H:%M:%S"))
    ends.append(we.strftime("%Y-%m-%dT%H:%M:%S"))

sub["suspicious_start"] = starts
sub["suspicious_end"] = ends
sub = sub[["account_id", "is_mule", "suspicious_start", "suspicious_end"]]

print("[5/5] Saving...", flush=True)
out = ARTIFACTS / "submissions" / "submission.csv"
sub.to_csv(out, index=False)
print(f"Rows: {len(sub)}", flush=True)
print(f"Score: [{sub['is_mule'].min():.6f}, {sub['is_mule'].max():.6f}]", flush=True)
print(f">= 0.5: {(sub['is_mule'] >= 0.5).sum()}", flush=True)
print(f"Saved: {out}", flush=True)
print("DONE", flush=True)
