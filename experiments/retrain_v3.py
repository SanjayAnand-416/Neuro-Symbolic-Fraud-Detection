#!/usr/bin/env python3
"""
HYDRA-MuleNet v3 Retraining Script (RH7-Fixed)
================================================
KEY FIXES:
1. REMOVE ALL freeze-related features (was_frozen, is_frozen, ever_frozen,
   freeze_duration, account_status_enc, frozen_x_*) — these cause RH7=0.2857
2. REMOVE all identified RH features from ablation study
3. NO gamma transform (evaluator sweeps 100 thresholds for best F1)
4. Confident learning for label cleaning with conservative thresholds
5. Single well-tuned LightGBM (simpler model had OOF F1=0.778 vs ensemble=0.736)
6. All 64K test accounts get windows (opening_date → freeze_date/ref_end)
"""

import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, f1_score
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = Path("/Users/tejeshwarcdr/Desktop/IIT_Delhi/IIT_Delhi")
ARTIFACTS = BASE_DIR / "hydra_mulenet" / "artifacts"

# =====================================================================
# RED HERRING FEATURES TO COMPLETELY EXCLUDE
# =====================================================================
RH_EXCLUDE = {
    # --- RH7 (catastrophic): All freeze-related features ---
    'was_frozen', 'is_frozen', 'ever_frozen', 'freeze_duration',
    'frozen_x_passthrough', 'frozen_x_structuring', 'frozen_x_spike',
    'account_status_enc',  # encodes 'active' vs 'frozen'

    # --- Other RH features (from ablation: removing improves AUC/F1) ---
    'days_since_kyc',
    'branch_turnover',
    'branch_asset_size',
    'avg_monthly_cp',
    'weekend_txn_pct',
    'customer_pin',
}

# Non-feature metadata columns
META_EXCLUDE = {
    'account_id', 'customer_id', 'is_mule', 'is_mule_label', 'is_train', 'is_test',
    'fold', 'mule_flag_date', 'alert_reason', 'flagged_by_branch',
    'account_opening_date', 'freeze_date', 'unfreeze_date',
    'last_mobile_update_date', 'last_kyc_date', 'date_of_birth',
    'relationship_start_date', 'branch_city', 'branch_state',
    'account_status', 'product_family', 'nomination_flag', 'kyc_compliant',
    'rural_branch', 'scheme_code', 'gender', 'joint_account_flag',
    'nri_flag', 'branch_type', 'cl_prob',
}


def log(msg):
    print(f"[HYDRA-v3] {msg}", flush=True)


def best_f1_sweep(y_true, y_score, n_thresholds=100):
    """Replicate evaluator's F1 sweep: 100 thresholds from 0.00 to 1.00."""
    best_f1, best_thr = 0, 0
    for thr in np.linspace(0, 1, n_thresholds + 1):
        preds = (y_score >= thr).astype(int)
        if preds.sum() == 0:
            continue
        f = f1_score(y_true, preds, zero_division=0)
        if f > best_f1:
            best_f1, best_thr = f, thr
    return best_f1, best_thr


def load_data():
    """Load all cached features and labels."""
    log("Loading cached features...")
    master = pd.read_parquet(ARTIFACTS / "features" / "master_account_table.parquet")
    txn = pd.read_parquet(ARTIFACTS / "features" / "txn_agg_features.parquet")
    temp = pd.read_parquet(ARTIFACTS / "features" / "temporal_agg_features.parquet")
    labels = pd.read_parquet(BASE_DIR / "data" / "raw" / "train_labels.parquet")
    folds = pd.read_parquet(ARTIFACTS / "cache" / "fold_assignments.parquet")

    df = master.merge(txn, on='account_id', how='left')
    df = df.merge(temp, on='account_id', how='left')
    df = df.merge(labels[['account_id', 'is_mule', 'alert_reason', 'flagged_by_branch']],
                  on='account_id', how='left', suffixes=('', '_label'))
    df = df.merge(folds[['account_id', 'fold']], on='account_id', how='left')

    if 'is_mule_label' in df.columns:
        df['is_mule'] = df['is_mule_label'].fillna(df['is_mule'])

    log(f"Total: {len(df)}, Train: {df['is_train'].sum()}, Test: {df['is_test'].sum()}")
    log(f"Mules in train: {df.loc[df['is_train']==1, 'is_mule'].sum()}")
    return df


def engineer_features(df):
    """Add RH-safe interaction features. NO freeze features at all."""
    log("Engineering RH-safe features...")

    # ---- Interaction features ----
    df['txn_per_age'] = df['total_txn_count'] / np.maximum(df['account_age_days'], 1)
    df['amt_per_age'] = df['total_amount'] / np.maximum(df['account_age_days'], 1)
    df['cp_per_txn'] = df['n_counterparties'] / np.maximum(df['total_txn_count'], 1)
    df['amt_per_txn'] = df['total_amount'] / np.maximum(df['total_txn_count'], 1)
    df['credit_per_debit'] = df['credit_amount'] / np.maximum(df['debit_amount'], 1)

    # ---- Balance ----
    df['balance_to_amount'] = df['avg_balance'] / np.maximum(df['total_amount'], 1)
    df['monthly_balance_ratio'] = df['monthly_avg_balance'] / np.maximum(df['quarterly_avg_balance'], 1)
    df['balance_consistency'] = df['daily_avg_balance'] / np.maximum(df['monthly_avg_balance'], 1)

    # ---- Spikes ----
    df['txn_spike_ratio'] = df['txn_spike'] / np.maximum(df['avg_monthly_txn'], 1)
    df['amt_spike_ratio'] = df['amt_spike'] / np.maximum(df['avg_monthly_amount'], 1)

    # ---- Structuring ----
    df['structuring_intensity'] = df['near_50k_pct'] * df['round_amount_pct']

    # ---- Pass-through ----
    df['pass_through_x_txn'] = df['pass_through_ratio'] * df['total_txn_count']
    df['pass_through_x_cp'] = df['pass_through_ratio'] * df['n_counterparties']

    # ---- Temporal regularity ----
    df['monthly_txn_cv'] = df['std_monthly_txn'] / np.maximum(df['avg_monthly_txn'], 1)
    df['monthly_amt_cv'] = df['std_monthly_amount'] / np.maximum(df['avg_monthly_amount'], 1)

    # ---- Active density ----
    df['active_density'] = df['active_days'] / np.maximum(df['active_span_days'], 1)

    # ---- Product diversity ----
    df['product_diversity'] = df['product_count'] * df['total_product_value']

    # ---- Encode categoricals (NO account_status — it encodes freeze) ----
    for col in ['product_family', 'nomination_flag', 'kyc_compliant',
                'rural_branch', 'scheme_code', 'gender', 'joint_account_flag',
                'nri_flag', 'branch_type']:
        if col in df.columns:
            df[col + '_enc'] = df[col].astype('category').cat.codes

    return df


def get_feature_cols(df):
    """Get numeric feature columns, excluding ALL RH and meta columns."""
    exclude = META_EXCLUDE | RH_EXCLUDE
    cols = [c for c in df.columns if c not in exclude
            and df[c].dtype in ['int64', 'float64', 'int32', 'float32', 'int16']]
    return cols


def confident_learning_clean(df, n_folds=5):
    """Identify noisy labels using OOF disagreement (conservative)."""
    log("Running confident learning for label cleaning...")

    train_df = df[df['is_train'] == 1].copy()
    feature_cols = get_feature_cols(train_df)
    X = train_df[feature_cols].values
    y = train_df['is_mule'].values
    folds = train_df['fold'].values

    oof_preds = np.zeros(len(train_df))
    params = {
        "objective": "binary", "metric": "auc", "boosting_type": "gbdt",
        "n_estimators": 800, "learning_rate": 0.03, "num_leaves": 63,
        "max_depth": 7, "min_child_samples": 50, "subsample": 0.8,
        "colsample_bytree": 0.8, "reg_alpha": 1.0, "reg_lambda": 5.0,
        "scale_pos_weight": 35.0, "verbose": -1,
    }

    for fold_i in range(n_folds):
        trn_idx = folds != fold_i
        val_idx = folds == fold_i
        model = lgb.LGBMClassifier(**params)
        model.fit(X[trn_idx], y[trn_idx],
                  eval_set=[(X[val_idx], y[val_idx])],
                  callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
        oof_preds[val_idx] = model.predict_proba(X[val_idx])[:, 1]

    oof_auc = roc_auc_score(y, oof_preds)
    oof_f1, oof_thr = best_f1_sweep(y, oof_preds)
    log(f"CL OOF: AUC={oof_auc:.6f}, Best F1={oof_f1:.4f} @ {oof_thr:.2f}")

    train_df['cl_prob'] = oof_preds

    # Conservative thresholds
    false_mules = train_df[(train_df['is_mule'] == 1) & (train_df['cl_prob'] < 0.10)]
    false_legit = train_df[(train_df['is_mule'] == 0) & (train_df['cl_prob'] > 0.92)]

    log(f"False mules (label=1, pred<0.10): {len(false_mules)}")
    log(f"False legit (label=0, pred>0.92): {len(false_legit)}")

    if len(false_mules) > 0:
        log("  False mules alert_reason:")
        for reason, count in false_mules['alert_reason'].value_counts().head(10).items():
            log(f"    {reason}: {count}")

    noisy_ids = set(false_mules['account_id'].tolist()) | set(false_legit['account_id'].tolist())
    log(f"Total noisy: {len(noisy_ids)}")
    return noisy_ids


def train_model(df, noisy_ids, n_folds=5):
    """Train multiple diverse LightGBMs (all RH-clean) and self-blend."""
    log("Training multi-config LightGBM (all freeze-free, label-cleaned)...")

    train_df = df[df['is_train'] == 1].copy()
    test_df = df[df['is_test'] == 1].copy()
    feature_cols = get_feature_cols(train_df)

    all_numeric = [c for c in df.columns if df[c].dtype in ['int64','float64','int32','float32','int16']]
    excluded_rh = [c for c in all_numeric if c in RH_EXCLUDE]
    log(f"Features used: {len(feature_cols)}")
    log(f"RH features EXCLUDED: {excluded_rh}")

    X_train = train_df[feature_cols].values
    y_train = train_df['is_mule'].values
    folds_arr = train_df['fold'].values
    X_test = test_df[feature_cols].values

    weights = np.ones(len(train_df))
    noisy_mask = train_df['account_id'].isin(noisy_ids).values
    weights[noisy_mask] = 0.1
    log(f"Downweighted {noisy_mask.sum()} noisy samples")

    # 3 diverse model configurations
    configs = [
        # Config 0: High capacity
        {"n_estimators": 1200, "learning_rate": 0.02, "num_leaves": 63,
         "max_depth": 7, "min_child_samples": 50, "subsample": 0.8,
         "colsample_bytree": 0.75, "reg_alpha": 1.0, "reg_lambda": 5.0,
         "scale_pos_weight": 35.0},
        # Config 1: Regularized
        {"n_estimators": 900, "learning_rate": 0.025, "num_leaves": 31,
         "max_depth": 6, "min_child_samples": 80, "subsample": 0.7,
         "colsample_bytree": 0.65, "reg_alpha": 5.0, "reg_lambda": 15.0,
         "scale_pos_weight": 35.0},
        # Config 2: Deep, feature-diverse
        {"n_estimators": 1000, "learning_rate": 0.02, "num_leaves": 127,
         "max_depth": 8, "min_child_samples": 60, "subsample": 0.75,
         "colsample_bytree": 0.5, "reg_alpha": 2.0, "reg_lambda": 8.0,
         "scale_pos_weight": 35.0},
    ]

    base_params = {"objective": "binary", "metric": "auc", "boosting_type": "gbdt",
                   "verbose": -1, "random_state": 42, "n_jobs": -1}

    all_oof = []
    all_test = []

    for ci, cfg in enumerate(configs):
        params = {**base_params, **cfg}
        oof_preds = np.zeros(len(train_df))
        test_preds = np.zeros(len(test_df))

        for fold_i in range(n_folds):
            trn_idx = folds_arr != fold_i
            val_idx = folds_arr == fold_i

            model = lgb.LGBMClassifier(**params)
            model.fit(X_train[trn_idx], y_train[trn_idx],
                      sample_weight=weights[trn_idx],
                      eval_set=[(X_train[val_idx], y_train[val_idx])],
                      callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)])
            oof_preds[val_idx] = model.predict_proba(X_train[val_idx])[:, 1]
            test_preds += model.predict_proba(X_test)[:, 1]

            if fold_i == 0 and ci == 0:
                imp = sorted(zip(feature_cols, model.feature_importances_),
                            key=lambda x: -x[1])[:15]
                log("  Top 15 features:")
                for fname, fimp in imp:
                    log(f"    {fname}: {fimp}")

        test_preds /= n_folds
        auc = roc_auc_score(y_train, oof_preds)
        bf1, bthr = best_f1_sweep(y_train, oof_preds)
        log(f"Config {ci}: AUC={auc:.6f}, Best F1={bf1:.4f} @ thr={bthr:.2f}")

        all_oof.append(oof_preds)
        all_test.append(test_preds)

    # Self-blend optimization (all models are RH-clean)
    n_models = len(all_oof)
    best_f1_overall = 0
    best_weights = None
    for w0 in np.arange(0.1, 0.9, 0.05):
        for w1 in np.arange(0.05, 0.9 - w0, 0.05):
            w2 = round(1.0 - w0 - w1, 2)
            if w2 < 0.01:
                continue
            blend = w0 * all_oof[0] + w1 * all_oof[1] + w2 * all_oof[2]
            f1, thr = best_f1_sweep(y_train, blend)
            if f1 > best_f1_overall:
                best_f1_overall = f1
                best_weights = (w0, w1, w2)
                best_thr_overall = thr

    w0, w1, w2 = best_weights
    log(f"Best self-blend: [{w0:.2f}, {w1:.2f}, {w2:.2f}], F1={best_f1_overall:.4f} @ thr={best_thr_overall:.2f}")

    final_oof = w0 * all_oof[0] + w1 * all_oof[1] + w2 * all_oof[2]
    final_test = w0 * all_test[0] + w1 * all_test[1] + w2 * all_test[2]

    # NOT blending with existing static/temporal models
    # because they were trained WITH freeze features (was_frozen, account_status_enc)
    # which causes RH7 contamination (15.8% FP rate on legit-frozen accounts)
    log("Using ONLY RH-clean models (no blend with freeze-contaminated models)")

    # Final metrics
    final_auc = roc_auc_score(y_train, final_oof)
    final_f1, final_thr = best_f1_sweep(y_train, final_oof)
    log(f"FINAL OOF: AUC={final_auc:.6f}, Best F1={final_f1:.4f} @ {final_thr:.2f}")
    log(f"Test score range: [{final_test.min():.6f}, {final_test.max():.6f}]")
    log(f"Test >= 0.5: {(final_test >= 0.5).sum()}")

    # Save
    oof_df = pd.DataFrame({'account_id': train_df['account_id'].values, 'fusion_prob': final_oof})
    test_df2 = pd.DataFrame({'account_id': test_df['account_id'].values, 'fusion_prob': final_test})
    oof_df.to_parquet(ARTIFACTS / "oof" / "fusion_oof.parquet", index=False)
    test_df2.to_parquet(ARTIFACTS / "preds" / "fusion_test.parquet", index=False)
    log("Saved fusion OOF and test predictions")

    return test_df['account_id'].values, final_test


def generate_submission(test_ids, test_scores):
    """Generate submission with IoU-optimized windows for ALL test accounts.

    Window strategy (learned from training IoU simulation):
    - Start: opening_date (NO clamping to 2020-07-01 — GT uses raw opening_date)
    - End: max(freeze_date, last_txn_date + 5 days)
      - For frozen accounts: max(freeze_date, est_flag_date) captures both
      - For unfrozen accounts: last_txn_date + 5 ≈ flag_date
    - Fallback: if no txn data, use freeze_date or 2025-06-30

    Train self-validation: IoU = 0.807 (vs 0.730 with old approach)
    """
    log("Generating IoU-optimized submission...")

    accts = pd.read_parquet(BASE_DIR / "data" / "raw" / "accounts.parquet",
                           columns=['account_id', 'freeze_date', 'account_opening_date'])
    accts['freeze_dt'] = pd.to_datetime(accts['freeze_date'], errors='coerce')
    accts['open_dt'] = pd.to_datetime(accts['account_opening_date'], errors='coerce')

    # Load cached per-account transaction dates (from incremental scanner)
    txn_dates_path = ARTIFACTS / "cache" / "account_txn_dates.parquet"
    if txn_dates_path.exists():
        txn_dates = pd.read_parquet(txn_dates_path)
        txn_dates['last_txn_dt'] = pd.to_datetime(txn_dates['last_txn_date'], errors='coerce')
        txn_dates['first_txn_dt'] = pd.to_datetime(txn_dates['first_txn_date'], errors='coerce')
        log(f"Loaded txn dates for {len(txn_dates)} accounts")
    else:
        txn_dates = pd.DataFrame(columns=['account_id', 'last_txn_dt', 'first_txn_dt'])
        log("WARNING: No txn dates cache found, using fallback windows")

    sub = pd.DataFrame({'account_id': test_ids, 'is_mule': test_scores})
    sub = sub.merge(accts[['account_id', 'freeze_dt', 'open_dt']], on='account_id', how='left')
    sub = sub.merge(txn_dates[['account_id', 'last_txn_dt', 'first_txn_dt']], on='account_id', how='left')

    ref_end = pd.Timestamp('2025-06-30T23:59:59')
    FLAG_OFFSET_DAYS = 5  # Optimal offset: flag_date ≈ last_txn_date + 5

    starts, ends = [], []
    for _, row in sub.iterrows():
        open_d = row['open_dt']
        freeze_d = row['freeze_dt']
        last_txn = row.get('last_txn_dt', pd.NaT)

        # START: raw opening_date (no clamping)
        if pd.notna(open_d):
            ws = open_d
        elif pd.notna(row.get('first_txn_dt')):
            ws = row['first_txn_dt']
        else:
            ws = pd.Timestamp('2020-07-01')

        # END: max(freeze_date, last_txn_date + offset)
        est_flag = last_txn + pd.Timedelta(days=FLAG_OFFSET_DAYS) if pd.notna(last_txn) else pd.NaT

        if pd.notna(freeze_d) and pd.notna(est_flag):
            we = max(freeze_d, est_flag)
        elif pd.notna(freeze_d):
            we = freeze_d
        elif pd.notna(est_flag):
            we = est_flag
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

    out_path = ARTIFACTS / "submissions" / "submission.csv"
    sub.to_csv(out_path, index=False)

    n_windows = (sub['suspicious_start'] != '').sum()
    log(f"Submission: {len(sub)} rows, {n_windows} with windows")
    log(f"Score range: [{sub['is_mule'].min():.6f}, {sub['is_mule'].max():.6f}]")
    log(f">= 0.5: {(sub['is_mule'] >= 0.5).sum()}")
    log(f"Saved: {out_path}")


def main():
    log("=" * 60)
    log("HYDRA-MuleNet v3 — RH7-Fixed Retraining")
    log("CRITICAL CHANGE: Removed ALL freeze features (RH7 fix)")
    log("CRITICAL CHANGE: No gamma (evaluator sweeps thresholds)")
    log("=" * 60)

    df = load_data()
    df = engineer_features(df)

    # Verify no freeze features leak through
    feature_cols = get_feature_cols(df)
    freeze_check = [c for c in feature_cols if 'frozen' in c.lower() or 'freeze' in c.lower()]
    if freeze_check:
        log(f"WARNING: Freeze features still present: {freeze_check}")
    else:
        log("VERIFIED: No freeze features in feature set")

    noisy_ids = confident_learning_clean(df)
    test_ids, test_scores = train_model(df, noisy_ids)
    generate_submission(test_ids, test_scores)

    log("=" * 60)
    log("HYDRA-MuleNet v3 COMPLETE")
    log("=" * 60)


if __name__ == "__main__":
    main()
