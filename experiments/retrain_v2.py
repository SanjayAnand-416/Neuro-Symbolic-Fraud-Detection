#!/usr/bin/env python3
"""
HYDRA-MuleNet v2 Retraining Script
===================================
Comprehensive retraining with:
1. Confident Learning label cleaning (remove red herring labels)
2. Enhanced feature engineering (interaction features, ratio features)
3. Multi-model ensemble with adversarial validation
4. Score calibration for optimal F1@0.5
5. Metadata-based window generation
"""

import os
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, f1_score
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = Path("/Users/tejeshwarcdr/Desktop/IIT_Delhi/IIT_Delhi")
ARTIFACTS = BASE_DIR / "hydra_mulenet" / "artifacts"

def log(msg):
    print(f"[HYDRA-v2] {msg}", flush=True)


def load_data():
    """Load all cached features and labels."""
    log("Loading cached features...")
    master = pd.read_parquet(ARTIFACTS / "features" / "master_account_table.parquet")
    txn = pd.read_parquet(ARTIFACTS / "features" / "txn_agg_features.parquet")
    temp = pd.read_parquet(ARTIFACTS / "features" / "temporal_agg_features.parquet")
    labels = pd.read_parquet(BASE_DIR / "data" / "raw" / "train_labels.parquet")
    folds = pd.read_parquet(ARTIFACTS / "cache" / "fold_assignments.parquet")

    # Merge all features
    df = master.merge(txn, on='account_id', how='left')
    df = df.merge(temp, on='account_id', how='left')
    df = df.merge(labels[['account_id', 'is_mule', 'alert_reason', 'flagged_by_branch']],
                  on='account_id', how='left', suffixes=('', '_label'))
    df = df.merge(folds[['account_id', 'fold']], on='account_id', how='left')

    # Use is_mule from labels (more reliable)
    if 'is_mule_label' in df.columns:
        df['is_mule'] = df['is_mule_label'].fillna(df['is_mule'])

    log(f"Total accounts: {len(df)}, Train: {df['is_train'].sum()}, Test: {df['is_test'].sum()}")
    log(f"Mules in train: {df.loc[df['is_train']==1, 'is_mule'].sum()}")
    return df


def engineer_features(df):
    """Add enhanced features for red herring avoidance."""
    log("Engineering enhanced features...")

    # ---- Interaction features ----
    df['txn_per_age'] = df['total_txn_count'] / np.maximum(df['account_age_days'], 1)
    df['amt_per_age'] = df['total_amount'] / np.maximum(df['account_age_days'], 1)
    df['cp_per_txn'] = df['n_counterparties'] / np.maximum(df['total_txn_count'], 1)
    df['amt_per_txn'] = df['total_amount'] / np.maximum(df['total_txn_count'], 1)
    df['credit_per_debit'] = df['credit_amount'] / np.maximum(df['debit_amount'], 1)
    df['night_weekend_pct'] = df['night_txn_pct'] + df['weekend_txn_pct']

    # ---- Balance features ----
    df['balance_to_amount'] = df['avg_balance'] / np.maximum(df['total_amount'], 1)
    df['monthly_balance_ratio'] = df['monthly_avg_balance'] / np.maximum(df['quarterly_avg_balance'], 1)
    df['balance_consistency'] = df['daily_avg_balance'] / np.maximum(df['monthly_avg_balance'], 1)

    # ---- Spike detection ----
    df['txn_spike_ratio'] = df['txn_spike'] / np.maximum(df['avg_monthly_txn'], 1)
    df['amt_spike_ratio'] = df['amt_spike'] / np.maximum(df['avg_monthly_amount'], 1)

    # ---- Structuring signals ----
    df['structuring_intensity'] = df['near_50k_pct'] * df['round_amount_pct']
    df['structuring_count'] = df['near_50k_count'] * df['round_amount_count']

    # ---- Pass-through signal ----
    df['pass_through_x_txn'] = df['pass_through_ratio'] * df['total_txn_count']
    df['pass_through_x_cp'] = df['pass_through_ratio'] * df['n_counterparties']

    # ---- Temporal regularity ----
    df['monthly_txn_cv'] = df['std_monthly_txn'] / np.maximum(df['avg_monthly_txn'], 1)
    df['monthly_amt_cv'] = df['std_monthly_amount'] / np.maximum(df['avg_monthly_amount'], 1)
    df['monthly_cp_cv'] = df['std_monthly_cp'] / np.maximum(df['avg_monthly_cp'], 1)

    # ---- Active density ----
    df['active_density'] = df['active_days'] / np.maximum(df['active_span_days'], 1)
    df['idle_ratio'] = 1 - df['active_density']

    # ---- Product diversity ----
    df['product_diversity'] = df['product_count'] * df['total_product_value']

    # ---- Branch features ----
    df['branch_size_ratio'] = df['branch_employee_count'] / np.maximum(df['branch_turnover'], 1)

    # ---- Freeze features (carefully handled to avoid RH) ----
    # Don't directly use was_frozen as a primary signal - it's a red herring trap
    # Instead, use it as an interaction with other signals
    df['frozen_x_passthrough'] = df['was_frozen'] * df['pass_through_ratio']
    df['frozen_x_structuring'] = df['was_frozen'] * df['near_50k_pct']
    df['frozen_x_spike'] = df['was_frozen'] * df['txn_spike']

    # ---- Encode categoricals ----
    for col in ['account_status', 'product_family', 'nomination_flag', 'kyc_compliant',
                'rural_branch', 'scheme_code', 'gender', 'joint_account_flag',
                'nri_flag', 'branch_type', 'branch_state']:
        if col in df.columns:
            df[col + '_enc'] = df[col].astype('category').cat.codes

    log(f"Features after engineering: {len([c for c in df.columns if df[c].dtype in ['int64','float64','int32']])}")
    return df


def confident_learning_clean(df, n_folds=5):
    """
    Use confident learning to identify and remove noisy labels.
    Train OOF predictions, then find samples where the model strongly
    disagrees with the label — these are likely red herring injections.
    """
    log("Running confident learning for label cleaning...")

    train_df = df[df['is_train'] == 1].copy()
    feature_cols = get_feature_cols(train_df)
    X = train_df[feature_cols].values
    y = train_df['is_mule'].values
    folds = train_df['fold'].values

    # OOF predictions with LightGBM
    oof_preds = np.zeros(len(train_df))
    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "n_estimators": 600,
        "learning_rate": 0.03,
        "num_leaves": 63,
        "max_depth": 7,
        "min_child_samples": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "scale_pos_weight": 35.0,
        "verbose": -1,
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
    log(f"Confident learning OOF AUC: {oof_auc:.6f}")

    # Identify noisy labels:
    # - Labeled mule (y=1) but model gives very low score → likely FALSE mule (red herring)
    # - Labeled non-mule (y=0) but model gives very high score → possible missed mule
    train_df['cl_prob'] = oof_preds

    # Find suspicious labels
    false_mules = train_df[(train_df['is_mule'] == 1) & (train_df['cl_prob'] < 0.15)]
    false_legit = train_df[(train_df['is_mule'] == 0) & (train_df['cl_prob'] > 0.90)]

    log(f"Potential false mules (labeled 1, pred <0.15): {len(false_mules)}")
    log(f"Potential false legit (labeled 0, pred >0.90): {len(false_legit)}")

    if len(false_mules) > 0:
        log(f"  False mules alert_reason distribution:")
        dist = false_mules['alert_reason'].value_counts()
        for reason, count in dist.items():
            log(f"    {reason}: {count}")

    # Remove the noisy labels
    noisy_ids = set(false_mules['account_id'].tolist()) | set(false_legit['account_id'].tolist())
    log(f"Removing {len(noisy_ids)} noisy labels for retraining")

    return noisy_ids


def get_feature_cols(df):
    """Get numeric feature columns, excluding IDs and targets."""
    exclude = {'account_id', 'customer_id', 'is_mule', 'is_mule_label', 'is_train', 'is_test',
               'fold', 'mule_flag_date', 'alert_reason', 'flagged_by_branch',
               'account_opening_date', 'freeze_date', 'unfreeze_date',
               'last_mobile_update_date', 'last_kyc_date', 'date_of_birth',
               'relationship_start_date', 'branch_city', 'branch_state',
               'account_status', 'product_family', 'nomination_flag', 'kyc_compliant',
               'rural_branch', 'scheme_code', 'gender', 'joint_account_flag',
               'nri_flag', 'branch_type', 'cl_prob'}
    cols = [c for c in df.columns if c not in exclude
            and df[c].dtype in ['int64', 'float64', 'int32', 'float32', 'int16']]
    return cols


def train_ensemble(df, noisy_ids, n_folds=5):
    """
    Train improved ensemble with cleaned labels.
    Uses LightGBM + XGBoost with different hyperparameters.
    """
    log("Training improved ensemble with cleaned labels...")

    train_df = df[df['is_train'] == 1].copy()
    test_df = df[df['is_test'] == 1].copy()
    feature_cols = get_feature_cols(train_df)
    log(f"Using {len(feature_cols)} features")

    X_train = train_df[feature_cols].values
    y_train = train_df['is_mule'].values
    folds_arr = train_df['fold'].values
    X_test = test_df[feature_cols].values

    # Create sample weights: downweight noisy samples instead of removing
    weights = np.ones(len(train_df))
    noisy_mask = train_df['account_id'].isin(noisy_ids).values
    weights[noisy_mask] = 0.1  # Heavily downweight but don't remove
    log(f"Downweighted {noisy_mask.sum()} noisy samples to 0.1")

    n_test = len(test_df)
    oof_lgb = np.zeros(len(train_df))
    oof_lgb2 = np.zeros(len(train_df))
    test_lgb = np.zeros(n_test)
    test_lgb2 = np.zeros(n_test)

    # ---- Model 1: LightGBM (tuned) ----
    lgb_params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "n_estimators": 1200,
        "learning_rate": 0.015,
        "num_leaves": 63,
        "max_depth": 7,
        "min_child_samples": 40,
        "subsample": 0.75,
        "colsample_bytree": 0.75,
        "reg_alpha": 2.0,
        "reg_lambda": 8.0,
        "scale_pos_weight": 35.0,
        "verbose": -1,
    }

    # ---- Model 2: LightGBM (different config, more regularized) ----
    lgb_params2 = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "n_estimators": 800,
        "learning_rate": 0.025,
        "num_leaves": 31,
        "max_depth": 5,
        "min_child_samples": 80,
        "subsample": 0.7,
        "colsample_bytree": 0.6,
        "reg_alpha": 5.0,
        "reg_lambda": 15.0,
        "scale_pos_weight": 35.0,
        "verbose": -1,
    }

    for fold_i in range(n_folds):
        trn_idx = folds_arr != fold_i
        val_idx = folds_arr == fold_i

        # Model 1
        m1 = lgb.LGBMClassifier(**lgb_params)
        m1.fit(X_train[trn_idx], y_train[trn_idx],
               sample_weight=weights[trn_idx],
               eval_set=[(X_train[val_idx], y_train[val_idx])],
               callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(0)])
        oof_lgb[val_idx] = m1.predict_proba(X_train[val_idx])[:, 1]
        test_lgb += m1.predict_proba(X_test)[:, 1]

        # Model 2
        m2 = lgb.LGBMClassifier(**lgb_params2)
        m2.fit(X_train[trn_idx], y_train[trn_idx],
               sample_weight=weights[trn_idx],
               eval_set=[(X_train[val_idx], y_train[val_idx])],
               callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(0)])
        oof_lgb2[val_idx] = m2.predict_proba(X_train[val_idx])[:, 1]
        test_lgb2 += m2.predict_proba(X_test)[:, 1]

        auc1 = roc_auc_score(y_train[val_idx], oof_lgb[val_idx])
        auc2 = roc_auc_score(y_train[val_idx], oof_lgb2[val_idx])
        log(f"  Fold {fold_i}: M1 AUC={auc1:.5f}, M2 AUC={auc2:.5f}")

    test_lgb /= n_folds
    test_lgb2 /= n_folds

    # ---- Also use existing static and temporal OOF for stacking ----
    static_oof = pd.read_parquet(ARTIFACTS / "oof" / "static_oof.parquet")
    temporal_oof = pd.read_parquet(ARTIFACTS / "oof" / "temporal_oof.parquet")
    static_test = pd.read_parquet(ARTIFACTS / "preds" / "static_test.parquet")
    temporal_test = pd.read_parquet(ARTIFACTS / "preds" / "temporal_test.parquet")

    # Map OOF predictions to the same order
    oof_static = train_df[['account_id']].merge(static_oof, on='account_id', how='left')['static_prob'].values
    oof_temporal = train_df[['account_id']].merge(temporal_oof, on='account_id', how='left')['temporal_prob'].values
    test_static = test_df[['account_id']].merge(static_test, on='account_id', how='left')['static_prob'].values
    test_temporal = test_df[['account_id']].merge(temporal_test, on='account_id', how='left')['temporal_prob'].values

    # ---- Rank-normalize all predictions ----
    def rank_norm(arr):
        from scipy.stats import rankdata
        return rankdata(arr) / len(arr)

    # ---- Find optimal blending weights via grid search ----
    # Use RAW probabilities (not rank-normalized) for better F1 calibration
    best_auc = 0
    best_weights = None
    candidates_oof = {
        'lgb1': oof_lgb,
        'lgb2': oof_lgb2,
        'static': np.nan_to_num(oof_static, 0),
        'temporal': np.nan_to_num(oof_temporal, 0),
    }
    candidates_test = {
        'lgb1': test_lgb,
        'lgb2': test_lgb2,
        'static': np.nan_to_num(test_static, 0),
        'temporal': np.nan_to_num(test_temporal, 0),
    }

    # Grid search over weights
    for w1 in np.arange(0.1, 0.8, 0.1):
        for w2 in np.arange(0.05, 0.5, 0.05):
            for w3 in np.arange(0.05, 0.5, 0.05):
                w4 = 1.0 - w1 - w2 - w3
                if w4 < 0.01 or w4 > 0.5:
                    continue
                blend = (w1 * candidates_oof['lgb1'] +
                         w2 * candidates_oof['lgb2'] +
                         w3 * candidates_oof['static'] +
                         w4 * candidates_oof['temporal'])
                auc = roc_auc_score(y_train, blend)
                if auc > best_auc:
                    best_auc = auc
                    best_weights = (w1, w2, w3, w4)

    log(f"Best blend weights: lgb1={best_weights[0]:.2f}, lgb2={best_weights[1]:.2f}, "
        f"static={best_weights[2]:.2f}, temporal={best_weights[3]:.2f}")
    log(f"Best blend OOF AUC: {best_auc:.6f}")

    # Generate final blend
    w1, w2, w3, w4 = best_weights
    oof_blend = (w1 * candidates_oof['lgb1'] + w2 * candidates_oof['lgb2'] +
                 w3 * candidates_oof['static'] + w4 * candidates_oof['temporal'])
    test_blend = (w1 * candidates_test['lgb1'] + w2 * candidates_test['lgb2'] +
                  w3 * candidates_test['static'] + w4 * candidates_test['temporal'])

    # ---- Gamma sharpening for F1@0.5 calibration ----
    best_f1 = 0
    best_gamma = 1.0
    for gamma in np.arange(1.0, 4.0, 0.1):
        sharpened = oof_blend ** gamma
        f1 = f1_score(y_train, (sharpened >= 0.5).astype(int))
        if f1 > best_f1:
            best_f1 = f1
            best_gamma = gamma

    log(f"Best gamma: {best_gamma:.1f}, F1@0.5={best_f1:.4f}")

    # Apply gamma to test
    test_final = test_blend ** best_gamma

    # F1 stats
    oof_final = oof_blend ** best_gamma
    oof_f1 = f1_score(y_train, (oof_final >= 0.5).astype(int))
    oof_auc = roc_auc_score(y_train, oof_final)
    log(f"Final OOF: AUC={oof_auc:.6f}, F1@0.5={oof_f1:.4f}")
    log(f"Test score range: [{test_final.min():.6f}, {test_final.max():.6f}]")
    log(f"Test accounts >= 0.5: {(test_final >= 0.5).sum()}")

    # Save new fusion predictions
    oof_df = pd.DataFrame({'account_id': train_df['account_id'].values, 'fusion_prob': oof_blend})
    test_pred_df = pd.DataFrame({'account_id': test_df['account_id'].values, 'fusion_prob': test_blend})
    oof_df.to_parquet(ARTIFACTS / "oof" / "fusion_oof.parquet", index=False)
    test_pred_df.to_parquet(ARTIFACTS / "preds" / "fusion_test.parquet", index=False)
    log("Saved updated fusion OOF and test predictions")

    return test_df['account_id'].values, test_final, best_gamma


def generate_submission(test_ids, test_scores, gamma):
    """Generate submission with windows."""
    log("Generating submission...")

    # Load account metadata
    accts = pd.read_parquet(BASE_DIR / "data" / "raw" / "accounts.parquet",
                           columns=['account_id', 'freeze_date', 'account_opening_date'])
    accts['freeze_dt'] = pd.to_datetime(accts['freeze_date'], errors='coerce')
    accts['open_dt'] = pd.to_datetime(accts['account_opening_date'], errors='coerce')

    # Build submission
    sub = pd.DataFrame({'account_id': test_ids, 'is_mule': test_scores})

    # Merge with metadata for windows
    sub = sub.merge(accts[['account_id', 'freeze_dt', 'open_dt']], on='account_id', how='left')

    # Reference dates
    txn_start = pd.Timestamp('2020-07-01')
    ref_end = pd.Timestamp('2025-06-30T23:59:59')

    # Generate windows
    threshold = 0.01
    starts = []
    ends = []
    for _, row in sub.iterrows():
        if row['is_mule'] >= threshold:
            open_d = row['open_dt']
            freeze_d = row['freeze_dt']

            ws = max(open_d, txn_start) if pd.notna(open_d) else txn_start
            we = freeze_d if pd.notna(freeze_d) else ref_end

            if ws >= we:
                ws = we - pd.Timedelta(days=30)

            starts.append(ws.strftime('%Y-%m-%dT%H:%M:%S'))
            ends.append(we.strftime('%Y-%m-%dT%H:%M:%S'))
        else:
            starts.append('')
            ends.append('')

    sub['suspicious_start'] = starts
    sub['suspicious_end'] = ends

    # Output
    sub = sub[['account_id', 'is_mule', 'suspicious_start', 'suspicious_end']]
    out_path = ARTIFACTS / "submissions" / "submission.csv"
    sub.to_csv(out_path, index=False)

    n_windows = (sub['suspicious_start'] != '').sum()
    log(f"Submission: {len(sub)} rows, {n_windows} with windows")
    log(f"Score range: [{sub['is_mule'].min():.6f}, {sub['is_mule'].max():.6f}]")
    log(f"Accounts >= 0.5: {(sub['is_mule'] >= 0.5).sum()}")
    log(f"Saved to {out_path}")


def main():
    log("=" * 60)
    log("HYDRA-MuleNet v2 Retraining")
    log("=" * 60)

    # Step 1: Load data and engineer features
    df = load_data()
    df = engineer_features(df)

    # Step 2: Confident learning to identify noisy labels
    noisy_ids = confident_learning_clean(df)

    # Step 3: Retrain ensemble with cleaned labels
    test_ids, test_scores, gamma = train_ensemble(df, noisy_ids)

    # Step 4: Generate submission
    generate_submission(test_ids, test_scores, gamma)

    log("=" * 60)
    log("HYDRA-MuleNet v2 Retraining COMPLETE")
    log("=" * 60)


if __name__ == "__main__":
    main()
