#!/usr/bin/env python3
"""
HYDRA-MuleNet Production Pipeline v2
======================================
Single authoritative entrypoint for training, inference, and submission.

Stages:
  0   Load cached feature data (master + txn_agg + temporal + static + graph + balance + KYC)
  1   Scan transaction dates (if cache missing)
  2   Feature engineering (interactions, recency, graph)
  3   Adversarial validation
  4   Feature selection
  5   Cross-model confident learning (LGB + LogReg + XGBoost)
  6   Train base models (3 LGB + 1 CatBoost + 1 XGBoost)
  7   Nested blend optimization
  7.5 Stacking meta-learner (conditional)
  8   Threshold stability analysis
  9   Holdout calibration (conditional)
 10   Tiered window generation
 11   Submission writer
 12   Metrics & robustness report
"""

import os
import sys
import time
import warnings
from pathlib import Path
from itertools import product as iter_product

import numpy as np
import pandas as pd
import lightgbm as lgb
import catboost as cb
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, f1_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

# =====================================================================
# PATHS
# =====================================================================
ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS = ROOT_DIR / "artifacts"
RAW_DIR = ROOT_DIR / "data" / "raw"
TXN_DIR = RAW_DIR / "transactions"

FEATURES_DIR = ARTIFACTS / "features"
CACHE_DIR = ARTIFACTS / "cache"
OOF_DIR = ARTIFACTS / "oof"
PREDS_DIR = ARTIFACTS / "preds"
SUB_DIR = ARTIFACTS / "submissions"
REPORT_DIR = ARTIFACTS / "reports"

for d in [FEATURES_DIR, CACHE_DIR, OOF_DIR, PREDS_DIR, SUB_DIR, REPORT_DIR, RAW_DIR, TXN_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# =====================================================================
# RED HERRING & METADATA EXCLUSIONS
# =====================================================================
RH_EXCLUDE = {
    "was_frozen", "is_frozen", "ever_frozen", "freeze_duration",
    "frozen_x_passthrough", "frozen_x_structuring", "frozen_x_spike",
    "account_status_enc", "days_since_kyc", "branch_turnover",
    "branch_asset_size", "avg_monthly_cp", "weekend_txn_pct",
    "customer_pin",
}

META_EXCLUDE = {
    "account_id", "customer_id", "is_mule", "is_mule_label",
    "is_train", "is_test", "fold", "mule_flag_date",
    "alert_reason", "flagged_by_branch",
    "account_opening_date", "freeze_date", "unfreeze_date",
    "last_mobile_update_date", "last_kyc_date", "date_of_birth",
    "relationship_start_date", "branch_city", "branch_state",
    "account_status", "product_family", "nomination_flag", "kyc_compliant",
    "rural_branch", "scheme_code", "gender", "joint_account_flag",
    "nri_flag", "branch_type", "cl_prob",
    "first_txn_date", "last_txn_date", "txn_count_scan",
    "branch_code", "product_code", "currency_code",
    "name", "address", "phone_number", "address_last_update_date",
    "passbook_last_update_date", "cheque_allowed", "cheque_availed",
    "num_chequebooks", "branch_address", "branch_pin_code",
}

# Behavioral core features safe from AV exclusion
BEHAVIORAL_CORE = {
    "total_txn_count", "total_amount", "avg_amount", "std_amount",
    "credit_count", "debit_count", "credit_amount", "debit_amount",
    "n_counterparties", "active_days", "pass_through_ratio",
    "near_50k_pct", "round_amount_pct", "large_txn_pct",
    "night_txn_pct", "amount_cv", "credit_debit_ratio",
    "txn_per_day", "active_span_days", "median_amount",
    "avg_monthly_txn", "std_monthly_txn", "max_monthly_txn",
    "avg_monthly_amount", "std_monthly_amount",
    "txn_per_age", "amt_per_age", "cp_per_txn", "amt_per_txn",
    "pass_through_x_txn", "pass_through_x_cp",
    "structuring_intensity", "monthly_txn_cv", "monthly_amt_cv",
    "active_density", "balance_to_amount", "credit_per_debit",
    "balance_consistency", "txn_spike_ratio", "amt_spike_ratio",
    "interarrival_mean", "interarrival_std",
}

REFERENCE_DATE = pd.Timestamp("2025-06-30")
N_FOLDS = 5


def log(msg):
    print(f"[PIPELINE] {msg}", flush=True)


def best_f1_sweep(y_true, y_score, n_thresholds=100):
    """Replicate evaluator F1 sweep: 101 thresholds from 0.00 to 1.00."""
    best_f1, best_thr = 0.0, 0.0
    for thr in np.linspace(0, 1, n_thresholds + 1):
        preds = (y_score >= thr).astype(int)
        if preds.sum() == 0:
            continue
        f = f1_score(y_true, preds, zero_division=0)
        if f > best_f1:
            best_f1, best_thr = f, thr
    return best_f1, best_thr


# =====================================================================
# STAGE 0: LOAD CACHED DATA
# =====================================================================
def load_data():
    log("=" * 60)
    log("STAGE 0: Loading cached feature data")
    log("=" * 60)

    master = pd.read_parquet(FEATURES_DIR / "master_account_table.parquet")
    txn = pd.read_parquet(FEATURES_DIR / "txn_agg_features.parquet")
    temp = pd.read_parquet(FEATURES_DIR / "temporal_agg_features.parquet")
    labels = pd.read_parquet(RAW_DIR / "train_labels.parquet")
    folds = pd.read_parquet(CACHE_DIR / "fold_assignments.parquet")

    df = master.merge(txn, on="account_id", how="left")
    df = df.merge(temp, on="account_id", how="left")
    df = df.merge(
        labels[["account_id", "is_mule", "alert_reason", "flagged_by_branch"]],
        on="account_id", how="left", suffixes=("", "_label"),
    )
    df = df.merge(folds[["account_id", "fold"]], on="account_id", how="left")

    if "is_mule_label" in df.columns:
        df["is_mule"] = df["is_mule_label"].fillna(df["is_mule"])
        df.drop(columns=["is_mule_label"], inplace=True, errors="ignore")

    # Optional: graph features (try hydra local first, then processed)
    graph_path = FEATURES_DIR / "graph_dataset.parquet"
    graph_processed_path = BASE_DIR / "data" / "processed" / "graph_features.parquet"
    if graph_path.exists():
        graph_df = pd.read_parquet(graph_path)
        df = df.merge(graph_df, on="account_id", how="left")
        log(f"  Merged graph features (local): {len(graph_df.columns) - 1} columns")
    elif graph_processed_path.exists():
        graph_df = pd.read_parquet(graph_processed_path)
        # Drop columns that duplicate existing or encode the label
        graph_drop = {"is_mule", "branch_mule_rate", "customer_mule_rate"}
        graph_df = graph_df.drop(columns=[c for c in graph_drop if c in graph_df.columns], errors="ignore")
        overlap = set(graph_df.columns) & set(df.columns) - {"account_id"}
        if overlap:
            graph_df = graph_df.drop(columns=list(overlap), errors="ignore")
        df = df.merge(graph_df, on="account_id", how="left")
        log(f"  Merged graph features (processed): {len(graph_df.columns) - 1} columns")

    # Optional: behavior scores
    behavior_path = FEATURES_DIR / "behavior_scores.parquet"
    if behavior_path.exists():
        beh_df = pd.read_parquet(behavior_path)
        df = df.merge(beh_df, on="account_id", how="left")
        log(f"  Merged behavior scores: {len(beh_df.columns) - 1} columns")

    # Optional: KYC flags
    kyc_path = FEATURES_DIR / "kyc_flags.parquet"
    if kyc_path.exists():
        kyc_df = pd.read_parquet(kyc_path)
        overlap = set(kyc_df.columns) & set(df.columns) - {"account_id"}
        if overlap:
            kyc_df = kyc_df.drop(columns=list(overlap), errors="ignore")
        df = df.merge(kyc_df, on="account_id", how="left")
        log(f"  Merged KYC flags: {len(kyc_df.columns) - 1} columns")

    log(f"  Total accounts: {len(df)}")
    log(f"  Train: {df['is_train'].sum()}, Test: {df['is_test'].sum()}")
    log(f"  Mules in train: {df.loc[df['is_train'] == 1, 'is_mule'].sum():.0f}")
    return df


# =====================================================================
# STAGE 1: LOAD TRANSACTION DATES (cache only — no live scan)
# =====================================================================
def load_txn_dates():
    log("=" * 60)
    log("STAGE 1: Transaction date loading")
    log("=" * 60)

    cache_path = CACHE_DIR / "account_txn_dates.parquet"
    if cache_path.exists():
        result = pd.read_parquet(cache_path)
        log(f"  Loaded cached txn dates: {len(result)} accounts")
        return result

    log("  Cache not found — windows will use metadata only (opening_date, freeze_date)")
    log("  To generate cache, run: python scan_txn_fast.py")
    return None


# =====================================================================
# STAGE 2: FEATURE ENGINEERING
# =====================================================================
def engineer_features(df):
    log("=" * 60)
    log("STAGE 2: Feature engineering")
    log("=" * 60)

    _cols_before = set(df.columns)

    # Interaction features (from retrain_v3, proven safe)
    df["txn_per_age"] = df["total_txn_count"] / np.maximum(df["account_age_days"], 1)
    df["amt_per_age"] = df["total_amount"] / np.maximum(df["account_age_days"], 1)
    df["cp_per_txn"] = df["n_counterparties"] / np.maximum(df["total_txn_count"], 1)
    df["amt_per_txn"] = df["total_amount"] / np.maximum(df["total_txn_count"], 1)
    df["credit_per_debit"] = df["credit_amount"] / np.maximum(df["debit_amount"], 1)

    df["balance_to_amount"] = df["avg_balance"] / np.maximum(df["total_amount"], 1)
    df["monthly_balance_ratio"] = df["monthly_avg_balance"] / np.maximum(df["quarterly_avg_balance"], 1)
    df["balance_consistency"] = df["daily_avg_balance"] / np.maximum(df["monthly_avg_balance"], 1)

    df["txn_spike_ratio"] = df["txn_spike"] / np.maximum(df["avg_monthly_txn"], 1)
    df["amt_spike_ratio"] = df["amt_spike"] / np.maximum(df["avg_monthly_amount"], 1)

    df["structuring_intensity"] = df["near_50k_pct"] * df["round_amount_pct"]

    df["pass_through_x_txn"] = df["pass_through_ratio"] * df["total_txn_count"]
    df["pass_through_x_cp"] = df["pass_through_ratio"] * df["n_counterparties"]

    df["monthly_txn_cv"] = df["std_monthly_txn"] / np.maximum(df["avg_monthly_txn"], 1)
    df["monthly_amt_cv"] = df["std_monthly_amount"] / np.maximum(df["avg_monthly_amount"], 1)

    df["active_density"] = df["active_days"] / np.maximum(df["active_span_days"], 1)

    df["product_diversity"] = df["product_count"] * df["total_product_value"]

    # Graph interaction features (if graph data available)
    if "fan_asymmetry" in df.columns:
        # Core graph ratios
        df["graph_in_out_amount"] = df.get("in_total_amount", 0) / np.maximum(df.get("out_total_amount", 1), 1)
        df["graph_bidir_flow"] = df.get("bidir_edge_pct", 0) * df.get("total_degree", 0)
        df["graph_exclusive_x_fan"] = df.get("exclusive_cp_pct", 0) * np.abs(df.get("fan_asymmetry", 0))
        df["graph_degree_x_passthrough"] = df.get("total_degree", 0) * df["pass_through_ratio"]
        df["graph_concentration_x_velocity"] = df.get("out_top_cp_share", 0) * df["txn_per_day"]
        df["graph_shared_cp_x_txn"] = df.get("shared_cp_pct", 0) * df["total_txn_count"]
        df["graph_degree_per_age"] = df.get("total_degree", 0) / np.maximum(df["account_age_days"], 1)
        log("  Added graph interaction features (processed)")
    elif "fan_in_degree" in df.columns:
        df["graph_fan_asymmetry"] = df["fan_in_degree"] / np.maximum(df["fan_out_degree"], 1)
        df["graph_reciprocal_ratio"] = df["reciprocal_cp_count"] / np.maximum(df["total_unique_cp"], 1)
        if "max_edge_concentration" in df.columns and "txn_per_day" in df.columns:
            df["graph_concentration_x_velocity"] = df["max_edge_concentration"] * df["txn_per_day"]
        log("  Added graph interaction features (local)")

    # Mule-specific behavioral compound features
    df["rapid_drain_signal"] = (
        df["pass_through_ratio"] * df["credit_per_debit"] * df["txn_per_age"]
    )
    df["structuring_x_volume"] = df["near_50k_pct"] * df["total_txn_count"]
    df["night_x_passthrough"] = df["night_txn_pct"] * df["pass_through_ratio"]
    df["cp_diversity_x_volume"] = df["cp_per_txn"] * df["total_amount"]
    df["burst_x_passthrough"] = df["txn_spike_ratio"] * df["pass_through_ratio"]
    df["new_acct_high_vol"] = (df["account_age_days"] < 180).astype(float) * df["amt_per_age"]
    df["large_txn_x_cp"] = df["large_txn_pct"] * df["n_counterparties"]
    df["round_x_near50k"] = df["round_amount_pct"] * df["near_50k_pct"]

    # Log-transformed heavy-tailed features
    for col in ["total_amount", "total_txn_count", "avg_amount", "std_amount",
                "credit_amount", "debit_amount", "n_counterparties"]:
        if col in df.columns:
            df[f"log_{col}"] = np.log1p(df[col].clip(lower=0))

    # Encode categoricals (NO account_status — encodes freeze state)
    for col in ["product_family", "nomination_flag", "kyc_compliant",
                "rural_branch", "scheme_code", "gender", "joint_account_flag",
                "nri_flag", "branch_type"]:
        if col in df.columns:
            df[col + "_enc"] = df[col].astype("category").cat.codes

    n_new = len([c for c in df.columns if c not in _cols_before])
    log(f"  Engineered {n_new} new features (total columns: {len(df.columns)})")
    return df


# =====================================================================
# STAGE 3: ADVERSARIAL VALIDATION
# =====================================================================
def adversarial_validation(df, feature_cols):
    log("=" * 60)
    log("STAGE 3: Adversarial validation")
    log("=" * 60)

    train_mask = df["is_train"] == 1
    test_mask = df["is_test"] == 1

    X_av = pd.concat([
        df.loc[train_mask, feature_cols],
        df.loc[test_mask, feature_cols],
    ], ignore_index=True).fillna(0)
    y_av = np.concatenate([
        np.zeros(train_mask.sum()),
        np.ones(test_mask.sum()),
    ])

    av_model = lgb.LGBMClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.1,
        subsample=0.7, colsample_bytree=0.7, verbose=-1, n_jobs=-1,
    )

    # 3-fold OOF for honest AUC
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    av_oof = np.zeros(len(y_av))
    for trn_i, val_i in skf.split(X_av, y_av):
        av_model.fit(X_av.iloc[trn_i], y_av[trn_i])
        av_oof[val_i] = av_model.predict_proba(X_av.iloc[val_i])[:, 1]
    av_auc = roc_auc_score(y_av, av_oof)
    log(f"  AV AUC (OOF): {av_auc:.4f}")

    # Feature importances from full fit
    av_model.fit(X_av, y_av)
    imp = sorted(zip(feature_cols, av_model.feature_importances_), key=lambda x: -x[1])

    log("  Top-15 train/test distinguishing features:")
    for fname, fimp in imp[:15]:
        log(f"    {fname}: {fimp}")

    # Auto-exclude: top-10 AV features that are NOT in behavioral core
    av_flagged = []
    if av_auc > 0.55:
        for fname, fimp in imp[:10]:
            if fname not in BEHAVIORAL_CORE:
                av_flagged.append(fname)
        if av_flagged:
            log(f"  Auto-flagged for exclusion: {av_flagged}")
        else:
            log("  No features auto-flagged (all top AV features are behavioral core)")
    else:
        log("  AV AUC < 0.55 — no meaningful distribution shift detected")

    return av_auc, av_flagged


# =====================================================================
# STAGE 4: FEATURE SELECTION
# =====================================================================
def get_feature_cols(df, av_exclude=None):
    log("=" * 60)
    log("STAGE 4: Feature selection")
    log("=" * 60)

    exclude = META_EXCLUDE | RH_EXCLUDE
    if av_exclude:
        exclude = exclude | set(av_exclude)

    cols = [
        c for c in df.columns
        if c not in exclude
        and df[c].dtype in ["int64", "float64", "int32", "float32", "int16", "int8"]
    ]

    # Verify no freeze features leaked through
    freeze_check = [c for c in cols if "frozen" in c.lower() or "freeze" in c.lower()]
    if freeze_check:
        log(f"  WARNING: Freeze features present, removing: {freeze_check}")
        cols = [c for c in cols if c not in freeze_check]

    log(f"  Selected {len(cols)} features")
    if av_exclude:
        log(f"  AV-excluded: {av_exclude}")
    return cols


# =====================================================================
# STAGE 5: CROSS-MODEL CONFIDENT LEARNING
# =====================================================================
def confident_learning(df, feature_cols, n_folds=N_FOLDS):
    log("=" * 60)
    log("STAGE 5: Cross-model confident learning (LGB + LogReg)")
    log("=" * 60)

    train_df = df[df["is_train"] == 1].copy()
    X = train_df[feature_cols].values
    y = train_df["is_mule"].values
    folds_arr = train_df["fold"].values

    # Model 1: LightGBM OOF
    lgb_oof = np.zeros(len(train_df))
    lgb_params = {
        "objective": "binary", "metric": "auc", "boosting_type": "gbdt",
        "n_estimators": 800, "learning_rate": 0.03, "num_leaves": 63,
        "max_depth": 7, "min_child_samples": 50, "subsample": 0.8,
        "colsample_bytree": 0.8, "reg_alpha": 1.0, "reg_lambda": 5.0,
        "scale_pos_weight": 35.0, "verbose": -1, "n_jobs": -1,
    }

    for fold_i in range(n_folds):
        trn_idx = folds_arr != fold_i
        val_idx = folds_arr == fold_i
        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(
            X[trn_idx], y[trn_idx],
            eval_set=[(X[val_idx], y[val_idx])],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
        )
        lgb_oof[val_idx] = model.predict_proba(X[val_idx])[:, 1]

    lgb_auc = roc_auc_score(y, lgb_oof)
    lgb_f1, lgb_thr = best_f1_sweep(y, lgb_oof)
    log(f"  LGB CL OOF: AUC={lgb_auc:.6f}, F1={lgb_f1:.4f} @ {lgb_thr:.2f}")

    # Model 2: LogisticRegression OOF
    lr_oof = np.zeros(len(train_df))
    for fold_i in range(n_folds):
        trn_idx = folds_arr != fold_i
        val_idx = folds_arr == fold_i
        scaler = StandardScaler()
        X_trn = scaler.fit_transform(np.nan_to_num(X[trn_idx], nan=0.0))
        X_val = scaler.transform(np.nan_to_num(X[val_idx], nan=0.0))
        lr = LogisticRegression(max_iter=1000, class_weight="balanced", C=0.1, solver="lbfgs")
        lr.fit(X_trn, y[trn_idx])
        lr_oof[val_idx] = lr.predict_proba(X_val)[:, 1]

    lr_auc = roc_auc_score(y, lr_oof)
    log(f"  LR CL OOF: AUC={lr_auc:.6f}")

    # Intersection: only flag if BOTH models agree
    lgb_noisy = ((y == 1) & (lgb_oof < 0.10)) | ((y == 0) & (lgb_oof > 0.92))
    lr_noisy = ((y == 1) & (lr_oof < 0.15)) | ((y == 0) & (lr_oof > 0.85))
    noisy_mask = lgb_noisy & lr_noisy

    noisy_ids = set(train_df.loc[noisy_mask, "account_id"].tolist())

    n_false_mule = ((y == 1) & noisy_mask).sum()
    n_false_legit = ((y == 0) & noisy_mask).sum()
    log(f"  Noisy labels (cross-model intersection): {len(noisy_ids)}")
    log(f"    False mules (label=1, both predict <thresh): {n_false_mule}")
    log(f"    False legit (label=0, both predict >thresh): {n_false_legit}")

    return noisy_ids


# =====================================================================
# STAGE 6: TRAIN BASE MODELS
# =====================================================================
def train_base_models(df, feature_cols, noisy_ids, n_folds=N_FOLDS):
    log("=" * 60)
    log("STAGE 6: Training base models (3 LGB + 1 CatBoost + 1 XGBoost)")
    log("=" * 60)

    train_df = df[df["is_train"] == 1].copy()
    test_df = df[df["is_test"] == 1].copy()

    X_train = train_df[feature_cols].values
    y_train = train_df["is_mule"].values
    folds_arr = train_df["fold"].values
    X_test = test_df[feature_cols].values

    # Sample weights: downweight noisy labels
    weights = np.ones(len(train_df))
    noisy_mask = train_df["account_id"].isin(noisy_ids).values
    weights[noisy_mask] = 0.1
    log(f"  Downweighted {noisy_mask.sum()} noisy samples to 0.1")

    # LightGBM configs (proven diverse architectures)
    lgb_configs = [
        {"name": "LGB-HighCap", "n_estimators": 1500, "learning_rate": 0.015,
         "num_leaves": 63, "max_depth": 7, "min_child_samples": 40,
         "subsample": 0.85, "colsample_bytree": 0.8,
         "reg_alpha": 0.5, "reg_lambda": 3.0, "scale_pos_weight": 35.0},
        {"name": "LGB-Regularized", "n_estimators": 1200, "learning_rate": 0.02,
         "num_leaves": 47, "max_depth": 6, "min_child_samples": 50,
         "subsample": 0.75, "colsample_bytree": 0.7,
         "reg_alpha": 3.0, "reg_lambda": 10.0, "scale_pos_weight": 35.0},
        {"name": "LGB-Deep", "n_estimators": 1200, "learning_rate": 0.015,
         "num_leaves": 127, "max_depth": 8, "min_child_samples": 50,
         "subsample": 0.8, "colsample_bytree": 0.6,
         "reg_alpha": 1.0, "reg_lambda": 5.0, "scale_pos_weight": 35.0},
        {"name": "LGB-Diversity", "n_estimators": 1000, "learning_rate": 0.025,
         "num_leaves": 31, "max_depth": 5, "min_child_samples": 100,
         "subsample": 0.65, "colsample_bytree": 0.55,
         "reg_alpha": 8.0, "reg_lambda": 20.0, "scale_pos_weight": 35.0},
    ]

    lgb_base = {
        "objective": "binary", "metric": "auc", "boosting_type": "gbdt",
        "verbose": -1, "random_state": 42, "n_jobs": -1,
    }

    all_oof = []
    all_test = []
    feature_importances = None

    # Train LightGBM models
    for ci, cfg in enumerate(lgb_configs):
        name = cfg.pop("name")
        params = {**lgb_base, **cfg}
        oof_preds = np.zeros(len(train_df))
        test_preds = np.zeros(len(test_df))

        for fold_i in range(n_folds):
            trn_idx = folds_arr != fold_i
            val_idx = folds_arr == fold_i
            model = lgb.LGBMClassifier(**params)
            model.fit(
                X_train[trn_idx], y_train[trn_idx],
                sample_weight=weights[trn_idx],
                eval_set=[(X_train[val_idx], y_train[val_idx])],
                callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)],
            )
            oof_preds[val_idx] = model.predict_proba(X_train[val_idx])[:, 1]
            test_preds += model.predict_proba(X_test)[:, 1]

            if fold_i == 0 and ci == 0:
                feature_importances = sorted(
                    zip(feature_cols, model.feature_importances_),
                    key=lambda x: -x[1],
                )

        test_preds /= n_folds
        auc = roc_auc_score(y_train, oof_preds)
        bf1, bthr = best_f1_sweep(y_train, oof_preds)
        log(f"  {name}: AUC={auc:.6f}, F1={bf1:.4f} @ thr={bthr:.2f}")

        all_oof.append(oof_preds)
        all_test.append(test_preds)
        cfg["name"] = name  # restore

    # Train CatBoost
    log("  Training CatBoost...")
    cb_oof = np.zeros(len(train_df))
    cb_test = np.zeros(len(test_df))

    X_train_cb = pd.DataFrame(X_train, columns=feature_cols)
    X_test_cb = pd.DataFrame(X_test, columns=feature_cols)

    for fold_i in range(n_folds):
        trn_idx = folds_arr != fold_i
        val_idx = folds_arr == fold_i

        cb_model = cb.CatBoostClassifier(
            iterations=800, learning_rate=0.03, depth=6,
            l2_leaf_reg=5.0, auto_class_weights="Balanced",
            eval_metric="AUC", random_seed=42, verbose=0,
        )
        cb_model.fit(
            X_train_cb.iloc[np.where(trn_idx)[0]], y_train[trn_idx],
            sample_weight=weights[trn_idx],
            eval_set=(X_train_cb.iloc[np.where(val_idx)[0]], y_train[val_idx]),
            early_stopping_rounds=80,
        )
        cb_oof[val_idx] = cb_model.predict_proba(X_train_cb.iloc[np.where(val_idx)[0]])[:, 1]
        cb_test += cb_model.predict_proba(X_test_cb)[:, 1]

    cb_test /= n_folds
    cb_auc = roc_auc_score(y_train, cb_oof)
    cb_f1, cb_thr = best_f1_sweep(y_train, cb_oof)
    log(f"  CatBoost: AUC={cb_auc:.6f}, F1={cb_f1:.4f} @ thr={cb_thr:.2f}")

    all_oof.append(cb_oof)
    all_test.append(cb_test)

    # Train XGBoost
    log("  Training XGBoost...")
    xgb_oof = np.zeros(len(train_df))
    xgb_test = np.zeros(len(test_df))

    for fold_i in range(n_folds):
        trn_idx = folds_arr != fold_i
        val_idx = folds_arr == fold_i
        xgb_model = xgb.XGBClassifier(
            n_estimators=1200, learning_rate=0.02, max_depth=7,
            min_child_weight=50, subsample=0.8, colsample_bytree=0.7,
            reg_alpha=2.0, reg_lambda=8.0, scale_pos_weight=35.0,
            tree_method="hist", eval_metric="auc",
            random_state=42, verbosity=0, n_jobs=-1,
            early_stopping_rounds=80,
        )
        xgb_model.fit(
            X_train[trn_idx], y_train[trn_idx],
            sample_weight=weights[trn_idx],
            eval_set=[(X_train[val_idx], y_train[val_idx])],
            verbose=False,
        )
        xgb_oof[val_idx] = xgb_model.predict_proba(X_train[val_idx])[:, 1]
        xgb_test += xgb_model.predict_proba(X_test)[:, 1]

    xgb_test /= n_folds
    xgb_auc = roc_auc_score(y_train, xgb_oof)
    xgb_f1, xgb_thr = best_f1_sweep(y_train, xgb_oof)
    log(f"  XGBoost: AUC={xgb_auc:.6f}, F1={xgb_f1:.4f} @ thr={xgb_thr:.2f}")

    all_oof.append(xgb_oof)
    all_test.append(xgb_test)

    # Log top features
    if feature_importances:
        log("  Top-15 features (LGB-HighCap, fold 0):")
        for fname, fimp in feature_importances[:15]:
            log(f"    {fname}: {fimp}")

    return all_oof, all_test, y_train, folds_arr, feature_importances


# =====================================================================
# STAGE 7: NESTED BLEND OPTIMIZATION
# =====================================================================
def nested_blend(all_oof, all_test, y_train):
    log("=" * 60)
    log("STAGE 7: Nested blend optimization")
    log("=" * 60)

    n_models = len(all_oof)
    oof_arr = np.array(all_oof)  # shape (n_models, n_samples)
    test_arr = np.array(all_test)

    # Simple equal average baseline
    equal_oof = np.mean(oof_arr, axis=0)
    equal_f1, equal_thr = best_f1_sweep(y_train, equal_oof)
    equal_auc = roc_auc_score(y_train, equal_oof)
    log(f"  Equal average: AUC={equal_auc:.6f}, F1={equal_f1:.4f} @ {equal_thr:.2f}")

    # 3-fold inner CV for honest evaluation
    inner_kf = KFold(n_splits=3, shuffle=True, random_state=99)
    inner_splits = list(inner_kf.split(y_train))

    def neg_inner_f1(w_raw):
        """Negative inner-CV F1 for scipy.optimize (minimization)."""
        w = np.abs(w_raw)
        w = w / w.sum()
        blend = w @ oof_arr
        scores = []
        for _, val_idx in inner_splits:
            f1, _ = best_f1_sweep(y_train[val_idx], blend[val_idx])
            scores.append(f1)
        return -np.mean(scores)

    # Multi-start optimization with scipy
    best_inner_f1 = -1
    best_weights = np.ones(n_models) / n_models

    # Starting points: equal, each-model-heavy, and per-model-solo
    starts = [np.ones(n_models) / n_models]
    for i in range(n_models):
        w = np.ones(n_models) * 0.05
        w[i] = 1.0 - 0.05 * (n_models - 1)
        starts.append(w)
    # Also start from top-2 models heavy
    for i in range(n_models):
        for j in range(i + 1, n_models):
            w = np.ones(n_models) * 0.02
            w[i] = 0.40
            w[j] = 0.40
            w = w / w.sum()
            starts.append(w)

    for w0 in starts:
        res = minimize(neg_inner_f1, w0, method="Nelder-Mead",
                       options={"maxiter": 300, "xatol": 0.005, "fatol": 0.0001})
        w_opt = np.abs(res.x)
        w_opt = w_opt / w_opt.sum()
        inner_f1_val = -res.fun
        if inner_f1_val > best_inner_f1:
            best_inner_f1 = inner_f1_val
            best_weights = w_opt

    # Also try random search supplement (500 random weight vectors)
    rng = np.random.RandomState(42)
    for _ in range(500):
        w = rng.dirichlet(np.ones(n_models))
        w = np.maximum(w, 0.01)
        w = w / w.sum()
        blend = w @ oof_arr
        scores = []
        for _, val_idx in inner_splits:
            f1, _ = best_f1_sweep(y_train[val_idx], blend[val_idx])
            scores.append(f1)
        avg_f1 = np.mean(scores)
        if avg_f1 > best_inner_f1:
            best_inner_f1 = avg_f1
            best_weights = w

    # Apply best weights
    best_weights = tuple(best_weights)
    final_oof = sum(w * all_oof[i] for i, w in enumerate(best_weights))
    final_test = sum(w * all_test[i] for i, w in enumerate(best_weights))

    nested_auc = roc_auc_score(y_train, final_oof)
    nested_f1, nested_thr = best_f1_sweep(y_train, final_oof)
    log(f"  Nested blend weights: {[f'{w:.3f}' for w in best_weights]}")
    log(f"  Nested blend (inner CV avg F1): {best_inner_f1:.4f}")
    log(f"  Nested blend (full OOF): AUC={nested_auc:.6f}, F1={nested_f1:.4f} @ {nested_thr:.2f}")

    # Prefer simpler model if nested doesn't beat equal average meaningfully
    if nested_f1 < equal_f1 + 0.003:
        log(f"  Nested blend improvement < 0.003 F1 — using equal average for simplicity")
        final_oof = equal_oof
        final_test = np.mean(test_arr, axis=0)
        final_auc = equal_auc
        final_f1 = equal_f1
        final_thr = equal_thr
        used_weights = tuple(1.0 / n_models for _ in range(n_models))
    else:
        final_auc = nested_auc
        final_f1 = nested_f1
        final_thr = nested_thr
        used_weights = best_weights

    log(f"  FINAL BLEND: AUC={final_auc:.6f}, F1={final_f1:.4f} @ {final_thr:.2f}")
    return used_weights, final_oof, final_test


# =====================================================================
# STAGE 7.5: STACKING META-LEARNER
# =====================================================================
def stacking_meta_learner(all_oof, all_test, y_train, fold_ids, blend_oof, blend_test):
    """Train a LGB meta-learner on base model OOFs + disagreement features."""
    log("=" * 60)
    log("STAGE 7.5: Stacking meta-learner")
    log("=" * 60)

    oof_stack = np.column_stack(all_oof)
    test_stack = np.column_stack(all_test)
    n_base = oof_stack.shape[1]

    # Disagreement / agreement features
    oof_max = np.max(oof_stack, axis=1, keepdims=True)
    oof_min = np.min(oof_stack, axis=1, keepdims=True)
    oof_std = np.std(oof_stack, axis=1, keepdims=True)
    oof_mean = np.mean(oof_stack, axis=1, keepdims=True)
    oof_range = oof_max - oof_min
    oof_median = np.median(oof_stack, axis=1, keepdims=True)

    test_max = np.max(test_stack, axis=1, keepdims=True)
    test_min = np.min(test_stack, axis=1, keepdims=True)
    test_std = np.std(test_stack, axis=1, keepdims=True)
    test_mean = np.mean(test_stack, axis=1, keepdims=True)
    test_range = test_max - test_min
    test_median = np.median(test_stack, axis=1, keepdims=True)

    # Pairwise differences between all models
    oof_diffs = []
    test_diffs = []
    for i in range(n_base):
        for j in range(i + 1, n_base):
            oof_diffs.append((oof_stack[:, i] - oof_stack[:, j]).reshape(-1, 1))
            test_diffs.append((test_stack[:, i] - test_stack[:, j]).reshape(-1, 1))

    # Products between top models (captures agreement signal)
    oof_prods = []
    test_prods = []
    for i in range(min(n_base, 3)):
        for j in range(i + 1, min(n_base, 4)):
            oof_prods.append((oof_stack[:, i] * oof_stack[:, j]).reshape(-1, 1))
            test_prods.append((test_stack[:, i] * test_stack[:, j]).reshape(-1, 1))

    X_meta_train = np.hstack([oof_stack, oof_max, oof_min, oof_std, oof_mean,
                               oof_range, oof_median] + oof_diffs + oof_prods)
    X_meta_test = np.hstack([test_stack, test_max, test_min, test_std, test_mean,
                              test_range, test_median] + test_diffs + test_prods)

    log(f"  Meta-learner features: {X_meta_train.shape[1]} ({n_base} base + {X_meta_train.shape[1] - n_base} derived)")

    meta_oof = np.zeros(len(y_train))
    meta_test = np.zeros(X_meta_test.shape[0])

    meta_params = {
        "objective": "binary", "metric": "auc", "boosting_type": "gbdt",
        "n_estimators": 500, "learning_rate": 0.02, "num_leaves": 15,
        "max_depth": 4, "min_child_samples": 80,
        "subsample": 0.7, "colsample_bytree": 0.8,
        "reg_alpha": 2.0, "reg_lambda": 10.0,
        "scale_pos_weight": 35.0, "verbose": -1, "n_jobs": -1,
    }

    for fold_i in range(N_FOLDS):
        trn_idx = fold_ids != fold_i
        val_idx = fold_ids == fold_i
        model = lgb.LGBMClassifier(**meta_params)
        model.fit(
            X_meta_train[trn_idx], y_train[trn_idx],
            eval_set=[(X_meta_train[val_idx], y_train[val_idx])],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
        )
        meta_oof[val_idx] = model.predict_proba(X_meta_train[val_idx])[:, 1]
        meta_test += model.predict_proba(X_meta_test)[:, 1]

    meta_test /= N_FOLDS
    meta_auc = roc_auc_score(y_train, meta_oof)
    meta_f1, meta_thr = best_f1_sweep(y_train, meta_oof)
    log(f"  Stacking meta-learner: AUC={meta_auc:.6f}, F1={meta_f1:.4f} @ thr={meta_thr:.2f}")

    blend_f1, _ = best_f1_sweep(y_train, blend_oof)

    if meta_f1 > blend_f1 + 0.002:
        log(f"  Meta-learner improves F1 ({meta_f1:.4f} > {blend_f1:.4f}) — using meta-learner")
        return meta_oof, meta_test, True
    else:
        log(f"  Meta-learner does not improve F1 — keeping blend")
        return blend_oof, blend_test, False


# =====================================================================
# STAGE 8: THRESHOLD STABILITY
# =====================================================================
def threshold_stability(oof_preds, y_train, fold_ids):
    log("=" * 60)
    log("STAGE 8: Threshold stability analysis")
    log("=" * 60)

    fold_thresholds = []
    fold_f1s = []
    fold_aucs = []

    for fold_i in range(N_FOLDS):
        mask = fold_ids == fold_i
        if mask.sum() == 0:
            continue
        auc_i = roc_auc_score(y_train[mask], oof_preds[mask])
        f1_i, thr_i = best_f1_sweep(y_train[mask], oof_preds[mask])
        fold_thresholds.append(thr_i)
        fold_f1s.append(f1_i)
        fold_aucs.append(auc_i)
        log(f"  Fold {fold_i}: AUC={auc_i:.6f}, F1={f1_i:.4f} @ thr={thr_i:.2f}")

    thr_arr = np.array(fold_thresholds)
    iqr = np.percentile(thr_arr, 75) - np.percentile(thr_arr, 25)
    log(f"  Threshold: mean={thr_arr.mean():.3f}, std={thr_arr.std():.3f}, IQR={iqr:.3f}")
    log(f"  AUC: mean={np.mean(fold_aucs):.6f}, std={np.std(fold_aucs):.6f}")
    log(f"  F1: mean={np.mean(fold_f1s):.4f}, std={np.std(fold_f1s):.4f}")

    if iqr > 0.15:
        log("  WARNING: Threshold IQR > 0.15 — threshold is unstable")

    return {
        "fold_thresholds": fold_thresholds,
        "fold_f1s": fold_f1s,
        "fold_aucs": fold_aucs,
        "threshold_mean": float(thr_arr.mean()),
        "threshold_std": float(thr_arr.std()),
        "threshold_iqr": float(iqr),
    }


# =====================================================================
# STAGE 9: HOLDOUT CALIBRATION
# =====================================================================
def calibrate(oof_preds, y_train, fold_ids):
    log("=" * 60)
    log("STAGE 9: Holdout calibration (isotonic)")
    log("=" * 60)

    # Use fold 0 as holdout for evaluation
    holdout_mask = fold_ids == 0
    fit_mask = fold_ids != 0

    # Fit isotonic on folds 1-4
    iso = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
    iso.fit(oof_preds[fit_mask], y_train[fit_mask])

    # Evaluate on fold 0
    raw_holdout = oof_preds[holdout_mask]
    cal_holdout = iso.transform(raw_holdout)

    raw_auc = roc_auc_score(y_train[holdout_mask], raw_holdout)
    cal_auc = roc_auc_score(y_train[holdout_mask], cal_holdout)
    raw_f1, raw_thr = best_f1_sweep(y_train[holdout_mask], raw_holdout)
    cal_f1, cal_thr = best_f1_sweep(y_train[holdout_mask], cal_holdout)

    log(f"  Fold-0 holdout — Raw: AUC={raw_auc:.6f}, F1={raw_f1:.4f}")
    log(f"  Fold-0 holdout — Cal: AUC={cal_auc:.6f}, F1={cal_f1:.4f}")

    use_cal = cal_f1 >= raw_f1
    if use_cal:
        log("  Calibration ACCEPTED (improves or matches F1)")
        # Refit on ALL OOF for final calibrator
        iso_final = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
        iso_final.fit(oof_preds, y_train)
        return iso_final, True
    else:
        log("  Calibration REJECTED (hurts F1)")
        return None, False


# =====================================================================
# STAGE 9.5: GAMMA SHARPENING (post-calibration score separation)
# =====================================================================
def gamma_sharpen(oof_preds, y_train, test_preds):
    """Search for optimal gamma + power-law that maximizes F1 under the evaluator's 100-threshold sweep.

    Transform 1 (gamma): p' = p^g / (p^g + (1-p)^g)
    Transform 2 (power): p' = p^a  (simple power law)
    Transform 3 (beta):  p' = betacdf(p, a, b) (sigmoid-like)
    """
    log("=" * 60)
    log("STAGE 9.5: Gamma sharpening for evaluator alignment")
    log("=" * 60)

    raw_f1, raw_thr = best_f1_sweep(y_train, oof_preds)
    log(f"  Raw OOF F1: {raw_f1:.4f} @ thr={raw_thr:.2f}")

    best_transform = "none"
    best_params = None
    best_f1 = raw_f1

    # Search 1: Gamma transform (fine grid)
    for g in np.arange(0.2, 3.01, 0.02):
        p = np.clip(oof_preds, 1e-6, 1 - 1e-6)
        pg = np.power(p, g)
        sharpened = pg / (pg + np.power(1 - p, g))
        gf1, _ = best_f1_sweep(y_train, sharpened)
        if gf1 > best_f1:
            best_f1 = gf1
            best_transform = "gamma"
            best_params = g

    # Search 2: Simple power transform
    for a in np.arange(0.2, 3.01, 0.02):
        powered = np.power(np.clip(oof_preds, 1e-6, 1), a)
        pf1, _ = best_f1_sweep(y_train, powered)
        if pf1 > best_f1:
            best_f1 = pf1
            best_transform = "power"
            best_params = a

    # Search 3: Shifted sigmoid  p' = 1 / (1 + exp(-k*(p - c)))
    for k in np.arange(5, 30, 1):
        for c in np.arange(0.1, 0.95, 0.05):
            sig = 1.0 / (1.0 + np.exp(-k * (oof_preds - c)))
            sf1, _ = best_f1_sweep(y_train, sig)
            if sf1 > best_f1:
                best_f1 = sf1
                best_transform = "sigmoid"
                best_params = (k, c)

    if best_transform != "none":
        improvement = best_f1 - raw_f1
        log(f"  Best transform: {best_transform}, params={best_params}, F1: {best_f1:.4f} (+{improvement:.4f})")

        if best_transform == "gamma":
            g = best_params
            p_oof = np.clip(oof_preds, 1e-6, 1 - 1e-6)
            pg_oof = np.power(p_oof, g)
            final_oof = pg_oof / (pg_oof + np.power(1 - p_oof, g))
            p_test = np.clip(test_preds, 1e-6, 1 - 1e-6)
            pg_test = np.power(p_test, g)
            final_test = pg_test / (pg_test + np.power(1 - p_test, g))
        elif best_transform == "power":
            a = best_params
            final_oof = np.power(np.clip(oof_preds, 1e-6, 1), a)
            final_test = np.power(np.clip(test_preds, 1e-6, 1), a)
        elif best_transform == "sigmoid":
            k, c = best_params
            final_oof = 1.0 / (1.0 + np.exp(-k * (oof_preds - c)))
            final_test = 1.0 / (1.0 + np.exp(-k * (test_preds - c)))

        return final_oof, final_test, best_params
    else:
        log("  No transform improves F1 — keeping raw scores")
        return oof_preds, test_preds, 1.0


# =====================================================================
# STAGE 10: TIERED WINDOW GENERATION
# =====================================================================
def _compute_iou_arrays(pred_start, pred_end, gt_start, gt_end):
    """Vectorised IoU computation for datetime arrays."""
    inter_s = np.maximum(pred_start, gt_start)
    inter_e = np.minimum(pred_end, gt_end)
    intersection = np.maximum(0, (inter_e - inter_s) / np.timedelta64(1, 'D') + 1)
    union_s = np.minimum(pred_start, gt_start)
    union_e = np.maximum(pred_end, gt_end)
    union = np.maximum(1, (union_e - union_s) / np.timedelta64(1, 'D') + 1)
    return intersection / union


def generate_windows(df, test_scores, txn_dates_df):
    log("=" * 60)
    log("STAGE 10: Tiered window generation (IoU-optimised)")
    log("=" * 60)

    # ---- Load metadata ----
    labels = pd.read_parquet(RAW_DIR / "train_labels.parquet")
    accts = pd.read_parquet(RAW_DIR / "accounts.parquet",
                            columns=["account_id", "freeze_date", "account_opening_date"])

    mules = labels[labels["is_mule"] == 1].merge(accts, on="account_id", how="left")
    mules["flag_dt"] = pd.to_datetime(mules["mule_flag_date"], errors="coerce")
    mules["freeze_dt"] = pd.to_datetime(mules["freeze_date"], errors="coerce")
    mules["open_dt"] = pd.to_datetime(mules["account_opening_date"], errors="coerce")

    has_txn_dates = txn_dates_df is not None and len(txn_dates_df) > 0
    if has_txn_dates:
        txn_dates_df = txn_dates_df.copy()
        txn_dates_df["last_txn_dt"] = pd.to_datetime(txn_dates_df["last_txn_date"], errors="coerce")
        txn_dates_df["first_txn_dt"] = pd.to_datetime(txn_dates_df["first_txn_date"], errors="coerce")
        mules = mules.merge(
            txn_dates_df[["account_id", "last_txn_dt", "first_txn_dt"]],
            on="account_id", how="left",
        )
    else:
        mules["last_txn_dt"] = pd.NaT
        mules["first_txn_dt"] = pd.NaT

    ref_end = pd.Timestamp("2025-06-30T23:59:59")
    valid = mules.dropna(subset=["flag_dt", "open_dt"]).copy()

    # ---- Phase A: Learn freeze-to-flag gap from training ----
    # GT = [opening_date, max(freeze_date, flag_date)]
    gt_start = valid["open_dt"].values.astype("datetime64[ns]")
    gt_end_raw = valid[["freeze_dt", "flag_dt"]].max(axis=1).fillna(valid["flag_dt"])
    gt_end = gt_end_raw.values.astype("datetime64[ns]")

    # Learn median gap for frozen mules: flag_date - freeze_date
    frozen_mules = valid[valid["freeze_dt"].notna()].copy()
    frozen_mules["gap_days"] = (frozen_mules["flag_dt"] - frozen_mules["freeze_dt"]).dt.days
    positive_gaps = frozen_mules.loc[frozen_mules["gap_days"] > 0, "gap_days"]
    median_pos_gap = int(positive_gaps.median()) if len(positive_gaps) > 0 else 0
    pct_flag_after_freeze = (frozen_mules["gap_days"] > 0).mean() * 100
    log(f"  Frozen mules: {len(frozen_mules)}, {pct_flag_after_freeze:.1f}% have flag AFTER freeze")
    log(f"  Median positive gap (flag-freeze): {median_pos_gap} days")

    # Learn median gap for txn-to-flag: flag_date - last_txn_date
    best_txn_offset = 0
    if has_txn_dates:
        txn_mules = valid[valid["last_txn_dt"].notna()].copy()
        txn_mules["txn_gap"] = (txn_mules["flag_dt"] - txn_mules["last_txn_dt"]).dt.days
        if len(txn_mules) > 0:
            median_txn_gap = int(txn_mules["txn_gap"].median())
            log(f"  Median txn-to-flag gap: {median_txn_gap} days ({len(txn_mules)} mules with txn dates)")

    # ---- Phase A2: Grid search for best window-end strategy ----
    # Strategy: for each mule, pred_end = max(freeze_dt + gap, last_txn_dt + offset), capped at ref_end
    # Grid search over (freeze_gap, txn_offset) combinations

    best_iou = 0
    best_freeze_gap = median_pos_gap
    best_txn_offset = 0

    if has_txn_dates:
        has_txn = valid["last_txn_dt"].notna().values
        has_freeze = valid["freeze_dt"].notna().values
        freeze_vals = valid["freeze_dt"].values.astype("datetime64[ns]")
        txn_vals = valid["last_txn_dt"].values.astype("datetime64[ns]")
        open_vals = valid["open_dt"].values.astype("datetime64[ns]")
        ref_end_np = np.datetime64(ref_end)

        for fg in range(0, 301, 10):
            for to in range(0, 101, 5):
                # Compute predicted end for each mule
                pred_end = np.full(len(valid), ref_end_np, dtype="datetime64[ns]")

                # Frozen accounts: freeze + gap
                freeze_est = freeze_vals + np.timedelta64(fg, 'D')
                # Txn-based: last_txn + offset
                txn_est = txn_vals + np.timedelta64(to, 'D')

                # Combine: max of available estimates
                for i in range(len(valid)):
                    candidates = []
                    if has_freeze[i]:
                        candidates.append(freeze_est[i])
                    if has_txn[i]:
                        candidates.append(txn_est[i])
                    if candidates:
                        pred_end[i] = min(max(candidates), ref_end_np)

                ious = _compute_iou_arrays(open_vals, pred_end, gt_start, gt_end)
                mean_iou = np.nanmean(ious)
                if mean_iou > best_iou:
                    best_iou = mean_iou
                    best_freeze_gap = fg
                    best_txn_offset = to

        log(f"  Grid search (with txn dates): freeze_gap={best_freeze_gap}d, txn_offset={best_txn_offset}d, IoU={best_iou:.4f}")
    else:
        # Without txn dates: just search freeze gap
        has_freeze = valid["freeze_dt"].notna().values
        freeze_vals = valid["freeze_dt"].values.astype("datetime64[ns]")
        open_vals = valid["open_dt"].values.astype("datetime64[ns]")
        ref_end_np = np.datetime64(ref_end)

        for fg in range(0, 401, 5):
            pred_end = np.full(len(valid), ref_end_np, dtype="datetime64[ns]")
            freeze_est = freeze_vals + np.timedelta64(fg, 'D')
            for i in range(len(valid)):
                if has_freeze[i]:
                    pred_end[i] = min(freeze_est[i], ref_end_np)

            ious = _compute_iou_arrays(open_vals, pred_end, gt_start, gt_end)
            mean_iou = np.nanmean(ious)
            if mean_iou > best_iou:
                best_iou = mean_iou
                best_freeze_gap = fg

        log(f"  Grid search (metadata only): freeze_gap={best_freeze_gap}d, IoU={best_iou:.4f}")

    # ---- Phase B: Build test windows ----
    # No blank windows — IoU is only scored on actual GT mules, no penalty for extras
    # Providing windows for ALL accounts maximises coverage (960/960)

    test_df = df[df["is_test"] == 1].copy()
    test_df["is_mule_score"] = test_scores

    test_df = test_df.merge(
        accts[["account_id", "freeze_date", "account_opening_date"]],
        on="account_id", how="left", suffixes=("", "_acct"),
    )
    fd_col = "freeze_date_acct" if "freeze_date_acct" in test_df.columns else "freeze_date"
    od_col = "account_opening_date_acct" if "account_opening_date_acct" in test_df.columns else "account_opening_date"

    test_df["freeze_dt"] = pd.to_datetime(test_df[fd_col], errors="coerce")
    test_df["open_dt"] = pd.to_datetime(test_df[od_col], errors="coerce")

    if has_txn_dates:
        test_df = test_df.merge(
            txn_dates_df[["account_id", "last_txn_dt", "first_txn_dt"]],
            on="account_id", how="left",
        )
    else:
        test_df["last_txn_dt"] = pd.NaT
        test_df["first_txn_dt"] = pd.NaT

    starts, ends = [], []
    n_with_window = 0

    for _, row in test_df.iterrows():
        prob = row["is_mule_score"]

        # -- Window START: always opening_date (matches GT start) --
        open_d = row["open_dt"]
        if pd.notna(open_d):
            ws = open_d
        elif pd.notna(row.get("first_txn_dt")):
            ws = row["first_txn_dt"]
        else:
            ws = pd.Timestamp("2020-07-01")

        # -- Window END: use learned offsets --
        freeze_d = row["freeze_dt"]
        last_txn = row.get("last_txn_dt", pd.NaT)

        candidates = []
        if pd.notna(freeze_d):
            candidates.append(freeze_d + pd.Timedelta(days=best_freeze_gap))
        if pd.notna(last_txn):
            candidates.append(last_txn + pd.Timedelta(days=best_txn_offset))

        if candidates:
            we = max(candidates)
        else:
            we = ref_end

        # Cap at ref_end
        we = min(we, ref_end)

        # Score-dependent adjustment: for very low-prob accounts, use wider window
        # For very high-prob accounts, trust the estimate more
        if prob < 0.02:
            # Very unlikely mule — give full span as safety net
            we = ref_end

        # Safety: ensure start < end
        if ws >= we:
            ws = we - pd.Timedelta(days=30)

        starts.append(ws.strftime("%Y-%m-%dT%H:%M:%S"))
        ends.append(we.strftime("%Y-%m-%dT%H:%M:%S"))
        n_with_window += 1

    log(f"  Windows generated: {n_with_window} (all accounts get windows — no IoU penalty for extras)")
    test_df["suspicious_start"] = starts
    test_df["suspicious_end"] = ends
    return test_df[["account_id", "suspicious_start", "suspicious_end"]]


# =====================================================================
# STAGE 11: SUBMISSION WRITER
# =====================================================================
def write_submission(df, test_scores, windows_df):
    log("=" * 60)
    log("STAGE 11: Writing submission")
    log("=" * 60)

    test_df = df[df["is_test"] == 1][["account_id"]].copy()
    test_df["is_mule"] = test_scores

    sub = test_df.merge(windows_df, on="account_id", how="left")
    sub["suspicious_start"] = sub["suspicious_start"].fillna("")
    sub["suspicious_end"] = sub["suspicious_end"].fillna("")
    sub = sub[["account_id", "is_mule", "suspicious_start", "suspicious_end"]]

    # Validate
    test_accounts = pd.read_parquet(RAW_DIR / "test_accounts.parquet")
    expected_count = len(test_accounts)
    actual_count = len(sub)
    n_dupes = sub["account_id"].duplicated().sum()

    log(f"  Row count: {actual_count} (expected: {expected_count})")
    if actual_count != expected_count:
        log(f"  WARNING: Row count mismatch!")
    if n_dupes > 0:
        log(f"  WARNING: {n_dupes} duplicate account_ids!")

    log(f"  is_mule range: [{sub['is_mule'].min():.6f}, {sub['is_mule'].max():.6f}]")
    log(f"  is_mule >= 0.5: {(sub['is_mule'] >= 0.5).sum()}")
    log(f"  Windows present: {(sub['suspicious_start'] != '').sum()}")
    log(f"  Windows blank: {(sub['suspicious_start'] == '').sum()}")

    # Save
    out_path = SUB_DIR / "submission_production.csv"
    sub.to_csv(out_path, index=False)
    # Also save canonical name
    sub.to_csv(SUB_DIR / "submission.csv", index=False)
    log(f"  Saved: {out_path}")
    log(f"  Also saved: {SUB_DIR / 'submission.csv'}")
    return out_path


# =====================================================================
# STAGE 12: METRICS & ROBUSTNESS REPORT
# =====================================================================
def generate_report(oof_preds, y_train, fold_ids, df, feature_cols,
                    av_auc, av_flagged, stability, used_weights,
                    feature_importances, noisy_count, use_cal):
    log("=" * 60)
    log("STAGE 12: Generating metrics & robustness report")
    log("=" * 60)

    final_auc = roc_auc_score(y_train, oof_preds)
    final_f1, final_thr = best_f1_sweep(y_train, oof_preds)
    brier = brier_score_loss(y_train, oof_preds)

    lines = [
        "# HYDRA-MuleNet Production Report",
        "",
        "## OOF Metrics",
        f"- **AUC-ROC**: {final_auc:.6f}",
        f"- **Best F1**: {final_f1:.4f} @ threshold={final_thr:.2f}",
        f"- **Brier Score**: {brier:.6f}",
        "",
        "## Ensemble",
        f"- Models: 3 LightGBM + 1 CatBoost + 1 XGBoost + stacking meta-learner",
        f"- Blend weights: {[f'{w:.2f}' for w in used_weights]}",
        f"- Calibration applied: {use_cal}",
        "",
        "## Confident Learning",
        f"- Method: LGB + LogReg intersection",
        f"- Noisy labels identified: {noisy_count}",
        "",
        "## Adversarial Validation",
        f"- AV AUC: {av_auc:.4f}",
        f"- Flagged features: {av_flagged}",
        "",
        "## Threshold Stability",
        f"- Per-fold thresholds: {[f'{t:.2f}' for t in stability['fold_thresholds']]}",
        f"- Mean: {stability['threshold_mean']:.3f}",
        f"- Std: {stability['threshold_std']:.3f}",
        f"- IQR: {stability['threshold_iqr']:.3f}",
        "",
        "## Per-Fold Metrics",
    ]

    for i, (auc_i, f1_i, thr_i) in enumerate(zip(
        stability["fold_aucs"], stability["fold_f1s"], stability["fold_thresholds"]
    )):
        lines.append(f"- Fold {i}: AUC={auc_i:.6f}, F1={f1_i:.4f}, thr={thr_i:.2f}")

    lines.append("")
    lines.append("## Subgroup AUC")

    train_df = df[df["is_train"] == 1].copy()
    train_df["oof_pred"] = oof_preds

    # Subgroup: account_age quartile
    if "account_age_days" in train_df.columns:
        try:
            train_df["age_q"] = pd.qcut(train_df["account_age_days"], 4, labels=False, duplicates="drop")
            for q in sorted(train_df["age_q"].dropna().unique()):
                mask = train_df["age_q"] == q
                if mask.sum() > 50 and train_df.loc[mask, "is_mule"].nunique() > 1:
                    sg_auc = roc_auc_score(train_df.loc[mask, "is_mule"], train_df.loc[mask, "oof_pred"])
                    lines.append(f"- Account age Q{int(q)}: AUC={sg_auc:.4f} (n={mask.sum()})")
        except Exception:
            pass

    # Subgroup: txn volume quartile
    if "total_txn_count" in train_df.columns:
        try:
            train_df["txn_q"] = pd.qcut(train_df["total_txn_count"], 4, labels=False, duplicates="drop")
            for q in sorted(train_df["txn_q"].dropna().unique()):
                mask = train_df["txn_q"] == q
                if mask.sum() > 50 and train_df.loc[mask, "is_mule"].nunique() > 1:
                    sg_auc = roc_auc_score(train_df.loc[mask, "is_mule"], train_df.loc[mask, "oof_pred"])
                    lines.append(f"- Txn volume Q{int(q)}: AUC={sg_auc:.4f} (n={mask.sum()})")
        except Exception:
            pass

    lines.append("")
    lines.append("## Top-30 Feature Importances")
    if feature_importances:
        for fname, fimp in feature_importances[:30]:
            lines.append(f"- {fname}: {fimp}")

    lines.append("")
    lines.append("## Score Distribution")
    test_df = df[df["is_test"] == 1]
    # Read back submission for score stats
    sub_path = SUB_DIR / "submission_production.csv"
    if sub_path.exists():
        sub = pd.read_csv(sub_path)
        for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
            lines.append(f"- P{p}: {np.percentile(sub['is_mule'], p):.6f}")

    lines.append("")
    lines.append(f"## Features Used: {len(feature_cols)}")
    lines.append("")
    lines.append("## RH-Excluded Features")
    for f in sorted(RH_EXCLUDE):
        lines.append(f"- {f}")

    report_text = "\n".join(lines)
    report_path = REPORT_DIR / "production_report.md"
    report_path.write_text(report_text)
    log(f"  Report saved: {report_path}")

    # Print summary
    log("")
    log("=" * 60)
    log("PRODUCTION PIPELINE SUMMARY")
    log("=" * 60)
    log(f"  OOF AUC:   {final_auc:.6f}")
    log(f"  OOF F1:    {final_f1:.4f} @ {final_thr:.2f}")
    log(f"  Brier:     {brier:.6f}")
    log(f"  AV AUC:    {av_auc:.4f}")
    log(f"  Thr IQR:   {stability['threshold_iqr']:.3f}")
    log(f"  Weights:   {[f'{w:.2f}' for w in used_weights]}")
    log(f"  Cal used:  {use_cal}")
    log(f"  Features:  {len(feature_cols)}")


# =====================================================================
# MAIN
# =====================================================================
def main():
    t_start = time.time()
    log("=" * 60)
    log("HYDRA-MuleNet PRODUCTION PIPELINE")
    log("Single authoritative training + inference entrypoint")
    log("=" * 60)

    # Stage 0
    df = load_data()

    # Stage 1
    txn_dates = load_txn_dates()

    # Stage 2
    df = engineer_features(df)

    # Stage 3
    feature_cols_initial = get_feature_cols(df, av_exclude=None)
    av_auc, av_flagged = adversarial_validation(df, feature_cols_initial)

    # Stage 4
    feature_cols = get_feature_cols(df, av_exclude=av_flagged)

    # Stage 5
    noisy_ids = confident_learning(df, feature_cols)

    # Stage 6
    all_oof, all_test, y_train, fold_ids, feat_imp = train_base_models(df, feature_cols, noisy_ids)

    # Stage 7
    used_weights, final_oof, final_test = nested_blend(all_oof, all_test, y_train)

    # Stage 7.5: Stacking meta-learner
    final_oof, final_test, used_stacking = stacking_meta_learner(
        all_oof, all_test, y_train, fold_ids, final_oof, final_test,
    )

    # Stage 8
    stability = threshold_stability(final_oof, y_train, fold_ids)

    # Stage 9
    calibrator, use_cal = calibrate(final_oof, y_train, fold_ids)
    if use_cal:
        final_test = calibrator.transform(final_test)
        final_oof = calibrator.transform(final_oof)  # for honest report metrics

    # Stage 9.5: Gamma sharpening
    final_oof, final_test, gamma_used = gamma_sharpen(final_oof, y_train, final_test)

    # Stage 10
    windows_df = generate_windows(df, final_test, txn_dates)

    # Stage 11
    write_submission(df, final_test, windows_df)

    # Stage 12
    generate_report(
        final_oof, y_train, fold_ids, df, feature_cols,
        av_auc, av_flagged, stability, used_weights,
        feat_imp, len(noisy_ids), use_cal,
    )

    elapsed = time.time() - t_start
    log(f"\nTotal pipeline time: {elapsed / 60:.1f} minutes")
    log("PIPELINE COMPLETE")


if __name__ == "__main__":
    main()
