# HYDRA-MuleNet: Final Architecture

## Overview

HYDRA-MuleNet is a production mule-account detection system for the RBIH National Fraud Prevention Challenge. It predicts per-account `is_mule` probability and `suspicious_start`/`suspicious_end` temporal windows.

**Primary metric**: AUC-ROC. **Secondary**: best-threshold F1. **Bonus**: Temporal IoU. **Robustness**: RH_Avoidance (penalizes shortcuts on red-herring features).

**Production results** (OOF on 96K training accounts):
- AUC-ROC: 0.9515
- Best F1: 0.7424 @ threshold 0.82
- Brier Score: 0.0224
- Threshold IQR: 0.020 (very stable across folds)

## Production Entrypoint

```
python hydra_mulenet/run_pipeline.py
```

Single file, 1089 lines, ~5 minutes end-to-end. No other scripts need to be run.

**Config**: `hydra_mulenet/configs/production.yaml`

## Pipeline Stages

```
Stage 0   Load cached data           load_data()
Stage 1   Transaction dates          load_txn_dates()
Stage 2   Feature engineering        engineer_features()
Stage 3   Adversarial validation     adversarial_validation()
Stage 4   Feature selection          get_feature_cols()
Stage 5   Confident learning         confident_learning()
Stage 6   Train 3 LGB + 1 CatBoost  train_base_models()
Stage 7   Nested blend               nested_blend()
Stage 8   Threshold stability        threshold_stability()
Stage 9   Holdout calibration        calibrate()
Stage 10  Tiered windows             generate_windows()
Stage 11  Submission writer          write_submission()
Stage 12  Metrics report             generate_report()
```

### Stage 0: Data Loading

Loads pre-computed feature parquets (no raw data access needed):
- `artifacts/features/master_account_table.parquet` — account-level demographics, branch metadata, product info
- `artifacts/features/txn_agg_features.parquet` — transaction aggregates (counts, amounts, counterparties, structuring signals)
- `artifacts/features/temporal_agg_features.parquet` — temporal behavior (monthly patterns, spikes, dormancy)
- `artifacts/cache/fold_assignments.parquet` — pre-computed StratifiedGroupKFold(n=5, group=customer_id)
- `data/raw/train_labels.parquet` — ground truth labels

Optionally merges if available:
- `artifacts/features/graph_dataset.parquet` — network topology features (fan-in/out, reciprocity, concentration)
- `artifacts/features/behavior_scores.parquet` — 13 DuckDB-computed behavior scores

### Stage 1: Transaction Date Loading

Loads `artifacts/cache/account_txn_dates.parquet` if it exists (per-account first/last transaction dates). If missing, the pipeline continues with metadata-only windows. The cache can be generated separately via `python scan_txn_fast.py` (~30 min).

### Stage 2: Feature Engineering

17 interaction features engineered from base features. All are RH-safe (no freeze/status features):

| Family | Features |
|--------|----------|
| Activity ratios | txn_per_age, amt_per_age, cp_per_txn, amt_per_txn, credit_per_debit |
| Balance signals | balance_to_amount, monthly_balance_ratio, balance_consistency |
| Spike detection | txn_spike_ratio, amt_spike_ratio |
| Structuring | structuring_intensity (= near_50k_pct * round_amount_pct) |
| Pass-through | pass_through_x_txn, pass_through_x_cp |
| Temporal regularity | monthly_txn_cv, monthly_amt_cv |
| Density | active_density |
| Product | product_diversity |

If graph features are present, adds: graph_fan_asymmetry, graph_reciprocal_ratio, graph_concentration_x_velocity.

Categorical encoding for: product_family, nomination_flag, kyc_compliant, rural_branch, scheme_code, gender, joint_account_flag, nri_flag, branch_type. **account_status is NOT encoded** (it encodes freeze state = RH7).

### Stage 3: Adversarial Validation

Detects train/test distribution shift:
1. Builds binary target (train=0, test=1)
2. Trains LightGBM (n_est=200, depth=3) with 3-fold StratifiedKFold
3. Computes OOF AUC — threshold for concern is 0.55
4. If AUC > 0.55: inspects top-10 feature importances, auto-flags features NOT in the behavioral core set
5. Behavioral core features (flow, structuring, counterparty, timing) are never auto-excluded

**Last run**: AV AUC = 0.5453 — no meaningful shift detected, no features excluded.

### Stage 4: Feature Selection

Three exclusion layers:

1. **META_EXCLUDE** (35 columns): IDs, dates, labels, strings, raw categoricals
2. **RH_EXCLUDE** (14 features): All freeze-related features + validated red herrings from ablation
3. **AV_EXCLUDE** (dynamic): Features flagged by adversarial validation

Only numeric columns survive. A final freeze-word check catches any leakers.

**Last run**: 90 features selected.

### Stage 5: Cross-Model Confident Learning

Identifies noisy labels using two model families:

- **LightGBM OOF** (5-fold): flags label=1 with pred < 0.10, label=0 with pred > 0.92
- **LogisticRegression OOF** (5-fold, balanced, C=0.1, StandardScaler): flags label=1 with pred < 0.15, label=0 with pred > 0.85

Only labels flagged by **both** models (intersection) are marked noisy. This is more conservative than single-model filtering, reducing false noise identification.

Noisy samples receive sample_weight=0.1 during training (not dropped entirely).

**Last run**: 429 noisy labels identified.

### Stage 6: Base Model Training

Four models, each trained independently with 5-fold CV:

| Model | Type | Key params |
|-------|------|-----------|
| LGB-HighCap | LightGBM | 1200 trees, lr=0.02, 63 leaves, depth=7 |
| LGB-Regularized | LightGBM | 900 trees, lr=0.025, 31 leaves, depth=6, high reg |
| LGB-Deep | LightGBM | 1000 trees, lr=0.02, 127 leaves, depth=8, colsample=0.5 |
| CatBoost | CatBoost | 800 iters, lr=0.03, depth=6, Balanced weights |

All models use:
- Early stopping on validation AUC (patience=80)
- sample_weight=0.1 for noisy labels
- scale_pos_weight=35 (LGB) or auto_class_weights=Balanced (CatBoost)
- Test predictions averaged across 5 folds

### Stage 7: Nested Blend Optimization

Fixes the overfitting problem in retrain_v3.py (which searched ~30K weight combos on fixed OOF):

1. Generates weight grid (step=0.10, min_weight=0.05, 165 combos for 4 models)
2. For each combo: computes blended OOF, then evaluates via 3-fold inner KFold
3. Selects weights with best average inner-validation F1
4. Compares against equal-average baseline
5. If nested blend doesn't beat equal average by > 0.005 F1, uses equal average for simplicity

**Last run**: Equal weights [0.25, 0.25, 0.25, 0.25] selected (CatBoost's genuine diversity meant equal weighting was optimal).

### Stage 8: Threshold Stability Analysis

Per-fold threshold sweep reveals how stable the optimal F1 threshold is across data splits:

| Fold | AUC | F1 | Threshold |
|------|-----|----|-----------|
| 0 | 0.9542 | 0.7510 | 0.88 |
| 1 | 0.9465 | 0.7440 | 0.81 |
| 2 | 0.9493 | 0.7365 | 0.76 |
| 3 | 0.9563 | 0.7495 | 0.80 |
| 4 | 0.9537 | 0.7540 | 0.82 |

IQR = 0.020 (well below 0.15 warning threshold).

### Stage 9: Holdout Calibration

Uses fold 0 as holdout:
1. Fits IsotonicRegression(y_min=0.001, y_max=0.999) on folds 1-4
2. Evaluates on fold 0: compares raw vs calibrated F1
3. Accepts calibration only if calibrated F1 >= raw F1
4. If accepted, refits on all OOF and transforms test scores

**Last run**: Rejected (raw scores already well-calibrated, calibration hurt fold-0 F1).

### Stage 10: Tiered Window Generation

Probability-gated windows with IoU optimization:

**Phase A — Offset learning** (on training mules):
- Grid searches offset in [0, 200] step 5: end_date = max(freeze_date, last_txn_date + offset)
- Maximizes mean training IoU against ground truth [opening_date, max(freeze_date, flag_date)]

**Phase B — Test window assignment**:
| Probability | Tier | Window strategy |
|------------|------|-----------------|
| < 0.05 | Blank | Empty strings (no window) |
| 0.05 - 0.30 | Conservative | opening_date → freeze_date or ref_end |
| >= 0.30 | Full | opening_date → max(freeze_date, last_txn + offset) |

Safety: if start >= end, pushes start back 30 days. All end dates capped at 2025-06-30.

**Last run**: 51,015 blank, 8,925 conservative, 4,122 full.

### Stage 11: Submission Writer

Validates and writes:
- Row count matches test_accounts.parquet
- No duplicate account_ids
- is_mule values in [0, 1]
- Timestamps well-formed where present

Saves to both `submission_production.csv` and `submission.csv`.

### Stage 12: Metrics Report

Generates `artifacts/reports/production_report.md` with:
- OOF metrics (AUC, F1, Brier)
- Ensemble config and weights
- CL noise statistics
- AV results
- Threshold stability
- Per-fold AUC/F1
- Subgroup AUC (account age quartiles, transaction volume quartiles)
- Top-30 feature importances
- Test score distribution (P1-P99)
- Feature count and RH exclusion list

## Red Herring Defense

14 features permanently excluded (`RH_EXCLUDE`):

| Feature | Why excluded |
|---------|-------------|
| was_frozen, is_frozen, ever_frozen, freeze_duration | RH7: freeze status encodes the label (frozen accounts ≈ flagged mules) |
| frozen_x_passthrough, frozen_x_structuring, frozen_x_spike | Interaction terms that propagate freeze leakage |
| account_status_enc | Encodes "active" vs "frozen" — same leakage as is_frozen |
| days_since_kyc | Ablation showed removal improves AUC/F1 |
| branch_turnover, branch_asset_size | Branch-level shortcuts unstable on private test |
| avg_monthly_cp | Redundant with n_counterparties, adds noise |
| weekend_txn_pct | Ablation showed removal improves F1 |
| customer_pin | Non-behavioral metadata |

Additionally, adversarial validation can dynamically exclude distribution-shifted features (none flagged in last run).

## Top-10 Features

By LightGBM gain importance:

1. **n_counterparties** (715) — counterparty diversity
2. **account_age_days** (670) — account maturity
3. **active_density** (669) — active_days / active_span_days
4. **active_span_days** (662) — timespan of activity
5. **std_monthly_cp** (580) — counterparty volatility
6. **large_txn_pct** (540) — % of large transactions
7. **max_monthly_cp** (528) — peak counterparty month
8. **active_days** (489) — total unique active days
9. **monthly_txn_cv** (461) — transaction count coefficient of variation
10. **night_txn_pct** (442) — % of nighttime transactions

## Data Flow

```
data/raw/accounts.parquet ─────────┐
data/raw/train_labels.parquet ─────┤
artifacts/features/*.parquet ──────┼── load_data() ── engineer_features()
artifacts/cache/fold_assignments ──┤       │
artifacts/cache/account_txn_dates ─┘       ▼
                                    adversarial_validation()
                                           │
                                    get_feature_cols()
                                           │
                                    confident_learning()
                                           │
                                    train_base_models()
                                           │
                                    ┌──────┴──────┐
                                    │ 4 OOF arrays │
                                    │ 4 test arrays│
                                    └──────┬──────┘
                                           │
                                    nested_blend()
                                           │
                                    threshold_stability()
                                           │
                                    calibrate() [conditional]
                                           │
                                    generate_windows()
                                           │
                                    write_submission()
                                           │
                                    generate_report()
                                           │
                              ┌─────────────┴──────────────┐
                              │                            │
              submission_production.csv         production_report.md
```

## Cross-Validation Strategy

StratifiedGroupKFold with 5 folds, grouping by `customer_id`:
- Ensures no customer appears in both train and validation within a fold
- Prevents customer-level leakage (some customers have multiple accounts)
- Stratified on `is_mule` to maintain ~1:35 class ratio per fold
- Pre-computed in `artifacts/cache/fold_assignments.parquet`

## Subgroup Robustness

Minimum AUC gap across quartiles:

| Subgroup | Q0 AUC | Q1 AUC | Q2 AUC | Q3 AUC | Gap |
|----------|--------|--------|--------|--------|-----|
| Account age | 0.9565 | 0.9412 | 0.9491 | 0.9531 | 0.015 |
| Txn volume | 0.9606 | 0.9449 | 0.9429 | 0.9405 | 0.020 |

All subgroups above 0.94 AUC — no catastrophic degradation.

## Repository Layout

```
hydra_mulenet/
├── run_pipeline.py              ← PRODUCTION ENTRYPOINT (1089 lines)
├── scan_txn_fast.py             ← Optional: generate txn date cache
├── configs/
│   └── production.yaml          ← All hyperparameters
├── artifacts/
│   ├── features/                ← Pre-computed feature parquets
│   ├── cache/                   ← Fold assignments, txn dates
│   ├── oof/                     ← OOF predictions
│   ├── preds/                   ← Test predictions
│   ├── submissions/             ← Final CSV submissions
│   └── reports/                 ← Production report
├── data/                        ← Library code (canonical.py, splits.py)
├── features/                    ← Library code (behavior_signals.py, graph_features.py)
├── models/                      ← Dead code (fusion.py, rh_shield.py, etc.)
├── evaluation/                  ← Dead code (evaluator.py, etc.)
├── core/                        ← Dead code (pipeline.py)
├── retrain_v2.py                ← Superseded
├── retrain_v3.py                ← Superseded
├── ARCHITECTURE_AUDIT.md        ← Full code audit
└── FINAL_ARCHITECTURE.md        ← This document
```

## Dead Code (not used by production)

| Module | Status | Reason |
|--------|--------|--------|
| `models/fusion.py` | DEAD | Train-test rank normalization leakage bug |
| `models/rh_shield.py` | DEAD | In-sample prediction bug, test-time placeholder |
| `models/static_backbone.py` | DEAD | Never imported by run_pipeline.py |
| `models/graph_branch.py` | DEAD | Stub — no forward() implementation |
| `models/event_encoder.py` | DEAD | Stub — placeholder BiGRU |
| `core/pipeline.py` | DEAD | 1900+ lines, never imported |
| `evaluation/evaluator.py` | DEAD | Not called by pipeline |
| `features/calendar_features.py` | DEAD | Stub — 72x120 day-level features |
| `features/event_features.py` | DEAD | Stub — 28x200 event features |

## Improvements Over retrain_v3.py

| Dimension | retrain_v3.py | run_pipeline.py |
|-----------|--------------|-----------------|
| Blend weight search | Fixed OOF, ~30K combos, overfits | 3-fold inner CV, 165 combos |
| Confident learning | Single LGB model | LGB + LogReg intersection |
| Model diversity | 3 LGBMs | 3 LGBMs + 1 CatBoost |
| Adversarial validation | None | Auto-detect shifted features |
| Calibration | None | Holdout isotonic (accepted only if helps) |
| Window gating | All accounts get windows | Tiered: blank/conservative/full |
| Threshold analysis | None | Per-fold stability with IQR |
| Subgroup robustness | None | Account age + txn volume quartile AUC |
| Metrics report | None | Full production_report.md |
| AUC | 0.9474 | 0.9515 |
| F1 | ~0.73 | 0.7424 |

## Future Work (not implemented, potential lifts)

1. **Transaction date cache**: Run `scan_txn_fast.py` to generate per-account txn dates (~30 min). Would improve window IoU by enabling offset-optimized end dates.
2. **Graph features**: Run `features/graph_features.py` to generate `graph_dataset.parquet`. Pipeline will auto-merge + create graph interaction features.
3. **Behavior scores**: Run `features/behavior_signals.py` to generate `behavior_scores.parquet`. Adds 13 DuckDB-computed behavioral signals.
4. **XGBoost**: Available (installed) but not added to ensemble. Would add a 5th model for more diversity.
5. **Multi-horizon features** (7d/30d/90d transaction windows): Requires additional transaction scans.
