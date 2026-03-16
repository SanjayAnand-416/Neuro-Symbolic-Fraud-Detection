# HYDRA-MuleNet: Complete Architecture Audit & Improvement Roadmap

**Date**: 2026-03-16
**Target**: RBIH National Fraud Prevention Challenge — Mule Account Detection
**Repository**: `hydra_mulenet/`

---

## SECTION 1 — What Is Already Implemented

### Repository Map

```
hydra_mulenet/
├── core/
│   ├── config.py          # HydraConfig (YAML loader)
│   ├── pipeline.py        # 20-stage HydraPipeline orchestrator (1900+ lines)
│   ├── checkpoint.py      # Stage-level checkpoint/resume
│   ├── logger.py          # HydraLogger
│   └── self_heal.py       # Corrupt-cache detection + auto-retry
├── data/
│   ├── ingestion.py       # Raw parquet loader
│   ├── canonical.py       # DuckDB master-view builder (accounts+customers+branch+labels)
│   └── splits.py          # StratifiedGroupKFold (customer_id groups, 5 folds)
├── features/
│   ├── static_features.py    # 150+ account-level static features
│   ├── calendar_features.py  # 72 features × 120 days per account (dense tensor)
│   ├── event_features.py     # 28 features × 200 txns per account (event tensor)
│   ├── graph_features.py     # ~89 graph/topology features (DuckDB + NetworkX)
│   └── behavior_signals.py   # 13 mule-behavior scores + 2 meta-features
├── models/
│   ├── static_backbone.py    # Branch A: LGB+XGB+CB blend (0.5/0.3/0.2)
│   ├── daily_temporal.py     # Branch B: TFTLite (PyTorch) / LGB fallback
│   ├── event_encoder.py      # Branch C: BiGRU (PyTorch) / LGB fallback
│   ├── graph_branch.py       # Branch D: LGB on graph features
│   ├── rh_shield.py          # Branch E: LGBMRegressor with soft labels
│   └── fusion.py             # Meta-learner: LGB on ~27 fusion features
├── localization/
│   ├── interval_decoder.py   # 5-stage suspicious window decoder
│   ├── curves.py             # Suspiciousness curve generator
│   └── plausibility.py       # Duration-prior enforcement
├── evaluation/
│   ├── metrics.py            # AUC, F1 sweep, temporal IoU
│   ├── validation.py         # Per-fold stability, Brier/ECE calibration
│   ├── robustness.py         # 7 RH-proxy fairness checks
│   └── reports.py            # Markdown report generation
├── optimization/
│   └── multi_objective.py    # Randomized multi-objective search (AUC+F1+IoU)
├── configs/
│   ├── default.yaml          # Standard (LGB 900, hidden=64)
│   ├── heavy.yaml            # High-capacity (LGB 1500, hidden=128)
│   └── fallback.yaml         # Safe/minimal (LGB 500, no PyTorch/NetworkX)
├── retrain_v2.py             # 2-model LGB + frozen OOF stacking + gamma
├── retrain_v3.py             # 3-model diverse LGB, RH7-clean, no gamma
├── generate_submission_v2.py # Gamma 2.0 + IoU grid-search windows
├── generate_submission_v3.py # Gamma 1.5 + IoU grid-search windows
├── gen_sub_quick.py          # Quick metadata-based windows
├── improve_windows.py        # GT=[opening_date, max(freeze, flag)] strategy
├── fix_iou.py                # IoU-optimized windows via training simulation
├── fix_windows_v2.py         # Simple opening_date → freeze_date windows
├── scan_txn_dates.py         # Incremental per-account first/last txn scanner
├── scan_txn_fast.py          # Fast version of above
├── artifacts/                # All outputs (features, models, OOF, preds, submissions)
└── logs/hydra.log
```

### True Architecture (from code, not hypothesis)

```
RAW PARQUETS (accounts, customers, demographics, product_details,
              branch, customer_account_linkage, transactions×396 files,
              train_labels, test_accounts)
  │
  ├─[Stage 2]─→ Canonical Master View (DuckDB 9-table join)
  │              → master_account_table.parquet
  │
  ├─[Stage 3]─→ StratifiedGroupKFold (customer_id groups, 5 folds)
  │              → fold_assignments.parquet
  │
  ├─[Pipeline]─→ Chunked txn aggregation (file-by-file)
  │              → txn_agg_features.parquet
  │              → temporal_agg_features.parquet
  │
  ├─[Stage 8]─→ Static Backbone (LGB+XGB+CB blend)
  │              → static_oof.parquet, static_test.parquet
  │              → fold_0..4.pkl
  │
  ├─[Stage 9]─→ Temporal Branch (LGB on monthly stats)
  │              → temporal_oof.parquet, temporal_test.parquet
  │
  ├─[Stages 10-12]─→ Event / Graph / RH-Shield (STUBS — not producing output)
  │
  ├─[Stage 13]─→ Fusion Meta-Learner (LGB on ~27 features from branch OOFs)
  │              → fusion_oof.parquet, fusion_test.parquet
  │              → Calibration selection (identity/isotonic/Platt/temp/gamma)
  │
  ├─[Stage 14]─→ Interval Localization (STALLED — I/O timeout)
  │              → test_windows.parquet (partial)
  │
  └─[Stage 18]─→ Submission Writer
                 → submission.csv
```

### Current Model Inventory

| Model | Type | Target | Feature Set | CV | OOF | Calibration | Output |
|-------|------|--------|------------|-----|-----|-------------|--------|
| Static Backbone | LGB+XGB+CB | is_mule | 150+ static+txn_agg | 5-fold SGKFold | Yes | Via fusion | is_mule prob |
| Temporal Branch | LGB | is_mule | 16 monthly stats | 5-fold SGKFold | Yes | Via fusion | is_mule prob |
| Event Encoder | BiGRU/LGB | is_mule | 28×200 event tensor | 5-fold SGKFold | **STUB** | — | — |
| Graph Branch | LGB | is_mule | ~89 graph feats | 5-fold SGKFold | **STUB** | — | — |
| RH Shield | LGBMRegressor | is_mule (soft) | Static + 11 augmented | 5-fold SGKFold | **STUB** | — | — |
| Fusion | LGB meta-learner | is_mule | ~27 branch OOF features | 5-fold SGKFold | Yes | 5 methods compared | is_mule prob |
| retrain_v3 | 3× diverse LGB | is_mule | Static feats − RH_EXCLUDE | 5-fold SGKFold | Yes | None (evaluator sweeps) | is_mule prob |

### Current Performance (OOF)

| Branch | AUC-ROC | Best F1 | Optimal Threshold |
|--------|---------|---------|-------------------|
| Static | 0.9474 | 0.6793 | 0.56 |
| Temporal | 0.9167 | 0.4914 | 0.86 |
| **Fusion** | **0.9513** | **0.7286** | **0.86** |

### Current Feature Inventory

| Family | Prefix | Count | Source Module |
|--------|--------|-------|--------------|
| Account Demographics | — | ~15 | `canonical.py` |
| Account Age/Dates | — | ~8 | `canonical.py` |
| Product Portfolio | — | ~6 | `canonical.py` |
| Branch Attributes | — | ~5 | `canonical.py` |
| Transaction Volume/Velocity | `vol_` | ~12 | `pipeline.py` (txn_agg) |
| Credit/Debit Asymmetry | — | ~8 | `pipeline.py` (txn_agg) |
| Structuring Indicators | `struct_` | ~8 | `pipeline.py` + `behavior_signals` |
| Pass-Through/Latency | — | ~4 | `pipeline.py` + `behavior_signals` |
| Monthly Temporal Stats | — | ~16 | `pipeline.py` (temporal_agg) |
| Behavior Scores (13 patterns) | — | 15 | `behavior_signals.py` |
| Retrain Interaction Features | — | ~25 | `retrain_v3.py` |
| Calendar Day-Level (STUB) | `vol_`/`flow_`/`struct_`/`cp_`/`temp_`/`dorm_`/`chgeo_`/`bal_` | 72×120 | `calendar_features.py` |
| Event Sequence (STUB) | — | 28×200 | `event_features.py` |
| Graph/Network (STUB) | `graph_` | ~89 | `graph_features.py` |
| RH-Shield Augmented (STUB) | — | 11 | `rh_shield.py` |

### Detailed Feature Groups

#### Static/Demographic Features (~15)
From `canonical.py` master view join:
- `account_age_days`, `customer_age_years`, `relationship_tenure_days`
- `days_since_mobile_update`, `days_since_kyc`
- `gender`, `branch_type`, `product_family`, `scheme_code`
- `branch_employee_count`, `branch_size_bucket`

#### Transaction Volume/Velocity (~12)
From `pipeline.py:_build_txn_aggregates`:
- `total_txn_count`, `total_amount`, `avg_amount`, `std_amount`, `median_amount`
- `active_days`, `active_span_days`, `txn_per_day`
- `amount_cv`, `large_txn_count`, `large_txn_pct`

#### Credit/Debit Asymmetry (~8)
- `credit_count`, `debit_count`, `credit_amount`, `debit_amount`
- `credit_debit_ratio`, `pass_through_ratio`, `net_flow`, `fan_asymmetry`

#### Structuring Indicators (~8)
- `near_50k_count`, `near_50k_pct`, `round_amount_count`, `round_amount_pct`
- `struct_near_50k_rate`, `struct_round_rate`, `struct_structuring_score`
- `structuring_intensity` (interaction)

#### Monthly Temporal Stats (~16)
From `pipeline.py:_build_temporal_agg`:
- `n_active_months`, `avg_monthly_txn`, `std_monthly_txn`, `max_monthly_txn`
- `avg_monthly_amount`, `std_monthly_amount`, `max_monthly_amount`
- `avg_monthly_cp`, `max_monthly_cp`, `std_monthly_cp`
- `avg_cr_dr_ratio`, `near_50k_rate`, `round_rate`
- `txn_spike`, `amt_spike`

#### Behavior Scores (15)
From `behavior_signals.py`:
1. `dormant_activation` — reactivation after 30+ day gap
2. `structuring` — near-50K + round amount blend
3. `rapid_pass_through` — high pass-through + velocity
4. `fan_in_fan_out` — min(in-degree, out-degree) concentration
5. `geographic_anomaly` — placeholder (branch pin null check only)
6. `new_account_high_value` — young account + high volume
7. `income_mismatch` — total_amount vs avg_balance ratio
8. `post_mobile_change_spike` — mobile-change recency × velocity
9. `round_amount` — round percentage threshold
10. `layered_subtle` — pass-through + low CV (consistent amounts)
11. `salary_cycle_exploit` — month-boundary transaction concentration
12. `branch_collusion` — branch-level mule rate from training labels
13. `mcc_amount_anomaly` — per-MCC coefficient-of-variation
14. `max_behavior_score` (meta)
15. `n_behaviors_triggered` (meta)

#### Interaction Features (~25)
From `retrain_v3.py:engineer_features`:
- `txn_per_age`, `amt_per_age`, `cp_per_txn`, `amt_per_txn`
- `credit_per_debit`, `balance_to_amount`, `monthly_balance_ratio`
- `balance_consistency`, `txn_spike_ratio`, `amt_spike_ratio`
- `structuring_intensity`, `structuring_count`
- `pass_through_x_txn`, `pass_through_x_cp`
- `monthly_txn_cv`, `monthly_amt_cv`, `monthly_cp_cv`
- `active_density`, `idle_ratio`
- `product_diversity`, `branch_size_ratio`

#### Calendar Day-Level (72 per day × 120 days) — STUB, NOT ACTIVE
Eight sub-families of 8 features each:
- **Volume**: `vol_txn_count`, `vol_log1p_amount`, `vol_roll7_mean_txn`, `vol_roll7_std_txn`, `vol_roll7_mean_amt`, `vol_roll7_std_amt`, `vol_zscore_txn`, `vol_zscore_amt`
- **Flow Balance**: `flow_credit`, `flow_debit`, `flow_pass_through_ratio`, `flow_net`, `flow_drain_intensity`, `flow_credit_debit_ratio`, `flow_net_7d_sum`, `flow_reversal_flag`
- **Structuring**: `struct_near_50k`, `struct_near_50k_rate`, `struct_round`, `struct_round_rate`, `struct_roll14_near50k`, `struct_roll14_round`, `struct_amount_entropy`, `struct_structuring_score`
- **Counterparty**: `cp_unique`, `cp_new_flag`, `cp_concentration`, `cp_fan_ratio`, `cp_roll7_unique`, `cp_acceleration`, `cp_diversity`, `cp_burst_new`
- **Temporal Rhythm**: `temp_night_rate`, `temp_weekend_rate`, `temp_sin_dow`, `temp_cos_dow`, `temp_sin_dom`, `temp_cos_dom`, `temp_activity_flag`, `temp_hour_entropy_proxy`
- **Dormancy**: `dorm_days_since_last`, `dorm_reactivation_flag`, `dorm_reactivation_intensity`, `dorm_density_7d`, `dorm_density_30d`, `dorm_streak_len`, `dorm_break_magnitude`, `dorm_is_first_30d`
- **Channel/Geo**: `chgeo_unique_channels`, `chgeo_channel_entropy`, `chgeo_unique_mcc`, `chgeo_mcc_novelty`, `chgeo_ip_count_proxy` (placeholder), `chgeo_geo_available` (placeholder), `chgeo_channel_shift`, `chgeo_mcc_diversity`
- **Balance**: `bal_change`, `bal_volatility`, `bal_drawdown` (placeholders=0), `bal_turnover_ratio`, `bal_intraday_range`, `bal_range_ratio`, `bal_max_single_ratio`, `bal_volume_spike`

#### Event Sequence (28 per txn × 200 txns) — STUB, NOT ACTIVE
- `amount`, `log1p_amount`, `is_credit`, `is_debit`, `channel_encoded`, `mcc_bucket`
- `inter_arrival_secs`, `log_inter_arrival`, `amount_zscore`
- `is_round`, `is_near_50k`, `is_large`
- `counterparty_frequency`, `counterparty_is_new`
- `hour_sin`, `hour_cos`, `day_sin`, `day_cos`
- `cumulative_daily_amount`, `daily_rank`
- `balance_after`, `balance_change_pct`, `amount_vs_mean_ratio`
- `sequence_position`, `gap_flag`, `is_weekend`, `is_night`, `burst_flag`

#### Graph/Network (~89) — STUB, NOT ACTIVE
- **Edge features**: `total_unique_cp`, `fan_in_degree`, `fan_out_degree`, `reciprocal_cp_count`, `max_edge_concentration`, `edge_amount_cv`, etc. (14 features)
- **Account-level graph stats**: `top3_cp_concentration`, `top5_cp_concentration`, `cp_diversity`, `cp_entropy` (5 features)
- **NetworkX topology**: `graph_degree`, `graph_weighted_degree`, `graph_2hop_reach`, `graph_3hop_reach`, `pagerank`, `betweenness_centrality`, `eigenvector_centrality`, `community_id`, `community_size`, `intra_community_edge_ratio`, etc. (15 features)
- **Temporal graph evolution**: `avg_cp_growth_rate`, `max_cp_growth_rate`, `edge_count_cv`, `active_months`, `recent_cp_fraction`, etc. (7 features)

#### RH-Shield Augmented (11) — STUB, NOT ACTIVE
- 6 pairwise absolute differences between branch OOF predictions
- `max`, `min`, `std`, `mean` of branch predictions
- `rh_suspicion` score

#### Red-Herring Excluded Features (RH_EXCLUDE)
```python
RH_EXCLUDE = {
    'was_frozen', 'is_frozen', 'ever_frozen', 'freeze_duration',
    'frozen_x_passthrough', 'frozen_x_structuring', 'frozen_x_spike',
    'account_status_enc',
    'days_since_kyc',
    'branch_turnover',
    'branch_asset_size',
    'avg_monthly_cp',
    'weekend_txn_pct',
    'customer_pin',
}
```

---

## SECTION 2 — What Is Strong in the Current Design

### Helping AUC (0.9513)

1. **Proper CV grouping** — `StratifiedGroupKFold` by `customer_id` prevents customer-level leakage across folds. This is a non-trivial and correct design choice (`data/splits.py`).
2. **Leakage-safe transaction cutoff** — Mule accounts' transactions are cut at `mule_flag_date`, preventing future-transaction leakage in positive training examples (`data/canonical.py:269-512`).
3. **RH7 exclusion in v3** — Removing freeze/status features eliminates a shortcut that correlates on public but fails privately (`retrain_v3.py:30-43`).
4. **Multi-model diversity** — Three LGB configs with different capacity/regularization profiles in `retrain_v3` provide some ensemble benefit.
5. **Behavior score features** — Capture domain-specific mule signals (dormancy, structuring, pass-through, fan-in/fan-out) as engineered scores (`features/behavior_signals.py`).
6. **High scale_pos_weight (35)** — Appropriate for the ~1:35 class imbalance.

### Helping F1 (0.7286)

1. **101-point threshold sweep** matching the evaluator's behavior (`retrain_v3.py`).
2. **Blend weight grid search** (`retrain_v3.py:284-304`) optimizing F1 directly.
3. **Confident learning** downweights noisy labels, reducing FP/FN from mislabeling (`retrain_v3.py:153-201`).

### Helping Temporal IoU

1. **GT-aware window formula**: `[opening_date, max(freeze_date, flag_date)]` — discovered via training-data analysis (`improve_windows.py`).
2. **Multiple window strategies** explored and compared (`fix_iou.py`, `fix_windows_v2.py`, `gen_sub_quick.py`).
3. **Median gap estimation** from training mules for test extrapolation.

---

## SECTION 3 — What Is Weak or Risky

### Critical Failure Modes

#### 1. TRAIN-TEST LEAKAGE IN FUSION (`fusion.py:110-117`)

Rank normalization is computed on **combined train+test** data before splitting:

```python
combined = np.vstack([oofs, tests])
ranks = _rankdata(combined[:, col])
```

This is **transductive leakage** — the rank of every training sample depends on test-set distribution. This inflates the fusion OOF AUC by an unknown amount. The reported 0.9513 fusion AUC may be optimistic.

#### 2. THREE BRANCHES ARE STUBS (Event, Graph, RH-Shield)

Stages 10-12 produce no artifacts. The fusion meta-learner currently only stacks 2 real signals (Static + Temporal). The ~27 fusion features from 5 branches degenerate to ~11 features from 2 branches, with the remaining filled by placeholders (0.5 or 0.0). This means the fusion learner is fitting on partially-informative features — some features are constant across all samples.

#### 3. BLEND WEIGHT OVERFITTING (`retrain_v3.py:288-301`)

The self-blend weight search tests ~300 weight combinations × 101 thresholds = ~30,000 evaluations on a fixed OOF set. No nested CV or holdout for the blending step. The selected blend weights and threshold may overfit.

#### 4. CALIBRATION EVALUATED ON TRAINING DATA (`fusion.py`)

Isotonic regression fit on OOF predictions and evaluated on the same OOF predictions. Being non-parametric, it can interpolate the training points, giving optimistically biased calibration metrics.

#### 5. RH-SHIELD TEST-TIME PLACEHOLDERS (`rh_shield.py:252-258`)

When branch predictions are missing at test time, augmented features are filled with 0.5 — creating a train/test distribution shift for 11 features.

#### 6. INTERVAL LOCALIZATION STALLED

Stage 14 has failed repeatedly (type errors, I/O timeouts, logger bugs). The current submission likely has empty or partial windows.

#### 7. IN-SAMPLE PREDICTIONS FOR LABEL DENOISING (`rh_shield.py:181-185`)

Strategy 5 ensemble denoising trains three LGBMs on full `X_train` and then predicts **on the same** `X_train`. These in-sample predictions are overconfident, making the 0.05 label-flipping threshold too conservative and Strategy 5 largely ineffective.

#### 8. TRAIN/EVAL OBJECTIVE MISMATCH (`rh_shield.py:274,290-293`)

`LGBMRegressor` with `objective="binary"` is trained on soft (smoothed) labels but early stopping monitors AUC against hard labels. This mismatch can cause early stopping to fire prematurely.

### Overfitting Risks

- **`scheme_code` / `product_family` encoding** — high-cardinality categoricals that can memorize public-set patterns.
- **`branch_collusion` behavior signal** — computed from training-set mule rates per branch. If public/private branch distributions differ, this is a shortcut.
- **`pin_mismatch_flag`** — may be a dataset artifact, not a genuine signal.
- **`customer_pin`** — was excluded in v3's `RH_EXCLUDE`, correctly.
- **Temporal branch threshold at 0.86** — extremely high, suggesting the temporal model's scores cluster near 1.0 for positives and near 0.0 for negatives, which could indicate overfitting or a degenerate score distribution.

### CV / Thresholding Issues

- The stable-threshold plateau method in `fusion.py` is sound in principle but uses an ad-hoc composite score that over-weights F1 vs AUC.
- `retrain_v3` optimizes blend weights for F1 (not AUC), potentially sacrificing ranking quality.
- There is no adversarial validation to detect public/private distribution shift.

### Interval Decoder Issues

| Priority | File | Issue |
|----------|------|-------|
| HIGH | `interval_decoder.py:160-161` | Top-20 heuristic for candidate starts can miss optimal intervals with gradual onsets |
| HIGH | `interval_decoder.py:378-379` | Off-by-one in timestamp conversion (`ref - lookback_days` instead of `ref - (lookback_days - 1)`) |
| MEDIUM | `interval_decoder.py:201-226` | Merge loop mutates interval bounds while iterating, potentially producing invalid merges |
| MEDIUM | `interval_decoder.py:95-106` | Stage 4 (probability boundary) and Stage 4b (gradient boundary) can undo each other |
| LOW | `plausibility.py:65-78` | Symmetric expansion/shrinkage ignores curve values, may include clean days |
| LOW | `plausibility.py:87-89` | Sanity check can produce 1-day interval that violates `min_days` prior |
| LOW | `curves.py:37-43` | Start/end boundary probabilities fused additively into suspiciousness curve (semantic mismatch) |

---

## SECTION 4 — Top 10 Improvements Ranked by Expected Impact

### 1. Fix Fusion Rank-Normalization Leakage

**Why**: Train-test leakage inflates OOF metrics. Fixing this gives honest evaluation and may reveal the fusion is weaker than thought — or stronger (if the model learns to rely on non-leaky features).

**Helps**: AUC (honest estimate), Robustness

**Difficulty**: Low

**File**: `models/fusion.py:110-117`

**Fix**: Compute ranks on train only, then rank-transform test independently using `searchsorted`.

---

### 2. Activate Graph Branch (Stage 11)

**Why**: Graph features (~89 features including PageRank, betweenness, community detection, fan-in/fan-out degree, counterparty concentration) are already fully implemented in `features/graph_features.py` but the model branch is a stub. Graph/network features are among the strongest signals for mule detection (fan-in/fan-out, pass-through chains, community structure).

**Helps**: AUC (+0.01-0.03 expected), F1

**Difficulty**: Medium (code exists, need to debug integration with pipeline)

**Files**: `core/pipeline.py` (Stage 11 integration), `models/graph_branch.py`, `features/graph_features.py`

---

### 3. Adversarial Validation for Public/Private Drift

**Why**: No mechanism to detect which features are public-specific shortcuts. Red herrings will degrade private-set performance silently.

**Helps**: Robustness (primary), AUC (indirect — removes brittle features)

**Difficulty**: Low

**Files**: New function in `retrain_v3.py` or `evaluation/robustness.py`

**Implementation**:

```python
def adversarial_validation(X_train, X_test, feature_names):
    """Train classifier to distinguish train vs test;
    features with high importance are distribution-shifted."""
    y_av = np.concatenate([np.zeros(len(X_train)), np.ones(len(X_test))])
    X_av = np.vstack([X_train, X_test])
    av_model = lgb.LGBMClassifier(n_estimators=200, max_depth=3)
    av_model.fit(X_av, y_av)
    av_auc = roc_auc_score(y_av, av_model.predict_proba(X_av)[:, 1])
    # AUC >> 0.5 means distribution shift; check top features
    importances = dict(zip(feature_names, av_model.feature_importances_))
    return av_auc, sorted(importances.items(), key=lambda x: -x[1])[:20]
```

---

### 4. Nested CV for Blend Weight Optimization

**Why**: The current grid search over ~30K weight/threshold combos on a fixed OOF set overfits.

**Helps**: F1 (honest), AUC (honest), Robustness

**Difficulty**: Low-Medium

**File**: `retrain_v3.py:284-301`

**Fix**: Use 2-fold or 3-fold split of the OOF predictions for blend weight selection:

```python
from sklearn.model_selection import KFold
blend_kf = KFold(n_splits=3, shuffle=True, random_state=99)
for blend_trn, blend_val in blend_kf.split(y_train):
    # search weights on blend_trn, evaluate on blend_val
    # average best weights across outer folds
```

---

### 5. Activate Event Encoder (Stage 10)

**Why**: Transaction-level event sequences (28 features × 200 most recent txns) capture fine-grained behavioral signals (burst patterns, inter-arrival anomalies, structuring sequences) that account-level aggregates miss. The BiGRU architecture and event feature builder are fully implemented.

**Helps**: AUC (+0.005-0.02 expected), F1, Temporal IoU (via step-level predictions)

**Difficulty**: Medium-High (PyTorch dependency, GPU recommended)

**Files**: `core/pipeline.py` (Stage 10), `models/event_encoder.py`, `features/event_features.py`

---

### 6. Feature Ablation with Stability Scoring

**Why**: Currently ~150+ features with no systematic ablation. Some features may hurt AUC on private data while appearing helpful on public. Need per-feature stability scoring.

**Helps**: Robustness, AUC

**Difficulty**: Low

**Priority ablation targets**: `scheme_code`, `branch_collusion`, `pin_mismatch_flag`, `night_txn_pct`, `customer_age_years`, `branch_size_bucket`

**Implementation**:

```python
def feature_stability_score(oof_preds, y_true, feature_df, feature_name, n_folds=5):
    """Drop one feature family, re-measure OOF AUC across folds.
    Features with high variance in per-fold AUC delta are unstable."""
    base_auc = roc_auc_score(y_true, oof_preds)
    # retrain without this feature, measure delta across folds
    # high delta variance = unstable feature = candidate for removal
```

---

### 7. Improve Window Strategy with Per-Account Gating

**Why**: Currently ALL test accounts get windows. The window formula uses a single `median_gap` for all frozen accounts — heterogeneous accounts get the same offset.

**Helps**: Temporal IoU

**Difficulty**: Low-Medium

**File**: `retrain_v3.py:328-409`, `improve_windows.py`

**Implementation**:

```python
HIGH_CONF_THRESH = 0.5
LOW_CONF_THRESH = 0.1
FLAG_OFFSET_DAYS = 5

for _, row in test_sub.iterrows():
    prob = row['is_mule']

    if prob < LOW_CONF_THRESH:
        # Low confidence: blank window
        starts.append('')
        ends.append('')
        continue

    # Start: always opening_date
    open_d = pd.to_datetime(row.get('account_opening_date'), errors='coerce')
    ws = open_d if pd.notna(open_d) else pd.Timestamp('2020-07-01')

    # End: depends on confidence tier
    freeze_d = pd.to_datetime(row.get('freeze_date'), errors='coerce')
    last_txn = pd.to_datetime(row.get('last_txn_date'), errors='coerce')

    est_flag = last_txn + pd.Timedelta(days=FLAG_OFFSET_DAYS) if pd.notna(last_txn) else pd.NaT

    if pd.notna(freeze_d) and pd.notna(est_flag):
        we = max(freeze_d, est_flag)
    elif pd.notna(freeze_d):
        we = freeze_d
    elif pd.notna(est_flag):
        we = est_flag
    else:
        we = REF_END

    we = min(we, REF_END)
    if we < ws:
        ws, we = we, ws

    starts.append(ws.strftime('%Y-%m-%d %H:%M:%S'))
    ends.append(we.strftime('%Y-%m-%d %H:%M:%S'))
```

---

### 8. Label Denoising with Cross-Model Disagreement

**Why**: The current confident learning uses the same model family (LGB) for noise detection and final training. Using a diverse second model (e.g., logistic regression or random forest) would give more reliable noise detection.

**Helps**: AUC, F1

**Difficulty**: Low

**File**: `retrain_v3.py:153-201`

**Fix**:

```python
# Add a logistic regression CL pass alongside the LGB CL pass
from sklearn.linear_model import LogisticRegression
lr_cl = LogisticRegression(max_iter=1000, class_weight='balanced')
# OOF predictions from LR
# Mark as noisy only if BOTH LR and LGB agree the label is suspect
noisy_ids = lgb_noisy_ids.intersection(lr_noisy_ids)
```

---

### 9. Score Calibration Post-Processing (Rank-Preserving)

**Why**: The fusion score distribution may have poor calibration — the current calibration selector's composite score is ad-hoc. A simpler rank-preserving post-processing would maintain AUC while potentially improving F1.

**Helps**: F1 (primary), AUC (preserves)

**Difficulty**: Low

**File**: `models/fusion.py:217-337`

**Implementation**:

```python
# Rank-preserve + beta calibration
from sklearn.isotonic import IsotonicRegression
# Fit isotonic ONLY on a held-out calibration fold (not full OOF)
cal_fold = fold_assignments == 0
iso = IsotonicRegression(y_min=0.001, y_max=0.999)
iso.fit(oof_preds[cal_fold], y_true[cal_fold])
calibrated = iso.transform(oof_preds)
```

---

### 10. Leave-One-Branch-Out Validation

**Why**: Branch-level collusion and branch-specific artifacts are explicitly called out as red herrings. Testing whether model performance degrades when entire branches are held out reveals reliance on branch-identity shortcuts.

**Helps**: Robustness

**Difficulty**: Medium

**File**: `evaluation/robustness.py` or new script

**Implementation**:

```python
def leave_one_branch_out(X, y, branch_ids, model_fn):
    results = []
    for branch in branch_ids.unique():
        mask = branch_ids != branch
        # train on all-but-one-branch, eval on that branch
        model = model_fn()
        model.fit(X[mask], y[mask])
        auc = roc_auc_score(y[~mask], model.predict_proba(X[~mask])[:, 1])
        results.append((branch, auc))
    return pd.DataFrame(results, columns=['branch', 'auc'])
```

---

## SECTION 5 — Low-Risk Next Experiments

### Quick Experiments (< 1 hour each)

1. **Fix rank leakage in `fusion.py`** — Change 6 lines, re-run fusion stage, compare OOF AUC before/after. If AUC drops significantly, the fusion was inflated.

2. **Ablate `scheme_code`** — Remove from feature set, retrain with `retrain_v3.py`, compare OOF AUC/F1. If minimal drop, it was a shortcut.

3. **Ablate `branch_collusion` behavior signal** — Same as above. This signal is computed from training mule rates per branch, which may not generalize.

4. **Ablate `night_txn_pct`** — Already suspicious since `weekend_txn_pct` is in `RH_EXCLUDE`.

5. **Run adversarial validation** — Train a binary classifier (train=0, test=1) and check if AUC >> 0.5. Report top-20 distinguishing features. These are distribution-shifted.

6. **Threshold stability test** — For the final blend, compute best-F1 threshold per fold. If IQR > 0.1, the threshold is unstable and needs calibration.

7. **Score distribution analysis** — Plot OOF score histograms for mules vs non-mules. Check for collapsed ranges, bimodal distributions, or overconfident tails.

### Medium Experiments (2-4 hours)

8. **Activate graph features as input to static backbone** — Load `graph_dataset.parquet` (if it can be generated), join to the existing static feature set, retrain. No new model architecture needed.

9. **Try CatBoost as an independent weak learner** — Instead of blending within static backbone, train CatBoost independently and add its OOF to the fusion set.

10. **Try isotonic calibration with proper holdout** — Hold out 1 fold from OOF for calibration fitting, evaluate on remaining 4.

---

## SECTION 6 — Recommended Architecture Revision

```
REVISED PIPELINE DESIGN
========================

STAGE A: DATA INGESTION & CANONICAL MODEL
  - DuckDB-based 9-table join → master_account_table.parquet
  - Chunked transaction aggregation → txn_agg_features.parquet
  - Monthly temporal aggregation → temporal_agg_features.parquet
  - Transaction date scanning → account_txn_dates.parquet
  - Canonical column typing, date normalization
  - LEAKAGE GUARD: mule txn cutoff at flag_date

STAGE B: FEATURE FAMILIES (cached independently)
  - Family 1: Static/demographic (account age, customer age, product count, etc.)
  - Family 2: Transaction volume/velocity (counts, amounts, rates, CV)
  - Family 3: Credit/debit asymmetry (ratios, net flow, pass-through)
  - Family 4: Structuring (near-50K %, round %, large txn %)
  - Family 5: Temporal rhythm (monthly stats, spike ratios, seasonality)
  - Family 6: Dormancy/activation (gap detection, reactivation intensity)
  - Family 7: Counterparty/fan-in-fan-out (degree, concentration, entropy)
  - Family 8: Graph/network (PageRank, betweenness, community, 2-hop reach)  ← ACTIVATE
  - Family 9: Behavior scores (13 domain scores)
  - Family 10: Interaction features (from retrain_v3)
  - RH_EXCLUDE applied at this stage (no freeze, no account_status)

STAGE C: CV SPLITS
  - StratifiedGroupKFold(n_splits=5, group=customer_id)  ← KEEP
  - Save fold_assignments.parquet

STAGE D: BASE MODELS (each generates OOF + test predictions)
  - Model D1: LightGBM on Families 1-10 (high-capacity)
  - Model D2: LightGBM on Families 1-10 (regularized)
  - Model D3: LightGBM on Families 1-10 (deep, feature-diverse)
  - Model D4: CatBoost on Families 1-10 (independent)
  - Model D5: Graph-only LightGBM on Family 8             ← ACTIVATE
  - [Optional] Model D6: BiGRU on event sequences         ← ACTIVATE IF GPU AVAILABLE

STAGE E: STACKER (strict OOF discipline)
  - Inputs: OOF predictions from D1-D5 (or D1-D6)
  - Build fusion features: raw probs, TRAIN-ONLY rank-normalized probs,
    pairwise diffs, summary stats
  - NO TRAIN-TEST LEAKAGE in rank normalization            ← FIX
  - Meta-learner: LightGBM with is_unbalance=True
  - Generate fusion_oof and fusion_test

STAGE F: CALIBRATION
  - Fit calibrator (isotonic or Platt) on HELD-OUT calibration fold
  - NOT on full OOF (prevents optimistic bias)             ← FIX
  - Apply to fusion_test
  - Verify rank-preservation (AUC should not change)

STAGE G: THRESHOLD OPTIMIZATION (on OOF)
  - Sweep 101 thresholds on OOF predictions
  - Use plateau-median method for stability
  - Store optimal threshold (for reference only — evaluator sweeps)

STAGE H: SUSPICIOUS WINDOW MODULE (separate from classification)
  - Inputs: fusion_prob, account metadata, txn_dates
  - Strategy:
    - Start: opening_date (raw, no clamping)
    - End: max(freeze_date, last_txn_date + learned_offset)
    - Learned_offset from training IoU optimization per stratum
  - Gating: tiered by mule probability
    - prob >= 0.5: tight window
    - 0.1 <= prob < 0.5: medium window
    - prob < 0.1: blank window

STAGE I: SUBMISSION WRITER
  - account_id, is_mule (raw fusion_prob, no gamma),
    suspicious_start, suspicious_end
```

---

## SECTION 7 — Concrete Code Changes

### Change 1: Fix Rank Leakage in Fusion (CRITICAL)

**File**: `models/fusion.py`
**Lines**: 108-120

```python
# BEFORE (leaky):
combined = np.vstack([oofs, tests])
for col in range(combined.shape[1]):
    ranks = _rankdata(combined[:, col])
    ranks = ranks / len(ranks)
    combined[:, col] = ranks
train_feats.append(combined[:n_trn])
test_feats.append(combined[n_trn:])

# AFTER (correct):
train_rank = np.zeros_like(oofs)
test_rank = np.zeros_like(tests)
for col in range(oofs.shape[1]):
    trn_sorted = np.sort(oofs[:, col])
    train_rank[:, col] = _rankdata(oofs[:, col]) / len(oofs[:, col])
    test_rank[:, col] = np.searchsorted(trn_sorted, tests[:, col]) / len(oofs[:, col])
train_feats.append(train_rank)
test_feats.append(test_rank)
```

---

### Change 2: Nested Blend Weight Optimization

**File**: `retrain_v3.py`
**Replace lines 284-304**

```python
def nested_blend_search(all_oof, y_train, fold_ids, n_configs=3):
    """Search blend weights with inner-CV to prevent overfitting."""
    from sklearn.model_selection import KFold
    inner_kf = KFold(n_splits=3, shuffle=True, random_state=99)

    weight_grid = []
    for w0 in np.arange(0.1, 0.9, 0.1):
        for w1 in np.arange(0.05, 0.9 - w0, 0.1):
            w2 = round(1.0 - w0 - w1, 2)
            if w2 >= 0.05:
                weight_grid.append((w0, w1, w2))

    best_score, best_weights = -1, None
    for w0, w1, w2 in weight_grid:
        blend = w0 * all_oof[0] + w1 * all_oof[1] + w2 * all_oof[2]
        inner_scores = []
        for inner_trn, inner_val in inner_kf.split(y_train):
            f1, _ = best_f1_sweep(y_train[inner_val], blend[inner_val])
            inner_scores.append(f1)
        avg_f1 = np.mean(inner_scores)
        if avg_f1 > best_score:
            best_score = avg_f1
            best_weights = (w0, w1, w2)

    return best_weights, best_score
```

---

### Change 3: Adversarial Validation

**File**: `retrain_v3.py` (add after feature engineering, before model training)

```python
def run_adversarial_validation(X_train, X_test, feature_cols):
    """Detect train/test distribution shift per feature."""
    y_av = np.concatenate([np.zeros(len(X_train)), np.ones(len(X_test))])
    X_av = pd.concat([X_train[feature_cols], X_test[feature_cols]], ignore_index=True)

    av_model = lgb.LGBMClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.1,
        subsample=0.7, colsample_bytree=0.7, verbose=-1
    )
    from sklearn.model_selection import cross_val_predict
    av_oof = cross_val_predict(av_model, X_av, y_av, cv=3, method='predict_proba')[:, 1]
    av_auc = roc_auc_score(y_av, av_oof)

    av_model.fit(X_av, y_av)
    imp = sorted(zip(feature_cols, av_model.feature_importances_), key=lambda x: -x[1])

    print(f"Adversarial Validation AUC: {av_auc:.4f}")
    print("Top-20 shifted features:")
    for feat, score in imp[:20]:
        print(f"  {feat}: {score}")

    # Features to consider dropping if AV AUC > 0.6
    if av_auc > 0.6:
        risky_features = [f for f, s in imp[:10]]
        print(f"WARNING: AV AUC={av_auc:.4f} suggests distribution shift.")
        print(f"Consider ablating: {risky_features}")
    return av_auc, imp
```

---

### Change 4: Activate Graph Features in retrain_v3

**File**: `retrain_v3.py` (after the transaction aggregate merge)

```python
# Load graph features if available
graph_path = ARTIFACTS / "features" / "graph_dataset.parquet"
if graph_path.exists():
    graph_df = pd.read_parquet(graph_path)
    df = df.merge(graph_df, on="account_id", how="left")
    print(f"[+] Merged graph features: {len(graph_df.columns)-1} columns")
else:
    print("[!] Graph features not found — run graph_features.py first")
```

---

### Change 5: Window Gating by Probability Tier

**File**: `retrain_v3.py` (replace the window generation loop, lines 366-396)

```python
HIGH_CONF_THRESH = 0.5
LOW_CONF_THRESH = 0.1
FLAG_OFFSET_DAYS = 5

for _, row in test_sub.iterrows():
    prob = row['is_mule']

    if prob < LOW_CONF_THRESH:
        starts.append('')
        ends.append('')
        continue

    open_d = pd.to_datetime(row.get('account_opening_date'), errors='coerce')
    ws = open_d if pd.notna(open_d) else pd.Timestamp('2020-07-01')

    freeze_d = pd.to_datetime(row.get('freeze_date'), errors='coerce')
    last_txn = pd.to_datetime(row.get('last_txn_date'), errors='coerce')

    est_flag = last_txn + pd.Timedelta(days=FLAG_OFFSET_DAYS) if pd.notna(last_txn) else pd.NaT

    if pd.notna(freeze_d) and pd.notna(est_flag):
        we = max(freeze_d, est_flag)
    elif pd.notna(freeze_d):
        we = freeze_d
    elif pd.notna(est_flag):
        we = est_flag
    else:
        we = REF_END

    we = min(we, REF_END)
    if we < ws:
        ws, we = we, ws

    starts.append(ws.strftime('%Y-%m-%d %H:%M:%S'))
    ends.append(we.strftime('%Y-%m-%d %H:%M:%S'))
```

---

### Change 6: Cross-Model Confident Learning

**File**: `retrain_v3.py` (enhance the CL pass, lines 153-201)

```python
def confident_learning_cross_model(X, y, folds, feature_cols):
    """Use LGB + LogReg disagreement for more robust noise detection."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    n = len(y)
    lgb_oof = np.zeros(n)
    lr_oof = np.zeros(n)

    for fold_id in sorted(folds.unique()):
        trn_idx = folds != fold_id
        val_idx = folds == fold_id

        # LGB OOF
        lgb_cl = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03,
                                     num_leaves=31, max_depth=5,
                                     scale_pos_weight=35, verbose=-1)
        lgb_cl.fit(X.loc[trn_idx, feature_cols], y[trn_idx])
        lgb_oof[val_idx] = lgb_cl.predict_proba(X.loc[val_idx, feature_cols])[:, 1]

        # LogReg OOF
        scaler = StandardScaler()
        X_trn_scaled = scaler.fit_transform(X.loc[trn_idx, feature_cols].fillna(0))
        X_val_scaled = scaler.transform(X.loc[val_idx, feature_cols].fillna(0))
        lr_cl = LogisticRegression(max_iter=1000, class_weight='balanced', C=0.1)
        lr_cl.fit(X_trn_scaled, y[trn_idx])
        lr_oof[val_idx] = lr_cl.predict_proba(X_val_scaled)[:, 1]

    # Noisy = both models agree the label is suspect
    lgb_noisy = ((y == 1) & (lgb_oof < 0.10)) | ((y == 0) & (lgb_oof > 0.92))
    lr_noisy = ((y == 1) & (lr_oof < 0.15)) | ((y == 0) & (lr_oof > 0.85))
    noisy_mask = lgb_noisy & lr_noisy  # intersection = high confidence noise

    return noisy_mask, lgb_oof
```

---

### Change 7: Leave-One-Branch-Out Validation

**File**: `evaluation/robustness.py` or new script

```python
def leave_one_branch_out(X, y, branch_ids, model_fn):
    results = []
    for branch in branch_ids.unique():
        mask = branch_ids != branch
        model = model_fn()
        model.fit(X[mask], y[mask])
        auc = roc_auc_score(y[~mask], model.predict_proba(X[~mask])[:, 1])
        results.append((branch, auc))
    return pd.DataFrame(results, columns=['branch', 'auc'])
```

---

## Summary Impact Table

| Improvement | AUC | F1 | IoU | Robustness | Difficulty |
|-------------|-----|-----|-----|------------|------------|
| Fix rank leakage (fusion) | +honest | +honest | — | +++ | Low |
| Activate graph branch | +++ | ++ | — | + | Medium |
| Adversarial validation | +indirect | +indirect | — | +++ | Low |
| Nested blend CV | +honest | +honest | — | ++ | Low |
| Activate event encoder | ++ | ++ | ++ | + | High |
| Feature ablation suite | + | + | — | +++ | Low |
| Tiered window gating | — | — | +++ | + | Low |
| Cross-model CL | + | ++ | — | + | Low |
| Calibration holdout fix | — | + | — | + | Low |
| Leave-one-branch-out | — | — | — | +++ | Medium |

**Priority sequence**: 1 → 3 → 6 → 4 → 2 → 7 → 8 → 9 → 10 → 5

---

## Feature Family vs Impact Matrix

| Feature Family | AUC | F1 | IoU | Robustness Risk |
|----------------|-----|----|-----|-----------------|
| Transaction volume/velocity | +++ | ++ | + | Low |
| Pass-through/latency | +++ | ++ | + | Low |
| Dormancy/activation | ++ | ++ | ++ | Low |
| Counterparty concentration | +++ | ++ | + | Low |
| Structuring indicators | ++ | ++ | + | Low |
| Behavior scores | ++ | ++ | + | Medium (branch_collusion) |
| Graph/network (STUB) | +++ expected | ++ expected | — | Low |
| Monthly temporal stats | ++ | + | + | Low |
| Interaction features | + | + | — | Low |
| Product/scheme encoding | + | + | — | **HIGH** (memorization) |
| Branch attributes | + | — | — | **HIGH** (identity leak) |
| Freeze/status features | — | — | — | **CRITICAL** (excluded) |
| Calendar day-level (STUB) | ++ expected | + expected | +++ expected | Low |
| Event sequences (STUB) | ++ expected | ++ expected | +++ expected | Low |
