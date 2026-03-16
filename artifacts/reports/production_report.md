# HYDRA-MuleNet Production Report

## OOF Metrics
- **AUC-ROC**: 0.956341
- **Best F1**: 0.7872 @ threshold=0.37
- **Brier Score**: 0.009763

## Ensemble
- Models: 3 LightGBM + 1 CatBoost + 1 XGBoost + stacking meta-learner
- Blend weights: ['0.03', '0.75', '0.02', '0.03', '0.02', '0.14']
- Calibration applied: True

## Confident Learning
- Method: LGB + LogReg intersection
- Noisy labels identified: 462

## Adversarial Validation
- AV AUC: 0.5475
- Flagged features: []

## Threshold Stability
- Per-fold thresholds: ['0.87', '0.88', '0.88', '0.90', '0.87']
- Mean: 0.880
- Std: 0.011
- IQR: 0.010

## Per-Fold Metrics
- Fold 0: AUC=0.958134, F1=0.8133, thr=0.87
- Fold 1: AUC=0.949481, F1=0.7627, thr=0.88
- Fold 2: AUC=0.953608, F1=0.7786, thr=0.88
- Fold 3: AUC=0.959992, F1=0.7871, thr=0.90
- Fold 4: AUC=0.961061, F1=0.8006, thr=0.87

## Subgroup AUC
- Account age Q0: AUC=0.9669 (n=24064)
- Account age Q1: AUC=0.9417 (n=24127)
- Account age Q2: AUC=0.9517 (n=23878)
- Account age Q3: AUC=0.9575 (n=24022)
- Txn volume Q0: AUC=0.9646 (n=24035)
- Txn volume Q1: AUC=0.9473 (n=24019)
- Txn volume Q2: AUC=0.9501 (n=24014)
- Txn volume Q3: AUC=0.9507 (n=24023)

## Top-30 Feature Importances
- active_span_days: 1247
- active_density: 1190
- edge_count_gini: 1065
- std_monthly_cp: 1052
- account_age_days: 1007
- fan_asymmetry: 920
- night_txn_pct: 901
- monthly_balance_ratio: 880
- structuring_intensity: 878
- branch_cp_per_acct: 805
- max_monthly_cp: 803
- min_cp_popularity: 785
- active_days: 768
- txn_spike: 759
- balance_consistency: 755
- large_txn_pct: 745
- customer_age_years: 700
- monthly_txn_cv: 661
- bidir_edge_pct: 637
- branch_employee_count: 635
- graph_degree_per_age: 629
- round_amount_pct: 628
- min_monthly_txn: 611
- std_monthly_txn: 576
- near_50k_pct: 535
- days_since_mobile_update: 524
- n_mcc: 523
- amt_spike_ratio: 517
- round_rate: 512
- in_out_ratio: 501

## Score Distribution
- P1: 0.002328
- P5: 0.002491
- P10: 0.003242
- P25: 0.003242
- P50: 0.003242
- P75: 0.003242
- P90: 0.004847
- P95: 0.023033
- P99: 0.838574

## Features Used: 159

## RH-Excluded Features
- account_status_enc
- avg_monthly_cp
- branch_asset_size
- branch_turnover
- customer_pin
- days_since_kyc
- ever_frozen
- freeze_duration
- frozen_x_passthrough
- frozen_x_spike
- frozen_x_structuring
- is_frozen
- was_frozen
- weekend_txn_pct