# HYDRA-MuleNet model card

## Intended use

This repository is a research and competition pipeline for ranking accounts for mule-account review. It is not an automated adverse-action or account-freezing system. Every alert requires investigator review and corroborating evidence.

## Data and split contract

Input data is local-only under `data/raw/`; it is never committed. `train_labels.parquet` must contain `account_id` and `is_mule`. The pipeline uses account-level, grouped folds and all learned preprocessing must be fit inside each training fold.

## Evaluation protocol

Report only out-of-fold AUC-ROC, PR-AUC, F1 with a threshold selected on an independent calibration fold, calibration error, and temporal IoU where interval labels exist. Record the git SHA, configuration fingerprint, input schema fingerprint, seed, feature list, and all branch availability in each report.

## Known limitations

Performance claims in historical reports were produced by earlier experimental paths and are not directly comparable. Fraud patterns drift, labels are noisy, and demographic or operational features can encode shortcuts. Monitor subgroup performance, adversarial-validation drift, and feature-family ablations before deployment.

## Release checklist

- Run the full test suite and schema validation.
- Verify no train/test leakage with the supplied tests.
- Re-run all metrics from raw data with the recorded config.
- Publish branch ablations and calibration diagnostics.
- Have a domain owner approve thresholds and investigation workflow.
