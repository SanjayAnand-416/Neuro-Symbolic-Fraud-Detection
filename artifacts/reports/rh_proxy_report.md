# RH Proxy Report

## RH Avoidance by Behavior Type

| RH | Behavior | N Mules | Detected | Det Rate | Mean Prob | AUC | Status |
|---|---|---|---|---|---|---|---|
| RH_1 | dormant_activation | 0 | 0 | 1.0000 | 0.0000 | N/A | **NO_SAMPLES** |
| RH_2 | structuring | 0 | 0 | 1.0000 | 0.0000 | N/A | **NO_SAMPLES** |
| RH_3 | rapid_pass_through | 0 | 0 | 1.0000 | 0.0000 | N/A | **NO_SAMPLES** |
| RH_4 | fan_in_fan_out | 0 | 0 | 1.0000 | 0.0000 | N/A | **NO_SAMPLES** |
| RH_5 | geographic_anomaly | 0 | 0 | 1.0000 | 0.0000 | N/A | **NO_SAMPLES** |
| RH_6 | new_account_high_value | 0 | 0 | 1.0000 | 0.0000 | N/A | **NO_SAMPLES** |
| RH_7 | income_mismatch | 0 | 0 | 1.0000 | 0.0000 | N/A | **NO_SAMPLES** |

**Overall: ALL PASS**

## Demographic Slice Fairness

- Worst AUC: product_family=O AUC=0.9476
- Best AUC: scheme_code=APY AUC=0.9795
- Gap: 0.0318

| Slice | Value | N | AUC | F1 |
|---|---|---|---|---|
| product_family | O | 9738 | 0.9476 | 0.7004 |
| branch_type | rural | 14007 | 0.9483 | 0.7471 |
| rural_branch | N | 84952 | 0.9490 | 0.7217 |
| scheme_code | REGULAR | 69392 | 0.9492 | 0.7276 |
| branch_type | urban | 57787 | 0.9496 | 0.7214 |
| scheme_code | PMJDY | 14341 | 0.9498 | 0.7028 |
| gender | F | 38244 | 0.9500 | 0.7286 |
| product_family | S | 56450 | 0.9506 | 0.7423 |
| gender | M | 57847 | 0.9521 | 0.7286 |
| product_family | K | 29903 | 0.9537 | 0.7172 |
| branch_type | semi-urban | 24297 | 0.9566 | 0.7352 |
| scheme_code | SCSS | 1889 | 0.9589 | 0.8000 |
| scheme_code | PMJJBY | 2891 | 0.9601 | 0.7864 |
| rural_branch | Y | 11139 | 0.9609 | 0.7750 |
| scheme_code | SSA | 938 | 0.9618 | 0.7826 |
| scheme_code | PMSBY | 4772 | 0.9653 | 0.7584 |
| scheme_code | APY | 1868 | 0.9795 | 0.7556 |
