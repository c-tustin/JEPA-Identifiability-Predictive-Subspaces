# Nonlinear frozen readers and matched supervised forecasts

Exploratory reuse of the inspected 2014 test year. RMSE in μg/m³; mean ± sample SD across paired seeds.

| Model | k | Condition | Test RMSE | Validation RMSE |
| --- | ---: | --- | ---: | ---: |
| full_input | — | — | 55.29 ± 0.08 | 61.41 |
| supervised | 2 | — | 55.43 ± 0.20 | 61.57 |
| random | 2 | — | 86.04 ± 7.68 | 91.17 |
| supervised | 8 | — | 55.29 ± 0.23 | 61.41 |
| random | 8 | — | 59.33 ± 2.55 | 64.63 |
| frozen | 2 | none | 66.18 ± 5.03 | 72.63 |
| frozen | 2 | weather | 65.89 ± 1.37 | 73.26 |
| frozen | 2 | shuffled_weather | 64.01 ± 1.42 | 69.92 |
| frozen | 8 | none | 56.49 ± 0.65 | 62.39 |
| frozen | 8 | weather | 56.57 ± 0.34 | 62.41 |
| frozen | 8 | shuffled_weather | 56.48 ± 0.64 | 62.38 |

Positive gain favors the nonlinear reader / supervised model respectively.

| k | Condition | Contrast | RMSE gain | 7-day block 95% interval |
| ---: | --- | --- | ---: | --- |
| 2 | none | ridge_minus_frozen_mlp | 5.61 | [2.62, 9.12] |
| 2 | none | frozen_mlp_minus_supervised | 10.87 | [7.72, 14.18] |
| 2 | weather | ridge_minus_frozen_mlp | 5.94 | [2.12, 10.78] |
| 2 | weather | frozen_mlp_minus_supervised | 10.46 | [7.92, 13.21] |
| 2 | shuffled_weather | ridge_minus_frozen_mlp | 6.15 | [2.81, 10.23] |
| 2 | shuffled_weather | frozen_mlp_minus_supervised | 8.59 | [6.28, 11.08] |
| 8 | none | ridge_minus_frozen_mlp | 6.95 | [4.33, 9.93] |
| 8 | none | frozen_mlp_minus_supervised | 1.21 | [0.36, 2.11] |
| 8 | weather | ridge_minus_frozen_mlp | 6.98 | [4.38, 10.01] |
| 8 | weather | frozen_mlp_minus_supervised | 1.28 | [0.52, 2.03] |
| 8 | shuffled_weather | ridge_minus_frozen_mlp | 6.93 | [4.33, 9.91] |
| 8 | shuffled_weather | frozen_mlp_minus_supervised | 1.19 | [0.35, 2.09] |

Block intervals resample seed-averaged squared errors, conditional on fitted models and 2014. They exclude training uncertainty and other years/stations. See metrics.json for 1/28-day sensitivity, all validation curves, selected checkpoints, monthly errors and hashes.

The supervised controls optimize the encoder with forecast labels; frozen JEPA encoders do not. Remaining gaps do not prove information loss or verify the predictive-closure theorem.
