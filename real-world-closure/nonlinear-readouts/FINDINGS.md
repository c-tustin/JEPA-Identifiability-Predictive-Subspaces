# Nonlinear readers explain most of the 8D forecast gap — December 6, 2026

**Completed:** all 18 original frozen JEPA encoders received nonlinear forecast
readers, alongside 15 controls. A nonlinear reader improves held-out RMSE for
**every one of the 18 encoders**. At 8D it removes about 85% of the original
RMSE gap to matched supervision. At 2D it removes about 35–42%, leaving a much
larger gap. These percentages describe forecast RMSE gaps, not information retained.

The evidence supports a substantial **linear-reader limitation**, especially at
8D. The remaining 2D gap is consistent with a representation/learning limitation
for this forecast under the tested reader and budget. It does not prove that
information was discarded: a stronger reader could still recover more.

## Matched comparison

Same six-hour pairs and chronological splits as the original pilot: 2010–2012
train, 2013 validation, 2014 test. All nonlinear heads are 64–64 GELU MLPs trained
to forecast physical-unit PM2.5. Input/target scales use training data only.
Supervised controls use the exact original 11–64–64–k encoder followed by that
head, trained end to end with forecast labels. Original JEPA encoders stay frozen;
there is no raw-weather bypass around their bottleneck during this evaluation.

Each nonlinear fit considers the same four learning-rate/weight-decay settings,
1,500 updates per candidate, batch 256 and seven validation checkpoints. All
selection uses validation MSE. Seeds, source-pair batch streams and forecast-label
budgets are paired; JEPA models additionally received their original pretraining.
See the pre-fit [protocol](PROTOCOL.md) and [implementation](run_readouts.py).

This is exploratory reuse of the **already-inspected 2014** test year. No setting
was changed in response to this follow-up's test errors. Three paired seeds measure
optimization variation; they are not independent datasets or years.

## Forecast results

RMSE in μg/m³, lower is better. Mean ± sample SD over three paired seeds.

| Bottleneck | JEPA training predictor input | Original ridge reader | Frozen nonlinear reader | Matched supervised encoder + head |
| ---: | --- | ---: | ---: | ---: |
| 2 | Zero weather | 71.90 ± 1.89 | **66.18 ± 5.03** | 55.43 ± 0.20 |
| 2 | Current weather | 71.84 ± 0.70 | **65.89 ± 1.37** | 55.43 ± 0.20 |
| 2 | Shuffled weather | 70.16 ± 1.29 | **64.01 ± 1.42** | 55.43 ± 0.20 |
| 8 | Zero weather | 63.43 ± 1.51 | **56.49 ± 0.65** | 55.29 ± 0.23 |
| 8 | Current weather | 63.55 ± 0.96 | **56.57 ± 0.34** | 55.29 ± 0.23 |
| 8 | Shuffled weather | 63.40 ± 1.57 | **56.48 ± 0.64** | 55.29 ± 0.23 |

The supervised reference is the same three models for each bottleneck, repeated
in the table for comparison; it has no JEPA predictor-input condition.

![Paired ridge/nonlinear forecasts and supervised references](output-full/comparison.png)

Additional controls:

| Forecast model | Test RMSE |
| --- | ---: |
| Direct full-input MLP (11–64–64–1) | 55.29 ± 0.08 |
| Frozen random 2D encoder + nonlinear reader | 86.04 ± 7.68 |
| Frozen random 8D encoder + nonlinear reader | 59.33 ± 2.55 |
| Original persistence | 61.24 |
| Original raw-unit pollution + weather ridge | 56.51 |

The random controls use the same initial encoder weights as the pilot and the
same reader search. JEPA learning improves their nonlinear forecast performance
at both capacities. The direct MLP has the same observed inputs but a shallower
architecture than the encoder-plus-head models.

The 8D JEPA forecasts now beat persistence and roughly match raw-unit regression,
so the original conclusion that they underperform these references was specific
to the original **linear** forecast reader. Their remaining mean gap to matched
supervision is 1.19–1.28 RMSE. The 2D nonlinear forecasts remain worse than
persistence and trail matched supervision by 8.57–10.75 RMSE. Two dimensions are
not inherently insufficient for this forecast: the supervised 2D model reaches
55.43. That does not imply a two-dimensional JEPA state must retain all useful
forecast information or that the tested MLP is an optimal decoder.

Weather supplied during JEPA pretraining still has no consistent downstream
advantage over zero/shuffled input in this experiment. This is not an intervention
on environmental dynamics and does not establish cross-subsidization or causality.

## Temporal uncertainty

Paired 2,000-resample bootstrap of **seven-calendar-day blocks** uses seed-averaged
squared errors at each timestamp. Positive values favor the nonlinear reader or
supervised model, respectively. These pooled-RMSE differences can differ slightly
from differences between the seed-mean RMSE values above.

| k | Condition | Ridge → nonlinear RMSE improvement (95% interval) | Nonlinear → supervised improvement (95% interval) |
| ---: | --- | ---: | ---: |
| 2 | Zero | 5.61 [2.62, 9.12] | 10.87 [7.72, 14.18] |
| 2 | Weather | 5.94 [2.12, 10.78] | 10.46 [7.92, 13.21] |
| 2 | Shuffled | 6.15 [2.81, 10.23] | 8.59 [6.28, 11.08] |
| 8 | Zero | 6.95 [4.33, 9.93] | 1.21 [0.36, 2.11] |
| 8 | Weather | 6.98 [4.38, 10.01] | 1.28 [0.52, 2.03] |
| 8 | Shuffled | 6.93 [4.33, 9.91] | 1.19 [0.35, 2.09] |

All these contrasts also remain above zero at the interval endpoints with the
pre-specified 1- and 28-day block sensitivities. This is conditional evidence
within 2014 and these fitted models, excluding training uncertainty and station/
year variation. Calendar-block lengths do not establish that remaining temporal
dependence is absent. It is not a fresh confirmatory generalization test.

## Evidence and next steps

- [Complete metrics and all validation curves](output-full/metrics.json).
- [Automatically generated results](output-full/RESULTS.md).
- [Independent checkpoint replay](output-full/VALIDATION.json) and [checks](CHECKS.md).
- Paired test forecasts: `output-full/predictions.npz`; 33 selected `.pt`
  checkpoints and exact executed-source snapshots under `output-full/`.
- Python 3.12.3, PyTorch 2.2.2, NumPy 1.26.4; deterministic CPU float32, two threads.
  132 candidate fits / 198,000 updates. Summed fit/evaluation/checkpoint time:
  904.6 seconds, including local CPU contention but excluding setup and the later
  independent audit/plotting. No paid infrastructure or new dataset was used.

The next discriminating check for 2D is a validation-selected reader-capacity and
reader-seed study on the same frozen checkpoints, with current-feature recovery
as an additional diagnostic. That can probe decoder limitations, but a null result
would still not prove information loss. Any confirmatory claim should freeze a
new protocol and use fresh stations/years or another dataset. Controlled changes
to cross-feature predictive dynamics remain necessary for the stronger mechanism
claim. This study does not verify the paper's assumptions or theorem.
