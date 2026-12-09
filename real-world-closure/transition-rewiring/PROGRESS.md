# Progress

## December 8, 2026

Completed the training-only coupling feasibility audit on 24,049 original Beijing
six-hour pairs. Five weather variables and two coupling orientations were checked.
Aligned wind permits a large increase in cross-feature predictive information
while preserving overlapping triple marginals and therefore endpoint exposure,
self-transitions and the reverse conditional forecast. The identity relating the
joint-information gain to I(W;R|P,V) was checked to 1e-12 for all candidate doses.

A fixed, independent temperature competitor was calibrated on training-table
information. Its named feature-set preference reverses relative to pollution/wind
between endpoint doses. Fixed one-hot pair encoders also reverse their unregularized
Bayes MSE ranking; intermediate MSE and information thresholds differ.

Three automated tests passed: margin preservation and monotone joint information,
an exact one-bit cross-feature example with zero self-information, and a degenerate
case with no feasible manipulation. The neutral condition retains some indirect
wind → pollution information; it is not labeled as fully shuffled weather.

Evidence: [feasibility.json](feasibility.json), `couplings.npz`,
[audit source](audit_couplings.py), [protocol](PROTOCOL.md).

Pending: no JEPA training has occurred. Calibrate/freeze the hard-code model's
noncollapse constraint and full objective; run continuous SIGReg and capacity
controls; define effect-size/power criteria; then run the paired dose/seed grid
and exact feature-retention measurements. Distinguish this engineered mechanism
test from forecasting on unchanged physical trajectories and from a causal
weather intervention.

The audit was rerun and reproduced the JSON and all 21 probability tables
exactly. The largest preserved-margin error was 2.08e-17. The feasibility figure
was visually inspected. Source hash and all 64 positive-probability input states
were verified; local document links were checked before publication.
