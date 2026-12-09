# A Beijing-derived test of cross-feature predictive selection

**December 8, 2026 — design and training-only distribution audit completed; no
JEPA models trained.** This is a controlled, semi-synthetic transition experiment
built from measured Beijing pollution/weather. Rewired pairs are not observations
of physical weather interventions or unchanged natural six-hour trajectories.

The experimental question is: **does making current wind useful for predicting
future pollution increase wind retention, even though wind's own predictability,
pollution's own predictability and observation exposure remain unchanged?**

The [paper](https://arxiv.org/html/2610.27364v1) tests selection changes caused by
cross-feature prediction. The previous [nonlinear-readout study](../nonlinear-readouts/FINDINGS.md)
only tested access to downstream forecast information. This proposal intervenes
on the predictive relationship and measures the retained feature identities.

## What the feasibility check found

Fit four pollution bins using training PM2.5 quartiles and use the four actual
wind categories. Form the empirical six-hour transition table on the original
24,049 complete-endpoint training pairs, with no validation/test result screening.
Five candidate weather features and two coupling orientations were screened on
training data only. Wind direction is the proposed primary feature because it
allows a strong cross-link change with weak, unchanged self-predictability.
The wind category order is the dataset order NE, NW, SE, cv; the aligned coupling
is a mathematical choice, not an ordering of physical wind strength.

| Quantity, bits | Neutral q=0 | Linked q=1 |
| --- | ---: | ---: |
| Wind's self-predictive information | 0.164 | 0.164 |
| Wind → future pollution, beyond current pollution | 0.013 | 0.777 |
| Joint predictive information of pollution + wind | 0.655 | 1.467 |
| Joint information of pollution + fixed temperature competitor | 1.061 | 1.061 |

These are exact calculations on **constructed finite distributions fitted to the
training sample**, not neural outcomes, unbiased information estimates for the
physical process, or evidence of real-world wind causality.

![Audited manipulation; feature retention has not been measured](feasibility.png)

The construction preserves the full binned observation distribution at each
endpoint, both self-transition tables and the entire weather-next conditional
law given the current pollution/weather pair. Only the cross-time coupling is
changed. See [PROTOCOL.md](PROTOCOL.md) for the construction, its exact information
identity, the rate-controlled model proposal and the pending calibration gates.

A fixed independent temperature competitor makes the prediction concrete: the
pollution/wind pair starts less predictively informative than pollution/temperature
and ends more informative. Actual JEPA retention is the unrun test. Pair-code
references are feasible named-feature encodings, not global optima over mixed codes.

## Proposed neural experiment

Train from scratch at q={0,.25,.5,.75,1}, with ten paired seeds and the same
architecture, initialization, exposure, regularization and optimization budget.
Measure which current features can be recovered from the frozen encoder, including
whether increasing wind retention displaces the unchanged temperature competitor.
The primary contrast is q=1 versus q=0; intermediate doses describe the response.

A hard 16-symbol code can retain either pair of four-state features but cannot
retain all 64 triples exactly (at most four bits). Exact Bayes feature recovery
and conditional entropy can then be computed by enumerating all 64 input states,
removing the linear-versus-nonlinear-probe ambiguity. Named-feature retention
and arbitrary mixed-code partitions must both be reported.

This hard-rate model is a **modified JEPA**, with a categorical bottleneck; it
must be accompanied by a conventional continuous SIGReg JEPA before making a
claim about that implementation. Merely using a one- or two-dimensional continuous
latent does not certify an information bottleneck. The model loss, entropy
constraint and optimization budget still need calibration and freezing; no neural
protocol is represented as preregistered or already executed.

## Evidence and reproduction

```sh
# From predictive-closure-workspace, with the original NumPy environment:
python3.12 real-world-closure/transition-rewiring/audit_couplings.py
python3.12 -m unittest discover -s real-world-closure/transition-rewiring -p 'test_*.py' -v
python3.12 real-world-closure/transition-rewiring/plot_feasibility.py
```

- [feasibility.json](feasibility.json): all weather candidates, both coupling
  orientations, doses, unchanged quantities, source/data hashes and code-pair references.
- `couplings.npz`: exact neutral/linked finite probability tables and competitor.
- [PROGRESS.md](PROGRESS.md): completed checks and unrun work.
- [Original data and license](../NOTICE.md).

The distribution and manipulation identities are mathematical guarantees for the
constructed tables. Feature-selection changes remain empirical hypotheses.
