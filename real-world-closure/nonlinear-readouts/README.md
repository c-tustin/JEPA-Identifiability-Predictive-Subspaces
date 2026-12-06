# Nonlinear frozen readouts and matched supervised forecasts

This follow-up asks whether the original pollution forecast gap came from the
frozen representation or its linear reader. It reuses all 18 pilot encoders and
adds 15 controls. The [fixed protocol](PROTOCOL.md) specifies the comparison;
[FINDINGS.md](FINDINGS.md) records the completed results and interpretation.

For each saved JEPA encoder, compare its original ridge forecast with a nonlinear
64–64 GELU reader. For each bottleneck size, fit the same encoder-plus-reader
architecture end to end with forecast labels. Frozen random encoders distinguish
JEPA learning from information present at initialization. A direct full-input MLP
provides another supervised reference with a shallower architecture.

All nonlinear fits forecast raw-unit six-hour-ahead PM2.5, use training-only affine
scales, and share the training pairs, batch index streams, candidate grid and
validation-selection rule. The supervised latent scale is fixed from initial
train-only encoder outputs; gradients pass through it. This matches architecture,
observations, objective and forecast-fitting budget, not total training compute:
JEPA models also received their original self-supervised pretraining. Frozen
readers receive no weather bypass. There is no prediction clipping.

Seeds are paired; a JEPA encoder's seed is also its reader seed. Mean/SD over
three seeds combine these sources of optimization variability. Bootstrap
contrasts use pooled seed-averaged squared errors, while the table averages
per-seed RMSE; their values can differ slightly. Calendar-block intervals are
conditional on the fitted models and the single inspected 2014 test year.

From `predictive-closure-workspace`, with the original study's Python 3.12 / pinned
NumPy and PyTorch environment:

```sh
python3.12 -m unittest discover -s real-world-closure/nonlinear-readouts -p 'test_*.py' -v
python3.12 real-world-closure/nonlinear-readouts/run_readouts.py --output real-world-closure/nonlinear-readouts/output-reproduction
python3.12 real-world-closure/nonlinear-readouts/audit_readouts.py real-world-closure/nonlinear-readouts/output-reproduction
python3.12 real-world-closure/nonlinear-readouts/plot_results.py real-world-closure/nonlinear-readouts/output-reproduction
```

The run refuses to overwrite an existing directory. Use `--pilot` and `--data`
to relocate archived pilot checkpoints or the pinned CSV. A short integration
smoke can use `--steps 2 --interval 1 --seeds 0 --output /tmp/closure-readout-smoke`;
its results are not scientific evidence.

Outputs include all selected forecast checkpoints, train/validation/test metrics,
all candidate validation curves, paired test predictions, monthly errors,
1/7/28-day bootstrap sensitivity, data/checkpoint hashes and exact run-source
snapshots. `audit_readouts.py` independently reopens every selected checkpoint,
recomputes forecasts and metrics, and checks the recorded validation minima.
The `parameters` field counts forecast-fitting parameters; for frozen JEPA/random
models the external frozen encoder is not included in that count.

The recorded run is explicitly versioned in `output-full/`; new output directories
are ignored by default. The exact executed scripts live in `output-full/source/`.
The current runner/auditor also accept portable data-path overrides, added while
the recorded run was underway; the auditor additionally rechecks ridge forecasts.
These changes do not alter training or model selection. The audit records its
own source hash separately from the original run-source snapshots.
A fresh checkout downloads the hash-pinned UCI data on its first run.

A nonlinear reader's improvement establishes that ridge limited this forecast.
A remaining matched supervised gap does not establish information loss: stronger
readers or different optimization could still decode the frozen representation.
