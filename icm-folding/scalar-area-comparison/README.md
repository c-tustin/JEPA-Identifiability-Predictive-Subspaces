# Area-only InfoNCE, SIGReg and VICReg

Train three scalar encoders on the same area-only objects, initial weights, source splits, batch plans and 4,000-update schedule. The observation is projected area A=A0/d². No learned model receives vertex coordinates or distance labels. Frozen source actors were originally coordinate-trained; this is a representation comparison, not scalar-observation actor retraining.

The InfoNCE task is **scalar area versus its own code**, with a scalar learned critic and 255 mismatched area candidates. It is not temporal InfoNCE. SIGReg and scalar VICReg retain their temporal-alignment recipes. All losses receive exactly the same 256 endpoint objects per update. Scalar VICReg has no off-diagonal covariance term. The encoder is `tanh(4A) → 1 → 48 → 48 → 1` with tanh hidden layers and a linear code output.

[Fixed protocol](PROTOCOL.md) · [Trainer and formula checks](run.py) · [Independent audit/report](report.py)

```sh
OPENBLAS_NUM_THREADS=1 python3 icm-folding/scalar-area-comparison/run.py --check
OPENBLAS_NUM_THREADS=1 python3 icm-folding/scalar-area-comparison/run.py
OPENBLAS_NUM_THREADS=1 python3 icm-folding/scalar-area-comparison/report.py
```

Run from the workspace root. The previous scalar-area and original source datasets must be available. All 45 fits are new; exact InfoNCE replay against the 15 existing area-only encoders/critics is required. SIGReg/VICReg use the same endpoint objects but different objectives and no critic, so this compares recipes rather than matched compute or a regularizer-only causal intervention.

**Completed December 6, 2026:** all 45 fits and independent reload checks passed. infonce: 0/15 final folds (0 material), 0 collapsed; sigreg: 15/15 final folds (15 material), 0 collapsed; vicreg: 0/15 final folds (0 material), 0 collapsed. All 15 InfoNCE encoders and critics reproduced the previous area-only checkpoints bit-for-bit. Final checks use 20,001 float64 points on physical distance [1,16]. Finite-grid checks are empirical, not injectivity guarantees. No downstream decoder is trained in this folding-only comparison.

Checkpoints remain local derived artifacts. Publish code, protocols, numeric summaries, audits and figures; regenerate checkpoints with the commands above before running the checkpoint-dependent report. Exact InfoNCE replay also requires the previous `scalar-area-infonce` checkpoints, which are already part of that study's publication.


[Results and per-seed turns](output/RESULTS.md) · [Verification](output/verification.json) · [All distance representations](output/distance_comparison.png) · [Seed 131 in original code units](output/seed131_original_units.png) · [Folds during training](output/fold_history.png). Matching vector SVG files are included. The all-seed comparison centers, scales and sign-orients codes only for display; these transformations preserve folds. The seed-131 panels retain original code units.


## Three one-at-a-time SIGReg tests (December 6)

[Fixed ablation protocol](ABLATIONS_PROTOCOL.md) · [Trainer and shared-state checks](ablations.py) · [Independent report](ablations_report.py) · [Results](output/ablations/RESULTS.md).

All 60 fresh fits completed: baseline replay plus three separate interventions for each source. Baseline SIGReg: 15/15 final folds (15 material), 0 collapsed; Remove input tanh: 0/15 final folds (0 material), 0 collapsed; Balance SIGReg moments: 0/15 final folds (0 material), 0 collapsed; Remove alignment: 15/15 final folds (15 material), 0 collapsed. Every baseline replay reproduces the previous SIGReg encoder bit-for-bit. Independent analytic-area reloads and finite-difference checks passed for all 60 final models on 20,001 float64 points.

| Intervention | What changes | What stays fixed |
|---|---|---|
| Remove input tanh | `tanh(4A) → 4A` | Gain 4, hidden tanh layers, initial parameters, data, both loss coefficients and schedule |
| Balance SIGReg moments | Inverse-frequency weighting of global sine/cosine means across 32 occupied log-area bins | Native alignment pairs, shared output tensor, original input map, SIGReg multiplier 256 and coefficient .1 |
| Remove alignment | Drop alignment; train with `.1 × SIGReg` | Input map, endpoint sampling, SIGReg coefficient/multiplier and schedule |

Rebalancing changes the measure of the regularizer, not temporal data sampling. Mean TV between actual batch-normalized weighted bin contributions and the equal occupied-bin target is 0.021312; finite-batch self-normalization is not identical to the population target. No empty bin is synthesized. Removing input tanh changes the initial function even though parameters match. All three interventions start from initialization, not existing folded encoders.

Training histories distinguish the two successful final outcomes: without input tanh, 10/15 encoders start folded and 13/15 have a sampled fold after initialization; five initially ordered runs acquire a sampled fold. All are ordered at saved checks from update 1,600 onward. Balanced moments start with the same three initial folds as baseline, clear them by update 100, and have no detected folds at later saved checks. Thus removing tanh eliminates final folds here, but does not prevent all temporary folds.

These are conditional causal intervention results, not universal guarantees, a factorial interaction study or proof of one exact gradient mechanism. A monotone curve need not recover log-distance linearly or improve downstream performance. Sources are reused from coordinate-trained frozen actors. No downstream decoder or actor retraining is performed.

[Seed 131: four distance representations](output/ablations/seed131_interventions.png) · [All 15 sources](output/ablations/distance_interventions.png) · [Training fold counts](output/ablations/fold_history.png) · [Regularizer occupancy](output/ablations/occupancy_intervention.png) · [Verification](output/ablations/verification.json). PNG and vector SVG files are provided; checkpoints remain local and their hashes are in the audit.

```sh
OPENBLAS_NUM_THREADS=1 python3 icm-folding/scalar-area-comparison/ablations.py --check
OPENBLAS_NUM_THREADS=1 python3 icm-folding/scalar-area-comparison/ablations.py
OPENBLAS_NUM_THREADS=1 python3 icm-folding/scalar-area-comparison/ablations_report.py
```
