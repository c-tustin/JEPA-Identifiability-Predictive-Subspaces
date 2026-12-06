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
