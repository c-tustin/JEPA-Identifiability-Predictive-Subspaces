# Portable GitHub snapshot

Updated November 28, 2026 from the local ICM folding workspace. The multistate-sigreg study (2-d state, 150 fits) is included with its protocol, code, per-cell records, summary, diagnostics and figures; its generated datasets and checkpoints stay local and regenerate deterministically. The multidim-sigreg study (D = 1–16 SIGReg on ICM occupancy) is included with its protocol, code, per-cell records, summary and figures; its 100 encoder checkpoints stay local and regenerate in about 20 minutes. The fold-downstream study (folded encoder versus its monotone rearrangement) is included with its hash-locked protocol, code, per-cell records, summary and figures; it reads the initialization-crossing checkpoints, which stay local and must be regenerated first. The occupancy-feature-isolation study is included with its code, protocols, prediction locks, cell measurements, audits, figures and the ten fresh policy source datasets (9100–9109); its derived encoder checkpoints stay local and are inventoried in the manifest. Dense raw/code convergence histories and representation plots were recovered by replay, matching all 15 encoder/scorer/decoder checkpoints bit-for-bit; scorer drift is distinguished from downstream prediction error. See raw-embedding-infonce/CONVERGENCE.md. The raw observation/own embedding InfoNCE study includes all 15 new checkpoints, its fixed protocol, independent verification, and final curves. Its report compares with earlier alternative-objective checkpoints, which must first be regenerated using that study's README; the raw/code trainer itself only requires the stored source datasets. The fold-development note derives sufficient slope-reversal conditions from occupancy, encoder response and optimizer state; its small verifier checks algebra and an analytic polynomial example, without claiming a trained-MLP certificate. All study source code, protocols, reports, PNG/PDF figures and JSON audits are included. Each study appears once; named entry points are relative source-folder links. `SOURCE_MANIFEST.json` records the original path and SHA-256, inclusion policy, and published SHA-256 for adapted files.

The existing original qualitative study and its baseline sources are reused from the repository's `behavior-policy-experiments` tree through a relative link. No unrelated branches were merged. The scalar-MLP study's root path and occupancy driver's provenance root were adapted to this layout; loss/training formulas were not changed. Original audit files describe their original code hashes and run paths; use the manifest to distinguish those from the portable paths.

Included raw artifacts: five recent ICM source datasets/policies (140–144), all inverse-occupancy learning-rate checkpoints, and all new weighted-moment validation and EMA checkpoints. Older occupancy/mechanistic/constrained and alternative-objective derived checkpoints remain in the source workspace rather than adding hundreds of megabytes to Git. The 30 derived OU checkpoints likewise remain local (about 515 MB); both OU studies' code, protocols, figures, numerical results, audits and source/checkpoint hashes are included. Their hashes, available reports and inclusion flags are retained in the manifest. These omitted checkpoints must be regenerated before running the corresponding checkpoint-dependent reports; figure and table availability does not imply they are bundled.

For the new studies, run from repository root:

```sh
python3 -m pip install -r icm-folding/requirements.txt
OPENBLAS_NUM_THREADS=1 python3 icm-folding/weighted-moments-validation/run.py
OPENBLAS_NUM_THREADS=1 python3 icm-folding/weighted-moments-validation/report.py
```

To recreate the new shared-input OU experiments and checkpoint-dependent figures, run these commands from repository root (the original source ICM data are already present in the repository):

```sh
OPENBLAS_NUM_THREADS=1 python3 icm-folding/shared-occupancy-ou/run.py --check
OPENBLAS_NUM_THREADS=1 python3 icm-folding/shared-occupancy-ou/run.py
OPENBLAS_NUM_THREADS=1 python3 icm-folding/shared-occupancy-ou/report.py
OPENBLAS_NUM_THREADS=1 python3 icm-folding/icm-matched-ou/run.py --check
OPENBLAS_NUM_THREADS=1 python3 icm-folding/icm-matched-ou/run.py
OPENBLAS_NUM_THREADS=1 python3 icm-folding/icm-matched-ou/report.py
```

The ICM-matched report also renders the earlier multimodal fits, so run the studies in the displayed order. The shared-loss input identity is audited explicitly; final fold counts are finite-grid empirical checks. The passive OU process targets occupancy and does not reproduce the original actor's action limits or transition dynamics.

The invariant-alignment occupancy experiment can be regenerated independently of those derived checkpoints:

```sh
OPENBLAS_NUM_THREADS=1 python3 icm-folding/occupancy-causal-dwell/run.py --check
OPENBLAS_NUM_THREADS=1 python3 icm-folding/occupancy-causal-dwell/run.py
OPENBLAS_NUM_THREADS=1 python3 icm-folding/occupancy-causal-dwell/report.py
```

Its derived checkpoints likewise stay local and are inventoried in the manifest. All protocols, figures, results and same-state fork diagnostics are included. The analytic statement concerns cancellation of alignment on stay pairs; final fold checks remain empirical.

To regenerate historical occupancy artifacts, run `icm-folding/sources/explanations/occupancy-folding/run_study.py`, followed by policy diagnostics and its report. The original README's `explanations/...` commands are relative to the source workspace; in this layout use the `icm-folding/sources/` prefix. For the gradient, matched-concentration, and hard-order studies, regenerate their prerequisites in that sequence before their checkpoint-based reports or the no-fold verifier. Existing original qualitative-study baseline data and settings are already present in the repository. The learning-rate report likewise needs its original-rate controls regenerated first. The alternative-objective study is regenerated by the ordered commands in its README, from the repository root.

This snapshot is evidence and reproducible research code. Weighted moments' standard-gain prevention, failure to repair existing folds, input-gain stress failures, and constrained models' analytic guarantees are reported separately.

## December 6: Area-only comparison of three objectives

Added the matched scalar-area InfoNCE, SIGReg and VICReg comparison, code, fixed protocol, summaries, independent checkpoint audits and figures. All 45 derived checkpoints stay local; their hashes and regeneration commands are included. The 15 InfoNCE runs reproduce the previous scalar-area checkpoints exactly. No actor retraining or analytic no-fold guarantee is claimed.

## December 6: Three area-only SIGReg interventions

Added 60 new baseline/input-map/regularizer-measure/alignment fits, a fixed protocol, trainer and independent audits, numeric summaries and figures. Checkpoints remain local derived caches and their SHA256s are published. All baseline replays match the earlier area-only SIGReg encoders. Final folds and transient sampled folds are reported separately; no interval-wide no-fold guarantee is claimed.

## December 8: Exact-observation experiment review

Added the 12-page Word review, authoring content and builder, scope/source hash audit and render verification. The user requires exactly the same observations for alignment and SIGReg; separate-minibatch and split-source/distribution empirical studies are excluded. The review distinguishes conditional final fold reduction from transient resolution, late repair and analytic guarantees, and proposes higher-dimensional and realistic-observation extensions. No new training or checkpoint payload is included. A local unfinished protocol is identified as such and is not presented as completed evidence.
