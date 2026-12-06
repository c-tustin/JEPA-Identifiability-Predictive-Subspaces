# Verification — December 6, 2026

- Original pipeline: seven tests passed, including pinned-upstream SIGReg values
  and gradients, chronological splits, missing-hour handling and ridge selection.
- Nonlinear readers: four tests passed, including nonlinear signal recovery,
  test-independent selection and weights, supervised encoder gradients and paired
  calendar-block bootstrap consistency.
- Two-update integration smoke: 11 selected models (one seed; all conditions and
  both bottlenecks) saved and reopened. Independent replay exactly reproduced
  predictions, all split metrics, recorded validation minima and six original
  ridge forecasts. Source/data/pilot hashes verified.

The smoke run lives outside the repository and is not empirical forecast evidence.
Full-study replay verified all **33 selected checkpoints** and **18 original
ridge forecasts**. Predictions reproduced exactly from serialized weights;
train/validation/test metrics and all validation-selection minima reproduced.
The original pilot's checkpoints remained hash-identical. See
[VALIDATION.json](output-full/VALIDATION.json) for hashes and replay evidence.

The exported comparison PNG was visually inspected; axes, labels, paired points
and legend are readable. The same figure is also available as a PDF. Local
Markdown links were checked before publication. The study was published using an
isolated index based on main, preserving the existing checkout and unrelated work.
