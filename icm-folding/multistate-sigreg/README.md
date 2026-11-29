# SIGReg with a 2-d state (completed, Nov 28)

**With a 2-d state, skewed occupancy makes SIGReg alias states again, and when the skew is in both state dimensions,
extra embedding dimensions do not fix it.** Under occupancy skewed in depth and in lateral offset (skew-db), ordinary
SIGReg is aliased in 5/5 seeds at every embedding dimension up to D = 8, four times the state dimension. It squeezes the
2-d state onto nearly a line (effective dimensionality about 1.0–1.3 at every D). Occupancy weighting removes that
aliasing from D = 3 and plans better in 14/15 paired fits at D ≥ 3. With skew in one dimension only (skew-d), the
picture resembles the 1-d-state world shifted by one: a genuine 2-d fold at D = 2 (5/5 seeds, about 27% of data) that
is gone by D = 4.

[Protocol (hash-locked)](PROTOCOL.md) · [World, trainer and evaluation](run.py) · [Effective-dimension diagnostic](collapse.py) ·
[Summary](output/summary.json) · [By dimension](output/by_dimension.png) · [D = 2 embeddings](output/d2_embeddings.png) ·
[Diagnostic results](output/exploratory_collapse.json)

## Design

- **World.** The original triangle pinhole renderer with depth d ∈ [1, 16] and lateral offset b ∈ [−3, 3]. The
  observation has 6 coordinates, and there are 5 actions of 0.25.
- **Occupancy.** Scripted random-walk policies. Realized mass below d = 2 is 7% (balanced), 86% (skew-d, like ICM) and
  85% (skew-db, which also puts about 81% at b < −2).
- **Fits.** D ∈ {1, 2, 3, 4, 8}, ordinary and occupancy-weighted SIGReg (64 random projections per step), 5 seeds:
  150 fits.
- **Aliasing.** A state is aliased if a state more than four moves away embeds closer than its nearest one-move
  neighbour. A fit is aliased if more than 1% of native data is.
- **Downstream.** The Protocol 1 harness generalized to a 2-d state: next-observation decoder, (log d, b) readout, and
  MPC planning over 16 steps toward 2-d goals.

## Results (ordinary / weighted; aliased fits out of 5, then seed medians)

| Occupancy, D | Aliased fits | Median aliased mass | Effective dim (median) | Next-obs MSE (median) | Standard-goal plan error (median) |
| --- | --- | --- | --- | --- | --- |
| skew-db, 2 | 5 / 5 | 0.086 / 0.033 | 1.20 / 1.37 | 0.078 / 0.046 | 1.35 / 1.54 |
| skew-db, 3 | 5 / 0 | 0.069 / 0.000 | 1.15 / 1.72 | 0.062 / 0.004 | 1.29 / 1.00 |
| skew-db, 4 | 5 / 0 | 0.108 / 0.000 | 1.01 / 1.83 | 0.012 / 0.003 | 1.39 / 0.85 |
| skew-db, 8 | 5 / 0 | 0.173 / 0.000 | 1.01 / 1.67 | 0.054 / 0.003 | 1.32 / 0.98 |
| skew-d, 2 | 5 / 5 | 0.284 / 0.221 | 1.32 / 1.69 | 0.074 / 0.095 | 0.71 / 1.55 |
| skew-d, 3 | 3 / 0 | 0.022 / 0.000 | 1.47 / 2.17 | 0.008 / 0.006 | 0.90 / 0.95 |
| skew-d, 4 | 0 / 0 | 0 / 0 | 1.56 / 2.36 | 0.004 / 0.005 | 0.71 / 0.58 |
| skew-d, 8 | 0 / 0 | 0 / 0 | 1.44 / 2.52 | 0.004 / 0.004 | 1.03 / 0.81 |
| balanced, 2 | 4 / 5 | 0.026 / 0.054 | 1.96 / 1.99 | 0.023 / 0.034 | 0.32 / 0.45 |
| balanced, 4 | 2 / 0 | 0.007 / 0.005 | 3.21 / 3.87 | 0.006 / 0.003 | 0.60 / 0.65 |
| balanced, 8 | 1 / 0 | 0.004 / 0.004 | 2.51 / 4.09 | 0.003 / 0.002 | 0.83 / 0.75 |

At D = 1 every fit is aliased, as it must be: a 2-d state cannot map one-to-one onto a line. Seed 3 of skew-db has poor
next-observation error in every arm (1.6–2.6), which is why medians are shown; the means are in the summary.

## What the pictures show ([D = 2 embeddings](output/d2_embeddings.png))

- **Balanced:** a smooth 2-d sheet.
- **Skew-d, D = 2:** the near-depth part of the sheet folds back over itself, a genuine 2-d fold. Weighting does not
  prevent it at D = 2.
- **Skew-db, ordinary:** the whole sheet collapses into a thin needle. The heavily visited corner (near the object, at
  the side wall) is stretched along one direction, and the remaining state variation is squeezed into the needle's
  width.
- **Skew-db, weighted:** keeps a 2-d sheet.

The effective-dimension numbers say the same at every D. Ordinary SIGReg under skew-db stays near 1, which is the
aliasing that extra dimensions cannot remove.

## Pre-registered predictions

| Prediction | Outcome |
| --- | --- |
| S1: D = 1 aliased in every fit | **Held** (30/30) |
| S2: D = 2 ordinary skew-d aliased in ≥ 3/5, and more often than balanced | **Held**, narrowly (5 vs 4). Balanced aliasing is small (median 2.6% of data versus 28%). |
| S3: no aliased ordinary fit at D ≥ 4 | **Failed**: 13 aliased fits. Ten are skew-db at all seeds and D; three are balanced fits just over the 1% bar (≤ 1.6%). |
| S4: weighting reduces D = 2 skew-d aliasing in ≥ 4/5 | **Held** (5/5), but only from 0.28 to 0.22. Both arms stay folded. |
| S5: weighted plans better at D ≥ 3 under skew in ≥ 70% of pairs | **Held**, 22/30. skew-db 14/15; skew-d 8/15, so no clear difference there. |
| S6: aliasing tracks next-obs error (D ∈ {2, 3}) | **Held**, Spearman ρ = 0.73 (p = 4e-6) |

## Meaning

- **Aliasing is not a 1-d artifact.** With a multi-dimensional state, SIGReg under skewed occupancy can lose a state
  dimension through near-collapse. When the skew involves several state dimensions, embedding width does not rescue it.
  This is the realistic JEPA concern: LeJEPA's embeddings are wide, but states and occupancy are too.
- **Where it is present, aliasing tracks downstream damage.** ρ = 0.73 with next-observation error. Under skew-db,
  weighting removes the aliasing and improves planning and prediction in almost every pair.
- **Weighting is not a universal fix.** It does not prevent the D = 2 fold, and under skew-d at D = 2 it plans worse
  than ordinary (0/5 pairs better).

## Limits

- Scripted policies, not ICM, and only 2-d state.
- Clean 6-d observations, not images.
- Five seeds; one seed is an outlier for next-observation error.
- D ≤ 8 and 64 projections.
- Privileged weights.
- The effective-dimension diagnostic and the picture readings are exploratory; only S1–S6 were pre-registered.

## Reproduce

From the workspace root, about 30 minutes on 10 CPU workers:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 icm-folding/multistate-sigreg/run.py --workers 10
python3 icm-folding/multistate-sigreg/collapse.py
```

Datasets are generated deterministically into `output/data/`. Checkpoints in `output/runs/` stay local.
