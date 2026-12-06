# Area-only comparison: measured folding results

Completed December 6, 2026. All 45 new 4,000-update fits completed.
All models receive only scalar projected area. Frozen ICM sources are reused from coordinate-trained actors.

| Method | Final folds | Material folds | Collapsed | Any sampled fold (includes initialization) | Minimum output std |
|---|---:|---:|---:|---:|---:|
| InfoNCE: area / own code | 0/15 | 0/15 | 0/15 | 3/15 | 3.468461 |
| SIGReg | 15/15 | 15/15 | 0/15 | 15/15 | 0.654852 |
| VICReg (scalar) | 0/15 | 0/15 | 0/15 | 3/15 | 1.364060 |

All 15 new InfoNCE encoders and critics reproduce their earlier scalar-area checkpoints bit-for-bit.
Source datasets, transition/endpoint plans and initial encoder weights match within every source across methods.
Each final curve and derivative was independently recomputed with the analytic inverse-square area renderer on 20,001 float64 points and checked against finite differences.
Folding means sampled derivative sign reversal; material folds have backward variation > .001 of total variation. Codes with std <= 1e-5 are reported as collapsed separately.
InfoNCE uses own-observation pairing and a critic; SIGReg/VICReg use temporal alignment. This is a complete-recipe comparison, not a matched-compute or regularizer-only causal estimate.
No hyperparameter sweep, new source cohort, scalar-observation actor training or downstream decoder is included. Finite-grid fold checks are empirical, not injectivity guarantees.

| Seed | Method | Fold | Material | Backward fraction | Output std | Turning distances |
|---|---|---:|---:|---:|---:|---|
| 130 | infonce | 0 | 0 | 0.000000 | 3.70059 | none |
| 130 | sigreg | 1 | 1 | 0.312503 | 0.81201 | 2.12838 |
| 130 | vicreg | 0 | 0 | 0.000000 | 3.45767 | none |
| 131 | infonce | 0 | 0 | 0.000000 | 4.17392 | none |
| 131 | sigreg | 1 | 1 | 0.212636 | 0.72823 | 2.42236 |
| 131 | vicreg | 0 | 0 | 0.000000 | 2.52731 | none |
| 132 | infonce | 0 | 0 | 0.000000 | 4.48570 | none |
| 132 | sigreg | 1 | 1 | 0.232703 | 0.72653 | 2.38481 |
| 132 | vicreg | 0 | 0 | 0.000000 | 2.37727 | none |
| 133 | infonce | 0 | 0 | 0.000000 | 4.17478 | none |
| 133 | sigreg | 1 | 1 | 0.197748 | 0.71861 | 2.47647 |
| 133 | vicreg | 0 | 0 | 0.000000 | 2.61188 | none |
| 134 | infonce | 0 | 0 | 0.000000 | 3.46846 | none |
| 134 | sigreg | 1 | 1 | 0.301252 | 0.83718 | 2.21814 |
| 134 | vicreg | 0 | 0 | 0.000000 | 4.88601 | none |
| 135 | infonce | 0 | 0 | 0.000000 | 4.65801 | none |
| 135 | sigreg | 1 | 1 | 0.370017 | 1.06932 | 2.02429 |
| 135 | vicreg | 0 | 0 | 0.000000 | 4.43829 | none |
| 136 | infonce | 0 | 0 | 0.000000 | 3.54758 | none |
| 136 | sigreg | 1 | 1 | 0.047461 | 0.65485 | 2.95414, 5.88390 |
| 136 | vicreg | 0 | 0 | 0.000000 | 1.36406 | none |
| 137 | infonce | 0 | 0 | 0.000000 | 3.52762 | none |
| 137 | sigreg | 1 | 1 | 0.288829 | 0.78144 | 2.09912 |
| 137 | vicreg | 0 | 0 | 0.000000 | 3.53616 | none |
| 138 | infonce | 0 | 0 | 0.000000 | 4.88530 | none |
| 138 | sigreg | 1 | 1 | 0.323293 | 0.84621 | 2.06150 |
| 138 | vicreg | 0 | 0 | 0.000000 | 4.10133 | none |
| 139 | infonce | 0 | 0 | 0.000000 | 4.06243 | none |
| 139 | sigreg | 1 | 1 | 0.213366 | 0.72136 | 2.36699 |
| 139 | vicreg | 0 | 0 | 0.000000 | 2.42509 | none |
| 140 | infonce | 0 | 0 | 0.000000 | 4.81148 | none |
| 140 | sigreg | 1 | 1 | 0.312511 | 0.81717 | 2.09489 |
| 140 | vicreg | 0 | 0 | 0.000000 | 3.09238 | none |
| 141 | infonce | 0 | 0 | 0.000000 | 4.42247 | none |
| 141 | sigreg | 1 | 1 | 0.335971 | 0.88560 | 2.04534 |
| 141 | vicreg | 0 | 0 | 0.000000 | 3.34478 | none |
| 142 | infonce | 0 | 0 | 0.000000 | 4.66248 | none |
| 142 | sigreg | 1 | 1 | 0.379741 | 1.14810 | 2.07932 |
| 142 | vicreg | 0 | 0 | 0.000000 | 4.42781 | none |
| 143 | infonce | 0 | 0 | 0.000000 | 3.81500 | none |
| 143 | sigreg | 1 | 1 | 0.236922 | 0.70465 | 2.13639 |
| 143 | vicreg | 0 | 0 | 0.000000 | 2.47166 | none |
| 144 | infonce | 0 | 0 | 0.000000 | 3.90617 | none |
| 144 | sigreg | 1 | 1 | 0.296306 | 0.80472 | 2.18346 |
| 144 | vicreg | 0 | 0 | 0.000000 | 3.95377 | none |

![Distance representations compared](distance_comparison.png)

![Seed 131 in original code units](seed131_original_units.png)

![Sampled folding through training](fold_history.png)
