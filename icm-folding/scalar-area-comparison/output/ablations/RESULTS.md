# Area-only SIGReg: three one-at-a-time interventions

Completed December 6, 2026. 60 new fits; 15 sources × baseline plus three interventions.

| Arm | Final folds | Material folds | Collapsed | Any sampled fold (includes initialization) | Min output std | Mean log-distance R² |
|---|---:|---:|---:|---:|---:|---:|
| Baseline SIGReg | 15/15 | 15/15 | 0/15 | 15/15 | 0.654852 | 0.1810 |
| No input tanh (4A) | 0/15 | 0/15 | 0/15 | 15/15 | 0.582164 | 0.5689 |
| Balanced SIGReg moments | 0/15 | 0/15 | 0/15 | 3/15 | 0.771050 | 0.9174 |
| No temporal alignment | 15/15 | 15/15 | 0/15 | 15/15 | 0.654039 | 0.1518 |

Baseline SIGReg: 3/15 folded initially; 15/15 folded at a sampled update after initialization; 12 initially ordered runs subsequently folded. Last sampled fold across sources: 4000.

No input tanh (4A): 10/15 folded initially; 13/15 folded at a sampled update after initialization; 5 initially ordered runs subsequently folded. Last sampled fold across sources: 1500.

Balanced SIGReg moments: 3/15 folded initially; 0/15 folded at a sampled update after initialization; 0 initially ordered runs subsequently folded. Last sampled fold across sources: 0.

No temporal alignment: 3/15 folded initially; 15/15 folded at a sampled update after initialization; 12 initially ordered runs subsequently folded. Last sampled fold across sources: 4000.

All 15 baseline replays match the previous SIGReg weights bit-for-bit. All 60 final curves and physical-distance derivatives were independently recomputed using analytic A0/d² on 20,001 float64 points, checked against finite differences and saved outputs.
The no-input-tanh arm changes tanh(4A) to 4A; hidden tanh activations and initial parameters are retained, but the starting function changes.
Balanced moments change only the regularizer measure through inverse-bin-count weighted sine/cosine means; alignment pairs and output tensors remain native. This is not resampling the temporal data or exact population/stratified balanced training.
Mean TV of realized, within-batch-normalized weighted mass from the equal occupied-bin target: 0.021312.
No-alignment training keeps .1 SIGReg with no compensating change to loss scale. Initial-state audits verify alignment-gradient identity and exact regularizer-only gradients.
Results are conditional on these reused sources, architecture, binning, optimizer and budget. Removing final folds does not prove calibrated distance recovery or downstream improvement. Finite-grid checks are not injectivity guarantees; temporal sampling can miss brief folds.

| Seed | Arm | Fold | Material | Backward fraction | Output std | Turning distances |
|---|---|---:|---:|---:|---:|---|
| 130 | baseline | 1 | 1 | 0.312503 | 0.812007 | 2.12838 |
| 130 | no_input_tanh | 0 | 0 | 0.000000 | 0.686336 | none |
| 130 | balanced_moments | 0 | 0 | 0.000000 | 0.800748 | none |
| 130 | no_alignment | 1 | 1 | 0.342564 | 0.898228 | 2.11618 |
| 131 | baseline | 1 | 1 | 0.212636 | 0.728228 | 2.42236 |
| 131 | no_input_tanh | 0 | 0 | 0.000000 | 0.646463 | none |
| 131 | balanced_moments | 0 | 0 | 0.000000 | 0.829711 | none |
| 131 | no_alignment | 1 | 1 | 0.223140 | 0.732726 | 2.40309 |
| 132 | baseline | 1 | 1 | 0.232703 | 0.726535 | 2.38481 |
| 132 | no_input_tanh | 0 | 0 | 0.000000 | 0.635973 | none |
| 132 | balanced_moments | 0 | 0 | 0.000000 | 0.799632 | none |
| 132 | no_alignment | 1 | 1 | 0.245340 | 0.734727 | 2.36482 |
| 133 | baseline | 1 | 1 | 0.197748 | 0.718614 | 2.47647 |
| 133 | no_input_tanh | 0 | 0 | 0.000000 | 0.634671 | none |
| 133 | balanced_moments | 0 | 0 | 0.000000 | 0.811336 | none |
| 133 | no_alignment | 1 | 1 | 0.206137 | 0.721490 | 2.45646 |
| 134 | baseline | 1 | 1 | 0.301252 | 0.837176 | 2.21814 |
| 134 | no_input_tanh | 0 | 0 | 0.000000 | 0.710611 | none |
| 134 | balanced_moments | 0 | 0 | 0.000000 | 0.784330 | none |
| 134 | no_alignment | 1 | 1 | 0.322895 | 0.890677 | 2.21251 |
| 135 | baseline | 1 | 1 | 0.370017 | 1.069321 | 2.02429 |
| 135 | no_input_tanh | 0 | 0 | 0.000000 | 0.717030 | none |
| 135 | balanced_moments | 0 | 0 | 0.000000 | 0.771050 | none |
| 135 | no_alignment | 1 | 1 | 0.400413 | 1.375247 | 2.03403 |
| 136 | baseline | 1 | 1 | 0.047461 | 0.654852 | 2.95414, 5.88390 |
| 136 | no_input_tanh | 0 | 0 | 0.000000 | 0.582164 | none |
| 136 | balanced_moments | 0 | 0 | 0.000000 | 0.820161 | none |
| 136 | no_alignment | 1 | 1 | 0.053646 | 0.654039 | 2.92561, 6.30174 |
| 137 | baseline | 1 | 1 | 0.288829 | 0.781436 | 2.09912 |
| 137 | no_input_tanh | 0 | 0 | 0.000000 | 0.685635 | none |
| 137 | balanced_moments | 0 | 0 | 0.000000 | 0.806887 | none |
| 137 | no_alignment | 1 | 1 | 0.316809 | 0.834875 | 2.10013 |
| 138 | baseline | 1 | 1 | 0.323293 | 0.846214 | 2.06150 |
| 138 | no_input_tanh | 0 | 0 | 0.000000 | 0.705341 | none |
| 138 | balanced_moments | 0 | 0 | 0.000000 | 0.774181 | none |
| 138 | no_alignment | 1 | 1 | 0.357619 | 0.977137 | 2.08172 |
| 139 | baseline | 1 | 1 | 0.213366 | 0.721363 | 2.36699 |
| 139 | no_input_tanh | 0 | 0 | 0.000000 | 0.617582 | none |
| 139 | balanced_moments | 0 | 0 | 0.000000 | 0.808746 | none |
| 139 | no_alignment | 1 | 1 | 0.225968 | 0.727462 | 2.34705 |
| 140 | baseline | 1 | 1 | 0.312511 | 0.817170 | 2.09489 |
| 140 | no_input_tanh | 0 | 0 | 0.000000 | 0.653590 | none |
| 140 | balanced_moments | 0 | 0 | 0.000000 | 0.796327 | none |
| 140 | no_alignment | 1 | 1 | 0.344684 | 0.910383 | 2.10043 |
| 141 | baseline | 1 | 1 | 0.335971 | 0.885596 | 2.04534 |
| 141 | no_input_tanh | 0 | 0 | 0.000000 | 0.670314 | none |
| 141 | balanced_moments | 0 | 0 | 0.000000 | 0.783948 | none |
| 141 | no_alignment | 1 | 1 | 0.370904 | 1.057210 | 2.04215 |
| 142 | baseline | 1 | 1 | 0.379741 | 1.148098 | 2.07932 |
| 142 | no_input_tanh | 0 | 0 | 0.000000 | 0.717024 | none |
| 142 | balanced_moments | 0 | 0 | 0.000000 | 0.777153 | none |
| 142 | no_alignment | 1 | 1 | 0.405756 | 1.448625 | 2.09229 |
| 143 | baseline | 1 | 1 | 0.236922 | 0.704650 | 2.13639 |
| 143 | no_input_tanh | 0 | 0 | 0.000000 | 0.621718 | none |
| 143 | balanced_moments | 0 | 0 | 0.000000 | 0.813043 | none |
| 143 | no_alignment | 1 | 1 | 0.259252 | 0.720395 | 2.12122 |
| 144 | baseline | 1 | 1 | 0.296306 | 0.804722 | 2.18346 |
| 144 | no_input_tanh | 0 | 0 | 0.000000 | 0.694866 | none |
| 144 | balanced_moments | 0 | 0 | 0.000000 | 0.791866 | none |
| 144 | no_alignment | 1 | 1 | 0.318695 | 0.853254 | 2.17294 |

![Seed 131 interventions](seed131_interventions.png)

![All distance curves](distance_interventions.png)

![Training folds](fold_history.png)

![Regularizer occupancy intervention](occupancy_intervention.png)
