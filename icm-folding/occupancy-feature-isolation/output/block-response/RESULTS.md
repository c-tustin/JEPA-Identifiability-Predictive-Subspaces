# Layer freezing under block-level SIGReg pressure

December 6, 2026. All 42 fits passed dense reload and provenance checks. The six all-parameter controls reproduce the previous both-rigid checkpoints bit for bit. All frozen parameters remain exactly at their initial values in every saved intermediate and final state. The starting function is identical across arms.

| Trainable parameters | Any turn / 6 | Material (>0.001) / 6 | Junction (>0.1) / 6 |
| --- | ---: | ---: | ---: |
| all | 6 | 6 | 6 |
| readout | 2 | 2 | 1 |
| hidden | 6 | 6 | 5 |
| first | 0 | 0 | 0 |
| second | 6 | 6 | 5 |
| freeze_first | 6 | 6 | 6 |
| freeze_second | 6 | 6 | 6 |

Predeclared readout-only prediction held: **False**. Hidden-only prediction held: **False**.

Layer freezing changes the trainable parameters for both SIGReg and alignment. These interventions establish sufficiency or failure within the tested architecture and 4,000-update budget; they do not prove a unique cause, a global impossibility, or injectivity between grid points. Small turns and large junction folds are reported separately. The input laws are historical pooled-source interventions.

[Measurements](summary.json) · [Audit](verification.json) · [Curves](layer_freezing.png)
