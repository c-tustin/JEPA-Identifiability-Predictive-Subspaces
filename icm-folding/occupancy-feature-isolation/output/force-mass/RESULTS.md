# Near-mass crossover of far-shift removal

December 6, 2026. All 16 cells passed independent dense reload, provenance/source/plan/initialization checks and exact realized-mass checks. Both conditional shapes and alignment remain fixed within each source.

| Target near mass | Arm | Any turn / 4 | Material / 4 | Relative junction / 4 | Target-law SD range |
| ---: | --- | ---: | ---: | ---: | --- |
| 0.625 | original | 4 | 4 | 4 | [0.8120881117887042, 0.8409739697107413] |
| 0.625 | no_far_shift | 4 | 4 | 4 | [0.9063897059172757, 1.0144185732803606] |
| 0.875 | original | 4 | 4 | 4 | [1.0299608271273502, 1.2596686676446571] |
| 0.875 | no_far_shift | 0 | 0 | 0 | [3.198719326956666, 4.276043863725556] |

Predictions held: {'original': True, 'low_no_far_shift': True, 'high_no_far_shift': True}.

These are two inspected historical profiles and two initializations. The endpoint and all failed predictions are retained; no universal occupancy or force criterion follows. Removing a code-gradient component does not fix actual group motion through the network and Adam.

[All cells](summary.json) · [Audit](verification.json)
