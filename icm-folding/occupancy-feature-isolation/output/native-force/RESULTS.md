# Force-component removal from native, unprojected SIGReg

December 6, 2026. All 40 models passed independent dense reload and provenance checks. The source-9109/init-131 baseline exactly reproduces its earlier checkpoint. All gradient residuals beyond the removed component remain present.

| Removed component | Any turn / 8 | Material (>0.001) / 8 | Junction (>0.1) / 8 | Native code SD range |
| --- | ---: | ---: | ---: | --- |
| original | 8 | 8 | 8 | 0.8495–1.383 |
| no_near_shift | 3 | 2 | 1 | 0.003458–13.07 |
| no_near_scale | 8 | 8 | 7 | 0.6569–0.8061 |
| no_far_shift | 4 | 4 | 4 | 0.9043–4.784 |
| no_far_scale | 8 | 8 | 7 | 0.7986–1.776 |

Predeclared predictions held: {'original': True, 'no_far_shift': False, 'no_near_scale': True}.

The absolute SD and all small turns are retained. The endpoint is the predeclared relative backward fraction; collapse or inflation must be distinguished when interpreting mechanisms. Removing a group-mean code-gradient component does not hold the group mean fixed: the shared network and Adam can still move it indirectly. These interventions change the gradient field along the full trajectory. They do not establish a new loss function, a universal occupancy threshold, a global optimum, or all-input injectivity. Native source 9109 is an already inspected exception, not a new held-out source.

[All cells](summary.json) · [Audit](verification.json) · [Curves](native_force.png)
