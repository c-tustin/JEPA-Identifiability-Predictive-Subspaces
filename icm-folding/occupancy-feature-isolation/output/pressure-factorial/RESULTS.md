# Four-pressure factorial intervention

December 6, 2026. All 64 fits passed independent final dense reload, identity/provenance checks and the twelve bit-exact old-control replays. Each arm has the same starting function and forward loss values; its gradient field is deliberately changed.

Bit order: **near shift, near scale, far shift, far scale**. Each row has four cells (two masses × two initializations).

| Mask | Any turn / 4 | Material (>0.001) / 4 | Junction (>0.1) / 4 | Grid code SD range |
| --- | ---: | ---: | ---: | --- |
| 0000 | 4 | 4 | 4 | 2.973e-05–3.537e-05 |
| 0001 | 0 | 0 | 0 | 0.4967–0.6273 |
| 0010 | 0 | 0 | 0 | 0.05109–0.1622 |
| 0011 | 3 | 3 | 3 | 0.009526–0.01715 |
| 0100 | 0 | 0 | 0 | 2.311–15.99 |
| 0101 | 2 | 0 | 0 | 11.06–17.69 |
| 0110 | 2 | 1 | 0 | 0.01481–20.12 |
| 0111 | 1 | 0 | 0 | 9.355–10.36 |
| 1000 | 0 | 0 | 0 | 0.01792–0.02883 |
| 1001 | 0 | 0 | 0 | 0.5999–0.6247 |
| 1010 | 0 | 0 | 0 | 0.8904–1.066 |
| 1011 | 4 | 4 | 4 | 0.6277–0.6945 |
| 1100 | 2 | 2 | 0 | 2.406–4.743 |
| 1101 | 0 | 0 | 0 | 4.826–8.529 |
| 1110 | 3 | 3 | 2 | 2.957–9.967 |
| 1111 | 4 | 4 | 4 | 0.705–3.143 |

Predeclared predictions held: {'0110': False, '1011': False, '1101': True}.

Minimal folding subsets (exploratory):
- m0.75, initialization 131: 0000
- m0.75, initialization 133: 0000
- m0.875, initialization 131: 0000
- m0.875, initialization 133: 0000

The alignment-only mask 0000 nearly collapses the code (SD around 3e-5) but has a large relative backward fraction. Its registered geometric fold remains counted. A relative fold threshold alone does not identify the large, noncollapsed SIGReg failure. No post-hoc scale filter is substituted for the registered endpoint.

These are trajectory interventions, not a decomposition of a fixed final optimum. Removing a component can change every later code and force. These code-gradient projections also do not constrain actual group motion after propagation through the shared network and Adam. Necessity or sufficiency here applies only to this factorial, architecture, optimizer, laws and update budget. The forward SIGReg value does not generate the ablated arm’s gradient. Sampled geometry supplies no all-input guarantee.

[Measurements](summary.json) · [Audit](verification.json) · [Reversal and code-scale figure](factorial_with_scale.png)
