# Factorial test of the four retained SIGReg pressures

Fixed December 6, 2026, after observing partial layer-freezing results and before training these cells. This is a follow-up to the rigid-force experiment, which found folds with group shift + scale, but none with shifts alone or scales alone.

## Design

Four switches, in this order: near shift, near scale, far shift, far scale. A switch retains the corresponding component of SIGReg's code gradient; every switch leaves forward code and loss values unchanged. Each group receives its original affine-projected gradient when both switches are on, its mean gradient for shift alone, its centered-code component for scale alone, and no SIGReg gradient when both are off. Alignment is unchanged.

All 16 subsets × masses 0.75 and 0.875 × initializations 131 and 133 = 64 fits. Same actual pooled-source observations, baseline encoder, endpoint plan 9600131, source-131 alignment plan and Adam schedule as rigid.py. Four thousand updates. Each subset is trained from scratch from the identical function; this tests the entire training trajectory, not an infinitesimal or single-step attribution.

Masks 1111, 1010 and 0101 must reproduce respectively both-rigid, shift-only and scale-only prior checkpoints exactly. Mask 0000 is alignment-only. Never reinterpret the unchanged forward SIGReg loss as the objective whose gradient is followed in an ablated arm.

## Predictions

Specific hypothesis: expanding the near group while shifting the far group toward it suffices to create the large fold. Predict mask 0110 folds (backward fraction > 0.1) in at least 3/4 cells; removing near scale (1011) or far shift (1101) leaves at most 1/4 large folds each. All other outcomes are exploratory and all failures will be retained. A component being necessary among these projections is not evidence it is necessary under the unprojected objective, other optimizers, or other distributions.

Independent audit: reload all 64 final models on a 20,001-point float64 log-distance grid; verify provenance, source and sampling hashes, identical starts, exact pre-existing control replays, and publish all 16 masks with any-turn, material (>0.001) and junction (>0.1) counts. Retain intermediate parameter states at updates 0,100,200,300,500,1000,2000,4000. No analytic guarantee is claimed.
