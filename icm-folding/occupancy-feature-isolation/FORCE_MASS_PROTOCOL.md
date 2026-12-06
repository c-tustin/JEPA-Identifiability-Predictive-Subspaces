# Does near mass change which SIGReg pressure the fold requires?

Fixed December 6, 2026, after scoring the native-force tests, before these 16 fits. Removing far-mean code gradient prevents folds in sources 131,132,133,139 (all near mass >0.84) but not source 136 (0.686) or 9109 (0.567). This could be near mass or another source-profile difference.

Cross the conditional profiles of sources 131 and 136 with near masses 0.625 and 0.875, initializations 131 and 133, and original SIGReg versus no-far-shift. Sixteen fits. Sampling uses actual observations, inverse conditional empirical CDF and the same uniform plan 8900131 in all cells. Keep both conditional shapes, input support, source-131 alignment, initial function, Adam schedule and 4,000-update budget fixed. This is a pure endpoint marginal intervention; alignment remains from source 131.

Use native_force.py unchanged through a wrapper, with separate mass-specific output/lock directories. Checkpoint identities explicitly label target mass and original source mass; do not call the reweighted law native. Far-shift removal subtracts only the far group's constant code-gradient component and retains the entire residual.

Predictions: original SIGReg folds (>0.1 backward fraction) in at least 7/8 total control cells. At mass 0.625, no-far-shift still folds in at least 3/4; at mass 0.875, it folds in at most 1/4. This tests a mass-dependent pressure pathway, not a general near-mass predictor. All any-turn/material/junction outcomes and code scales are retained. Independent dense reload, provenance/plan/initialization checks, exact realized sampling and weighted population-scale reporting required. Two historical profiles, not a fresh source cohort or an injectivity theorem.
