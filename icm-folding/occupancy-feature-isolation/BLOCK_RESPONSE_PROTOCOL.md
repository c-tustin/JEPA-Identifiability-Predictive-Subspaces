# Which encoder parameters turn block pressure into a fold?

Fixed December 6, 2026, before these fits. Follows the 52 rigid-force fits.

The previous test retained an affine code gradient within each group (a constant plus a coefficient times centered code). It removed the residual beyond that affine gradient, not every difference in force between individual tail codes. Shift and scale together folded; either alone did not. The open question is where the network converts these pressures into a nonmonotone function.

## Intervention

Use the existing both-rigid gradient, original tanh(4x) encoder, Adam schedule and 4,000 updates. Laws m0.625, m0.75, m0.875; initializations 131 and 133. Identical actual observation atoms, source-131 alignment plan, endpoint plan (9600131), initial weights and initial codes in every arm.

Seven arms (42 fits): all parameters; readout only (net.4); hidden layers only (net.0 and net.2); first layer only; second layer only; freeze first layer; freeze second layer. Biases follow their layer. Freezing changes both losses' accessible parameters; this localizes sufficiency within the architecture and does not isolate SIGReg from alignment or identify a unique parameter subset. All-parameter controls must reproduce existing both-rigid checkpoints bit for bit.

## Predictions and checks

Working hypothesis: adapting the linear readout of the initial nonlinear features suffices to form the bend. Predict junction folds (backward/total variation > 0.1) in at least 5/6 readout-only cells, versus at most 1/6 hidden-only cells. These are deliberately falsifiable, architecture-specific predictions. All other arms are exploratory localization and all outcomes will be retained. Also report the earlier material threshold > 0.001 and any derivative turn so these definitions cannot be confused.

Save optimizer state, initial state, hashes of laws/atoms/indices/alignment plan, trainable parameter names, and intermediate states at updates 0, 100, 200, 300, 500, 1000, 2000 and 4000. An independent report must reload final checkpoints, recompute 20,001-point float64 geometry, verify frozen parameters stayed bit-identical, verify the shared starting function and baseline replay, and check provenance.

This is a finite-budget, sampled-geometry experiment, not an injectivity proof or a universal occupancy criterion. It uses historical pooled-source laws rather than a fresh validation cohort.
