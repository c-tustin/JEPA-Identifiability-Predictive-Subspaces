# Frozen nonlinear readers and matched supervision — December 6, 2026

Fixed before this follow-up's training. This is exploratory reuse of the inspected
2014 test year, not a new confirmatory holdout. No new representation pretraining.

- Reopen all 18 original pilot checkpoints. Verify data/preprocessing and source
  snapshot hashes and reproduce their original ridge forecasts before comparison.
- Keep exact six-hour, complete-endpoint pairs and the original 2010–2012 training,
  2013 validation, 2014 test split. No new predictors, weather bypass or future
  observations. Forecast raw-unit future PM2.5 by squared error.
- For each frozen latent, fit a 64–64 GELU scalar head, with train-only input and
  target standardization. Compare to the original seven-penalty ridge reader on
  the same latent. Encoder parameters receive no updates.
- Matched supervised controls use the exact original 11–64–64–k GELU encoder
  followed by that scalar head (k=2,8), trained end to end. Initialize encoders as
  in the pilot, without JEPA pretraining. The latent affine standardization is
  fixed from train-only initial encoder outputs, and remains differentiable.
- Controls: identically initialized but frozen random encoders at k=2,8, and a
  direct 11–64–64–1 MLP on the original transformed inputs. Full-input MLP is an
  access-to-information reference; it is shallower than encoder-plus-head models.
- Seeds 0,1,2, paired across conditions; the reader seed equals the corresponding
  encoder seed. Seed variability therefore combines reader and encoder effects.
- Each fit considers learning rates {0.001,0.0003} × AdamW weight decay {0,0.01}.
  Batch size 256, gradient clipping 5, CPU float32, two threads, 1,500 updates per
  candidate. Shared source-pair index streams by seed. Evaluate validation raw-unit
  MSE every 250 updates and at update 1; choose the candidate/checkpoint with
  smallest validation MSE (first in iteration order breaks ties). No refitting on
  validation or train+validation, and no test evaluation before selection finishes.
- Recompute each selected model's forecasts from its serialized checkpoint;
  save test predictions, source/data/checkpoint hashes, all validation curves,
  settings, runtime, train/validation/test metrics and monthly RMSE.
- Report all seeds, paired ridge-to-nonlinear RMSE gains, and matched supervised
  gaps. Include descriptive paired seven-calendar-day-block bootstrap intervals
  (2,000 resamples) on seed-averaged squared errors; intervals describe temporal
  variation within 2014 conditional on these fits, not population generalization.
  Report sensitivity to 1- and 28-day blocks without selecting favorable intervals.

Interpretation: an improved nonlinear frozen reader demonstrates a limitation of
ridge for this target. A remaining supervised gap is evidence consistent with a
representation/learning limitation under these tested readers and budgets, not
proof that the encoder discarded information. Failure of one MLP reader does not
prove absence of decodable information. Supervised controls use future pollution
labels to optimize the encoder; the JEPA encoder never received those labels.
The study does not establish predictive closure or causal weather effects.
