# December 6: near mass switches the pressure pathway

**Strongest new result:** changing only near occupancy switches whether SIGReg needs the far group's mean-gradient component to sustain a fold. This is a causal mechanism result for the tested profiles, not a complete occupancy-to-fold prediction rule.

All **170 new fits** are complete and independently audited. An additional 46 previously pending fits passed their audits (30 temporal InfoNCE interventions, eight within-region shape swaps, eight shoulder-mass swaps). All failed predictions are retained.

## The decisive mass crossover

[Locked protocol](FORCE_MASS_PROTOCOL.md) · [all 16 cells](output/force-mass/RESULTS.md) · [audit](output/force-mass/verification.json) · [figure](output/force-mass/mass_crossover.png)

Take source-131 and source-136 conditional near/far profiles, each at two common encoder initializations. Change only the probability of drawing a near endpoint. Actual observations, both conditional shapes, input support, source-131 alignment, initial functions, endpoint uniform plan and optimizer schedule stay fixed. The intervention removes only the far group's mean code-gradient component; every other SIGReg gradient component remains.

| Probability below distance 2 | Ordinary SIGReg: folds / 4 | Far-mean gradient removed: folds / 4 |
| ---: | ---: | ---: |
| 62.5% | 4 | 4 |
| 87.5% | 4 | 0 |

Here all fold-positive cells exceed both the material threshold (0.001) and relative junction threshold (0.1); the four high-mass intervention cells have no turn at all. All three predeclared predictions held. At high mass the monotone intervention solutions have target-law code SD 3.20–4.28, versus 1.03–1.26 for ordinary SIGReg. This is an inflated alternative branch, not a clean recovery of the original target or a repair of an already folded encoder.

The earlier native-source discrepancy is therefore not explained solely by different conditional profiles: the pressure dependence can be switched within either profile by near mass alone. This does not locate an exact transition threshold or establish the same mechanism for every occupancy.

![Mass crossover; each curve is centered and scaled under its target law](output/force-mass/mass_crossover.png)

## What the native-source tests establish

[40-cell experiment](output/native-force/RESULTS.md) · [eight-cell replication](output/native-force-confirm/RESULTS.md)

Across the five originally folded source datasets at encoder initializations 131 and 133, ordinary SIGReg folds 10/10. Removing far shift prevents 8/10, covering sources 131,132,133,139; source 136 still folds at both initializations. Source 9109, the previously discovered lower-near-mass exception, also still folds at both initializations. Thus the prediction that far shift was universally necessary failed.

In the primary eight-comparison cohort (131,136,139,9109), removing near shift leaves 1/8 large relative folds; removing near scale or far scale leaves 7/8 each, and all eight retain material folds in either scale-removal arm. No tested individual component is universally necessary. These are prevention-from-initialization trajectory interventions, with the same forward loss values but altered gradient fields. Removing a code-gradient component does not constrain the actual group mean through shared parameters and Adam.

## Other completed tests and corrections

- **[42 layer-freezing fits](output/block-response/RESULTS.md):** large relative folds are all parameters 6/6, readout only 1/6, hidden only 5/6, first layer only 0/6, second layer only 5/6; freezing either hidden layer individually retains 6/6. Both predeclared readout/hidden predictions failed. No single hidden layer is indispensable; readout adaptation can fold in one case. All six old baseline replays and saved frozen parameters are bit-exact.
- **[64 pressure-subset fits](output/pressure-factorial/RESULTS.md):** near shift + far shift + far scale folds 4/4; the proposed near scale + far shift pair folds 0/4. Removing far shift from the complete four-component projection gives 0/4, but that necessity does not generalize to unprojected SIGReg. Two of three predictions failed; twelve old-control replays are bit-exact.
- **[Exact force identity](output/block-force-identity.json):** the implemented loss has an exact finite-frequency excess-landscape gradient. The Gaussian-density picture is an approximation. A group rescale retains a gradient proportional to centered code; earlier wording that all differential tail pull was removed was incorrect. Exact force and projection checks agree within 4.45e-16.
- **[Scale matters](output/pressure-factorial/factorial_with_scale.png):** alignment-only training nearly collapses (grid SD around 3e-5) yet exceeds the relative reversal threshold. All registered counts remain. Report absolute scale alongside relative geometry when interpreting this fixed-Gaussian-target experiment; this does not create a universal scale criterion for InfoNCE.
- **[Temporal InfoNCE audit](output/temporal-interaction/RESULTS.md):** at weight 100, attached encoder gradients prevent 6/6 SIGReg folds; detaching restores all six baseline encoders and Adam states exactly. Weights 1 and 10 still fold 6/6. The corresponding [raw/code experiment](output/interaction/RESULTS.md) was already audited. Neither establishes a no-fold theorem.
- **[Fine-shape audits](output/shoulder/RESULTS.md):** the source-9104/source-9109 conditional shoulder-mass effect survives all eight independent reload/provenance checks, as do the [eight regional-profile swaps](output/deep-shape/RESULTS.md). These are local shape effects and cannot be replaced by near mass alone.

## What remains unresolved

There is still no validated scalar feature or initial-state statistic that reliably predicts folding for arbitrary new occupancy laws. The historical near-mass swap is causal, conditional far shape causes exceptions, and the new crossover shows near mass also changes the gradient pathway. Encoder geometry and optimization remain part of the explanation. We have not proved which residual forces sustain the low-mass branch or derived a universal fold boundary.

The historical five/five split is not evidence that stronger near clustering monotonically increases folding: the originally nonfolded sources are more extremely near-heavy than the folded ones, and controlled dose sweeps have a nonmonotone fold window. The new results refine that mechanism without turning the observed window into a general criterion.

## Reproduction and provenance

Run the listed trainers with `--design`, then `--shard K --shards N`; run the corresponding report or `--audit` after all cells finish. Protocol and code hashes are locked before fitting. Existing locks deliberately reject changed dependencies. In a portable checkout, retain published output as evidence and move each regenerated study's output directory aside before creating new locks; regenerate prerequisite geometry/rigid and source checkpoints first. The source-9109 exact replay additionally needs its earlier native encoder checkpoint. Original and portable dependency hashes can differ through the documented path adaptation; do not overwrite the archived locks or claim such a replay was checked without its prerequisite checkpoint.

Derived checkpoints and intermediate parameter states remain local and are inventoried by hash in the publication manifest. Published summaries contain every cell; audits contain checkpoint hashes. Dense 20,001-point float64 checks are empirical, not all-input injectivity certificates. No actor was retrained in this continuation.
