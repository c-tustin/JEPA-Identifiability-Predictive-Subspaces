# Why the code folds: evidence and working explanations

Written November 22, 2026; updated the same day with the kernel test, the force landscape and the phase map. This organizes every fold experiment in this study around one mechanism. Each claim
below is labelled by its evidence:
- **tested**: pre-registered and confirmed;
- **falsified**: pre-registered and failed;
- **observed**: measured, but not pre-registered.

Updated December 6, 2026 with [170 new audited fits](DECEMBER_6_RESULTS.md), including a causal near-mass crossover, [layer-freezing results](output/block-response/RESULTS.md) and an [exact force/projection check](block_force_identity.py). None of this is an analytic guarantee or an exact predictor for new occupancy laws. Earlier mechanistic hypotheses below are retained with their failed causal tests.

![framework](output/framework.png)

![phase map](output/phase.png)

## The one-sentence version

The experiments connect three ingredients in the large SIGReg folds studied here:
- an objective forces the code histogram toward a fixed shape;
- the histogram starts out lopsided;
- the encoder's parametrization lets that pressure turn into a bend of the code curve. With an identical starting
  histogram, changing only what the encoder can move changed the outcome.

At each update the retained code gradient needs four coefficients. SIGReg's force can be cut down to "move the spike and the tail as blocks, and
adjust each block's spread", and the fold still forms in 12 of 12 cases, with the same size. Position alone or spread
alone does not fold.

**Revised twice after causal tests below.**
- "The spike can't stretch, so bending wins the race": falsified.
- "A residual force beyond group shift and rescale is needed": falsified. Rescale still gives different codes different forces; the earlier claim that all differential pull was removed was too strong.

Layer freezing now localizes some of the response: readout-only training gives a large fold in 1/6 cells; hidden-only and second-hidden-layer-only each give 5/6. Either hidden layer can be frozen individually and all 6/6 cells still fold. There is no single indispensable layer among those tested. Near mass now demonstrably changes which pressure pathway is needed: far-shift removal prevents all four high-mass folds but none of four low-mass folds with conditional profiles fixed. The residual mechanism sustaining the low-mass branch remains open.

Training ends in one of three states:
- **stretched**: monotone and symmetric;
- **folded**;
- **inflated**: the code scale blows up so the heavy region alone looks Gaussian, and the tail is left out of SIGReg's
  reach.

Which state wins is set jointly by the near mass and by how strongly the encoder's input squashes the near-wall region
(the phase map above).

## The three ingredients

### 1. A force: SIGReg targets a fixed shape for the code histogram

SIGReg asks that the histogram of codes across states look like N(0, 1). The code is a scalar function f(d) of
distance, so the histogram is just the occupancy P pushed through f.

| Objective | Fixed shape target? | Folds? |
| --- | --- | --- |
| SIGReg, or only its even (cosine) half | yes | yes |
| variance control + skewness penalty | yes | yes |
| InfoNCE + skewness penalty | yes | yes |
| InfoNCE, temporal InfoNCE, variance control alone | no | no |

**Tested.** Adding only a skewness penalty to InfoNCE makes it fold under the same occupancies.

Raw/code InfoNCE has no explicit Gaussian marginal target. With an unrestricted critic, an invertible code transformation could be absorbed by the critic; our finite neural critic and finite training budget do not establish that invariance. The absence of a Gaussianization force is a supported distinction, not a no-fold theorem. The same qualification applies to the tested temporal InfoNCE objective, which uses a different scorer.

There is direct gradient evidence too: [raw/code](output/interaction/RESULTS.md) and [temporal](output/temporal-interaction/RESULTS.md) InfoNCE at weight 100 prevent all six tested SIGReg folds each. Detaching the encoder restores all six folds and reproduces the zero-weight encoder parameters and Adam states exactly. Lower weights can still fold. This tests prevention from initialization, not repair of an already folded encoder. The variance control elsewhere has small turns and some material folds; the table above refers to the particular large-junction-fold comparisons, not universal fold freedom.

### 2. What the force pushes on: a heavy cluster next to a tail

Through the initial encoder, the near-wall states (d < 2) become a spike and the far states a tail (panel a). This
histogram is skewed.

**Exact finite-frequency force.** Write C_j = mean cos(t_j y), S_j = mean sin(t_j y), and g_j = exp(−t_j²/2). The implemented loss is N times MMD² with the finite-frequency kernel k(u,v) = Σ_j w_j cos(t_j(u−v)). For a batch of N codes, its gradient on code u is exactly twice the derivative of

  E_finite(u) = Σ_j w_j [(C_j−g_j) cos(t_j u) + S_j sin(t_j u)].

[block_force_identity.py](block_force_identity.py) checks this and the group projection below to maximum error 4.45e−16 in three test laws ([audit](output/block-force-identity.json)). The finite-frequency kernel approximates a Gaussian kernel. Its continuous Gaussian-kernel approximation gives the excess landscape

  E(u) = (code histogram blurred by a unit Gaussian)(u) − (N(0, 2) density)(u),

and codes would slide downhill on E in code space. [force_landscape.py](force_landscape.py) compares this approximation against the exact SIGReg1D
gradient: correlation ≥ 0.999 on skew-normal laws and on the three native initial code laws, with zero-crossings
matching to 0.01.

E is high where the codes over-fill the Gaussian (at the spike) and low where they under-fill it (in the gap between
spike and tail). This gives a sign pattern:
- codes in the spike are pushed outward;
- codes between the gap's bottom and the tail's own crest are pulled back: the pull-back band;
- codes beyond the crest slide outward: the start of ejection.

The band depends on the law. The earlier values 1.1 and 3.45 were specific to a skew-normal:

| Near mass | Pull-back band (standardized) | Tail at initialization |
| --- | --- | --- |
| 0.5 | 0.43–2.17 | median 1.0, end 1.98: it sits in the gap and just compresses |
| 0.75 | 1.04–3.02 | end 2.89: the whole tail is pulled back |
| 0.9375 | 1.63–4.63 | median 3.8, end 5.88: the outer part slides out |

For the baseline encoder, the near mass m sets where the tail sits, giving three regimes (panel c, 307 audited fits):

| Regime | Near mass | What happens |
| --- | --- | --- |
| balanced | ≤ 0.5 | Spike and tail have similar mass. The histogram is roughly symmetric, the pull is weak and symmetric, and the tail just compresses. Monotone. |
| skewed, tail in reach | about 0.6–0.9 | The tail sits in the pull-back band, so it is pulled back. This is the fold regime. |
| tail out of reach | ≳ 0.92 | The light tail starts beyond the band and is pushed out (ejection). SIGReg instead fits the spike alone, by inflating the code scale (raw sd ≈ 3). Monotone. |

**Tested.**
- Removing asymmetry at fixed near mass stopped the fold in the tested interventions. This does not establish a universal necessary condition; the earlier corpus includes low-skewness exceptions.
- Ejection: traced exactly at m = 0.9375.

**Falsified.**
- Skewness is not sufficient. Laws whose skewness came from far mass piled at d 2–3, with no spread tail, did not fold.

### 3. Which response wins: how strongly the encoder squashes the heavy region

> **Read with the causal stretch test below.** The stretch-versus-bend race in this section was the working hypothesis.
> Holding the starting histogram fixed falsified it at m = 0.625 and 0.75: the fold formed on schedule even when the
> spike could stretch. The measurements here stand; the interpretation is revised below.

A skewed histogram can be made Gaussian in two ways:
- **Stretch the heavy region.** For an ideal continuous law with a strictly increasing CDF, the quantile map Φ⁻¹(F_P(d)) is monotone. A deterministic mapping of empirical atoms cannot exactly produce a continuous Gaussian law.
- **Bend the tail** back over the heavy region, which folds the code.

Gradient descent takes whichever the encoder can express quickly. That is set by its tangent kernel: how far moving one
state's code drags another's. The measurements below use [kernel.py](kernel.py) at both initializations; 0 means two
codes can only move together.

| Encoder input map | Near cluster d 1 vs 1.9 | Tail d 4 vs 16 | Folds at m = 0.625–0.875? |
| --- | ---: | ---: | --- |
| `tanh(4x)` (baseline) | 0.003–0.005 | 0.14–0.16 | yes, all 6 |
| `x` | 0.06 | 0.02–0.03 | no, 0 of 6 |
| `tanh(x)` | 0.03–0.04 | 0.02–0.03 | no, 0 of 6 |

In the baseline encoder, the near cluster is locked together, because `tanh(4x)` squashes d = 1–2 into 3.5% of the input
range. Spreading the cluster is therefore slow, while the tail can bend freely. Panel b shows the race at m = 0.75 (replays
bit-identical to the saved fits):
- **Baseline:** the far end of the tail drops from 2.9 to 0.3 standard deviations within about 500 steps, passing the tail
  median that stays near 1.8. The code curve turns back: a fold. The cluster spreads only later.
- **`x` input:** the tail moves as one block (end minus median stays about 0.3), while the cluster spreads from 0.35 to
  0.7. Skewness reaches 0 monotonically.

**Observed** (the geometry test, 48 fits):
- Changing only the input map, with the same occupancies, initial weights and training, removed every fold (0 of 32 fits
  under `x` and `tanh(x)`, at m from 0.125 to 0.9375).
- The initial skewness was up to 2.7 in these encoders, so this falsified the pre-registered skewness rule (19 of 38
  correct) and both of its specific hypotheses.

**Falsified** (the compact-cluster test, 32 fits): the refined guess "a cluster with tiny input span is enough" failed.
- A cluster squeezed into d ∈ [1, 1.02) under `x` did not fold.
- A wide cluster did fold at initialization 133 under both unsquashed maps.

**Prospective kernel test** ([protocol](KERNEL_PROTOCOL.md), [code](kernel_test.py), 52 fits; 40 of 52 correct).
- **The prediction.** Fold if the locking ratio L = decoupling(tail)/decoupling(cluster) at initialization exceeds 5.
- **What held.** Fold fraction rose across L bins (0.50, 0.57, 0.96), so the ordinal prediction held.
- **What failed.**
  - At m = 0.75, every map from `tanh(1.5x)` up folded, even at L = 2.
  - At m = 0.875, maps `tanh(1.5x)`–`tanh(2.5x)` ended inflated, not folded, even at L = 26.
  - Spearman correlation between log L and backward fraction was −0.04, not positive (predicted positive).
- **What decided it.** Within each map, all four initializations gave the same outcome. The squashing strength k of
  `tanh(kx)` decides; the initialization-to-initialization variation in L does not.

**A first-order statistic also failed** (recorded before the kernel test). It used the instantaneous kernel-filtered
velocity at initialization ([kernel_race.py](kernel_race.py)) and made 73–133 errors in 418 fits, against 44 for near
mass alone. The fold develops nonlinearly over about 300 steps.

**Phase map** ([phase.py](phase.py), exploratory, initialization 131; 45 cells). The fold threshold in k depends on the
near mass:

| near mass | smallest squashing that folds |
| --- | --- |
| 0.5 | 6 |
| 0.625 | 2 |
| 0.75 | 1.5 |
| 0.875 | 3 |
| 0.9375 | 6 |

Below the threshold, low near mass ends stretched and high near mass ends inflated. The fold is easiest near
m ≈ 0.7. There the histogram is skewed enough to create a strong pull-back, and the tail is heavy enough to stay within
the kernel's reach.

The fold versus no-fold boundary at m = 0.75 and 0.875 repeats at 2–4 initializations. One exception to the simple
picture: under `x` at m = 0.875, the run sat in the inflated state for about 1,000 steps and then stretched (race replay).
So the inflated state can be transient, and the map shows the state at 4,000 updates.

## Causal stretch test: starting histogram held fixed

([protocol](STRETCH_PROTOCOL.md), [code](stretch.py), [timing replays](stretch_race.py); 36 fits, pre-registered)

The baseline encoder gets one extra input channel whose weights start at zero, so the initial code is bit-identical
(maximum difference 0) and the starting histogram is the same. The channel is nonzero only near the wall (near-only:
the spike can stretch), only far from it (far-only: the tail bends more), or everywhere as a copy of `tanh(4x)`
(duplicate: control).

| Channel | m = 0.625 | m = 0.75 | m = 0.875 | Prediction |
| --- | --- | --- | --- | --- |
| near-only | fold 4/4 | fold 4/4 | no fold 4/4 | no fold in ≥ 10 of 12, **failed** (4 of 12) |
| far-only | fold 4/4 | fold 4/4 | fold 4/4 | fold in ≥ 10 of 12, held |
| duplicate | fold 4/4 | fold 4/4 | fold 4/4 | fold in ≥ 10 of 12, held |

**What this establishes.**
- **Causal, at m = 0.875:** the same starting histogram folds or does not depending only on what the encoder can move,
  at all four initializations. The starting histogram alone does not decide the outcome.
- **The stretch race is falsified at m = 0.625 and 0.75.** Bit-exact replays at m = 0.75, initialization 131:
  - with the near-only channel, the spike stretched much faster (spread 0.58 at step 300 against 0.28 for the
    duplicate), and skewness fell faster;
  - the tail's far end still crossed its median at step 300, the same step as the duplicate.
  The fold forms regardless of how fast the spike stretches.
- **At m = 0.875 the channel changed the path.** The near-only run went to the inflated state (sd ≈ 1.6) for about
  1,000 steps and then stretched; the duplicate folded at step 240.

**Revised mechanism (since falsified by the rigid test below).** The force landscape pulls the tail's far end back harder than its middle, because the landscape
steepens toward the tail's crest. If the encoder lets the end move independently, the end overtakes the middle. The
evidence for each part:
- tail decoupling 0.14–0.16 under `tanh(4x)` against 0.02–0.03 under `x`;
- folds under every map that resolves the tail;
- the race traces.

Stretching the spike competes with this only near the top of the fold window, where the tail starts near its crest.

**Not yet tested causally:** reducing only tail bendability with the starting histogram held fixed. Zero-initialized
channels can add flexibility but not remove it. That test needs a different design, such as freezing the parameters that
move the tail.

## Rigid-force tests: which part of SIGReg's force is needed

([protocol with two addenda](RIGID_PROTOCOL.md), [code](rigid.py); 52 fits, each condition pre-registered before it was
trained)

The baseline encoder is used, with an identical start and loss value. Only the gradient that SIGReg sends to the codes is
projected. "Rigid" means a group (spike: d < 2; tail: d ≥ 2) receives only a block shift plus a rescale about its own
mean; "shift" and "scale" keep only one of those two parts.

| Condition | m = 0.625 | m = 0.75 | m = 0.875 | Prediction |
| --- | --- | --- | --- | --- |
| tail rigid | fold 4/4 | fold 4/4 | fold 4/4 | no fold, **failed** |
| spike rigid | fold 4/4 | fold 4/4 | fold 4/4 | fold, held |
| both rigid | fold 4/4 | fold 4/4 | fold 4/4 | fold, held |
| shift only (both groups) | — | no fold 4/4 | no fold 4/4 | fold, **failed** |
| scale only (both groups) | — | no fold 4/4 | no fold 4/4 | no fold, held (scale blows up, sd 12–17) |

What this establishes:
- **The detailed shape of SIGReg's force is not needed.** With only block shift and rescale for each group, the fold
  forms at every mass and initialization, with backward fraction 0.33–0.37, the same as unmodified SIGReg.
- **A force residual beyond affine dependence on tail code is not needed** (tail rigid still folds). For group codes y_i and original code gradients g_i, the retained gradient is mean(g) + (y_i−mean(y))·Σ(g·(y−mean(y)))/Σ(y−mean(y))². The rescale term still supplies code-dependent differential pull. The exact projection and orthogonality identities are checked in [the force audit](output/block-force-identity.json).
- **Neither of the two tested parts alone reproduced the fold.** Moving the blocks alone leaves the code skewed and monotone (skewness 1.4–2.5).
  Rescaling alone inflates the code.

## How sure each claim is

| Claim | Status |
| --- | --- |
| SIGReg's force is the slope of a finite-frequency excess landscape | exact identity; Gaussian-density version is an approximation |
| Adding a skewness target makes the tested InfoNCE fits fold | pre-registered, held; plain InfoNCE is not guaranteed fold-free |
| The encoder's parametrization causally changes the outcome from an identical start | pre-registered, held at m = 0.875 (4/4 initializations) |
| Removing asymmetry at fixed mass prevents the tested folds | pre-registered, held; not a universal necessity theorem |
| "The spike can't stretch, so the tail bends" (race) | **falsified** at m = 0.625 and 0.75 |
| The fold needs a gradient residual beyond affine tail shift/rescale | **falsified** (tail rigid still folds); affine differential pull remains |
| Block-level SIGReg (shift and rescale of spike and tail) is enough to fold | pre-registered, held (12/12) |
| Block shift alone, or block rescale alone, is enough | shift-only **falsified** (0/8); scale-only did not fold, as predicted |
| A single hidden layer is indispensable | **not supported**: freezing either one retains 6/6 large folds |
| Readout-only reliably reproduces the large fold | **falsified**, 1/6; hidden-only and second-layer-only give 5/6 each |
| How the coupled pressures select a folded trajectory | **open** |
| Phase map and its wedge shape | exploratory; one initialization per cell outside the 0.75 and 0.875 rows |
| All of the above | one MLP architecture, one data source, 4,000 updates, fold threshold 0.1 |

## How the earlier puzzles fit

| Earlier puzzle | Explanation in this framework |
| --- | --- |
| "Mass below distance 2 causes the fold." | In the baseline encoder, d < 2 is exactly the squashed region, so near mass sets both the spike and where the tail sits. |
| Skewness is necessary but not sufficient. | Skewness creates the force (2); whether the tail bends depends on the tail being spread and on the kernel (3). |
| The fold disappears above m ≈ 0.92. | In the baseline encoder, the tail starts past its crest on the landscape and the run ends inflated (2). Stronger squashing (`tanh(6x)`) folds even there (3). |
| The same law folds at one initialization and not another. | Laws on the phase boundary for the baseline encoder. Away from the boundary, initializations agree (kernel test). |
| The tested plain InfoNCE fits did not fold. | No explicit Gaussian marginal target; collisions also impair discrimination. This is empirical, not a guarantee. |
| The InfoNCE gradient prevents the tested SIGReg folds at sufficient weight. | Attached/detached experiments: 6/6 prevented for each variant at weight 100; detaching restores bit-exact baseline encoders. Late repair was not tested here. |

## What is still open

0. **How the encoder converts block-level pressure into a bend.** [Layer-freezing tests](output/block-response/RESULTS.md) are complete. The [64-fit four-pressure factorial](output/pressure-factorial/RESULTS.md) is audited. Near shift + far shift + far rescale folds in 4/4, while near rescale + far shift folds in 0/4, falsifying the proposed pair. Removing far shift from the four-component gradient gives 0/4 folds. The [native unprojected-gradient test](output/native-force/RESULTS.md) is audited and falsifies universal far-shift necessity; see the December 6 native-source section below.
1. **Why the threshold curve has its shape.** A reduced model should reproduce the U-shaped fold threshold in (k, m) and the new mass-dependent pressure pathway. It must not assume the falsified stretch-versus-bend race.
2. **Is the inflated state stable?** It can be escaped (under `x` at m = 0.875 it was), so longer runs would show
   whether the inflated cells eventually stretch or fold.
3. **Other architectures.** Wider or deeper encoders, and encoders without input squashing but with other
   compressions (for example a learned first layer that saturates).
4. **A law-weighted predictor.** One that uses where each occupancy's spike and tail fall in the encoder's input; the
   compact-cluster misses suggest it is needed.

## Reproduce

- [geometry.py](geometry.py) and [GEOMETRY_PROTOCOL.md](GEOMETRY_PROTOCOL.md): input-map test; results in
  `output/geometry/summary.json`.
- [compact.py](compact.py) and [COMPACT_PROTOCOL.md](COMPACT_PROTOCOL.md): compact-cluster test; results in
  `output/compact/summary.json`.
- [race.py](race.py): bit-exact replays with race statistics, in `output/geometry/race/`.
- [kernel.py](kernel.py): tangent-kernel decoupling, in `output/kernel.json`.
- [kernel_test.py](kernel_test.py) and [KERNEL_PROTOCOL.md](KERNEL_PROTOCOL.md): prospective test; results in `output/kernel-test/summary.json`.
- [force_landscape.py](force_landscape.py): excess-landscape identity; `output/force_landscape.json`.
- [phase.py](phase.py): phase map; `output/phase.json`.
- [rigid.py](rigid.py) and [RIGID_PROTOCOL.md](RIGID_PROTOCOL.md): rigid-force tests; `output/rigid/summary.json`.
- [stretch.py](stretch.py), [STRETCH_PROTOCOL.md](STRETCH_PROTOCOL.md) and [stretch_race.py](stretch_race.py): causal stretch test; `output/stretch/`.
- [framework_figure.py](framework_figure.py): both figures above (`python3 framework_figure.py phase` also draws the map).
- Earlier skewness and cluster tests: [output/skew/RESULTS.md](output/skew/RESULTS.md).

## December 6: four-pressure factorial and the scale caveat

[Protocol](PRESSURE_FACTORIAL_PROTOCOL.md), [all 64 results](output/pressure-factorial/RESULTS.md), [audit](output/pressure-factorial/verification.json), [figure](output/pressure-factorial/factorial.png). All twelve prior-control replays are bit-exact.

Bit order is near shift, near rescale, far shift, far rescale. Mask 1011 folds in 4/4; 0110 in 0/4; 1101 in 0/4; 1110 in 2/4; full 1111 in 4/4. Thus the near-rescale-plus-far-shift sufficiency prediction and the necessity of near rescale both failed. Necessity of far shift *within the full four-component projection and these four cells* held. The native-source transfer test below falsifies extending far-shift necessity to ordinary SIGReg.

The alignment-only mask 0000 has relative backward fraction >0.1 in all four cells, but grid code SD is only 2.97e-5–3.54e-5. The far-only mask 0011 also has some large relative reversals at SD 0.0095–0.0172. All registered geometric outcomes remain counted. In this fixed-unit Gaussian-target setting, absolute scale distinguishes these near-collapsed curves from the ordinary SIGReg branch; this does not justify a universal scale threshold for InfoNCE, whose code scale has a different interpretation. A shape target is therefore not a general necessity theorem for a geometric turn.

A retained code-gradient component is not a constraint on actual group motion: shared network parameters and Adam can turn it into a different function-space response. Conversely, removing far shift at the code-gradient level does not hold the far group's mean fixed.

## December 6: native sources falsify a universal four-pressure explanation

[Primary 40-cell protocol](NATIVE_FORCE_PROTOCOL.md), [results](output/native-force/RESULTS.md), [audit](output/native-force/verification.json). Each ablation subtracts only one affine group-gradient component from ordinary SIGReg, preserving the entire residual. The source-9109 baseline replays its existing checkpoint bit for bit.

| Original-gradient arm | Relative junction folds / 8 |
| --- | ---: |
| Ordinary SIGReg | 8 |
| Remove near shift | 1 |
| Remove near rescale | 7 |
| Remove far shift | 4 |
| Remove far rescale | 7 |

The prediction that far shift is necessary failed: removing it prevents both source-131 and both source-139 folds, but both source-136 and both source-9109 fits still fold. Removing near shift prevents most, with a source-131/initialization-131 counterexample retained. Removing either rescale component alone still leaves material folds in all eight cases. No tested individual component is universally necessary across these trajectories.

An independently locked [eight-cell replication](NATIVE_CONFIRM_PROTOCOL.md), [results](output/native-force-confirm/RESULTS.md), [audit](output/native-force-confirm/verification.json), covers the remaining original folded sources 132 and 133: ordinary SIGReg folds 4/4, no-far-shift 0/4. Across the five original folded sources, removing far shift prevents 8/10 folds (131,132,133,139), with source 136 unchanged at both initializations. The near-collapsed alignment-only control does not explain these counterexamples: native code SD remains about order one where those SIGReg fits still fold.

The two resistant sources have lower native near mass. The separately locked [16-cell mass crossover](output/force-mass/RESULTS.md) is complete and independently audited. With source-131 and source-136 conditional profiles held fixed, ordinary SIGReg folds 4/4 at each near mass. Removing far shift retains 4/4 folds at 62.5% near mass but removes all turns in 4/4 at 87.5%. All three predeclared predictions held. Thus near mass causally switches this pressure dependence within either profile. The high-mass monotone solutions inflate the target-law code SD to 3.20–4.28; this is an alternative branch, not a clean repair or a universal threshold. [Complete December 6 results](DECEMBER_6_RESULTS.md).
