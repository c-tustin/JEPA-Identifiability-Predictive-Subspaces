# Proposed mechanism experiment — December 8, 2026

Status: distribution audit executed; neural protocol proposed, with explicit
pretraining gates. No learned-retention results and no claim of preregistration.

## 1. Intervention and invariants

Let P,W denote current pollution quartile and wind category, and R,V their
six-hour-future states. Use training-only pollution cut points. The empirical
table is T(P,W,R,V), estimated from the original 2010–2012 complete endpoints.
Preserve the two overlapping marginals

    A(P,W,V) = sum_R T(P,W,R,V)
    B(P,R,V) = sum_W T(P,W,R,V).

Their common margin is M(P,V). Set

    T0(P,W,R,V) = A(P,W,V) B(P,R,V) / M(P,V),

with zero mass for empty strata. This makes W and R conditionally independent
given P,V. Within every fixed (P,V) stratum, construct T1 by rank-aligning the W
and R masses while retaining their row/column sums. Define

    Tq = (1-q) T0 + q T1,  q in {0,.25,.5,.75,1}.

The audit also computes reverse-aligned couplings as a sensitivity candidate;
aligned wind is the primary proposal, chosen on training feasibility only.

Every dose has exactly the same:

- complete present observation law p(P,W) and future observation law p(R,V);
- pollution self-transition law p(P,R), and weather self-transition law p(W,V);
- marginal entropy and single-feature self-predictability;
- weather-next conditional law p(V|P,W), hence reverse incremental predictive
  information I(P;V|W), not merely its unconditioned pairwise correlation;
- law p(R|P,V), and all quantities determined by A and B.

The changed object is how current W and future R couple within (P,V). Higher-order
transition interactions involving them change as part of this intervention. It
is not a claim that an isolated physical causal edge was modified. This protocol
preserves laws of the specified **binned variables**, not every raw-valued,
seasonal or 11-column correlation in the original dataset. Those other columns
are not supplied to the model.

The neutral condition need not have I(W;R|P)=0: W can still inform V, which is
associated with R. Its exact zero is I(W;R|P,V)=0. Report both quantities; never
call q=0 complete removal of all weather forecast information.

## 2. Exact connection to the paper's set-level objective

By the information chain rule,

    I((P,W);(R,V)) = I((P,W);V) + I(P;R|V) + I(W;R|P,V).

The first two terms depend only on A and B and therefore remain fixed. The last
term is zero at q=0. Thus the entire increase in joint predictive information is
exactly the introduced cross-feature conditional link. This is a mathematical
identity for the constructed distribution, not a theorem about learned encoders.

For each fixed stratum the last term is KL(Tq || T0) under the fixed marginals.
It is nondecreasing from q=0 along this mixture ray; the joint set's predictive
information increases without increasing any feature's self-predictability or
its observation exposure. The simpler forecast quantity I(W;R|P) is measured,
not assumed monotone; it also increases strongly in the audited wind proposal.
V appears only in this generator/identity, never as a predictor input.

## 3. An unchanged competitor

Add C, an independent four-bin temperature process derived from the empirical
six-hour temperature self-transition table. It is independent of the P,W process
at both times. This intentionally removes natural temperature/wind/pollution
correlations and is another explicit semi-synthetic aspect.

Mix that temperature table once with the product of its endpoint marginals.
Select the empirical-table mixture weight on training data only, by bisection,
so I(P;R)+I(C;C_next) is halfway between the low/high pollution-wind information.
Freeze this competitor at all doses. The fitted weight is 0.8243271494; its
pollution/temperature set information is 1.0609513035 bits throughout.

At q=0 the named pair P,C outranks P,W; at q=1 P,W outranks P,C. The W,C pair
is also reported. No individual feature's self-transition ranking changes.
This makes feature displacement testable rather than allowing unlimited extra
weather retention with no competition.

Whole-pair codes are only feasible reference encoders. Mixed/partial codes can
be better, and the paper's full feature set includes functions beyond these three
named variables. Failure to switch whole pairs alone does not refute its theorem.

## 4. Model and capacity plan — calibration pending

Observation: one-hot P,W,C (12 inputs). No timestamp, other weather columns,
future wind, temperature side input or supervised pollution forecast loss.
The full transition table factorizes into Tq(P,W,R,V) and the fixed C transition.
All 64 current input states can be enumerated; their law is identical across q.

**Rate-controlled arm:** a JEPA variant whose only transmitted representation is
one of 16 code symbols. Predictor input and target both use those symbols; no
continuous skip path or extra logits may reach a probe or predictor. At most four
bits can pass, so it cannot recover all 64 positive-probability triples exactly.
Both named pairs have 16 states and are individually feasible. Pollution/wind
current entropy is 3.725 bits; pollution/temperature is approximately four bits.

A categorical one-hot latent with an MSE probability predictor gives a Brier-loss
JEPA. Use an explicitly audited noncollapse/code-entropy constraint; the coefficient,
constraint tolerance, straight-through/relaxation schedule and update budget must
be frozen after positive-control calibration. Do not silently replace this arm's
objective with direct mutual-information maximization and call it standard JEPA.
The finite code support bounds entropy but does not make its marginal entropy
identical for every encoder, nor give Gaussian errors. The paper's MSE/MI theorem
is not claimed to hold for this categorical arm.

The audit supplies Bayes-optimal MSE for two *fixed whole-pair one-hot encoders*,
P,W and P,C. Their ranking also reverses between endpoint doses. This is a
separate reference from MI ranking: intermediate switching doses differ. These
numbers exclude code regularization and are not scores for a continuous SIGReg
model or global optima over learned encodings. Before freezing training, verify
that both reference encoders satisfy the final entropy constraint and that their
**full training objective**, including regularization, still changes preference.
If that fails, the proposed prediction is not supported for that loss; report
that outcome and revise explicitly before neural training.

**Continuous companion:** original-style tabular MSE + SIGReg JEPA, gradients
through both encoder endpoints, with fixed small/large latent settings. Its
capacity is empirical. Report saturation if all features are retained at every
dose; do not call that evidence against predictive closure. A result limited to
the rate-controlled arm establishes a finding for that variant, not vanilla JEPA.

Proposed replication: ten paired neural seeds × five doses, common initialization
and data random streams. Budgets are matched across q and frozen after calibration.
No future-feature labels optimize the encoder beyond JEPA's own latent target.
All models train from scratch; changing a readout on old encoders cannot test
feature-selection changes during representation learning.

## 5. Measurements and decision rules

For hard codes K, enumerate all 64 states using their common population weights.
Compute exact Bayes decoding accuracy, H(P|K), H(W|K), H(C|K), their information
fractions 1-H(F|K)/H(F), joint-feature recovery and I(W;K|P). Report both unconditional
and conditional wind information: conditional recovery alone may reflect an XOR-like
mixed code and is insufficient to say wind can be recovered from K alone.
Report the code partition, code usage and entropy, and latent temporal information.
These quantities avoid a weak learned probe masquerading as information loss.

For continuous codes, use validation-selected nonlinear readers, random-encoder
controls and supervised joint-reconstruction positive controls. Exact population
feature-conditionals can additionally be computed for the finite input-state map;
report any latent-precision/noise tolerance used so exact float differences are
not mistaken for robustly accessible information.

Primary contrast: wind's recoverable information at q=1 minus q=0, paired by seed.
The predicted signature includes greater wind recovery, reduced C recovery and
retained pollution recovery, with all generator invariants passing. Report effects
for every seed and uncertainty over optimization seeds, not resampled pairs as if
they were independent empirical environments. Intermediate dose response, conditional
wind information and code partitions are secondary diagnostics. A null result needs
capacity, optimization, target retention and code-regularization checks before it
can count against the proposed mechanism in this implementation.

Independent exact pair encoders, untrained networks, shuffled probe labels and
large-code/no-capacity-pressure controls test measurement and capacity. Add a
sham generator that samples T0 at every nominal q, using the same population sizes;
it should not systematically change retention. Positive controls must demonstrate
that the probe/model can represent the relevant features before interpreting nulls.

## 6. Scope of evidence and next gates

Independent samples from a train-fitted 64-state generator do not create an unseen
station/year or an unseen-state generalization test. Primary exact enumeration is
a controlled finite-population experiment. Optimization seeds describe training
variation conditional on that empirical generator. Replicate fixed choices using
nonoverlapping source-year tables or calendar-block resampled source tables to
assess sensitivity to the estimated environment; report failed manipulation gates.
Do not tune the effect on those replications. The 2014 data was already inspected
in earlier work and cannot be presented as a fresh confirmatory holdout.

Before training: freeze capacity/entropy and actual-loss calibration; define
numerical acceptance tolerances and a power/effect-size plan; archive generator,
source hashes and final model protocol. Then execute the frozen seed/dose grid,
replay selected artifacts and publish all outcomes. An unmodified observational
follow-up on fresh stations/years is required for a stronger natural-data claim.
