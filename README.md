# Lean 4 formalization and scripts for the RQMC confidence-interval impossibility theorem

[Hexagon 2612.01053v1](https://hexagonmath.org/2612.01053v1) · [Single-column PDF](reading-edition/main.pdf) · [LaTeX source](reading-edition/main.tex)

Companion repository for the preprint *Impossibility of Finite-Sample Valid Randomized Quasi-Monte
Carlo Confidence Intervals from Replicate Means Without Integrand Bounds* (Samuil Petkov).

<!-- mathematical-illustration -->
## How can every sample miss a whole unit of area?

Suppose three groups of points give nearly identical estimates of an integral. Now add $(N+1)x^N$ to the function on $[0,1]$. The integral increases by exactly one for every positive integer $N$. Yet at every fixed sample point below 1, the added value tends to zero as $N$ grows. Even an analytic function can hide a large change in a narrow strip at the endpoint.

Small changes in the sample means alone do not rule out a procedure that reacts to tiny differences. Petkov’s proof adds random analytic perturbations with zero integral and shows that the resulting distributions of the means can become arbitrarily close in total variation. This answers Zexin Pan’s question for infinite-precision linearly scrambled binary nets with digital shifts. Using only replicate means and no common size bound, no finite-endpoint interval can guarantee positive finite-sample coverage uniformly over the paper’s analytic class.

![A narrowing spike keeps unit area while the changes in three four-point sample means shrink toward zero.](docs/intuition/motion.gif)

These three fixed point sets illustrate the spike term alone, with the vertical scale following its peak and the mean scale fixed. [Reproduce the animation](docs/intuition/make_motion.py)
<!-- /mathematical-illustration -->

## Contents

| File | What it is |
|---|---|
| `Proof.lean` | Self-contained Lean 4 formalization (9,086 lines). SHA-256 `747acee19eaff3073a11548b8baa41234d4ef473bfd35bb95528a3ee5990dbab`, as cited in the paper. |
| `CheckAxioms.lean` | Prints the axioms used by the main theorem. |
| `scripts/scout.py`, `scripts/explore.py` | Python scripts for the numerical illustrations in Section 5.3 of the paper (not formally verified). |
| `lakefile.toml`, `lake-manifest.json`, `lean-toolchain` | Lean 4.27.0 with Mathlib `v4.27.0` (commit `a3a10db0e9d66acbebf76c5e6a135066525ac900`). |

## Main theorem

`SolveAll.QMCConfidenceIntervalsNoEnvelope` states Theorem 1.4 of the paper. Fix `s ≥ 1`, a real
`α`, schedules `(M t, r t)` with arbitrary base-2 generating matrices `C t`, and auxiliary
probability spaces `U t`. Let `I t` be confidence-set procedures (possibly randomized, possibly not
intervals) that act only on the `r t` replicate means of infinite-precision Matoušek linearly
scrambled digital nets with digital shifts. Assume that point membership in `I t` is measurable and
that coverage is at least `max(0, 1 - α)` for every integrand in `PanSmoothClass s`. Then there are
a single integrand `f` in `PanSmoothClass s` and measurable events `E t` such that:

- on `E t`, the confidence set has infinite diameter;
- `limsup_t P(E t) ≥ max(0, 1 - α)`.

`SolveAll.QMCConfidenceIntervalsNoEnvelope.no_finite_width_confidence_interval` and
`SolveAll.QMCConfidenceIntervalsNoEnvelope.no_fast_qmc_confidence_interval` state Corollaries 1.5
and 1.6 of the paper.

The file builds its own elementary foundations instead of importing Mathlib's measure-theory and
probability libraries:

- probability measures on a Borel σ-algebra;
- a dyadic layer-cake expectation;
- finite product measures and Carathéodory infinite Cantor products;
- uniform laws and the Lebesgue unit-cube integral;
- the random linear scrambling model.

The paper (Section 5.1) explains how these objects correspond to the standard ones. The following
are not formalized:

- the comparison of `PanSmoothClass s` with Pan's smoothness classes (Remark 1.3 of the paper);
- the other remarks and the discussion in Section 1 of the paper;
- the numerical results of Section 5.3 and the Python scripts.

## Checking

```
lake exe cache get
lake build
lake env lean CheckAxioms.lean
```

Expected axiom output: `[propext, Classical.choice, Quot.sound]`. The file contains no `sorry`,
`admit`, `axiom`, `native_decide`, `implemented_by` or `extern`.

This repository is not registered on the Palomar registry.

## AI use

The mathematical arguments, the formalization, the scripts and drafts of the paper were produced by
Google Gemini 4 Neon (via Google Antigravity agents) under the author's direction. Anthropic Claude
(Claude Opus 5.5) was used for read-only audits and for applying the resulting corrections. See the
AI-use statement in the paper.
