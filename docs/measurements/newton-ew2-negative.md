# Eisenstat–Walker orbit-Newton negative result

## Outcome

No solver patch is proposed. Every tested Eisenstat–Walker choice-2
integration either increased the orbit-HVP count for at least one supported
system, failed a supported solve, or required a prohibited cap, floor,
fallback, or system-dependent switch. The experiments used
`d966a2fdc400de757aa540ecd81b1109d52220df`.

The proton 20/10/5 K success criterion is not satisfied by that base. At 20
and 10 K the certified orbit has projected Morse index zero and is refused.
At 5 K the orbit reaches index one, but the sector determinant extrapolation
does not converge. Removing the low eigenvector would remove the physical
even kink–antikink separation mode, not a gauge mode, and would change the
rate.

## Base architecture

The proposed preconditioning and molecular deflation largely already exist:

- `Precond` builds the full harmonic saddle operator
  `K ⊗ I + M ⊗ |Λ|` in the chirped cosine representation. This is stronger
  than retaining only its diagonal.
- `rigid_basis` and `project` remove molecular translations and rotations from
  both the operator and residual.
- The full-period time-translation mode is odd and is absent from the
  half-period cosine/Dirichlet Newton sector.
- `ColdRate` already reports `newton_steps`, `orbit_hvps`, `saddle_hvps`, and
  `det_hvps`.

## Baseline counters

These netlib measurements use pre-CODATA temperatures.

| system | K | result | orbit HVPs | total HVPs | Newton steps |
|---|---:|---|---:|---:|---:|
| proton | 150 | `ln κ = 1114.397094433745906` | 7,201 | 9,341 | 27 |
| proton | 100 | `ln κ = 2150.621843573651404` | 32,488 | 35,900 | 35 |
| proton | 50 | `ln κ = 5274.948416792260105` | 43,350 | 55,466 | 39 |
| proton | 20 | `Err(Index)`, projected index 0 | 105,940 | unavailable | 53 |
| proton | 10 | `Err(Index)`, projected index 0 | 214,097 | unavailable | 57 |
| proton | 5 | determinant extrapolation refusal | 293,585 | unavailable | 79 |
| CBE | 150 | `ln κ = 11.450226186875994` | 10,076 | 21,458 | 24 |
| CBE | 100 | `ln κ = 28.543903767740318` | 33,407 | 51,467 | 34 |
| CBE | 50 | `Err(Index)`, projected index 3 | 186,188 | unavailable | 92 |
| CBE | 40 | `Err(Index)`, projected index 3 | 297,704 | unavailable | 112 |

Counters were measurements only and the temporary instrumentation was
removed.

## Eisenstat–Walker experiments

Choice 2 is
`η_k = γ (||F_k|| / ||F_{k-1}||)^α`. The convergence theorem requires the two
residuals to belong to consecutive Newton iterations of the same nonlinear
system. Here each arclength corrector normally performs exactly one Newton
step, then the next rung changes the bordered nonlinear system. Therefore an
EW ratio is available only during multi-step correction at one rung; carrying
it between rungs is not justified.

The standard convergence-backed practical recurrence is safeguarded:
`η_k = min(η_max, max(γ (φ_k/φ_{k-1})^α, γ η_{k-1}^α))`, with
`η_max < 1`. The lower safeguard prevents oversolving after an anomalously
good step, while the uniform upper bound is part of the convergence argument.
Banning caps, floors, and tuned thresholds prohibits both safeguards. A raw
cap-free recurrence can refuse whenever its value is outside `(0, 1)`, but it
cannot claim the usual uniform-`η_max` convergence theorem.

The first forcing term is not derived by EW choice 2. A fixed initial value
would itself be a tuned tolerance. Nonetheless, the standard and nearby
published parameter choices were measured to determine whether any happened
to be regression-free:

| forcing experiment | proton orbit HVPs (150/100/50 K) | CBE orbit HVPs (150/100 K) | result |
|---|---|---|---|
| `γ=.9, α=2, η₀=.9` | 8,442 / 40,581 / 37,252 | 8,514 / 23,599 | proton 150 and 100 regress |
| `γ=.5, α=2` | 9,408 / 31,885 / 67,357 | unavailable | proton 150 and 50 regress |
| `γ=.9, α=(1+√5)/2` | 12,147 / 32,847 / 35,122 | 8,110 / failure | proton 150 regresses; CBE 100 fails |
| `γ=.9, α=2, η₀=.1` | 13,596 / 27,457 / 49,582 | 9,928 / 28,678 | proton 150 and 50 regress |
| certification-derived first solve, then `α=2` | 11,169 / 28,313 / 120,176 | 10,930 / 32,296 | proton 150 and 50 regress |
| certification-derived first solve, then golden `α` | 9,559 / 31,180 / 113,504 | 9,586 / 31,064 | proton 150 and 50 regress |

Using the previous rung's observed quadratic ratio as though it were an EW
ratio generated forcing terms greater than one: 3.271 for proton and 1.824
for CBE. Making those values admissible would require a prohibited cap or
fallback.

There is a second correctness issue in the bordered continuation: the Krylov
bound is relative to the complete scaled orbit-plus-arclength right-hand side,
while the nonlinear actual-merit calculation uses only the orbit residual. A
complete EW2 integration would have to hold the bordered equilibration fixed
throughout one corrector and certify actual and predicted decrease in the same
composite norm. That is a larger algorithmic correction, not a tolerance
substitution, and does not resolve the missing initialization or safeguard
policy.

A diagonal-only harmonic/free-particle preconditioner was also tested. Proton
orbit HVPs were 14,946 / 17,126 / 43,431; CBE 150 K regressed numerically and
CBE 100 K failed its fixed-merit test. It was removed. Correction recycling
was likewise removed after changing continuation trajectories and regressing
supported systems.

## Low-temperature obstruction

At low temperature the small even eigenvalue is the physical
kink–antikink-separation mode. The full-period phase/time translation is an
odd sine-sector mode and is not present in this cosine Newton space.
Deflating the even mode would alter the projected Morse index and determinant,
so it is not an optional zero-mode deflation.

Some looser EW trajectories reached projected index one at 20 K, but the
sector determinant still failed its existing monotone extrapolation
certificate. Weakening that certificate or changing determinant methods would
violate the numerical contract.

## Verification

Rust 1.88.0, release mode, serial test threads, and
`OPENBLAS_NUM_THREADS=1` were used.

- OpenBLAS `ldd`: the release test executable resolved `libopenblas.so.0`.
- OpenBLAS full suite: 107 passed, with only the known
  `crossover_roundoff_refuses_the_instanton` failure.
- netlib `ldd`: the release test executable resolved netlib `liblapack.so.3`
  and `libblas.so.3`, with no `libopenblas`.
- netlib full suite: 107 passed, with only the same known failure.
- `cargo +1.88.0 clippy --release --all-targets -- -A clippy::erasing_op`
  exited successfully.

No rgmin change was needed or found to be generically valid.
