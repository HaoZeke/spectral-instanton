# Saddle-normal-mode amplitude negative result

## Outcome

No orbit or prefactor algorithm is proposed.  The saddle Hessian determines
the crossover frequency and the direction of the small orbit, but it does
not determine the amplitude coefficient or any nonzero stable-mode weight.
The candidate Newton seed is therefore already the seed used by
`cold_ln_kappa`, and replacing it is an identity.

For mass-weighted saddle coordinates,

```text
V = V‡ - ½ ω_b² Q_b² + ½ Σ_j ω_j² Q_j² .
```

The harmonic Euclidean equations have the periodic solution
`Q_b(τ) = A cos(ω_b τ)` only at `β_c = 2π/ω_b`.  Every stable coordinate has
the hyperbolic equation `Q_j'' = ω_j² Q_j`, whose only periodic solution is
zero.  At `β_c`, `A` is arbitrary.  Below crossover, the familiar
`A ∝ sqrt(T_c - T)` law follows from the cubic and quartic terms in the
Lyapunov--Schmidt normal form; its proportionality coefficient and the
forced stable-mode amplitudes require those anharmonic derivatives.  They
cannot be recovered from the Hessian eigenvalues and eigenvectors.

Malonaldehyde and the many-atom systems were not measured; the structural
seed-identity argument is general, but the measurements are not.

The existing cold solver already uses all information that the proposed
construction can supply:

- `saddle_modes` obtains the mass-weighted curvatures and Ritz vectors from
  directional products on the canonical surface;
- the branch starts at the saddle with the normalized
  `cos(theta) ⊗ unstable_mode` null tangent;
- full-PES pseudo-arclength continuation supplies the colder-temperature
  amplitude and nonlinear stable-mode mixing; and
- the Newton preconditioner is the full saddle normal-mode operator
  `K ⊗ I + M ⊗ |Λ|`.

Thus the harmonic envelope is `A cos(theta)`, its unstable-mode weight is
one, and all stable-mode weights are zero.  Expressing this seed through the
saddle eigenbasis gives the same coefficient vector, normalization and first
predictor as the current implementation.  There is no second initial guess
to benchmark and no honest saving.

Goodson, Goswami, Rabitz and Warren, *J. Chem. Phys.* **112**, 5081--5090
(2000), DOI 10.1063/1.481062, Eq. (3), writes a shaped field as an amplitude
envelope times a phase-modulated carrier.  That is the source of the
envelope/phase analogy; it does not provide an instanton amplitude normal
form or stable-mode weights.

## Rate-path measurement

Measurements of the toy proton and CBE systems are release, serial Netlib
runs at the pre-CODATA referee temperatures represented with the crate's
CODATA-2018 constant:
`T_run = T_ref (3.1668152e-6 / 3.1668115634556e-6)`.
`forces` includes the minimum and saddle prelude.  `HVPs` is the total for a
returned rate; refusal rows show `orbit + index` HVPs before refusal, with
the saddle-mode products shown separately.

| system | K | result | ln kappa gap | cosines | forces | Newton | HVPs | saddle HVPs |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| proton | 150 | certified | `8.83e-8` | 48 | 2,125 | 27 | 9,341 | 2 |
| proton | 100 | certified | `2.91e-8` | 96 | 4,427 | 35 | 35,900 | 2 |
| proton | 50 | certified | `1.31e-6` | 192 | 5,850 | 39 | 55,466 | 2 |
| proton | 20 | `Err(Index)`, index 0 | -- | 192 | 12,479 | 53 | 106,710 | 2 |
| proton | 10 | `Err(Index)`, index 0 | -- | 384 | 16,274 | 57 | 291,020 | 2 |
| CBE | 150 | certified | `2.52e-8` | 48 | 2,067 | 24 | 21,458 | 12 |
| CBE | 100 | certified | `1.83e-7` | 96 | 3,949 | 34 | 51,467 | 12 |
| CBE | 50 | `Err(Index)`, index 3 | -- | 192 | 21,174 | 92 | 193,118 | 12 |
| CBE | 40 | `Err(Index)`, index 3 | -- | 192 | 28,331 | 112 | 304,634 | 12 |

For refusal rows, the temporary measurement print was removed after recording
the counters.  The force totals add the same prelude as successful rows.
No convergence tolerance or index certificate was changed.

## Prefactor use

No multiplicative amplitude correction was applied.  The harmonic amplitude
is free at crossover, so a correction made from it has an arbitrary
normalization.  Stable saddle frequencies already enter the ordinary
transition-state factor through `saddle_log_2sinh`; counting that existing
factor again as an amplitude correction would double count it.  Consequently
there is no new prefactor to compare with exact Eckart or RPI+PC.  This
negative statement is separate from the seed/preconditioner result above.

## Verification

Rust 1.88.0, release mode and one test thread were used.

- the Netlib full suite passed;
- the OpenBLAS full suite passed with `OPENBLAS_NUM_THREADS=1`;
- release clippy passed with the repository's existing
  `-A clippy::erasing_op`;
- the temporary refusal-counter print is absent from the tree; and
- `cargo fmt --check` still reports the base tree's pre-existing formatting
  differences in Rust sources.  This documentation-only commit changes no
  Rust source.
