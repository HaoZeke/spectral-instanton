# Controller brief

`find_instanton` stays with the controller.
This crate turns a cosine sample into a stationary ring and scores it.

## Refinement

`cosine_warm_start` places
`x = x_saddle + amplitude * mode * cos(2 pi tau / beta)`.
`refine_index1` runs an index-1 Newton iteration.
Translations and the time-shift direction are projected out of the step.
The negative curvature is kept.
`continue_beta` repeats that refinement while the period grows.
The solve and the rate product are cyclic block factorizations.
A diagonal entry that would be replaced by ±1 is refused.
The time quasimode is accepted only when its residual error lies well
below the determinant shift, and block inertia at `±σ` finds exactly one
eigenvalue in the exclusion window.
`rgmin::Solver` minimizes and is not called for this saddle.

## Inputs

Coordinates are in bohr and the energy is in hartree.
The gradient is `dV/dx`.
Every bead needs its full Cartesian Hessian, `762` by `762` when the
system has 762 degrees of freedom.
Springs alone couple the beads.
Masses are in atomic units.
`masses_from_dalton` repeats `dalton * 1822.8885` on each Cartesian
component, and the dynamical matrix applies that factor once.
A periodic cell passes three whole-ring translations.
Rotations stay in the product.
The reactant geometry goes to `collapsed_reactant`.
Atom indices and the orthorhombic cell go to the bond callback.

## Outputs

`barrier_factor` fills `log_kappa` and `log_k_qr`.
`log_kappa` is the dimensionless ratio to one-dimensional
transition-state theory.
`log_k_qr` is `ln(k Q_r)` in atomic units, with `hbar = 1`.
That call leaves `log_k_au` and `k_per_s` empty.

`rate_from_well` divides by the harmonic reactant partition at the same
bead count and the same `beta`.
It fills `log_k_au`.
The reciprocal-second rate is

`k_per_s = k_au / 2.4188843265857e-17`.

`beta_from_kelvin` uses `1 / (3.1668152e-6 * T)`.
`crossover_temperature` is `|omega| / (2 pi k_B)`.

## Refusals

A projected gradient above `1e-6` is refused before a rate is returned.
A time-shift overlap below `0.99`, or a gap ratio below `100`, returns
an error.
The runner exits 2 when no input path is given.
