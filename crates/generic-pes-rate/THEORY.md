# Finite-bead rate

The controller keeps `find_instanton`.
This crate refines a cosine warm start to a stationary ring.
The refinement is an index-1 Newton step on the bead action.
The phase direction and the translations are projected out of the step.
The negative curvature stays in the Hessian, so the search does not fall
into a minimum of the action.
The linear solve is the cyclic block factorization.
It has no coordinate cap at 1024.

## Measure

Richardson and Althorpe, J. Chem. Phys. 131, 214106 (2009), give

```
k Q_r = (1/beta_N) sqrt(S0 / (2 pi))
        * product' (beta_N |eta|)^{-1} * exp(-S)
```

at `hbar = 1`.
`S0` is the kinetic invariant `sum m |Delta x|^2 / beta_N`.
`|eta|` is the square root of an eigenvalue of the mass-weighted ring
Hessian.
The product omits the time-shift mode.
The v1 bead weight uses the phase `1/2 ln(2 pi S0)` and a factor `P` for
the removed mode.
That weight equals the expression above times `2 pi beta`.

`barrier_factor` reports `log_kappa`.
For a one-dimensional barrier,

```
k_TST Q_r = exp(-beta V_b) / (2 pi beta)
```

so `kappa = k / k_TST` and

```
log_kappa = log(k Q_r) + beta V_b + ln(2 pi beta)
```

when the action inside `k Q_r` uses the reactant asymptote as the energy
zero.
`log_kappa` is dimensionless.
The report leaves `k_per_s` empty for that call.
`rate_from_well` then divides that same `k Q_r` by the harmonic ring
polymer at the reactant, at the same bead count and the same `beta`.
The result is `log_k_au`, the logarithm of the rate in atomic units.
The conversion to reciprocal seconds is
`k_per_s = k_au / 2.4188843265857e-17`, and it is applied only to that
rate.

## External flux check

The symmetric Eckart transmission integral supplies an absolute `k Q_r`
that does not use the ring determinant.
At `beta = 24` and 64 beads the ring value is `-20.849`.
The flux value is `-20.651`.
The difference is `-0.198`.
The same difference appears between `log_kappa = 8.167` and the exact
transmission logarithm `8.365`.
A missed factor `2 pi beta` would have moved the logarithm by about
`5.02`.
The remaining gap is the semiclassical error of the instanton against
the exact flux.

## Bead convergence at beta = 24

The closed steepest-descent logarithm is `8.16139`.
The action error and the prefactor remainder, after that action error is
removed, are

```
P=64   action error -0.00634   prefactor remainder +0.0120
P=128  action error -0.00158   prefactor remainder +0.00299
P=256  action error -0.00040   prefactor remainder +0.00075
```

Each doubling cuts both remainders by about four.
The two-point extrapolation that left `+0.0175` does not survive at 256
beads.

## Why 64-bead log kappa moved from 8.180189 to 8.167049

The action on that row is unchanged, `-6.006337`.
v1 `fluctuation` formed the dense ring, took its LU logarithm, and
subtracted `ln|λ|` of the QL eigenvalue of the time-shift vector.
At 64 beads that eigenvalue was about `-4.4e-13`.
v2 replaced that subtraction with the LU logarithm of the complement of
the same eigenvector (`complement_logabs`).
The two kept products differ by `0.013140` in `log_kappa`.
The block score in this deposit uses a shifted block factorization whose
64-bead value is `8.167049`, on the v2 side of that split.
The orbit is unchanged.
The kept product is what moved.

## Bead convergence at beta = 48

The closed value is `28.81482`.
At 128 beads the action error is `-0.00538` and the prefactor remainder
is `+0.01067`.
At 256 beads they are `-0.00134` and `+0.00266`.
The prefactor remainder falls by about four, as it does at `beta = 24`.
A 32-bead row at this period is still refused by the time-shift gap.

## Partition and the rate per second

The one-dimensional biased well has a library reactant weight.
After `beta V` of the minimum is removed, that weight matches the
independent Matsubara product `harmonic_bead_log_q` to `1e-14`.
`k_per_s = exp(log_k_au) / 2.4188843265857e-17`.
Call the bead-partition rate
`k_old` and the exact-oscillator rate `k_new`.
Then `k_new / k_old = Q_bead / Q_exact`.
On this fixture the ratio is `1.09241822449447`.
`k_old` is `3.9341262573321325e15` s^-1 and `k_new` is
`4.297711220971852e15` s^-1.
The barrier is of order one hartree, so those reciprocal-second figures
are the unit conversion of the fixture.

The symmetric Eckart barrier defines `k Q_r`, not a bound reactant.
The independent flux is `k Q_r = (1 / 2π) ∫ T(E) exp(-β E) dE` at
`ħ = 1`, with `T(E)` the exact transmission.
Dividing by the stated oscillator `Q_r = 1 / (2 sinh(β ω / 2))` at
`ω = 1` gives `k`.
At `β = 24` that partition has log `-12`, the flux rate has log
`-8.651176658212712`, and the reciprocal-second value is
`7.231470433585626e12`.
The same division applied to the bead `log(k Q_r)` differs from the flux
by the semiclassical gap, about `-0.198`.

## Projectors and the block score

`rate_from_well` and `refine_index1` call the block score.
A counter on full-ring assembly stays at zero through that public path
on a 24-bead, 6-dof ring (144 coordinates) whose bead Hessians couple
the two atoms.
Three translations are removed by a bead-wise basis change when each
bead Hessian annihilates them.
Their phonon copies stay in the product through the closed spring-ring
formula.
A diagonal entry the block factorization would replace by ±1 is refused.
That replacement changes later Schur complements, so it is not reported
as an exact inertia.
The time quasimode carries a residual `r = ‖(M − ρ I) v‖`.
Block inertia of `M − σ I` and `M + σ I` counts eigenvalues in
`[-σ, σ)`.
After the translation projectors are removed, that count has to be 1.
`σ` is half of `(|ρ_next| − r_next)`.
Every other eigenvalue has absolute value at least `σ`.
With `δ = σ − |ρ|` and `r < δ`, the eigenvalue error is at most
`r² δ / (δ² − r²)`.
That error has to sit well below the shift `τ`.
The shift moves each kept logarithm by at most `τ / (|λ| − τ)`.
The sum of those moves is at most `n_kept τ / (σ − τ)`.
The logged shift bound, including the uncertainty in `ln|λ_t + τ|`,
stays at most `1e-4`.
A second eigenvalue inside the window changes the inertia count.
The rate is refused.
The index stored on the rate is the negative count of the shifted block
factorization.
On the 2048-bead Eckart ring that count is 1.

`rgmin::Solver` minimizes.
The spectral crate uses it for coefficient steps and for lowering a
double well.
A minimum step follows the negative curvature off the instanton.
This crate leaves `rgmin` unused on the bead saddle.

The bead saddle needs a full Cartesian Hessian on every bead.
For 762 degrees of freedom that block is `762` by `762`.
Springs are the only coupling between beads.
No 254-atom surface is evaluated.
OpenBLAS `dsyev` diagonalized one indefinite 4-bead ring.
Each block is `762` by `762`, the ring has a time quasimode and three
translations, and the dense matrix has `3048` coordinates.
The structured scalar-chain spectrum and that dense spectrum differ by
`5e-14`.
The block score's kept logarithm agrees with the structured product to
`2e-9`, with one kept negative and four modes removed.
The same shape at 64 beads, through
`refine_index1` and `rate_from_well`, finished in about `840` s with a
high-water mark of `2.61` GB.
That public path allocated no dense ring, removed four modes, and kept
one negative eigenvalue.
It is not a molecular rate.

## Scope

The reactant in `rate_from_well` is the harmonic ring polymer.
No bath spectral density is added.
The generic run uses an asymmetric bond, two harmonic transverse bonds,
and three translations.
It starts from a single cosine about the potential saddle and continues
in `beta`.
It is stationary at 32 beads and at 64 beads, with one negative mode
kept and four modes removed.
A 762 by 64 molecular surface is not run.
