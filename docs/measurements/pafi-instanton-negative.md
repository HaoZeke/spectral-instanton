# PAFI amplitude and prefactor checks: measured negative on toy systems

Base: `95e6708daf5fbf9a0f5bf6442c4a67fb376d16c6`.
The PAFI implementation is `rgflux` PR 44 at
`4b44961f48522ea4211522842ae74c01657f8429`; this experiment does not
reimplement PAFI.

## Result

This is a measured negative on three toy systems: an analytic two-coordinate
proton surface, bimolecular CBE, and one-dimensional Eckart. Projected average
force integration (PAFI) supplies a classical constrained free-energy profile.
It does not sample the imaginary-time path measure or calculate the fluctuation
determinant of that path. The two tested uses have separate outcomes:

1. **Basis shaping or an initial guess:** rejected before changing the
   instanton solver. The thermodynamically natural amplitude made the existing
   chirped-cosine representation catastrophically less compressible.
2. **Full classical multiplicative rate-prefactor correction on these toy
   checks:** rejected. Its harmonic transverse sector is already represented,
   at semiclassical order, by the instanton fluctuation determinant.
   Multiplying by that full classical PAFI transverse partition counts that
   sector twice.

No convergence criterion was changed and no PAFI-dependent production path
was added. This boundary does not rule out anharmonic transverse corrections
beyond the quadratic determinant or a subtractive residual scheme that removes
the overlapping harmonic sector before adding a correction.

## Classical PAFI profile

The analytic two-coordinate proton surface has the minimum-energy path
`y = x^2 / 5`, from `(-5, 5)` to the saddle `(0, 0)`. The canonical `rgflux`
native engine sampled 65 path images with 33 PAFI planes, 20,000 discarded
steps and 80,000 production steps per plane. The atomic-unit Langevin
parameters were `dt = 0.5` and `gamma = 0.02`; the masses and Boltzmann
constant are the stack values. All rows use seed `0x50414649`.

The 1 K row estimates the finite-plane, finite-step baseline. The last column
is the apparent logarithmic rate factor after subtracting that baseline,
`-beta [Delta F(T) - Delta F(1 K)]`. It is a classical entropy factor, not an
instanton correction.

| T (K) | Delta F - Delta V (Ha) | PAFI standard error (Ha) | shift from 1 K (Ha) | apparent `delta ln k` |
|---:|---:|---:|---:|---:|
| 150 | -1.47108e-3 | 1.16041e-4 | -5.01644e-4 | +1.0560 |
| 100 | -1.31546e-3 | 9.47243e-5 | -3.46026e-4 | +1.0927 |
| 50 | -1.15416e-3 | 6.69223e-5 | -1.84728e-4 | +1.1666 |
| 20 | -1.05037e-3 | 4.22306e-5 | -8.09385e-5 | +1.2779 |
| 10 | -1.01208e-3 | 2.97690e-5 | -4.26485e-5 | +1.3467 |
| 1 | -9.69432e-4 | 9.41138e-6 | -- | -- |

The nonzero 1 K intercept is the observed finite-plane, finite-step baseline;
this run did not decompose it into discretisation and thermal contributions.
Subtracting it is only a diagnostic, not a certified quantum correction.

## Amplitude-envelope rejection gate

For a direct test of the proposal, the PAFI profile was compared with the
potential on the MEP and mapped onto the converged instanton by its nearest MEP
coordinate. The only partition-function amplitude supplied by that profile is

`A(tau) = exp(-beta [delta F(s(tau)) - delta F(s_turn)] / 2)`.

An eighth-degree Chebyshev fit removed sampling corners before forming
`A(tau)`. The converged orbit was then projected as
`x(tau) / A(tau)` onto the same chirped cosine coordinate. This is an offline
rejection gate: a candidate that cannot represent the already converged orbit
more compactly cannot reduce its certified Newton work.

| T (K) | production cosines | range of `A` | plain max error at K/2 | PAFI-shaped max error at K/2 |
|---:|---:|---:|---:|---:|
| 150 | 48 | 6.99e-1 to 2.61e15 | 3.93e-6 | 2.20e14 |
| 100 | 96 | 1.00 to 1.40e24 | 2.03e-9 | 1.08e22 |
| 50 | 192 | 1.00 to 4.63e48 | 1.81e-8 | 3.35e45 |

The exponential is large because a classical hyperplane partition is not a
wavefunction amplitude. Arbitrarily clipping or flooring it would remove its
thermodynamic meaning and is not an acceptable basis definition. There is no
canonical conversion from the scalar MEP profile to mode-by-mode instanton
coefficients either. The candidate was therefore not wired into Newton for
these toy runs.

## Certified instanton work remains the baseline

The unchanged chirped solver was run at the requested temperatures with the
`1e-4` logarithmic certification budget. Counts exclude the host's separate
minimum and saddle probes. A refusal has no certified cosine or work count.

| System | T (K) | result | cosines | Newton steps | HVPs | forces |
|---|---:|---|---:|---:|---:|---:|
| proton | 150 | certified | 48 | 27 | 9,341 | 2,122 |
| proton | 100 | certified | 96 | 35 | 35,900 | 4,424 |
| proton | 50 | certified | 192 | 39 | 55,466 | 5,847 |
| proton | 20 | `SiError::Index`, Morse index 0 | -- | -- | -- | -- |
| proton | 10 | `SiError::Coarse`, sector extrapolation stopped | -- | -- | -- | -- |
| CBE | 150 | certified | 48 | 24 | 21,458 | 2,065 |
| CBE | 100 | certified | 96 | 34 | 51,467 | 3,947 |
| CBE | 50 | `SiError::Index`, Morse index 3 | -- | -- | -- | -- |
| CBE | 40 | `SiError::Index`, Morse index 3 | -- | -- | -- | -- |

In particular, CBE 50 and 40 K retain the required typed `Index` refusal.
PAFI cannot repair an incorrect Morse index because its scalar classical
profile contains neither the projected second variation nor its negative-mode
count.

For the toy bimolecular CBE case, a second obstruction appears before amplitude
fitting. The separated H + CH4 reactant contains a free relative translation.
The PAFI reactant partition is therefore proportional to the chosen asymptotic
path length (the available geometry places the separated H about 138 bohr away).
Without a standard-state volume or confining convention, its normalized
classical rate and any amplitude derived from it are truncation-dependent.
Such a convention is external to the instanton fluctuation determinant.

## Real-system checks

The canonical `rgflux` PAFI implementation was run serially on three deposited
paths. Malonaldehyde uses its GFN2-xTB surface at 250, 200, 150, and 100 K
below `T_c = 281.49 K`. H + CH4 at 300 K and H + H2 at 310.295696 K use
`rgpot`'s POTLIB engine at
`39487a20526b6bfd8a10e754c569ec7ffcf41cc6`, backed by `potlibc`
`362e3d8fc4a82283b363665d1072ed4eb07e30c8`; the surface identifiers are
`ch52008` and `h3lsth`. No PAFI or potential implementation is duplicated in
the measurement scripts.

Each row has two independent nine-plane runs and one seventeen-plane run.
Every run discards four steps and retains 32 steps per plane. The reported
convergence bound is conservative for the observed refinement: the absolute
nine-plane seed difference plus the absolute nine-to-seventeen-plane shift,
plus all three reported Monte Carlo bars. It bounds the measured seed and
plane variation, but is not a claim about every unmeasured discretisation.
`scripts/run_pafi_real_systems.py` generates the raw runs, plane profiles, and
bound table in `logs/pafi-real-system-runs.tsv`,
`logs/pafi-real-system-profiles.tsv`, and
`logs/pafi-real-system-convergence.tsv`.

| system | T (K) | final `delta ln k` | observed bound | bounded interval | envelope-error ratio range | envelope verdict | prefactor verdict |
|---|---:|---:|---:|---:|---:|---|---|
| malonaldehyde | 250 | +0.1062 | 0.4278 | -0.3217 to +0.5340 | 1.33e3 to 2.95e3 | negative | unscored |
| malonaldehyde | 200 | +0.1040 | 0.3987 | -0.2947 to +0.5027 | 3.07e4 to 3.96e4 | negative | unscored |
| malonaldehyde | 150 | +0.1104 | 0.3112 | -0.2007 to +0.4216 | 6.07e2 to 4.14e3 | negative | unscored |
| malonaldehyde | 100 | +0.1929 | 0.3121 | -0.1192 to +0.5049 | 4.27e4 to 4.74e5 | negative | inconclusive |
| H + CH4 | 300 | -0.0026 | 0.0731 | -0.0757 to +0.0704 | 2.41e3 to 2.96e3 | negative | inconclusive |
| H + H2 | 310.295696 | -0.0218 | 0.1067 | -0.1286 to +0.0849 | numerical floor | inconclusive | unscored |

For malonaldehyde, all three levels at all four temperatures make the
half-size cosine fit worse by at least three orders of magnitude, so the
envelope result is a measured negative despite the broad prefactor intervals.
At 100 K the bounded corrected range is `kappa = 644.65` to `1203.40`, which
contains the deposited `kappa = 726.29899`; the prefactor result is therefore
inconclusive, not negative. The other malonaldehyde temperatures have no
independent prefactor referee and remain unscored.

For H + CH4 the envelope result is negative, but the full-classical prefactor
interval contains the i-PI `kappa(300 K) = 9.7126498`, so that prefactor result
is inconclusive. H + H2 is already represented to below `1e-12` bohr by the
half-size cosine basis; its envelope comparison is at numerical roundoff and
its prefactor has no finite external referee, so neither arm is scored.
These checks do not test a subtractive anharmonic residual.

## Prefactor comparison

On the one-dimensional symmetric Eckart referee a PAFI hyperplane is a point:
there are no in-plane degrees of freedom to average. PAFI therefore reproduces
the classical potential profile and contributes exactly zero anharmonic
prefactor correction. The table compares that zero correction with the exact
transmission result and with the RPI+PC linear correction
`ln(1 + pi^2 / 48) = 0.1869913` for opacity 12.

| T (K) | standard / PAFI error in `ln kappa` | RPI+PC error in `ln kappa` |
|---:|---:|---:|
| 150 | -0.2033623 | -0.0163711 |
| 100 | -0.2018015 | -0.0148103 |
| 50 | -0.1599372 | +0.0270540 |
| 20 | +0.0240447 | +0.2110360 |
| 10 | +0.2572673 | +0.4442585 |

The table is generated from `exact-eckart-summary.csv` by
`scripts/pafi_eckart_errors.py`; its TSV record is
`logs/eckart-rpi-pc-ln-kappa.tsv`.

At 150 and 100 K the RPI+PC first-order correction has a smaller absolute error
than the standard estimate. It changes sign relative to the exact result at
50 K and is not a controlled deep-temperature correction in the last rows.
The Eckart control has no transverse degree of freedom, so it does not test an
anharmonic transverse residual. An anharmonic correction beyond the quadratic
determinant, or a subtractive determinant-plus-residual construction, remains
open and would require a separately defined quantum imaginary-time cumulant.

## Verdict

Measured negative on toy systems. Per real system, the envelope result is
negative for malonaldehyde and H + CH4 and inconclusive at the numerical floor
for H + H2. The full-classical prefactor result is inconclusive for
malonaldehyde at 100 K and H + CH4 at 300 K, and unscored elsewhere. Only the
full classical PAFI transverse entropy, when applied as a multiplicative
prefactor, overlaps the quadratic determinant sector. Anharmonic transverse
corrections beyond that determinant and subtractive residual schemes are not
ruled out.

## Sources

- T. D. Swinburne and M.-C. Marinica, Physical Review Letters 120, 135503
  (2018), projected average force integration.
- M. Sprik and G. Ciccotti, Journal of Chemical Physics 109, 7737 (1998),
  constrained mean forces.
- D. Z. Goodson, D. Goswami, H. Rabitz, and W. S. Warren, Journal of Chemical
  Physics 112, 5081 (2000), amplitude and phase modulation of basis functions.
- J. O. Richardson and S. C. Althorpe, Journal of Chemical Physics 131,
  214106 (2009), ring-polymer instanton rate theory and its prefactor.
- C. Eckart, Physical Review 35, 1303 (1930), exact barrier transmission.
