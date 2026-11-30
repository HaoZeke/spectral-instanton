# Measurement: Borel-Laplace resummation of the hbar series

Base `42a8d26b4cc6fecbba702c023119871cbab90922`. Rustc 1.88.0, serial
(`--test-threads=1`). Correctness runs only; no timings.

## Verdict

- **Proven, in the crate.** On the double-well top and the Eckart tops the
  Borel transform of the fluctuation series is itself a Stieltjes function,
  by an explicit positive measure. The Laplace integral of the S-fraction
  convergents of that Borel transform then encloses `F`, from the same
  coefficients as the direct S-fraction (`Series::prove_borel`). At equal
  coefficient counts the width ratio is 5 to 623 over the six measured rows
  (table below). The double-well top from its 10 jet coefficients goes from
  width 6.4e-5 to 8.1e-7; the Eckart `c = 2` top from 11 jet coefficients,
  1.1e-4 (over the 1e-4 bar) to 3.0e-7.
- **Toy cases only.** The double-well, `sech^2` and quartic tops are
  analytic toy models chosen because their Borel transforms have an explicit
  positive measure. No molecular quantity is measured. A malonaldehyde row is
  **unmeasured**: the jet certificate needs exact Taylor jets of the surface
  to order 20 or more (`Pes::taylor_jet`), and every surface in the crate,
  including the GFN2-xTB malonaldehyde surface of the rev13 kit (analytic
  Hessians only, no higher derivatives), refuses with `TaylorRefusal::NoJet`.
  There is also no witness for a molecular series.
- **Measured, not certified, on the Eckart rate.** For the asymmetric Eckart
  barrier the hbar series of `ln kappa` about the thermal instanton is
  asymptotic with a non-Stieltjes Borel transform. Borel-Pade-Laplace of
  its first `N` coefficients reaches the 1e-4 bar at `b = 3, 6, 15` with
  `N = 4..6` coefficients, against 28.9, 16.05 and 9.3 bars for the cumulant
  (one coefficient). It does not reach it at `b = 4/3, 2`, and on the
  symmetric barrier it is no better than the cumulant. The remainder is not a
  Borel effect (below). No bracket is claimed for this series.
- **Molecular referees: no claim.** The crate computes `Gamma_1`, and
  `Gamma_2` where the stationarity gate admits it; proton 150 K and 100 K
  refuse `Gamma_2`. The resummation needs `N >= 3` to `6` coefficients and
  there is no producer for them. No rate path is touched, so every
  Newton/HVP/force count and every referee comparison is unchanged.

## Why the Borel transform is Stieltjes for the two tops

`F(z) = sum_n Gamma_n z^n`, with `Gamma_n = (-1)^n m_n` for a positive
measure, is Stieltjes. Its Borel transform is
`B(zeta) = sum_n Gamma_n zeta^n / n!`, and `F = int_0^inf e^-zeta B(zeta) dzeta`.

- `sech^2` top: `Gamma_n = (-1)^n (2n-1)!! / (2c)^n` and
  `(2n-1)!!/n! = C(2n,n)/2^n`, so `B = (1 + zeta/c)^(-1/2)`
  `= E[1/(1 + zeta t / c)]` with `t` on the arcsine law.
- Quartic top (the `V0 = 2` double well): `Gamma_n = (-1)^n (4n-1)!! z^n / n!`.
  Legendre duplication gives
  `(4n-1)!!/n!^2 = 16^n pi^-1 2^-1/2 [Gamma(n+1/4)/n!] [Gamma(n+3/4)/n!]`, and
  each bracket is a Beta moment, `Beta(n+a, 1-a)/Gamma(1-a)`. A product of
  moment sequences is a moment sequence, so
  `B(zeta) = E[1/(1 + 16 z zeta T1 T2)]` for independent Beta variables, and
  `F = E exp(-z s^4)` is its Laplace transform because
  `int_0^inf e^-x J0(2 sqrt(x y)) dx = e^-y`.

The convergents of a Stieltjes function's S-fraction bound it pointwise, even
above and odd below. Every convergent and `e^-zeta` are completely monotone,
so `e^-zeta U(zeta)` is convex and decreasing: the midpoint sum is below its
integral, the trapezoid sum above, and the tail past `zeta = 40` is below
`U(40) e^-40`. There are 294912 panels (131072, 98304 and 65536 on
`[0, 2]`, `[2, 8]` and `[8, 40]`). The counts are not powers of two, but
the panel widths `2^-16`, `2^-14` and `2^-11` are, so every node is an exact
double and the sums are interval sums.

The parameter of the witness (`z` or `c`) is an interval in the crate, and
the coefficients must share it. `prove` and `prove_borel` narrow it by every
`Gamma_k` at once, to the values that reproduce all of them, and refuse
(`WitnessMismatch`) when no common value exists; a parameter that is not a
finite, strictly positive interval is `WitnessParameter`, and an empty or
non-finite coefficient is `NotFinite`.

## Fluctuation referees

`tests/resurgence_hvp.rs`, enclosure of `F` from the first `N` coefficients,
direct S-fraction (existing) against Borel-Laplace (new), at the same
coefficient count `N` in every row. Both contain the reference. Widths are
the ones `cargo test --release --test resurgence_hvp -- --nocapture` prints
(`resurgence_hvp-nocapture.log` in the deposit); the gain is their ratio.

| series | `N` | direct width | Borel-Laplace width | gain |
|---|---:|---:|---:|---:|
| double-well top jet | 10 | 6.38e-5 | 8.14e-7 | 78 |
| double-well top, closed form | 12 | 1.88e-5 | 8.49e-8 | 222 |
| Eckart top jet `c = 2` | 11 | 1.10e-4 | 3.04e-7 | 361 |
| Eckart `c = 2`, closed form | 12 | 6.11e-5 | 9.79e-8 | 623 |
| Eckart top jet `c = 12` | 11 | 2.44e-9 | 1.28e-10 | 19 |
| Eckart `c = 12`, closed form | 12 | 6.29e-10 | 1.25e-10 | 5 |

Where the series is nearly convergent (`c = 12`) the direct fraction is
already tight and the quadrature of the Laplace integral sets the floor.
The gain is smallest on the `c = 12` rows and largest on the Eckart `c = 2`
closed form (623), which is the more divergent series. The direct bracket is the optimal
enclosure from the first `N` moments of an arbitrary positive measure; the
Borel one is tighter because the Borel measure's positivity is extra
information, proved above and not assumed.

`certify/borel_laplace.py stieltjes` prints the first-`N` error of the
Borel-Pade-Laplace point value against the direct Pade. The Borel S-fraction
coefficients are positive on all 24 coefficients tried for each of the three
series. SHA-256 of its output:
`363f9931ca25efe2635789e3753f8f97f0fc5420f05b0fb7ec6a5a768f7c2d8b`.

| series | terms | direct Pade error | Borel-Pade-Laplace error |
|---|---:|---:|---:|
| Eckart `c = 2` | 6 | -1.06e-3 | -3.4e-5 |
| Eckart `c = 2` | 12 | -2.2e-5 | -2.4e-8 |
| Eckart `c = 2` | 24 | -8.2e-8 | -2.3e-13 |
| double-well top | 6 | -3.8e-4 | -2.9e-5 |
| double-well top | 12 | -7.1e-6 | -2.3e-8 |
| double-well top | 24 | -2.4e-8 | -2.4e-13 |

## The exact-Eckart rate series

`certify/borel_laplace.py eckart`. Normalization `V = 1`, `hbar = 1`,
opacity `gamma = 12`, large parameter `1/gamma` at fixed `b = beta/beta_c`;
the rows and the exact references are those of
`certify/beyond_rpi_scoreboard.py`. The series of `ln kappa` minus the
leading term is `sum_n l_n gamma^-n`. Its coefficients are computed at
100-digit precision: the Laplace expansion of the energy integral about the saddle, plus
the series of `2 gamma - 2 pi delta` from the exact Langer shift. `N = 1` is
the scoreboard cumulant. Gaps are `(approximation - exact) / 1e-4` in
`ln kappa`; the bar is 1. SHA-256 of the output:
`21d088c2d60e9281d7795c3d43360327ff1834a309eecc506cb032f816f9e0d9`.

Asymmetric barrier, `A = 0.25`:

| b | leading | linear RPI+PC | cumulant `N=1` | sum `N=4` | Borel `N=4` | Borel `N=6` | Borel `N=8` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4/3 | -343.7 | 1481 | 1658 | 1645 | 1646 | 1646 | 1647 |
| 2 | -1813.5 | -107 | 47.5 | 39.7 | 62.9 | 35.5 | 37.1 |
| 3 | -1835.7 | -175 | -28.9 | -0.94 | 0.503 | 0.269 | 0.434 |
| 6 | -1987.1 | -188 | -16.05 | -0.018 | 0.094 | 0.021 | 0.021 |
| 15 | -2053.0 | -193 | -9.30 | -0.054 | 0.076 | 0.023 | 0.022 |

Between `N = 14` and `N = 30` the Borel-Pade value moves by 7.4e-9 in
`ln kappa` at `b = 3` (1.4e-12 from `N = 26`), by 4e-13 at `b = 6` and by
1.5e-15 at `b = 15`, and the Laplace integral along
`+-20` degrees differs from the real-axis integral by less than 5e-18 bars
(`certify/borel_laplace.py eckart`, `N = 30`). That is an observation at the
tested orders, contours and precision: the Pade poles seen are complex and
the rotated contours agree. It does not prove that the exact Borel transform
has no singularity on the positive axis, so a Stokes jump, and with it a
difference between lateral and median sums, is not excluded. The
coefficients change sign and the Borel transform is not Stieltjes, so the
value is an estimate with an observed convergence, not a bracket.

Symmetric barrier: the energy integrand is exactly Gaussian in `sqrt E`, so
every Laplace coefficient vanishes (to 1e-100) and the series is the Langer
series alone, which converges. There is nothing to resum. The cumulant's
22.5 bars at `b = 2` are not a truncation error: the resummed series sits at
31.4, 47.0, 465.7, 2305 bars for `b = 2, 3, 6, 15`, so the cumulant's smaller
gap on those rows is a cancellation against a sector the series does not
contain.

## What the remainder is

The remaining gap after resummation is not an asymptotic-series effect:

- At `b <= 2` the next sector is the doubled instanton, `exp(-2 S(E))`, whose
  saddle at `b = 2` sits at the barrier top (`b/2 = 1`). The series about the
  single instanton does not see it; the Kemble geometric sum in `exp(-S)`
  does and the saddle expansion of each term is non-uniform at the top.
  `b = 4/3` is dominated by the same effect.
- At large `b` on the symmetric barrier the transmission vanishes linearly
  at threshold, `P(E) ~ E`, while the instanton integrand does not. This is
  the `sqrt(beta)` endpoint factor of `exact-eckart-rate.md`. It is
  `exp(-z^2)` with `z^2 = 2` at `b = 6`: not small at `gamma = 12`. On the
  asymmetric barrier the same sector is present, and its measured size at
  `b >= 3` is the 0.02 to 0.4 bars left after resummation; its mechanism
  there was not isolated.

The series has no information about either sector, so no series-internal
bar covers them. The measured gap is the only bound, and it is only
available because the Eckart reference is exact. In a molecular rate the
multi-instanton and threshold sectors would need their own orbits.

## Reproduce

```text
python3 certify/borel_laplace.py stieltjes
python3 certify/borel_laplace.py eckart
cargo test --release --test resurgence_hvp -- --test-threads=1
```
