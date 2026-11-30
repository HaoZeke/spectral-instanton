# acc1x: first-order instanton correction

Code-owned rows are the stdout of `si-acc1x` (release, `OPENBLAS_NUM_THREADS=1`).
`ln κ` is `ln(k/k_TST)`. The error columns are `ln κ_approx − ln κ_exact`.
A negative error is a rate below the exact rate. Bars are sums of the named
pieces. No bar in this file is a maximum of its pieces. The stdout appends
`rank_lin_cum`, `sign_cum`, `rank_lo_lin` and `rank_lo_cum`. Oracle lines
are marked `uncertified`: that logarithm is not a certified rate. The phrase
`unresolved within bar` means the gap does not exceed the summed bar. The
row does not pick the smaller central absolute error.

The order-ħ coefficient is `two_loop`: the cosine Wick sum on the resolvent
of the full periodic fluctuation operator. The negative eigenvalue stays in
that resolvent. A second, periodic discretisation of the same orbit removes
only the time-translation mode and is required to keep one negative
eigenvalue (`neg` below). A count of zero is refused and is not a rate.
The cumulant is `apply_first_order`, `ln κ_inst + Γ₁`. The linear row is
`ln κ_inst + ln(1+Γ₁)`.

On the coupled Eckart–Morse surface the instanton lies on `y = 0`, the
Hessian is diagonal there, and every mixed third derivative vanishes. The
transverse cubic and quartic diagrams use the harmonic Green function at
`V_yy = m ω²` with the same three weights, and the reactant Morse series is
subtracted. `Γ₁` is the longitudinal coefficient plus that transverse shift.

`Acc1xRefusal::NearCrossover` is returned when `β ≤ β_c` or the action
deficit `β(V‡−E)−W` is not above 1, so the omitted barrier-top sector is
not smaller than `e^{−1}`. The deficit is recorded only when it was
computed; otherwise the field is absent. For the symmetric Eckart barrier
the computed deficit is `γ(b−1)²/b`. `Acc1xRefusal::JetNotConverged` is a
diagram ladder that misses `LN_KAPPA_CERTIFICATION_BAR`.
`Acc1xRefusal::UncertifiedRateBar` is a summed bar on a certified `ln κ`
above that line. The scattering rows are an uncertified oracle, not that
certified rate.

## Symmetric Eckart, γ = 12

Exact column: `exact_eckart_rate`, the analytic continuum transmission and
its Boltzmann integral. Its bar is the nested-midpoint gap, the omitted
tail, and summation roundoff. `Γ₁ = 0.205617` against `π²/(4γ) = π²/48`,
inside `bar_g1` at every accepted `b`. `neg = 1`.

| b | ln κ LO | ln κ +1 | ln κ cum | ln κ exact | err LO | err +1 | err cum | bar cum | bar exact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4/3 | refusal `NearCrossover`, deficit 1 | | | | | | | | |
| 1.2 | refusal `NearCrossover`, deficit 0.4 | | | | | | | | |
| 1.5 | 4.305233 | 4.492224 | 4.510850 | 4.453346 | −0.14811 | +0.03888 | +0.05750 | 1.05e−7 | 4.43e−8 |
| 2 | 8.161392 | 8.348383 | 8.367009 | 8.364754 | −0.20336 | −0.01637 | +0.00225 | 8.53e−8 | 5.24e−8 |
| 3 | 17.958659 | 18.145651 | 18.164276 | 18.160461 | −0.20180 | −0.01481 | +0.00382 | 1.37e−6 | 7.92e−8 |
| 6 | 51.612086 | 51.799077 | 51.817703 | 51.772023 | −0.15994 | +0.02705 | +0.04568 | 3.94e−5 | 2.71e−8 |

`bar cum` is `bar_leading + bar_gamma1`. The absolute-log-error gap between
the linear term and the cumulant is 0.0186 at `b = 1.5`, 0.0141 at `b = 2`,
0.0110 at `b = 3` and 0.0186 at `b = 6`. Each gap exceeds the summed bar on
that row (the two correction bars plus `bar exact`). The largest of those
sums is 7.28062143e−5 at `b = 6`, from `bar_lin` 3.34178351e−5, `bar_cum`
3.93612899e−5 and `bar exact` 2.70893039e−8. The cumulant is closest at
`b = 2` and `b = 3`. The linear
correction is closer at `b = 1.5` and `b = 6`. Both corrections beat the
leading order at all four accepted temperatures: the smaller of those gaps
is 0.0906, outside the summed bar. The two refused temperatures are the
near-crossover neighbourhood, where the truncation is not the rate.

At the paper temperature `b = 2` the code-owned rates, in units of
`10^{−11}` and normalised by the paper TST factor at `m = 1836`,
`a = 0.6604`, are leading 2.39895, linear 2.89221, cumulant 2.94659,
analytic exact 2.93995. Dušek, Lawrence and Richardson, J. Chem. Phys. 164,
024104 (2026), Table II, quote 2.40, 2.88, 2.95 and 2.94 in the same units.
The difference is the continuum diagram against their `N = 1024` bead
truncation.

A separate log-derivative oracle, `converged_symmetric_scattering`, agrees
with the analytic `ln κ` inside its own summed step, range and quadrature
bar: the gaps are 1.2e−4 at `b = 1.5` (bar 3.1e−4), 1.8e−4 at `b = 2`
(bar 6.0e−4), 1.1e−3 at `b = 3` (bar 4.2e−3) and 6.4e−3 at `b = 6`
(bar 2.0e−2).

## Asymmetric Eckart at β = 2 β_c

`V∞ = −18/π`, `V0 = 13.5/π`, `a = 8/√(3π)`, `m = 1`, `β = 4π`. Longitudinal
`Γ₁ = 0.09979` (9.98%). `neg = 1`. The exact column is
`converged_asymmetric_scattering`: a scalar log-derivative integral whose
bar is the sum of the step, range and quadrature gaps on `ln κ`.

| | ln κ | err vs oracle | rate / 10^{−8} |
| --- | --- | --- | --- |
| leading | 9.065136 | −0.10072 | 3.67431 |
| linear | 9.160252 | −0.00561 | 4.04096 |
| cumulant | 9.164922 | −0.00094 | 4.05988 |
| oracle | 9.165859 | 0 | 4.06368 |

The oracle bar is the summed step, range and quadrature gap, 4.78e−3. The
absolute-log-error gap between the linear term and the cumulant is 4.67e−3,
so the +1 and cumulant are not resolved from each other within the oracle
bar on that row (`unresolved within bar`). The cumulant error −0.00094 does
not exceed the bar, so its sign is not resolved. Only the leading-order gap
0.101 is outside the bar. J. Chem. Phys. 164,
024104 (2026), Table I, quotes 3.674, 4.04 and 4.056 in the same units, and
relative errors −9% and −0.4% for the leading and linear rates. Those quoted
rates sit inside the oracle bar: `ln(4.056/4.06368) = −0.0019`.

## Eckart–Morse at β = 2 β_c

Longitudinal piece: the symmetric Eckart instanton at `b = 2` (`m = 1` in
`two_loop`; `ln κ` does not depend on that mass). Transverse piece:
`transverse_jet`. Rates below use the paper TST factor at `m = 1836`, so
the leading order is 2.39895×10^{−11} on every row. `neg = 1`.

The exact column is `converged_eckart_morse`, an uncertified oracle. Asymptotic
Morse channels are a Colbert–Miller sinc DVR (120 points on `y ∈ [−8, 28]`,
6 channels). The log-derivative matrix is propagated in `x` and matched to
flux-normalised open waves and decaying closed waves. The thermal integral
uses 32 Boltzmann nodes on `u ∈ (0, 36)`. The bar is the sum of the gaps from
the wing-step comparison, shortening the range to 0.75 of `x_max`, halving
the energy nodes, dropping to 4 channels, and `β` times the ground DVR miss.
The Boltzmann weight uses the DVR eigenvalue and the reactant partition uses
the analytic Morse levels, so that miss shifts `ln κ` by `β` times itself.
Every wing step used for the rate or the bound is at most `1/√(2 m ω)`,
because a longer constant-curvature step is a different propagator. When
doubling the wing would pass that limit the comparison uses half the step.
A miss whose image in `ln κ` is not below `10^{−5}` is
`Acc1xRefusal::DvrGroundMiss`, not a rate.

| σ_e | +1 / 10^{−11} | cum / 10^{−11} | oracle / 10^{−11} | err LO | err +1 | err cum | Γ₁ / % | bar exact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| uncoupled | 2.89221 | 2.94659 | 2.94086 | −0.20367 | −0.01668 | +0.00195 | 20.56 | 1.13e−3 |
| 1/4 | 2.93601 | 3.00087 | 3.00228 | −0.22434 | −0.02232 | −0.00047 | 22.39 | 1.83e−3 |
| 1/2 | 3.09661 | 3.20864 | 3.17940 | −0.28166 | −0.02639 | +0.00915 | 29.08 | 1.79e−3 |
| 1 | 3.26206 | 3.43775 | 3.42291 | −0.35546 | −0.04813 | +0.00433 | 35.98 | 2.09e−3 |
| 2 | 3.32468 | 3.52867 | 3.52199 | −0.38400 | −0.05765 | +0.00189 | 38.59 | 2.04e−3 |
| 4 | 3.34211 | 3.55440 | 3.54736 | −0.39117 | −0.05960 | +0.00198 | 39.32 | 2.24e−3 |
| 8 | 3.34659 | 3.56104 | 3.55383 | −0.39300 | −0.06008 | +0.00203 | 39.50 | 2.17e−3 |
| 16 | 3.34772 | 3.56272 | 3.55545 | −0.39345 | −0.06020 | +0.00204 | 39.55 | 2.18e−3 |
| 32 | 3.34800 | 3.56314 | 3.55586 | −0.39357 | −0.06023 | +0.00204 | 39.56 | 2.18e−3 |
| 64 | 3.34807 | 3.56324 | 3.55596 | −0.39360 | −0.06024 | +0.00205 | 39.56 | 2.19e−3 |
| 128 | 3.34809 | 3.56327 | 3.55599 | −0.39360 | −0.06024 | +0.00205 | 39.56 | 2.19e−3 |
| 256 | 3.34809 | 3.56327 | 3.55599 | −0.39360 | −0.06024 | +0.00205 | 39.56 | 2.18e−3 |

Against this oracle the cumulant is closest on every row, including
`σ_e ≥ 8`. On those rows the comparison wing step is half the reported
step, and both lie within `1/√(2 m ω)`. The smallest absolute-log-error gap
between the linear term and the cumulant is 0.0147 on the uncoupled row,
above that row's summed bar (oracle bar 1.13e−3, which includes the DVR
term of about 1.02e−6, plus a diagram bar under 1e−4). Every other row has
a larger gap. The leading order is low by 0.20 to 0.39 in `ln κ`. The
cumulant's central absolute log-error is at most 0.00915; adding the row
bar, that enclosure reaches about 0.011, so "within 0.01" is not resolved.
`bar cum` stays under 1e−4, so the comparison is not limited by the diagram
truncation. The printed cumulant sign is the central value. It is resolved
on the uncoupled row and at `σ_e = 1/2` and `σ_e = 1`. The gaps past the
summed bar there are 8.2e−4, 7.3e−3 and 2.16e−3. The DVR term is about
1.02e−6, below 1e−5, and does not close those gaps. At `σ_e = 1/4` and at
`σ_e ≥ 2` the cumulant sign is unresolved within bar.

J. Chem. Phys. 164, 024104 (2026), Table II, quotes a different exact column
(×10^{−11}): 2.94, 3.00, 3.18, 3.42, 3.52, 3.68, 3.57, 3.61, 3.63, 3.63,
3.64, 3.64 for the uncoupled row through `σ_e = 256`, and cumulant errors
+0.2, 0.0, +1.0, +0.4, +0.2, −3.1, −0.2, −1.4, −1.8, −2.0, −2.0, −2.0
percent. Their instanton columns (2.40, and the linear and cumulant rates
printed there) match the code-owned rates above to the table's rounding,
apart from the `N = 1024` bead shift already noted at `b = 2`.

Their exact column does not. The discrepancy is outside the oracle bar.
`ln(3.68/3.54736) = 0.037` at `σ_e = 4` against a bar of 0.0022, and
`ln(3.64/3.55599) = 0.023` at `σ_e = 256` against a bar of 0.0022. Scored
against the cited exact rates, the cumulant still beats the leading order
on every row. That log-error gap is about 0.20 to 0.40, outside the diagram
bar under 1e−4. Its worst cited loss is the `σ_e = 4` row (about −3%,
the same row the paper flags). Scored against the oracle, that row is a
win for the cumulant (+0.20%). Both statements are in the tables above.
The oracle is not adjusted to the cited column.

## Not computed

Collinear H + H₂, D + D₂ and T + T₂ use the CCI surface of the paper's
Ref. 62. That surface is not in this tree, and no rate was invented for it.
Table III of J. Chem. Phys. 164, 024104 (2026) quotes relative errors
(err₀ / err₁ / err₁c, percent) at `β = 2 β_c`: H −45 / −22 / −16,
D −35 / −15 / −12, T −28 / −11 / −8.4, with crossover temperatures
343.86 K, 243.24 K and 198.77 K. Those figures are quotations, not
measurements of this crate.
