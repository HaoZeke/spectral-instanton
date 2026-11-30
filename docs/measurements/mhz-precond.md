# MHz averaging as a preconditioner

This is the first-pass record. The tables below are the first pass's own
measurements on its own base. Quote the counts of `mhz-precond-2.md`, which
states the current counts, the selection API and the costs, and not these.

Base: `ac07197701646e98483d20933c544a384371b8cb` (`cold-shooting`).
Author: Rohit Goswami. The idea tested here follows the high-repetition-rate
pulse shaping of S. Dinda, S. N. Bandyopadhyay, and D. Goswami, *OSA
Continuum* **2**, 1386 (2019), DOI `10.1364/OSAC.2.001386`: a rapidly
modulated field acts, on average, as a slow effective field.

The previous attempt (`docs/measurements/mhz-average.md` on the
`mhz-average` lane) replaced the bounce Hessian in every Newton product by
its average and every row stalled at 12 cosines. Here every product, residual,
Morse index and determinant is computed by the same code as on the base. Only
the operator that preconditions the orbit's Krylov solves changes, so a
converged rate may differ from the base only by the inexactness of the solves,
which the bars already sum.

None of the counts below is current. The saddle-block column was measured
before `mhz-rung-fix-1` and the nodal column before the continuation fixes of
`mhz-precond-2.md`, and `develop` has since lowered the counts of both
columns. Several first-pass rows also ended on other refusals than they do
now.

## What was measured

All counts are Newton steps / orbit products / total products / forces at the
raw temperature, one thread. The orbit products include every product spent
building a preconditioner.

### 1. The time average alone

`H̄ = Σ_t ω_t H_t / Σ_t ω_t` with `ω_t = 2 w_t/φ̇_t` is the `n = 0` Fourier
term of `H(τ)` and couples no cosines. It was diagonalised once per corrector
and replaced the saddle's Hessian spectrum in `K ⊗ I + M ⊗ |Λ|` (the
existing blocks, with `|Λ|` the absolute eigenvalues of `H̄` on the saddle's
Eckart complement). Building `H̄` costs `d` products per node.

| row | base | `H̄`, build charged | `H̄`, build free |
| --- | --- | --- | --- |
| proton 150 K | 27 / 7201 / 9341 / 2122 | 28 / 9109 / 11249 / 2171 | 28 / 8353 / 10493 / 2171 |
| proton 100 K | 35 / 32488 / 35900 / 4424 | 34 / 25647 / 29059 / 3200 | 34 / 24455 / 27867 / 3200 |
| proton 50 K | 39 / 43350 / 55466 / 5847 | refused, fixed-β merit | refused, fixed-β merit |
| CBE 150 K | 24 / 10076 / 21458 / 2065 | 31 / 19102 / 30484 / 2680 | 31 / 10102 / 21484 / 2680 |
| CBE 100 K | 34 / 33407 / 51467 / 3947 | refused, fixed-β merit | refused, fixed-β merit |

Krylov iterations, base then `H̄`: proton 150 K 126 then 135; proton 100 K 229
then 204; CBE 150 K 165 then 184. Even when its build is free the average is
not a better preconditioner than the saddle blocks on the rows that finish,
and on proton 50 K and CBE 100, 50 and 40 K the changed solve trajectory made
the fixed-β Newton step fail its merit-decrease test. The average carries
none of the cosine coupling. The kink is localised in `τ`, which makes the
Fourier terms of `H(τ)` beyond `n = 0` large; that explanation was not
measured separately.

### 2. All Fourier terms: the assembled Jacobian

Keeping the average and every higher Fourier term of `H(τ)` is the full nodal
Hessian. A first Magnus or Floquet correction to the average is a truncation
of that hierarchy, and it needs the same `d` products per node that build the
whole operator, so no truncation is cheaper than the assembled operator. The
delivered `ColdPreconditioner::NodalHessian` assembles

```text
A = M^{-1/2} J M^{-1/2},   J = K ⊗ M + Σ_t ω_t c_t c_tᵀ ⊗ H_t
```

from `d` unit-vector products at each node at the start of every corrector
(`d − 6` on a nonlinear molecule; see `mhz-precond-2.md`),
removes the orbit's rigid generators, and preconditions the Krylov solves with
`|A|^{-1/2}` from one dense symmetric eigendecomposition. It is opt-in
(`cold_ln_kappa_with_preconditioner`); the default stays the saddle blocks, so
no default row moves.

Netlib and OpenBLAS, one thread. Newton steps / orbit products / total
products / forces, saddle blocks (the base) then nodal Hessian.

| row | saddle blocks | nodal Hessian |
| --- | --- | --- |
| proton 150 K | 27 / 7201 / 9341 / 2122 | 26 / 4290 / 6430 / 2097 (Netlib), 26 / 4437 / 6577 / 2097 (OpenBLAS) |
| proton 100 K | 35 / 32488 / 35900 / 4424 | 32 / 6999 / 10411 / 3042 |
| proton 50 K | 39 / 43350 / 55466 / 5847 | 32 / 14641 / 26757 / 5252 |
| CBE 150 K | 24 / 10076 / 21458 / 2065 | 20 / 10108 / 21490 / 1917 |
| CBE 100 K | 34 / 33407 / 51467 / 3947 | 28 / 20262 / 38322 / 3653 |

The other proton rows differ by the rounding of the linear algebra only:
OpenBLAS equals Netlib at proton 100 and 50 K and CBE 150 and 100 K; at
proton 150 K it spent 147 more products.

Krylov iterations, saddle blocks then nodal Hessian: proton 150 K 126 then 79
(Netlib); 100 K 229 then 99; 50 K 245 then 126; CBE 150 K 165 then 77; CBE
100 K 298 then 107.

Rates agree inside the summed bars. Printed `ln κ` at the CODATA 2018
temperature, Netlib, saddle then nodal: proton 150 K
`1114.3994486062991` and `1114.3994487101213`; 100 K `2150.6254288066939`
and `2150.6254288067025`; 50 K `5274.9555925973946` and
`5274.9555926299909`. The bars are `5.239e-5`, `5.442e-5` and
`7.011e-5` (saddle) and `7.016e-5` at 50 K (nodal); the gaps are below
`4e-7`. `nodal_preconditioner_keeps_the_proton_rates_and_saves_products`
asserts both against the referees at the pre-CODATA temperatures
(`1114.3970945219859`, `2150.6218435445658`, `5274.9484154905357`) and
against each other inside `bar_nodal + bar_saddle`.

### Rows that refuse

| row | saddle blocks | nodal Hessian |
| --- | --- | --- |
| proton 20 K | 53 / 105940 / – / 12476, `SiError::Index` | 52 / 21558 / – / 12122, `SiError::Index` |
| proton 10 K | 57 / 213712 / – / 16271, sector extrapolation refusal | 55 / 45354 / – / 21655, `SiError::Index` |
| proton 5 K | 79 / 293585 / – / 33157, sector extrapolation refusal | 70 / 70961 / – / 30607, `SiError::Index` |
| CBE 50 K | 92 / 186188 / – / 21172, `SiError::Index` | fixed-β merit failure, `SiError::Runtime` |
| CBE 40 K | 112 / 297704 / – / 28329, `SiError::Index` | fixed-β merit failure, `SiError::Runtime` |

Proton 20, 10 and 5 K refuse on both preconditioners; the nodal Hessian
reaches the typed index refusal at 10 K where the saddle blocks stop at the
determinant extrapolation, and spends 5384 more forces there. OpenBLAS
reproduced every count above except the base proton 10 K orbit products
(212943 for 213712) and the nodal proton 150 K products noted earlier.

## Why it is opt-in

The assembled operator costs `d` products per node and corrector (`d − 6` on a
nonlinear molecule); the saddle blocks cost none on the orbit. Whether the
build pays depends on how many Krylov iterations the saddle blocks need, and
that grows as the temperature falls, so the sign of the saving depends on the
temperature as well as on the surface. The current counts are in
`mhz-precond-2.md`. In total products, nodal against saddle, with
`ColdOptions::default()` on Netlib: the proton well saves 26.9, 56.0 and 46.2
percent at 150, 100 and 50 K; the 18-coordinate CBE model spends 19.0 percent
more at 300 K and saves 5.2 and 26.5 percent at 150 and 100 K. At proton 20 K
and below and at CBE 50 and 40 K both preconditioners return a refusal and no
total is compared. The first pass found the nodal operator costing more at CBE
150 K and ending on a merit-test refusal at CBE 50 and 40 K where the saddle
blocks end on `SiError::Index`. With the default options the second pass
measures the saving above at 150 K and `SiError::Index` from both
preconditioners at 50 and 40 K; with `strict = true` the nodal path at CBE
40 K still ends on the merit-test refusal where the saddle blocks end on
`SiError::Index` (`mhz-precond-2.md`). The nodal operator is
opt-in because it is not cheaper at every row, and no rule that picks the
preconditioner from the temperature or from a measured Krylov cost was
attempted: it would change trajectories on every system.

Restricting the nodal operator to the arclength correctors was also measured
in the first pass, on the first-pass base, and removed: proton 150, 100 and 50 K
spent 13986, 33772 and 115214 total products, and the CBE rows failed as above.

## Tests

- `assembled_jacobian_is_the_scaled_directional_product`: the assembled
  matrix equals `M^{-1/2} J M^{-1/2}` of `chirp::jacobian_matvec`, column by
  column, to `nodes · n · ε` times the column supremum, and costs exactly
  `d · nodes` products.
- `nodal_preconditioner_keeps_the_proton_rates_and_saves_products`: referee,
  summed-bar and product-count comparison at proton 150, 100 and 50 K, and the
  typed `SiError::Index` refusal at 20 K.
- `nodal_preconditioner_keeps_the_cbe_rates` (renamed in mhz-precond-2): the molecular path reaches the
  CBE 150 K referee within its bar.
