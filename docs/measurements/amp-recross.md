# Continuation resolution, derived rigid modes, and an uncertified barrier-top truncation (`amp-recross-6`)

Measured on `origin/develop` `f3a3a6040e77a93e5a13bddccdfd264dc4ff454e` (tree `a77cabb09e77933d99a077e916c67aa29cc8dd3f`). Library tests on that commit do not compile: `ChirpMap::forward` returns `Result`, and `chirp::reproject` plus two call sites still treat it as `f64`. Every row below was run with one local shim. It annotates the `reproject` closure so `forward`'s `Result` flattens, collects those `Result`s in `morse_index` and `si_morse_index`, and folds a full-period sample onto `θ ∈ [0, π]` before `ChirpMap::forward` in the shooting helpers, in `si_morse_index`, and in the chirped Morse test. That is the domain the `Result`-returning map accepts. The cold rate itself does not use that fold. The shim is identical on the base worktree and on this head. It is not part of the patch. Serial runs pin `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `RAYON_NUM_THREADS=1`.

`develop` already carries `forcing_tolerance` from tls-base-bisect-3. This patch leaves that reach rule in place.

## What the patch changes

- `branch_step_resolved` scores a continuation step in mass-weighted coordinates against the larger of the largest mass-weighted coefficient and `1/√ω_b`, and scores `λ = ln β` against the larger of `|λ|`, `|λ_c|`, `|λ_target|`, and `|λ_target − λ_c|`. A non-finite scale, mass, coefficient, or `λ` is refused with a typed continuation error. There is no `f64::max` fold.
- `ColdEckartRate::conversion_bar` is `2 * action_tolerance() + phase_orbit_bar + action_orbit_bar + formation_gap(log_kappa)`, while `ColdEckartRate::bar` stays `rate.bar`. The phase is `thermal_phase` = `½ ln(2π B)`. Its gradient factor is `1/B`. The dual norm on modes `k ≥ 1` uses the cold-path weight `ω_b / 2`.
- Rigid-mode counts come from the coordinate length and the atom count. `spatial = d / n_atoms`, translations are `spatial`, and the rotational algebra is `spatial (spatial − 1) / 2`. The numerical rank of those trial generators is the kept count: `spatial` for a monatomic body, `spatial + so(spatial)` when the body is nonlinear, and one less when it is linear. A rank that is none of these derived counts is `SiError::RigidRankMismatch`. In this embedding `spatial = 3`, so a monatomic body keeps 3, the trial width is 6, and a collinear molecule keeps 5.
- The default production generators stay on the laboratory axes, in the orbit projection and in the fluctuation determinant. `ColdOptions.principal_axes` opts into rotations about the principal axes whose moments clear the inertia floor. `i_max` is refused with `SiError::NonFiniteInertia` before the floor `64 ε I_max` is formed. That floor is a consistency check against `dsyevd`'s absolute error `~ ε ||I||`. Squaring the singular-value cutoff of `orthonormal_span` (`σ_max * max(d, n_gen) * ε`) falls inside that absolute error and would count a collinear roundoff null as a real moment. The mode count remains the generator rank. A moment count that disagrees with the rotational rank is `SiError::RotationalRankMismatch`.
- The barrier-top factor is `ln Φ(z) = ln(½ erfc(−z/√2))` through `libm::erfc` (`libm` `0.2.16`, already on the stack via `maryada`). `ErrorFunctionTruncation::certified` is `false`. The bar sums the base bar, the parameter bar, the roundoff bar `(8 + z²) ε |Δ ln κ|`, and the model bar `π²/(2 α_eff) + ½|Δ ln κ|`. The default `cold_ln_kappa` path does not call it.

## Temperature of a pre-CODATA referee

`pre_codata_kelvin(T) = T * KB_PRE_CODATA / KB_DEFAULT` with `KB_PRE_CODATA = 3.1668152e-6` and `KB_DEFAULT = 3.1668115634556e-6`.

| Nominal `T` (K) | `pre_codata_kelvin(T)` (K) |
|---:|---:|
| 300 | 300.00034449896941 |
| 150 | 150.00017224948471 |
| 100 | 100.00011483298981 |

The H+CH₄ bead referee `2.27340607912810677` compared at `pre_codata_kelvin(300)` is `ln κ = 2.2734049449018690` on Netlib (`0x40022feeee87587e`) and `2.2734049449018925` on OpenBLAS (`0x40022feeee8758b3`).

## CBE near crossover

On this base, with only the shim, Netlib already converges at 320, 321.99, 323.68, and 324 K. `335.55 K` returns `SiError::Index { expected: 1, found: 2 }`. The hangs recorded on `b08b9951` and `046d8c2e` are not reproduced on `f3a3a604`. Head converges at the same four temperatures. The new step test moves `ln κ` by a few tens of ULPs, inside `ColdRate::bar ≈ 5.12e-5`.

Netlib, head versus base. One ULP at `ln κ ≈ 2.24` is `2ε = 4.440892098500626e-16`.

| `T` (K) | Base `ln κ` | Head `ln κ` | Head − base | `B` (head) | Forces / HVPs / Newton |
|---:|---:|---:|---:|---:|---:|
| 320 | 2.2430409068923476 | 2.2430409068923658 | +41 ULP | 1.022430968671225 | 917 / 6388 / 17 |
| 321.99 | 2.2446295504158220 | 2.2446295504158260 | +9 ULP | 0.917175242392662 | 808 / 6057 / 16 |
| 323.68 | 2.2465338265872572 | 2.2465338265872443 | −29 ULP | 0.828992376701217 | 795 / 6005 / 15 |
| 324 | 2.2469501913472043 | 2.2469501913472238 | +44 ULP | 0.812418938496067 | 795 / 6030 / 15 |
| 335.55 | `Index { expected: 1, found: 2 }` | `Index { expected: 1, found: 2 }` | — | — | — |

OpenBLAS head also converges: 320 K `ln κ = 2.2430409068923360`, 321.99 K `2.2446295504158118`, 323.68 K `2.2465338265871435` (`B = 0.828992376701213`), 324 K `2.2469501913472802`, and 335.55 K is the same `Index` error. The 323.68 K value is `2.246533826587` with `B = 0.828992376701`, on both backends.

## Eckart `α = 12`, crossover at 300 K

`ColdEckartRate::conversion_bar` below is the summed bar. Every gap to `semiclassical_eckart_rate` lies inside that bar. Netlib:

| `T` (K) | `cold ln κ` | steepest descent | gap | summed bar | `qtst_bar` |
|---:|---:|---:|---:|---:|---:|
| 294 | 2.502762054097765 | 2.502762053903560 | 1.942e-10 | 1.0045e-7 | 5.1805e-5 |
| 285 | 2.513898711181504 | 2.513897748553291 | 9.626e-7 | 1.0909e-6 | 6.4200e-5 |
| 270 | 2.588618612231829 | 2.588618523883066 | 8.835e-8 | 1.9566e-7 | 6.1095e-5 |
| 240 | 2.996394312596833 | 2.996393672721541 | 6.399e-7 | 8.8437e-7 | 5.5870e-5 |
| 225 | 3.364126535559353 | 3.364124412152755 | 2.123e-6 | 2.8865e-6 | 5.2288e-5 |
| 150 | 8.161391857750203 | 8.161391858098673 | 3.485e-10 | 1.0515e-7 | 5.5886e-5 |
| 100 | 17.958659286587118 | 17.958659304044584 | 1.746e-8 | 1.4521e-7 | 6.3414e-5 |

`297 K` returns `SiError::Index { expected: 1, found: 2 }`. OpenBLAS reproduces the same inside-bar conclusion; its 294 K bar is `1.0045e-7` and its 100 K bar is `1.4521e-7`.

## H+CH₄ `CbePes` against `2.27340607912810677`, `11.45022621209`, and `28.543903951198`

`ColdRate::bar` includes the fixed orbit budget `cold_budget_half() = ½ × 10⁻⁴ = 5×10⁻⁵`. A referee residual much smaller than that budget stays inside the bar. The ratio is the budget, not a claim that the residual has been enclosed more tightly than `5×10⁻⁵`.

Netlib:

| Temperature | `ln κ` | gap | bar | bar / gap | referee inside bar |
|---|---:|---:|---:|---:|---|
| 300 K, `KB_DEFAULT` | 2.273406303615413 | 2.245e-7 | 5.247e-5 | 234 | yes |
| `pre_codata_kelvin(300)` | 2.273404944901869 | 1.134e-6 | 5.247e-5 | 46.3 | yes |
| 150 K, `KB_DEFAULT` | 11.450259563995527 | 3.335e-5 | 5.296e-5 | 1.59 | yes |
| `pre_codata_kelvin(150)` | 11.450226186877083 | 2.521e-8 | 5.296e-5 | 2100 | yes |
| 100 K, `KB_DEFAULT` | 28.543969128581459 | 6.518e-5 | 5.833e-5 | 0.895 | no |
| `pre_codata_kelvin(100)` | 28.543903767739160 | 1.835e-7 | 5.833e-5 | 318 | yes |

OpenBLAS agrees on every inside/outside call. Its literal 300 K value is `2.273406303615424` (gap `2.245e-7`, bar `5.247e-5`). Its literal 100 K gap is `6.518e-5` against bar `5.833e-5`, so the CODATA-2014 referee at 100 K is outside the `KB_DEFAULT` bar on both backends. The same referee at `pre_codata_kelvin(100)` is inside.

## Default route on `b915d075`

`origin/develop` `b915d075943d7feec40570fa940ccd080b5f3840` already returns `Result` from `ChirpMap::forward` and folds the half-period sample. This patch does not carry a chirp shim.

`ColdOptions` defaults `principal_axes` to false. The default CBE rows are the laboratory-axis arithmetic, so `default_cbe_path_preserves_develop_counters` keeps the develop words: Netlib `0x4026e6886bec2579` and OpenBLAS `0x4026e6886bec2321` at 150 K, with the 100 K and `pre_codata_kelvin(300)` words in that test. Turning principal axes on is what moved 150 K by −155 ULP on Netlib (`0x4026e6886bec24de`) and +940 ULP on OpenBLAS (`0x4026e6886bec26cd`). One ULP at `ln κ ≈ 11.45` is `8ε = 1.7763568394002505e-15`. Those shifted words are not the default route.

## Two orbits at 335.55 K

`cold_ln_kappa` and `cbe_rate_at_with_options(335.55, false)` are the default route. The finished orbit has six cosines. Its raw Jacobian has five negative eigenvalues. Three of them are the rigid kernel at `10⁻¹⁴` and below. After that kernel is projected out, two remain, `−0.04334` and `−7.010e-4`. The Morse index is 2. Both BLAS libraries refuse with `SiError::Index { expected: 1, found: 2 }`. Develop does the same. That refusal stays.

`cbe_rate_at` sets `certify.strict`. That is a different orbit: 24 cosines, 1279 forces, 9203 HVPs, 17 Newton steps. Its raw Jacobian has three negative eigenvalues. Two sit at `10⁻¹⁶` and leave with the rigid kernel. One remains, `−0.04385`. The index is 1. Develop already certifies this orbit, and the laboratory-axis rate is bit-identical to develop.

| Backend | `ln κ` | bits | bar bits |
|---|---:|---|---|
| Netlib | 2.2727337067363851 | `0x40022e8f027798d7` | `0x3e7a3d771207186a` |
| OpenBLAS | 2.2727337067357416 | `0x40022e8f0277932e` | `0x3e7a3d81fba336da` |

The certified values from the review, Netlib `2.2727337067360582` and OpenBLAS `2.2727337067360764`, are this same strict orbit with principal axes turned on. They are index 1 as well. They are not the default route, and they are not a reason to accept the index-2 orbit.

## Proton referees at the pre-CODATA temperature

Referees `1114.3970945219859` (150 K) and `2150.6218435445658` (100 K).

| Case | Netlib `ln κ` | gap | bar | inside |
|---|---:|---:|---:|---|
| `pre_codata_kelvin(150)` | 1114.3970944337459 | 8.824e-8 | 5.239e-5 | yes |
| `pre_codata_kelvin(100)` | 2150.6218435736514 | 2.909e-8 | 5.442e-5 | yes |

OpenBLAS gaps are `8.824e-8` and `2.909e-8`, both inside their bars. Literal 150 K and 100 K use `KB_DEFAULT` and are a different `β`; those gaps (`2.354e-3` and `3.585e-3` on Netlib) sit outside the bar because the referee was not computed at that temperature.
