# deept-asymptotic-4

The dilute-kink ladder is `cold_asymptotic_ladder`. Its first row is
`cold_ln_kappa`. Each later row integrates

`dc/dβ = (dc/dβ)_from exp[−ω_tail (β − β_from) / 2]`,

contracts the chirp width as `β_from / β_to`, and corrects at fixed β.
`ω_tail` is the soft mass-weighted reactant mode along the approach, not
the unstable curvature at the saddle and not the chord Rayleigh quotient.
On CoupledWell the valley tangent is the soft eigenvector, and
`ω_tail / ω_barrier = 2 − √2`. The chord quotient is `√2` times the barrier
frequency, which is `√2 + 1` times the soft mode. The barrier frequency
still sets the crossover.
A rejected corrector is returned. The route is opt-in.

The ladder commits sit on `cd6efb7a07b50cd3c07b402e4cb04503257dc1c4`
(`fix: refuse an unusable prefactor tail`).
That commit is `origin/develop` for this series. This series has no
separate maryada commit.

`finish` takes the surface and a `FinishParams` of twelve fields. The
asymptotic call passes every field: `system`, `orbit`, `beta`, `tol`,
`strict: false`, `principal_axes: false`,
`sector_det::SectorOptions::default()`, `QuarterSymmetry::HalfPeriod`,
`ColdDeterminant::UniformStormer`, `ColdFluctuation::Shooting`,
`ColdCurvature::Surface`, and `flow_gate: false`. The sector options and
the quarter symmetry are the same pair `cold_ln_kappa_with_options` passes
through `cold_ln_kappa_with_sector_options`, and the same pair the seeded
and tangent predictors pass. `QuarterSymmetry::HalfPeriod` is the enum
default. `SectorOptions::default()` selects
`SymplecticIntegrator::StormerTwoStep`. `strict` stays false, so the
tolerance stays `cold_budget_half()`.

The proton and CBE count rows below were logged on
`f967afa47e96bd3219f4a1f2475a9aaaadd3389b`
(this series' restack of the sector-control change; rustc 1.89.0,
29483883e, 2025-08-04). `a5c1a80f` is not an ancestor. Earlier restacks of
that change were `3f198a8a`, `51b822c7`, and `ccae6f21`. Those rows used the chord
Rayleigh tail
frequency, so the ladder `ln κ` digits are not this tip's rates. Six serial
samples used `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and
`MKL_NUM_THREADS=1`. OpenBLAS is `libopenblasp-r0.3.26.so`. Reference BLAS
and LAPACK are 3.12.0. `ldd` of the example and of the library test harness
resolves `libblas.so.3` and `liblapack.so.3` into
`/usr/lib/x86_64-linux-gnu/openblas-pthread` or into
`/usr/lib/x86_64-linux-gnu/blas` and `lapack`, matching that arm's
`LD_LIBRARY_PATH`.

`H` counts `Pes::product`, `Pes::directional`, and `evaluate` at derivative
order 2 or higher (`n_geom * n_dof`). `F` counts `evaluate` at derivative
order 1 or higher. `N` is `newton_steps`. `k` is the cosine count. Counts
and `ln κ` were identical across the six samples of each arm. Temperatures
use `pre_codata_kelvin`.

Cosine acceptance uses `sup_abs_diff`, the supremum of `|fine − coarse|`.
A non-finite entry is a refusal. `f64::max` returns the other operand when
one side is NaN, so `largest.max((fine − coarse).abs())` can hide that
entry. That fold is not used.

## Default rows

`default-bits.log` ran these tests alone, before the suite could poison
`CBE_TEST_LOCK`. All five passed on OpenBLAS:

- `default_path_preserves_develop_rate_bits`
- `default_cbe_path_preserves_develop_rate_bits`
- `default_options_preserve_cold_rate`
- `proton_and_cbe_150k_keep_their_bits_and_report_newton`
- `independent_ladder_is_the_default_cold_path_bit_for_bit`

`assert_preserved_bits` matches `ln κ` bits to the word stored for the
linked backend. The drift from the baseline bits has to sit inside
`rate.bar`. Those tests passing means the default rows are on those bits.
`PoisonError` belongs to the `a5c1a80f` log.

## Proton

Code-owned pins: `1114.397094521986` (150 K) and `2150.6218435445658`
(100 K). They are not outputs of `proton_gy_referee.py`. That script emits
the 50 K value `5274.948415490536`. The independent GY referees are 20 K
`14647.750782643439461` and 10 K `30268.254155744762329`.

### OpenBLAS 0.3.26

| T (K) | route | ln κ | bar | N | H | F | k |
|---:|---|---:|---:|---:|---:|---:|---:|
| 150 | cold | 1114.39709443374545 | 5.23865088e-5 | 27 | 9341 | 2122 | 48 |
| 100 | cold | 2150.62184357426668 | 5.44174478e-5 | 36 | 26193 | 3007 | 96 |
| 50 | cold | 5274.94841679804540 | 7.01349198e-5 | 39 | 55466 | 5847 | 192 |
| 150 | ladder | 1114.39709443374545 | 5.23865088e-5 | 27 | 9341 | 2122 | 48 |
| 100 | ladder | 2150.62184355423278 | 5.44174441e-5 | 6 | 27955 | 1163 | 48 |
| 50 | ladder | 5274.94841677829390 | 7.01115017e-5 | 6 | 40616 | 1643 | 96 |

Gaps of the logged `ln κ` to the 150 K and 100 K code-owned pins and to
the 50 K script value, cold then ladder: 150 K `−8.824054e-8`; 100 K
`+2.970091e-8` and `+9.667019e-9`; 50 K `+1.307510e-6` and `+1.287758e-6`.

| T (K) | route | error |
|---:|---|---|
| 20 | cold | index 1 expected, 0 found |
| 10 | cold | sector extrapolation stopped at level 4, gap 1.593 after 1.309 |
| 5 | cold | index 1 expected, 0 found |
| 20 | ladder | UnresolvedMorse { certified_negative: 0, unresolved: 1 } |

The ladder stops at the first refusal, so 10 K and 5 K have no ladder row.
At 100 K the cold row takes 36 Newton steps and 26193 true HVPs; the ladder
takes 6 Newton steps and 27955 true HVPs. At 50 K the cold row takes 39
Newton steps and 55466 true HVPs; the ladder takes 6 Newton steps and 40616
true HVPs. The 150 K ladder row matches the cold row, including the logged
`ln κ` digits.

### Netlib 3.12.0

| T (K) | route | ln κ | bar | N | H | F | k |
|---:|---|---:|---:|---:|---:|---:|---:|
| 150 | cold | 1114.39709443374591 | 5.23865088e-5 | 27 | 9341 | 2122 | 48 |
| 100 | cold | 2150.62184357426577 | 5.44174473e-5 | 36 | 26193 | 3007 | 96 |
| 50 | cold | 5274.94841679226010 | 7.01306994e-5 | 39 | 55466 | 5847 | 192 |
| 150 | ladder | 1114.39709443374591 | 5.23865088e-5 | 27 | 9341 | 2122 | 48 |
| 100 | ladder | 2150.62184355423005 | 5.44174473e-5 | 6 | 27955 | 1163 | 48 |
| 50 | ladder | 5274.94841677679233 | 7.00995143e-5 | 6 | 40616 | 1643 | 96 |

Newton, HVP, and force counts match OpenBLAS on every certified row. Gaps
to the 150 K and 100 K code-owned pins and to the 50 K script value, cold
then ladder: 150 K `−8.824009e-8`; 100 K `+2.970000e-8` and `+9.664291e-9`;
50 K `+1.301724e-6` and `+1.286257e-6`. The 10 K cold refusal on Netlib is
an index failure (1 expected, 0 found). On OpenBLAS that temperature stops
in the sector extrapolation. 20 K and 5 K cold rows are index failures on
both backends. On the chord-frequency log the 20 K ladder refusal is
UnresolvedMorse with no certified negative mode and one unresolved mode.
This tip's 50 K to 20 K asymptotic step refuses Morse index 0 (expected 1)
and returns no rate against the 20 K or 10 K referees.

## CBE

`11.45022621209` and `28.543903951198` are code outputs. The pin is
`cbe_rates_match_code_outputs`. This tip's H+CH4 asymptotic ladder returns
`OptimizerNotConverged` while the vibrational gradient stays above `gtol`.
The bead points in
`docs/measurements/h2h-lineb.md` are `11.45022602722 ± 2.0e-7` at 150 K and
`28.54390380708 ± 1.1e-7` at 100 K.

| Backend | T (K) | route | ln κ | bar | N | H | F | k |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| OpenBLAS | 150 | cold | 11.45022618687749 | 5.29594790e-5 | 24 | 21458 | 2065 | 48 |
| OpenBLAS | 100 | cold | 28.54390376774042 | 5.83348036e-5 | 34 | 51467 | 3947 | 96 |
| OpenBLAS | 150 | ladder | 11.45022618687749 | 5.29594790e-5 | 24 | 21458 | 2065 | 48 |
| OpenBLAS | 100 | ladder | 28.54390502414733 | 5.62281053e-5 | 9 | 68513 | 2128 | 96 |
| Netlib | 150 | cold | 11.45022618687602 | 5.29594792e-5 | 24 | 21458 | 2065 | 48 |
| Netlib | 100 | cold | 28.54390376774035 | 5.83348038e-5 | 34 | 51467 | 3947 | 96 |
| Netlib | 150 | ladder | 11.45022618687602 | 5.29594792e-5 | 24 | 21458 | 2065 | 48 |
| Netlib | 100 | ladder | 28.54390502414905 | 5.62281065e-5 | 9 | 68513 | 2128 | 96 |

Gaps of the logged `ln κ` to the bead points:

| Backend | route | 150 K | 100 K |
|---|---|---:|---:|
| OpenBLAS | cold | +1.596575e-7 | −3.933958e-8 |
| OpenBLAS | ladder | +1.596575e-7 | +1.217067e-6 |
| Netlib | cold | +1.596560e-7 | −3.933965e-8 |
| Netlib | ladder | +1.596560e-7 | +1.217069e-6 |

The 150 K value lies inside the ± 2.0e-7 bead uncertainty. The 100 K cold
value lies inside the ± 1.1e-7 uncertainty. The 100 K ladder value does not.
That gap is the `f967afa47e96bd3219f4a1f2475a9aaaadd3389b` log, which used
the chord Rayleigh tail frequency. It is not a rate of this tree. On that
log the gap to the cold output is `+1.256407e-6` on OpenBLAS
(28.54390502414733 − 28.54390376774042) and `+1.256409e-6` on Netlib.
Both sit inside the cold bar of 5.833e-5. On that log, at 100 K the cold
row takes 34 Newton steps and 51467 true HVPs; the ladder takes 9 Newton
steps and 68513 true HVPs, on both backends.

This head's logs contain no malonaldehyde evaluation.

## Serial suites

The 338 passed / 11 failed table was the `a5c1a80f` log.
This tip's serial command is
`cargo +1.89.0 test --release --locked --all-targets --all-features --no-fail-fast -- --test-threads=1`
from `crates/spectral-instanton`, with `RUST_MIN_STACK=268435456`,
`OPENBLAS_NUM_THREADS=1`, and `OMP_NUM_THREADS=1`.

| Backend | passed | failed | ignored |
|---|---:|---:|---:|
| OpenBLAS | 1295 | 0 | 67 |
| Netlib | 1295 | 0 | 67 |

The library tests are 1081 passed, 0 failed, 61 ignored on both backends.
56 ignored tests carry `needs GPR_CAPI`.

On the `a5c1a80f` log the four ladder tests passed on both backends. The 11
failures on that log were the same names on both backends:

1. `certified_math::tests::mpmath_oracles_require_multi_ulp_exp_and_log_enclosures`
2. `cold::tests::cbe_tangent_fallback_on_jumps_where_recycled_dies`
3. `cold::tests::collinear_cbe_50k_and_40k_are_refused`
4. `cold::tests::collinear_cbe_50k_and_40k_shooting_index_is_three`
5. `cold::tests::decay_mapped_cbe_50k_and_40k_are_index_refusals`
6. `cold::tests::default_cbe_path_preserves_develop_counters`
7. `cold::tests::h_ch4_grid_map_arms_match_real_system_referees`
8. `cold::tests::hch4_cbe_ladder_against_independent_and_recycled`
9. `cold::tests::proton_and_cbe_150k_keep_their_bits_and_report_newton`
10. `doublewell::tests::chebyshev_seed_on_cbe_300k_orbit_and_pre_codata_rate_against_referee`
11. `kink_nufft::tests::cbe_kink_matches_the_direct_prefactor_down_to_five_kelvin`

On that log the tangent test panics on the residual: OpenBLAS
`1.4033837994841204e-6` against tolerance `1.7010345435994291e-9`, Netlib
`1.4033837992467942e-6` against the same tolerance. That panic poisons
`CBE_TEST_LOCK`. Failures 3–11 then report `PoisonError` at the lock. The
enclosure test panics at `certified_math.rs:50` on
`sup().to_bits() - inf().to_bits() >= 4`. None of these tests is the new
ladder call.

On that log `cargo clippy --release --all-targets -- -D warnings` exits 101 on both
backends. Each log has 340 `error:` lines. The largest groups are 119
negated comparisons on partially ordered types, and `too_many_arguments`
(16 at 9/7, 15 at 8/7, 7 at 10/7). No diagnostic names the asymptotic
`finish` call.
