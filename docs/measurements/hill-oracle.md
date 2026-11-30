# CoupledWell deep-temperature Hill and Gel'fand-Yaglom referee

Base: `a98a35a628d1915901437f91c9be61d00cd92fb3`.
Rust `1.88.0`, Python `3` with `mpmath` (`gmpy` backend), single thread,
pinned to CPU 0 (`taskset -c 0`).

## Independence scope

Only `code/si/proton_gy_referee.py` is an independent referee: it accepts
zero `float64` inputs, does not call `solve_coupled` or any crate
routine, and derives the CoupledWell orbit, action, kinetic integral,
zero-mode Jacobian, negative eigenvalue, and transverse determinant
directly in `mpmath`.

By contrast, `si-hill-oracle` (`crates/spectral-instanton/src/bin/si_hill_oracle.rs`
and `code/si/export_proton_hill_oracle.py`) shares `solve_coupled` and
`thermal_phase` with `synthesis`, so it serves only as a same-codebase
diagnostic showing why `f64` dense Hill breaks down below `50` K.

## Per-temperature referee table and bar definitions

For each temperature, the headline `ln kappa` is taken from the finest
rung at doubled working precision (`2 * dps`). Its uncertainty bar is a
`convergence_estimate` combining the last converged `N`-refinement
difference `|F(N_fine) - F(N_prev)|`, the digit-doubling difference
`|F(2*dps) - F(dps)|`, the orbit-residual sensitivity, and the closed
root-bracket half-width `0.5 * ln|lo / hi|` on `lambda_-`. It is not a
rigorous interval/ball enclosure.

| T (K) | `ln kappa` | bar type | bar | `root_bracket_half_width` |
|---:|---:|:---|---:|---:|
| 50 | `5274.9484154905357382` | `convergence_estimate` | `2.82e-45` | `2.74174e-153` |
| 20 | `14647.750782643439461` | `convergence_estimate` | `9.02e-39` | `1.44993e-178` |
| 10 | `30268.254155744762329` | `convergence_estimate` | `1.25e-28` | `2.67806e-205` |
| 5 | `61508.567754766848121` | `convergence_estimate` | `4.35e-14` | `3.8025e-287` |

## Referee verdict and method comparison

All comparison datasets are recorded in `docs/measurements/proton-method-comparison.csv`.

| T (K) | GY referee | `synthesis` (Method A) | `zeta-contour` (one-sided) | `zeta-contour-3` (two-sided) | `cold-validate-1` |
|---:|---:|---:|---:|---:|---:|
| 50 | `5274.948415490536` | (cert: `5274.948415518365 +/- 6.9e-8`) | | | |
| 20 | `14647.750782643439` | `14647.750782643 +/- 5.1e-8` | `14647.75082632699 +/- 3.1e-6` | `14647.7507830 +/- 1.461e-5` (`+3.57e-7`) | `14647.156056143478` |
| 10 | `30268.254155744762` | | `30268.254191521 +/- 3.8e-6` | `30268.25415592701 +/- 1.462e-5` (`+1.82e-7`) | `30246.262772309153` |
| 5 | `61508.567754766848` | `61508.567754767 +/- 5.6e-8` | `61508.56789246476 +/- 1.55e-5` | `61508.56776699430 +/- 4.795e-4` (`+1.22e-5`) | `61443.420191448142` |

Findings:

1. **`synthesis` (Method A, branch-tangent G)**:
   - Agrees within its quoted bar at `20` K (`-4.4e-10` vs `5.1e-8`)
     and `5` K (`+1.5e-10` vs `5.6e-8`).
   - At `50` K, the GY referee agrees with the certified `50` K value
     `5274.948415518365 +/- 6.9e-8` to `2.78e-8`.
2. **One-sided `zeta-contour` (superseded)**:
   - Differs from the GY referee by `+4.37e-5` (`14.1x` its `3.1e-6` bar)
     at `20` K, `+3.58e-5` (`9.4x` its `3.8e-6` bar) at `10` K, and
     `+1.38e-4` (`8.9x` its `1.55e-5` bar) at `5` K, so the one-sided
     set is excluded by its bars.
3. **Two-sided `zeta-contour-3` (current)**:
   - Uses the actual `cold-zeta` bars `1.461e-5` (`20` K), `1.462e-5`
     (`10` K), and `4.795e-4` (`5` K). Its central values differ from the
     GY referee by `+3.57e-7` at `20` K (`14647.7507830`), `+1.82e-7` at
     `10` K (`30268.25415592701`), and `+1.22e-5` at `5` K
     (`61508.56776699430`); `zeta-gap-1` traced this residual to the
     Herring amplitude in `-1/2 ln|lambda_-|`.
   - All three `zeta-contour-3` values agree with the GY referee inside
     the stated `cold-zeta` bars (`0.024x`, `0.012x`, `0.026x`), so no
     exclusion is claimed beyond what the bars support.
4. **`cold-validate-1` (`mpmath` quadrature)**:
   - Lies below the GY referee by `0.594727` (`20` K), `21.991383`
     (`10` K), and `65.147563` (`5` K) because its negative eigenvalue
     plateaus near `-9.18e-23` instead of following the physical
     exponential scaling `exp(-omega_low * beta / 2)`.

## Pure-`mpmath` parity-separated GY ladder and digit doubling

On `[0, beta/4]`, the CoupledWell Euler-Lagrange BVP is solved in
`mpmath` via Taylor multiple shooting (seeded from the analytic 1D kink,
zero `float64` inputs) and reflected across `beta/4` via `R = diag(-1, 1)`
to propagate the Dirichlet (`Y(0) = 0, Y'(0) = I`) and Neumann
(`Y(0) = I, Y'(0) = 0`) Lagrangian frames with QR re-orthonormalisation.
The Dirichlet time-translation mode is removed analytically, and
`lambda_-` is isolated inside a certified sign-changing bracket of
`det(Omega_N(lambda)) = 0` (`isolate_bracketed_root`, which never returns
on `fc == 0` while `(hi - lo) > |c| * rel_tol`).

A rung is marked `converged` only when `|shift_D| < |lambda_-|`. At
`5` K, `N = 512` (`h = 30.84`, `deg = 100`) yields `|shift_D| = 4.82e-72 > |lambda_-| = 2.31e-74`
and an unconverged negative-mode factor `84.776264`; it is marked
`unconverged` and excluded from all headline values and convergence
estimates. Both `N = 1024` and `N = 2048` satisfy `|shift_D| << |lambda_-|`,
and the `360`-dps digit-double run at `N = 2048` confirms `digit_double_diff = 2.03e-29`.

| T (K) | kind | status | N | dps | `lambda_-` | `-1/2 ln|lambda_-|` | `transverse det` | `ln kappa` | `shift_D` | wall (s) |
|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | rung | converged | 64 | 80 | `-7.071370243891e-12` | `12.837483421891` | `-111.110430148125` | `5274.948415490536` | `-7.48e-44` | `16.89` |
| 50 | rung | converged | 128 | 80 | `-7.071370243891e-12` | `12.837483421891` | `-111.110430148125` | `5274.948415490536` | `-8.31e-54` | `26.76` |
| 50 | rung | converged | 256 | 80 | `-7.071370243891e-12` | `12.837483421891` | `-111.110430148125` | `5274.948415490536` | `-8.06e-61` | `44.11` |
| 50 | `2x dps` | converged | 256 | 160 | `-7.071370243891e-12` | `12.837483421891` | `-111.110430148125` | `5274.948415490536` | `-4.04e-100` | `175.81` |
| 20 | rung | converged | 128 | 100 | `-4.017761792507e-23` | `25.784366079659` | `-287.007834571035` | `14647.750782643439` | `-7.79e-48` | `41.56` |
| 20 | rung | converged | 256 | 100 | `-4.017761792507e-23` | `25.784366079659` | `-287.007834571035` | `14647.750782643439` | `1.51e-58` | `58.23` |
| 20 | rung | converged | 512 | 100 | `-4.017761792507e-23` | `25.784366079659` | `-287.007834571035` | `14647.750782643439` | `7.26e-69` | `116.78` |
| 20 | `2x dps` | converged | 512 | 200 | `-4.017761792507e-23` | `25.784366079659` | `-287.007834571035` | `14647.750782643439` | `-3.34e-114` | `447.19` |
| 10 | rung | converged | 256 | 120 | `-7.268609692452e-42` | `47.362504435748` | `-581.004177894960` | `30268.254155744762` | `-4.66e-54` | `75.57` |
| 10 | rung | converged | 512 | 120 | `-7.268609692452e-42` | `47.362504435748` | `-581.004177894960` | `30268.254155744762` | `-3.79e-67` | `118.01` |
| 10 | rung | converged | 1024 | 120 | `-7.268609692452e-42` | `47.362504435748` | `-581.004177894960` | `30268.254155744762` | `-1.58e-77` | `217.69` |
| 10 | `2x dps` | converged | 1024 | 240 | `-7.268609692452e-42` | `47.362504435748` | `-581.004177894960` | `30268.254155744762` | `1.22e-132` | `903.54` |
| 5 | rung | unconverged | 512 | 180 | `-2.313519073384e-74` | `84.776263553922` | `-1169.690011723370` | `61502.825237172845` | `4.82e-72` | `271.59` |
| 5 | rung | converged | 1024 | 180 | `-2.378951990738e-79` | `90.518781147925` | `-1169.690011723370` | `61508.567754766848` | `4.32e-90` | `435.59` |
| 5 | rung | converged | 2048 | 180 | `-2.378951990738e-79` | `90.518781147925` | `-1169.690011723370` | `61508.567754766848` | `-2.01e-105` | `714.32` |
| 5 | `2x dps` | converged | 2048 | 360 | `-2.378951990738e-79` | `90.518781147925` | `-1169.690011723370` | `61508.567754766848` | `1.57e-183` | `3031.89` |

## Term-by-term split (convergence estimates)

Every uncertainty below is a `convergence_estimate` computed solely from
converged rungs and digit doubling (not a rigorous interval enclosure):

| T (K) | action `-S` | zero-mode Jacobian | negative-mode factor | transverse det | saddle factor | total `ln kappa` |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | `5327.179036442700` (`2.4e-52`) | `4.366938358044` (`8.1e-55`) | `12.837483421891` (`2.8e-45`) | `-111.110430148125` (`4.0e-52`) | `41.675387416026` (`9.6e-82`) | `5274.948415490536` (`2.82e-45`) |
| 20 | `14800.418843696548` (`4.6e-57`) | `4.366938898203` (`1.4e-60`) | `25.784366079659` (`9.0e-39`) | `-287.007834571035` (`1.1e-57`) | `104.188468540065` (`8.9e-100`) | `14647.750782643439` (`9.02e-39`) |
| 10 | `30589.151953225642` (`1.8e-66`) | `4.366938898203` (`6.6e-68`) | `47.362504435748` (`1.3e-28`) | `-581.004177894960` (`3.5e-65`) | `208.376937080130` (`8.0e-120`) | `30268.254155744762` (`1.25e-28`) |
| 5 | `62166.618172283830` (`4.7e-89`) | `4.366938898203` (`1.1e-91`) | `90.518781147925` (`4.4e-14`) | `-1169.690011723370` (`1.0e-88`) | `416.753874160260` (`2.4e-179`) | `61508.567754766848` (`4.35e-14`) |

The single term responsible for the `0.595`, `21.99`, and `65.15`
discrepancy in `cold-validate-1` (as well as the `zeta-contour` vs
`zeta-contour-3` Herring-amplitude residual) is `-1/2 ln|lambda_-|`.

## Finite-`beta` scaling of the negative-mode amplitude ratio

With `omega_low = 0.00546671812270118` (the lowest normal-mode frequency
at the CoupledWell minimum), the dimensionless ratio
`C(T) = |lambda_-(T)| / exp(-omega_low * beta / 2)` converges to the cold
asymptotic constant `C_cold = 0.0002220838716666` across `20–5` K, while
sitting `-7.118e-7` relative below `C_cold` at `50` K. To inspect the
finite-`beta` scaling above and below `50` K, four auxiliary runs at
`80, 60, 40, 30` K were evaluated directly via
`proton_gy_referee.solve_orbit_staged(T, 80, 128, 64)` and
`proton_gy_referee.evaluate_rung(T, 80, 128, 64, ...)` (these four
auxiliary temperatures are not emitted in the headline CSVs):

| T (K) | source | `beta` | `exp(-omega_low * beta / 2)` | `C(T)` | `(C(T) - C_cold) / C_cold` | `rel / exp(-omega_low * beta / 2)` |
|---:|:---|---:|---:|---:|---:|---:|
| 80 | auxiliary | `3947.18` | `2.06237e-05` | `0.000222026946535` | `-2.563e-04` | `-12.4285` |
| 60 | auxiliary | `5262.91` | `5.65574e-07` | `0.000222081617456` | `-1.015e-05` | `-17.9468` |
| 50 | headline | `6315.49` | `3.18410e-08` | `0.000222083713594` | `-7.118e-07` | `-22.3539` |
| 40 | auxiliary | `7894.37` | `4.25337e-10` | `0.000222083868931` | `-1.231e-08` | `-28.9336` |
| 30 | auxiliary | `10525.82` | `3.19873e-13` | `0.000222083871664` | `-1.35e-11` | |
| 20 | headline | `15788.73` | `1.80912e-19` | `0.000222083871667` | `< 1e-15` | |
| 10 | headline | `31577.47` | `3.27291e-38` | `0.000222083871667` | `< 1e-15` | |
| 5 | headline | `63154.93` | `1.07120e-75` | `0.000222083871667` | `< 1e-15` | |

An **empirical two-parameter linear fit** to
`((C(T) - C_cold) / C_cold) / exp(-omega_low * beta / 2)` over `40–80` K
gives `(-0.00418 * beta + 4.0) * exp(-omega_low * beta / 2)`. At `50` K
(`beta = 6315.4932`, `exp(-omega_low * beta / 2) = 3.18410e-8`), the
fitted prefactor evaluates to `-22.3988` (giving `-7.132e-7` relative
shift), compared with the directly measured `50` K ratio `-22.3539`
(giving `-7.118e-7` relative shift); the `~2.0e-3` relative gap reflects
next-order non-linear terms outside the two-parameter `40–80` K fit.

## Dense `f64` Hill failure diagnostic (non-independent)

The `f64` dense Hill diagnostic (`si-hill-oracle`, `modes = N/8`,
analytic time-translation border, sharing `solve_coupled` and `phase`
with `synthesis`) reproduces `150`, `100`, and `50` K
(`1114.397094522074`, `2150.621843544636`, `5274.948415486945`) and fails
below `50` K because `|lambda_-| <= sqrt(matrix_dim) * eps * max|W|`
starting at `20` K (and at `5` K overflows to `-inf`, returning a typed
error and requiring `24.00` GiB peak against `15.5` GiB available RAM):

| T (K) | N | modes | dimension | `ln kappa` | R4 | `|dR4|` | wall (s) | orbit forces | Hill products | status |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| 50 | 2048 | 256 | 1026 | `5274.948414559377` | | | `1.035` | 35047 | 2050 | resolved |
| 50 | 4096 | 512 | 2050 | `5274.948415460611` | `5274.948415520693` | | `7.873` | 35047 | 4098 | resolved |
| 50 | 8192 | 1024 | 4098 | `5274.948415488582` | `5274.948415490448` | `3.02e-8` | `60.670` | 35047 | 8194 | resolved |
| 50 | 16384 | 2048 | 8194 | `5274.948415487048` | `5274.948415486945` | `3.50e-9` | `41.263` | 35047 | 16386 | resolved |
| 20 | 4096 | 512 | 2050 | `14645.452908452256` | | | `8.208` | 74784 | 4098 | lost negative |
| 20 | 8192 | 1024 | 4098 | `14644.122772997041` | `14644.034097300027` | | `60.949` | 74784 | 8194 | lost negative |
| 20 | 16384 | 2048 | 8194 | `14644.690485751711` | `14644.728333268690` | `6.94e-1` | `41.997` | 74784 | 16386 | failed conditioning |
| 20 | 32768 | 4096 | 16386 | `14644.835348470146` | `14644.845005984707` | `1.17e-1` | `340.289` | 74784 | 32770 | failed conditioning |
| 10 | 4096 | 512 | 2050 | `30237.041746674570` | | | `9.616` | 149856 | 4098 | lost negative |
| 10 | 8192 | 1024 | 4098 | `30242.781145584147` | `30243.163772178120` | | `62.958` | 149856 | 8194 | lost negative |
| 10 | 16384 | 2048 | 8194 | `30242.834557143660` | `30242.838117914293` | `3.26e-1` | `44.315` | 149856 | 16386 | failed conditioning |
| 5 | 4096 | 512 | 2050 | error: non-finite | | | | | | failed conditioning/memory |
| 5 | 8192 | 1024 | 4098 | error: non-finite | | | | | | failed conditioning/memory |
| 5 | 16384 | 2048 | 8194 | error: non-finite | | | | | | failed conditioning/memory |

## Commands

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 taskset -c 0 \
rustup run 1.88.0 cargo build --release \
  --manifest-path crates/spectral-instanton/Cargo.toml \
  --bin si-hill-oracle

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 taskset -c 0 \
python3 code/si/export_proton_hill_oracle.py

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 taskset -c 0 \
python3 code/si/proton_gy_referee.py

PYTHONPATH=code/si python3 -m unittest -v test_proton_gy_referee
```

## CSV checksums

```text
6a724669eac2888d626dd121d387eb885d9e1513c8e844c48864d6641f51a8c6  proton-gy-referee-ladder.csv
d8daedab6e5f0be053b6312bf3f602bc4308bcb9ceea8734a3567b6b2ef6dbb0  proton-gy-referee-summary.csv
2824291f7f2e4f80c35828d0cee347e6ce68b5d0731ac59b357a3d383e5f5111  proton-hill-oracle-ladder.csv
d266d8eb023806a2daf5f5b906a773e49cd1a3a44585fc11b2491f5432609289  proton-hill-oracle-summary.csv
8a4d8b9b434a81be91ca76d57e8e8480d798aea0e6851e95e77eff590238a6dc  proton-method-comparison.csv
467a5116580f139a264e3db3b4a18114ceac4a17268d2d92304eb5f7f2463695  proton-rp-oracle-ladder.csv
```
