# Chirped basis CODATA 2018 measurements (`gp-chirp-15A`)

Stack base: `3c2f42b3c2ed33c4d74ac4eca9d74e0a9777f4ba` (`cold-shooting`).
Toolchain: `rustc 1.88.0`, `OPENBLAS_NUM_THREADS=1`, `--test-threads=1`,
system netlib BLAS/LAPACK (`3.12.0`).

The arcsinh-chirped cosine basis (`crates/spectral-instanton/src/chirp.rs`)
is due to Debabrata Goswami. This series covers the chirped basis, `rgpot`
CODATA-2018 constants, and `1e-4` certification bar with true forces and
HVPs only; no GP/gpridge code is modified.

## Constants and pending rgpot units dependency

`spectral_instanton::units` and `generic_pes_rate::KB_HARTREE` read
`BOHR_TO_ANGSTROM`, `ANGSTROM_TO_BOHR`, `HARTREE_TO_EV`, `EV_TO_HARTREE`,
`KB_HARTREE` (`3.1668115634556e-6`), and `KB_EV` (`8.617333262e-5`) at build
time from `CppCore/rgpot/units.hpp` in the currently pinned `rgpot` checkout
(`9a43aefc1e8378dfbf29878f9b7f0c2c15543078`). `spectral::KB_DEFAULT` is
`units::KB_HARTREE`.

`DALTON_IN_ELECTRON_MASSES` and `ATOMIC_UNIT_OF_TIME_S` are not yet exported by
`rgpot` `9a43aefc`. `AMU` (`1822.8885`), `AMU_IN_ELECTRON_MASSES`, `AMU_TO_AU`,
`AMU_AU`, and `AU_TIME_S` remain at their base values pending `rgpot` PRs
`#190` and `#192`.

## Certification budget

`hill::LN_KAPPA_CERTIFICATION_BAR = 1e-4` is reused without adding a second
`1e-4` constant, while `hill::LN_KAPPA_TARGET = 1e-7` remains intact for the
double-well and unchirped CBE Hill/parity routes.

For the chirped route (`cold_ln_kappa`), the `1e-4` certification bar remains
a reporting quantity. `ColdOptions::default()` preserves the production
continuation schedule and counters by using its `5e-5` orbit allowance.
`CertifyOptions { strict: true }` opts into the stricter audit:

- Orbit continuation, Newton residuals, and `sector_det::sector_ratio` then use
  `action_tolerance() = 0.5e-7`.
- The orbit and determinant allowances must each fit their derived `5e-5`
  reporting share.
- `finish` always enforces their sum against `LN_KAPPA_CERTIFICATION_BAR` and
  returns a typed `SiError::Runtime` otherwise.

## Chirped route (`cold_ln_kappa`, CODATA 2018 `k_B`)

| System | T (K) | `ln kappa` | `bar` | Cosines | True gradients | HVPs | Newton steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| CoupledWell (proton) | 450 | `6.1467364685652504` | `8.555e-5` | 12 | 1,083 | 1,637 | 18 |
| CoupledWell (proton) | 150 | `1114.3994486062991` | `5.239e-5` | 48 | 2,122 | 9,341 | 27 |
| CoupledWell (proton) | 100 | `2150.6254288063551` | `5.442e-5` | 96 | 4,424 | 35,900 | 35 |
| CoupledWell (proton) | 50 | `5274.9555925973946` | `7.010e-5` | 192 | 5,847 | 55,466 | 39 |
| CoupledWell (proton) | 20 | `Err(SiError::Index { expected: 1, found: 0 })` | -- | -- | -- | -- | -- |
| CBE | 150 | `11.4502595639958` | `5.296e-5` | 48 | 2,065 | 21,458 | 24 |
| CBE | 100 | `28.5439691285804` | `5.833e-5` | 96 | 3,947 | 51,467 | 34 |
| CBE | 50 | `Err(SiError::Index { expected: 1, found: 3 })` | -- | -- | -- | -- | -- |

The 450 K row is just below the crossover (`beta` about 701.72). It is checked
against the pure-mpmath Gel'fand-Yaglom referee `certify/coupled_well_450k_gy.py`
(CODATA 2018 `k_B` bits `0x3eca90ad11890cbc`, `N=64` and `N=128` at 60 digits),
`6.1467365246757333303`, recorded in `testdata/coupled_well_450k_gy.txt`; the
regression test `coupled_well_at_450k_matches_the_mpmath_referee` reads that
record and not a literal. Measured on develop 7815f687 (with its one-line `determinant` repair in `workflow.rs`) and on the commit that adds
this row, which agree bit for bit on every one of these quantities; serial, Netlib and
OpenBLAS 0.3.26:

| Route | BLAS | `ln kappa` | Distance to referee | `bar` | Cosines | True gradients | HVPs | Newton steps |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| default | Netlib | `6.1467364685652504` | `5.611e-8` | `8.555e-5` | 12 | 1,083 | 1,637 | 18 |
| default | OpenBLAS | `6.1467364685661803` | `5.611e-8` | `8.555e-5` | 12 | 1,083 | 1,637 | 18 |
| `strict: true` | Netlib | `6.1467365255347106` | `8.59e-10` | `8.697e-8` | 24 | 1,626 | 2,597 | 19 |
| `strict: true` | OpenBLAS | `6.1467365255347026` | `8.59e-10` | `8.697e-8` | 24 | 1,626 | 2,597 | 19 |

Both distances sit inside their own bar. Before c3afc593 the 450 K row did not
certify at all: the arclength corrector asked its Krylov solve for a relative
residual `0.5 * target / g`, which exceeds one when `g` is already below the
target (3.5 to 5.3 at 450 K, with `g` near `5e-6` against `5e-5`), the secant
stalled, and the route returned `the continuation step fell below the
resolution of the branch`. `forcing_tolerance` caps that ratio at one half. Restoring the old formula on
top of c3afc593 (checked on develop 9751b9cd, not repeated on 3060c2ce) brings the collapse back and moves none of proton 150, 100 and
50 K or CBE 150 and 100 K, which never reach the capped branch.

## Unchirped cosine route (`coupled_ln_kappa` / `cbe_ln_kappa`, CODATA 2018 `k_B`)

For direct comparison, the unchirped cosine routes run at `LN_KAPPA_TARGET = 1e-7`
(`coupled_ln_kappa` refuses rates with `bar > LN_KAPPA_CERTIFICATION_BAR` like the
certified cold path; `cbe_ln_kappa` does not run the projected Morse index check):

| System | T (K) | `ln kappa` | `bar` | Orbit cosines | True gradients | HVPs |
|---|---:|---:|---:|---:|---:|---:|
| CoupledWell (`coupled_ln_kappa`, unchirped) | 150 | `1114.399448695` | `1.322e-2` | 50 | 13,029 | 15,704 |
| CoupledWell (`coupled_ln_kappa`, unchirped) | 100 | `2150.625429123` | `2.138e-2` | 70 | 22,701 | 25,016 |
| CoupledWell (`coupled_ln_kappa`, unchirped) | 50 | `5274.955591114` | `2.185e-2` | 172 | 34,845 | 38,908 |
| CoupledWell (`coupled_ln_kappa`, unchirped) | 20 | `14648.44663139` | `1.366e-2` | 389 | 74,784 | 96,445 |
| CBE (`cbe_ln_kappa`, unchirped) | 150 | `11.45025958923` | `1.244e-7` | 64 | 20,424 | 20,407 |
| CBE (`cbe_ln_kappa`, unchirped) | 100 | `28.54396927478` | `1.232e-7` | 128 | 46,611 | 39,613 |

At the `1e-4` certification bar, chirping reduces true-gradient evaluations by
~6-10x and is the only route reaching `bar <= 1e-4` on CoupledWell (proton), while
HVP counts increase relative to the unchirped cosine route (1.1-4.2x against the
`1e-4` cosine counts; 1.05-1.44x against the `1e-7` cosine counts above where
both converge).

## Pre-CODATA referee checks (`T * k_B(2014) / k_B(2018)`)

Independent referees (`code/si/proton_gy_referee.py`, `docs/measurements/hill-oracle.md`,
and `cold-reference.csv` at pre-CODATA `k_B = 3.1668152e-6`):

- CoupledWell (proton):
  - 150 K referee `1114.3970945219859` (chirped matches within `bar`)
  - 100 K referee `2150.6218435445658` (chirped matches within `bar`)
  - 50 K referee `5274.9484154905357` (chirped matches within `bar`)
  - 20 K referee `14647.750782643439461` (strict chirped mode returns a typed
    `SiError::Runtime` because the converged fixed-beta residual is not a
    contraction; it does not report an unmeasured Morse index)
  - 10 K referee `30268.254155744762329` (strict chirped mode returns a typed
    `SiError::Runtime` when the fixed-beta contraction cannot be certified)
  - historical, independently unverified 5 K comparison value
    `61508.567754766846` (strict chirped mode returns a typed
    `SiError::Runtime` when sector extrapolation cannot be certified)
- CBE:
  - 150 K referee `11.45022621209` (chirped matches within `bar`)
  - 100 K referee `28.543903951198` (chirped matches within `bar`)
