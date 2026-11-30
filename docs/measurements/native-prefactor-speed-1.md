# Native prefactor speed lane (measured closed)

**Verdict: closed — no shippable saving.** Independent review (2026-11-19,
confidence 0.95) measured two numerical blockers and **zero** force/HVP
reduction on every real system. The attempted patch series was not merged and is not
deposited in this repository; neither is the full review text.

## Intent (what was tried)

Generic Rust speedups on `detprime::path_primed` / `TemperatureClimb::prefactor`
for any `Pes`, without system-specific switches:

1. Nodal orthonormal span to reuse HVPs across Lanczos directions at one bead.
2. Geometry-bit cache to skip duplicate bead `ln det` values.
3. Lanczos warm-start from the previous bead residual.
4. `PathPrimedSession` carried on `TemperatureClimb` across continuation.

Patch stack: four commits on base `7b740bd3`, tree `6f2d7050` (mbox in handoff
`native-prefactor-speed-1/`).

## Measured outcome (reviewer-measured)

Toolchain (reviewer): rustc 1.88.0, gfortran 13, Netlib / OpenBLAS serial,
`OPENBLAS_NUM_THREADS=1`, `--test-threads=1`, `taskset` one core.

### Certified rates unchanged on the cold path

Cold `ln κ` never calls the patched prefactor. Base and head are bit-identical
within bar on proton, H+CH4 CbePes, and collinear CBE refusals (see review §b).

### Zero saving on real H+CH4 (same-host)

Command (reviewer):

```bash
OPENBLAS_NUM_THREADS=1 taskset -c 0 \
  LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/blas:/usr/lib/x86_64-linux-gnu/lapack \
  cargo run --release --bin si-same-host -- \
    --cbe build/libcbe.so \
    --saddle testdata/cbe_saddle_x.f64 \
    --samples 6
```

(Use `build/libcbe.so`, not `testdata/libcbe.so`, for HVPs.)

| metric | base `7b740bd3` | head (failed series) | head, scale fix only (`alpha = qnorm`) |
| --- | ---: | ---: | ---: |
| forces (150/100/75/50 K) | 67812 | 67812 | 67812 |
| HVPs | 1389527 | 1357537* | **1389527** |

\* Head counted fewer HVPs only because wrong `orbit_log_on` `ln` (finding 1)
changed convergence at 75 K — not a real product saving.

`prefactor_forces` at 100 K: **0** on base and head (consumer discards `ln det`;
`prefactor` runs once; cold path uses `sector_det`).

### Rate corruption on climb path (`orbit_log_on`)

Same-host `log_rate` at 75 K (H+CH4, n=6, Netlib):

| tree | 75 K `ln` |
| --- | --- |
| base | -112.58317370509178 |
| head (failed series) | **+37.819490313968416** |
| head, `alpha = qnorm` only | -112.58317370509181 |

The series accidentally routed `mean_spectrum` through the broken nodal span
(scale bug).

### Suite

| tree | BLAS | passed | failed |
| --- | --- | ---: | ---: |
| base | Netlib / OpenBLAS | 194 | 0 |
| head | Netlib / OpenBLAS | 194 | **3** (all new tests added by the series) |

## Root causes (lessons for a future lane)

### 1. Scale bug in `NodalCurvature::apply` (blocker)

Used `alpha = rnorm * qnorm` after `unit_direction` already normalized `q`, giving
`|r|·H w` instead of `H w`. Hidden on unit-mass toys where `|w| = 1`; breaks
real surfaces with `cart = y / sqrt(m)`.

**Fix required before any span reuse:** `alpha = qnorm` only; test non-unit
masses and non-unit `|w|`. **Keep `bead_apply` on the direct product for
`mean_spectrum`** unless spans are proven identical in ulps.

### 2. Lanczos warm-start (blocker)

With `basis = 2·n_remove < d`, Ritz values depend on the start vector; `ln det`
moved by **whole units**, not roundoff. Warm-start does not reduce product count
(Lanczos always runs fixed `m` steps).

**Lesson:** drop warm-start or allow only when `basis == d`.

### 3. `PathPrimedSession::values` cache keys (blocker)

Keyed on geometry bits only — ignored `Pes` identity, masses, `n_remove`,
`beta`/`alpha`, and refits. `generation()` was never overridden on real surfaces;
`admit_geometry` had no callers. Stale `ln det` gaps up to ~70 were demonstrated.

**Lesson:** any value cache must include pes + masses + `n_remove` + `nq` +
`beta` and clear on `at_beta`, `continue_beta`, `set_product`.

### 4. Why zero HVP saving anyway (review finding 6)

- Lanczos directions within a bead are orthogonal until `rank = d`; basis never
  reaches `d`.
- Across beads, geometries differ; span resets.
- Time-reversal half-grid already deduplicates beads.
- Shipped consumer does not revisit prefactor after `nq` doubling.

Even with bugs fixed, reviewer measurements showed **no measurable force/HVP or
wall-time win** on proton, H+CH4 cold, or collinear CBE (±1% noise).

### 5. `LOGDET_HVP` double-count in `mean_spectrum` (minor)

After routing `bead_apply` through the counter, `mean_spectrum` still added bead
counts → 2× inflation on H+CH4 150 K (7700 → 15400).

## Original FINDINGS table

The lane FINDINGS claimed "modest/largest" savings without numbers; the only
bench (`detprime_bench`) failed on CBE (`n_remove=7` with 1 Lanczos Ritz value).
**No reproducible HVP table was ever valid.**

## Regenerating review probes

The reviewer commands are in the Reproduction section of the full review
text, which is not deposited in this repository.

Do **not** `git am` the failed mbox onto `develop`.

## Status

| item | value |
| --- | --- |
| lane | `native-prefactor-speed-1` |
| outcome | **measured closed — FAIL** |
| shippable saving | none |
| PR | do not merge (#78 superseded by this record) |
| handoff | `native-prefactor-speed-1-closed/` (mbox + META) |