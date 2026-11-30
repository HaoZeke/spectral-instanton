# Beta-recycled cold ladder

Verdict: **per-system opt-in.** `cold_ladder` cuts proton force calls plus
HVPs by 19.6% and loses on CBE (-16.1%). There is no percentage gate: the
proton saving lands behind the explicit `ColdLadderRoute::BetaRecycled`
choice, while `ColdLadderRoute::Independent` and `cold_ln_kappa` retain the
unchanged cold path. CBE callers should remain independent.

## What the code is

`cold_ladder(pes, system, betas)` in `crates/spectral-instanton/src/cold.rs`
solves a list of inverse temperatures in order. The first rung and every rung
after an error is `cold_ln_kappa`. After a certified rate, the next rung is
`cold_ln_kappa_seeded`:

1. The carried orbit (cosine coefficients, chirp map, `ln beta`) is evaluated
   at its own beta and `J t = -dR/d ln beta` is solved for the tangent `t`, to
   the existing fixed-beta forcing `HALVING * target / ||rhs||`.
2. The orbit is moved to the new `ln beta` along `t` (the predictor). `t` is
   also handed to the first Newton solve as a one-vector MINRES augmentation:
   the initial guess is `alpha t`, with `alpha` the minimiser of the
   preconditioned residual norm that MINRES itself minimises.
3. The unchanged fixed-beta corrector (`Machine::correct`, residual gate,
   contraction diagnostic, merit decrease test) runs to the same
   `tol / sqrt(N)` target as the cold terminal rung.
4. The cosines are doubled only when the cold route's own coarse/fine check
   demands it (`max |R_fine - lift(R_coarse)| > target`), and the check is
   repeated on the doubled orbit exactly as `cold_orbit` repeats it.
5. `finish` is the cold route's `finish`: Morse index one, sector determinant,
   bar. Any error returns that error and clears the seed.

No clock is read. All numbers are the operation counters of the returned
`ColdRate` (`forces`, `hvps`, `orbit_hvps`, `det_hvps`). `hvps` is the whole
rung: saddle, orbit, determinant and Morse index. The tangent solve and the
recycled matvec are inside it.

## Regenerating

```
scripts/measure_beta_recycle.sh
```

runs `crates/spectral-instanton/examples/beta_recycle_counts.rs` for the cold
and ladder routes, rebuilds each ablation from `scripts/beta_recycle_ablations/*.patch`
in a scratch copy, and rewrites the generated block below with
`scripts/beta_recycle_table.py`. It needs rustc 1.89, gfortran, python3 and a
linkable BLAS/LAPACK; the BLAS in use is recorded from `ldd`.

Betas are `1 / (KB_DEFAULT * pre_codata_kelvin(T))`. Referees are the GY
values of `hill-oracle.md` (proton) and the shooting and bead values of
`cbe_rates_match_external_referees` (CBE 150 K and 100 K).

<!-- BEGIN GENERATED TABLES -->

BLAS in the generating run (ldd): libblas.so.3 /lib/x86_64-linux-gnu/libblas.so.3; liblapack.so.3 /lib/x86_64-linux-gnu/liblapack.so.3; libopenblas.so.0 /lib/x86_64-linux-gnu/libopenblas.so.0

### Counts per rung

| surface | T (K) | route | force calls | HVPs | forces+HVPs | orbit HVPs | det HVPs | cosines | Newton steps |
|---|---|---|---|---|---|---|---|---|---|
| proton | 150 | cold | 2122 | 8263 | 10385 | 6123 | 2138 | 48 | 27 |
| proton | 150 | ladder | 2122 | 8263 | 10385 | 6123 | 2138 | 48 | 27 |
| proton | 100 | cold | 3007 | 23056 | 26063 | 19644 | 3410 | 96 | 36 |
| proton | 100 | ladder | 1449 | 14175 | 15624 | 10763 | 3410 | 96 | 4 |
| proton | 50 | cold | 5847 | 48305 | 54152 | 36189 | 12114 | 192 | 39 |
| proton | 50 | ladder | 2889 | 43940 | 46829 | 31824 | 12114 | 192 | 4 |
| cbe | 150 | cold | 2065 | 20086 | 22151 | 8704 | 11370 | 48 | 24 |
| cbe | 150 | ladder | 2065 | 20086 | 22151 | 8704 | 11370 | 48 | 24 |
| cbe | 100 | cold | 3947 | 45065 | 49012 | 27005 | 18048 | 96 | 34 |
| cbe | 100 | ladder | 1739 | 58746 | 60485 | 28146 | 30588 | 96 | 6 |

| surface | T (K) | forces+HVPs cold | ladder | reduction | abs ln k ladder - ln k cold | ladder gap to referee | cold gap to referee | summed bar |
|---|---|---|---|---|---|---|---|---|
| proton | 150 | 10385 | 10385 | +0.0% | 0.000e+00 | 8.824e-08 | 8.824e-08 | 1.048e-04 |
| proton | 100 | 26063 | 15624 | +40.1% | 9.381e-10 | 2.876e-08 | 2.970e-08 | 1.088e-04 |
| proton | 50 | 54152 | 46829 | +13.5% | 1.408e-07 | 1.167e-06 | 1.308e-06 | 1.403e-04 |
| cbe | 150 | 22151 | 22151 | +0.0% | 0.000e+00 | 2.521e-08 | 2.521e-08 | 1.059e-04 |
| cbe | 100 | 49012 | 60485 | -23.4% | 6.531e-07 | 4.696e-07 | 1.835e-07 | 1.146e-04 |

### Totals

| scope | cold forces+HVPs | ladder forces+HVPs | reduction |
|---|---|---|---|
| all measured rungs | 161763 | 155474 | +3.9% |
| seeded rungs only (150 K is a cold start in both) | 129227 | 122938 | +4.9% |
| proton, all rungs | 90600 | 72838 | +19.6% |
| cbe, all rungs | 71163 | 82636 | -16.1% |

Total force+HVP reduction over all measured rungs: 3.89% (threshold 10%): **negative kit**.

### Ablation

| variant | proton 100 K | proton 50 K | cbe 100 K | total | vs cold |
|---|---|---|---|---|---|
| cold start | 3007 / 23056 | 5847 / 48305 | 3947 / 45065 | 129227 | |
| both (shipped) | 1449 / 14175 | 2889 / 43940 | 1739 / 58746 | 122938 | +4.9% |
| predictor-only | 1449 / 14078 | 2889 / 43940 | 1739 / 57684 | 121779 | +5.8% |
| recycling-only | 1643 / 15232 | Runtime refusal | Runtime refusal | not a rate on every rung | |
| seed-only | 1546 / 13389 | Runtime refusal | Runtime refusal | not a rate on every rung | |

Cells are force calls / HVPs of the seeded rungs; total is their sum. A refusal is the typed error the rung returned.

### Refusals

| surface | T (K) | cold | ladder |
|---|---|---|---|
| proton | 150 | ok, ln k 1114.39709, bar 5.24e-05, referee gap 8.824054e-8 | ok, ln k 1114.39709, bar 5.24e-05, referee gap 8.824054e-8 |
| proton | 100 | ok, ln k 2150.62184, bar 5.44e-05, referee gap 2.970091e-8 | ok, ln k 2150.62184, bar 5.44e-05, referee gap 2.876277e-8 |
| proton | 50 | ok, ln k 5274.94842, bar 7.01e-05, referee gap 1.307510e-6 | ok, ln k 5274.94842, bar 7.01e-05, referee gap 1.166713e-6 |
| proton | 20 | Index refusal: Morse index 0 (expected 1) | Runtime refusal: the sector extrapolation stopped converging at level 8: gap 2.073e0 after 3.598e-1 |
| proton | 10 | Runtime refusal: the sector extrapolation stopped converging at level 4: gap 1.593e0 after 1.309e0 | Runtime refusal: the sector extrapolation stopped converging at level 4: gap 1.593e0 after 1.309e0 |
| proton | 5 | Index refusal: Morse index 0 (expected 1) | Index refusal: Morse index 0 (expected 1) |
| cbe | 150 | ok, ln k 11.4502262, bar 5.30e-05, referee gap 2.521251e-8 | ok, ln k 11.4502262, bar 5.30e-05, referee gap 2.521251e-8 |
| cbe | 100 | ok, ln k 28.5439038, bar 5.83e-05, referee gap 1.834576e-7 | ok, ln k 28.5439044, bar 5.62e-05, referee gap 4.696451e-7 |
| cbe | 50 | Index refusal: Morse index 3 (expected 1) | Runtime refusal: the seeded fixed-beta corrector rejected its step |
| cbe | 40 | Index refusal: Morse index 3 (expected 1) | Index refusal: Morse index 3 (expected 1) |

<!-- END GENERATED TABLES -->
## Reading the tables

**Proton wins, CBE loses.** At proton 100 K the ladder spends 15624 against
26063 force calls plus HVPs. At 50 K it spends 46829 against 54152: the final
fixed-beta solves, not the continuation path, are most of the cold cost there,
and the ladder pays them too (4 Newton steps against 39, but each solve is
thousands of HVPs).

**CBE 100 K is worse in HVPs although it uses 56% fewer force calls**
(1739 against 3947). The orbit HVPs are 28146 against 27005. The larger excess is
the sector determinant: 30588 against 18048 HVPs. The determinant is of first
order in the orbit error. The cold route's last Newton step overshoots the
target and leaves a much better orbit; the ladder stops at the residual
target, and its sector extrapolation needs levels 6 and 7 where the cold one
stops at level 5 (gap sequence 7.975e-4, 1.667e-5 cold; 2.732e-3, 5.610e-4,
1.033e-4, 1.245e-5 ladder). Tightening the ladder's target to repair this
would be a tuned tolerance and is not done.

**Ablation.** The tangent predictor does all the work. Without it
(recycling-only and seed-only) the 50 K proton and 100 K CBE rungs fail the
fixed-beta merit decrease test and refuse. The one-vector recycle is worth
nothing: predictor-only uses 97 fewer HVPs at proton 100 K, the same count at
50 K, and 1062 fewer at CBE 100 K. Over the seeded rungs predictor-only reduces
the total by 5.8% against 4.9% for the shipped predictor plus recycling; over
all rungs the shipped route is 3.89% and predictor-only is 4.60%. These
percentages describe the measurements, not an acceptance threshold.

## Refusal rule

The ladder never returns Ok where the cold route refuses unless the Ok is
certified: bar at most `1e-4`, Morse index one, and the referee inside the
bar. `beta_ladder_returns_ok_only_where_cold_refuses_if_certified` checks that
at proton 150, 100, 50, 20, 10, 5 K against the six referees. The existing
relaxed proton ladder test is unchanged.

Two refusals differ in kind from the cold route, and both are typed:

- proton 20 K: cold refuses by Morse index 0 (the continued orbit is not the
  instanton). The seeded orbit sits on the index-one branch, passes the index
  gate and then fails the sector certificate (`Runtime`: the determinant
  extrapolation stops converging at level 8). It is not returned as a rate.
- CBE 50 K: cold refuses by Morse index 3. The seeded jump from 100 K reaches a
  fixed-beta Newton step that raises the merit (`Runtime`), so the corrector
  refuses before the index is computed.

After a refusal the next rung is a cold start. `beta_ladder_restarts_cold_after_a_refusal`
(proton 100, 20, 100 K) and
`cbe_ladder_certifies_150_100_and_refuses_50_40_without_seeding` (CBE 150, 100,
50, 40, 100 K) require the rung after the refusal to equal the independent cold
rung in `ln kappa` bits, forces, HVPs, cosines and Newton steps.

At proton 10 K the refusal kind depends on the BLAS: `Runtime` (sector
extrapolation) with OpenBLAS and `Index` (Morse index 0) with netlib. Cold and
ladder agree on each BLAS. Every force and HVP counter in the first three
tables is identical on both.

## CBE cold-reference invocation

The previous measurement script returned `Value("beta ... is not below the
crossover")` from the cold CBE reference while the ladder accepted the same
beta, and the quoted crossover changed from call to call. Cause: the script
opened a second `CbePes` for each cold reference while the ladder's instance
was still alive. `CbePes::open` calls `cbe_init`, which calls `prepot()`, and
`prepot()` is not idempotent on the library's shared Fortran state. The second
instance sits on a different surface (energy at the saddle 0.681 against
0.0239, gradient norm 6.1e-3 against 2.8e-11), so its saddle is not a saddle.
Existing tests avoid it because each `cbe_rate_at` drops its `CbePes` (which
unloads the library) before the next one opens. The example and the new CBE
test use one live `CbePes`. `CbePes::open` itself is unchanged.
