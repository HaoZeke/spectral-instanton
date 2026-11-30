# pimc-cv-2: kink centre integrated, negative mode refused (measured-closed)

**Lane:** `pimc-cv-2-closed-r2` (docs-only restack on `origin/develop`).

**Deposit base:** `e22811f1b0324892d5b188007db4dba1e3f03bf5` (`origin/develop`, fetched 2026-11-19; merge-base with `7fc0668c` is an ancestor).

**Source kit (not applied to develop):** `pimc-cv-2-closed.mbox` (sha256 `f0f8911a6e55f3addf9e60804b8d038271faef258201dcb5f11846b15cfd59a5`) and `pimc-cv-2-closed-findings.md` (neither file is deposited in this repository), built on pimc-cv-1 HEAD `d22357070bc1b92100b4109dde778e669dd89feb` (tree `2ca1b0fc3802c05ba8018af0f4d7dd779143609f`). That mbox does not apply here: the parent blob for `crates/spectral-instanton/src/bin/si_pimc.rs` is absent from `develop` history because the implementation lived on the pimc-cv-1 branch. Implementation HEAD was `ef8fdb9ad950d435e65ce39391fd924c19d1021b` (see handoff `pimc-cv-2/pimc-cv-2.meta`).

**This commit** records the measured outcome and deposits probe scripts and raw outputs only. No `si_pimc`, `pimc.rs`, or other library code is included. Tables and prose below are transcribed from the source findings and files under `docs/measurements/pimc-cv-2/`; numbers are not re-derived or rounded on this base.

**Reproducible on develop from this deposit**

- `python3 scripts/pimc_negmode_probe.py 3 64 300` (and other `b`, `N`, `samples`); stored transcripts: `negmode_probe_b*.txt`.

**Not reproducible on develop without the withdrawn pimc-cv-2 implementation**

- `si-pimc kink|eckart|cbe` (binary and CLI do not exist on `develop`).
- `certify/pimc_referees.py kink` (not present on `develop`; kink referee values are in `ref_kink.txt` from the lane's mpmath run).
- Seven `pimc` unit tests, release suite counts, and clippy/rustfmt checks in §6 (run on implementation HEAD `ef8fdb9a`, logs in `suite-*.log`).
- Faddeev-Popov slice attempt (replaced before first commit; outputs not kept).
- `exp/thimble.py`, `exp/one_d.py`, `exp/dense_chain_referee_check.py` (handoff `pimc-cv-2/exp/` only; not deposited).

The lane rules of `PREAMBLE-wave.txt` apply to the original implementation series unchanged: format-patch only, typed errors, no floors, caps, fallbacks or tuned tolerances, bars summed, counts as counters, both BLAS suites.

## Result in one paragraph

The kink problem is solved. The collective coordinate is traded for the mean of the chain, so the measure is a quadrature over hyperplanes of constant mean with unit Jacobian, and `ln K_cross` of the pinned-end double well agrees with the mpmath referee inside its summed bar at all eight (V0, omega T) points tried; pimc-cv-1 was off by 0.33 to 0.71. The negative mode is not solved. The frozen coordinate is removed: it is a biased estimator whose bias can sit outside any bar (pimc-cv-1: -0.033 against a bar of 0.004 at b = 3). Every ring problem with an unstable direction now returns a typed refusal, `PimcRefusal::NegativeModeUncertified`, and CBE additionally returns `PimcRefusal::RigidGeneratorsUnprojected`. I found no contour, thimble or continuation that certifies, and the evidence for that is below and in `scripts/pimc_negmode_probe.py`. The Eckart target (beat linear RPI+PC and the cumulant at b = 2, 3, 6, stop refusing at b = 4/3 and 1.5) is not met: the lane now refuses at every b, including those where pimc-cv-1 returned a number. CBE at 150 K and 100 K is not delivered; the unchanged base solver's leading values hit the referees (below).

## 1. Kink centre (B): validated

Method. The pinned-end chain `K(+x_e, -x_e; T)` has the kink centre as its collective variable. A linear functional with a constant normal, the mean of the free beads `m`, replaces the time-translation slice of pimc-cv-1:

* `Z = int dm  D(m)`, `D(m)` the density of the chain at mean `m`. The slice is the hyperplane `n . y = sqrt(n_free) m` with `n` the unit uniform vector, so `y = s n + E u` is an orthogonal change of variables, the Jacobian is one and `J = 1` exactly. Slices are parallel, so none can fold over another. I first built the Faddeev-Popov slice `perp d y_ref / d c` (zero-mode measure from the translation norm and `d t-hat / dc`), which is exact in principle; near the ends the slices through nearby centres cross each other, `J` changes sign and individual nodes returned non-positive integrals. That version is not shipped and I did not keep its outputs; the mean slice replaced it before the first commit.
* Each slice is a Gaussian at the constrained minimum. The reference path (a `tanh` kink whose end mismatch relaxes at `omega`) is moved to mean `m` and `refine_steps` Newton steps move the expansion point inside the slice; the proposal is the projected Hessian there. Exactness does not depend on how far the steps converge, because `Level.offset` and the Newton constant enter the weight.
* `D(m)` at each node is the existing multilevel estimate with the replicate seeds shared across nodes. Replicate `r` of the total is `sum_j w_j exp(Lambda_j + ln R_j^(r))`, so the Student bar comes from replicates of `ln Z`. The bead bar and the Richardson-residual bar are weighted by each node's share of `Z`; the quadrature bar is the difference of the leading-order integral between the nodes used and a rule with two more nodes per panel and `1/omega` more range at each end (Gaussian levels only, no sampling). The summed bar is `stat + bead + lambda + quad`.
* Quadrature: three Gauss-Legendre panels in `m` (the bulk, and two edge panels from `3/omega` inside each end to `3/omega` outside), five nodes each in the grid. The quadrature part of the summed bar (rule against a rule with two more nodes per panel and `1/omega` more range at each end) is between 3e-6 and 1.8e-4 over the grid (table below), far under the other parts.
* Unit test `kink_mean_slices_reproduce_the_referee` (implementation only): V0 = 1, omega T = 10, levels 32/64/128, log2 samples 8/6/5, 6 replicates, 4 nodes per panel, no wide modes; it asserts the referee `ln K_cross` lies in the summed bar and that the bar is under 0.05.

Command used on the implementation branch (per point): `si-pimc kink --v0 V --omega-t W --levels 64,128,256,512 --log2 10,7,5,4 --vac-log2 14,11,9,8 --reps 8 --refine 4 --edge-nodes 5 --mid-nodes 5 --outer-width 3 --inflate-modes 4 --inflate 1.5`, default seed 20261119, 8 replicates. Referees from `certify/pimc_referees.py kink` (mpmath, 70 oscillator functions), `ref_kink.txt`.

| V0 | omega T | ln K_cross | referee | error | bar | inside | ln K_stay | referee | error | bar | inside |
|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|:---:|
| 0.75 | 10 | -9.89189 | -9.88963 | -2.25e-03 | 3.39e-03 | yes | -5.66223 | -5.66150 | -7.23e-04 | 1.17e-03 | yes |
| 0.75 | 14 | -11.26623 | -11.26254 | -3.69e-03 | 4.43e-03 | yes | -7.56560 | -7.56384 | -1.76e-03 | 2.82e-03 | yes |
| 1.0 | 10 | -12.15362 | -12.15253 | -1.09e-03 | 3.26e-03 | yes | -5.71235 | -5.71194 | -4.07e-04 | 9.65e-04 | yes |
| 1.0 | 14 | -13.53801 | -13.53577 | -2.24e-03 | 3.46e-03 | yes | -7.64465 | -7.64389 | -7.61e-04 | 2.06e-03 | yes |
| 1.5 | 10 | -16.73490 | -16.73437 | -5.35e-04 | 3.12e-03 | yes | -5.76044 | -5.76015 | -2.91e-04 | 7.78e-04 | yes |
| 1.5 | 14 | -18.12045 | -18.11893 | -1.51e-03 | 3.01e-03 | yes | -7.71887 | -7.71836 | -5.06e-04 | 1.50e-03 | yes |
| 2.0 | 10 | -21.35593 | -21.35545 | -4.83e-04 | 3.08e-03 | yes | -5.78425 | -5.78400 | -2.44e-04 | 6.76e-04 | yes |
| 2.0 | 14 | -22.73566 | -22.73428 | -1.39e-03 | 3.02e-03 | yes | -7.75443 | -7.75398 | -4.43e-04 | 1.25e-03 | yes |

Kink bar parts (stat / bead / Richardson lambda / quadrature), same order: 1.8e-3 / 4.1e-5 / 1.54e-3 / 9e-6; 2.6e-3 / 1.5e-4 / 1.65e-3 / 6e-5; 1.65e-3 / 3.0e-5 / 1.58e-3 / 3e-6; 1.6e-3 / 1.1e-4 / 1.68e-3 / 8e-5; 1.5e-3 / 1.9e-5 / 1.59e-3 / 3e-6; 1.1e-3 / 7.6e-5 / 1.69e-3 / 1.2e-4; 1.4e-3 / 1.4e-5 / 1.60e-3 / 2e-5; 1.05e-3 / 5.7e-5 / 1.74e-3 / 1.7e-4. The Richardson residual of the Gaussian chain (1.5e-3 to 1.7e-3) is about half of the summed bar at every point, so the bar does not shrink with more samples.

Against the Gaussian-instanton value of the same quadrature (no sampling) and against pimc-cv-1:

| V0 | omega T | leading error (new) | corrected error (new) | pimc-cv-1 leading error | pimc-cv-1 corrected error |
|---:|---:|---:|---:|---:|---:|
| 0.75 | 10 | -0.0630 | -2.25e-03 | +0.5284 | +0.5400 |
| 0.75 | 14 | -0.1616 | -3.69e-03 | +0.2694 | +0.3834 |
| 1 | 10 | -0.0487 | -1.09e-03 | +0.5787 | +0.5899 |
| 1 | 14 | -0.1217 | -2.24e-03 | +0.3295 | +0.4168 |
| 1.5 | 10 | -0.0339 | -5.35e-04 | +0.6505 | +0.6594 |
| 1.5 | 14 | -0.0822 | -1.51e-03 | +0.4014 | +0.4604 |
| 2 | 10 | -0.0263 | -4.83e-04 | +0.7026 | +0.7098 |
| 2 | 14 | -0.0625 | -1.39e-03 | +0.4465 | +0.4910 |

Caveat. All sixteen errors are negative (mean -1.7e-3 for K_cross, -6e-4 for K_stay; each inside its bar). That is a one-sided residual and I do not have an explanation for it below the bar; I did not test whether it shrinks with more beads or more samples beyond the ablations of section 2. A fully quantified claim is therefore: the referee is inside the summed bar at 16 of 16 values, with every bar 1.2 to 6.5 times its error.

Heavy tails and the wide proposal. During development the plain Gaussian proposal gave a `ln K_stay` that sat about 5e-3 below the referee at V0 = 0.75, omega T = 10 (bar several times smaller), and more samples did not move it: the integrand has rare large weights, so the sample mean is biased low and the Student bar is optimistic. A dense transfer matrix of the discretised chain (`exp/dense_chain_referee_check.py`, handoff only) confirmed that the discretised value is the referee, so the fault was in the sampling. Drawing the four softest modes 1.5 times wider and reweighting each by the exact density ratio `rho exp(-z^2 (rho^2 - 1)/2)` removes the bias in these runs; the likelihood-ratio variance grows as `(rho^2 / sqrt(2 rho^2 - 1))^m` in the number `m` of widened modes, so widening more is worse and the setting is a design parameter (`--inflate-modes`, `--inflate`; default off). The estimator is exact for every value (unit test `inflated_proposal_leaves_the_open_chain_exact`, implementation only). The development logs of the proposal-width scan were not kept, so only the on/off comparison of `scan_1`/`scan_2` is shipped: vacuum statistical bar 9.4e-4 with, 2.7e-3 without; kink 1.65e-3 with, 2.49e-3 without.

## 2. Cost counters (D)

Counters are geometries asked of the surface, not time. Kink and vacuum at the settings above:

| quantity | pimc-cv-1 (single cost line) | pimc-cv-2 kink (15 slices) | pimc-cv-2 vacuum |
|---|---:|---:|---:|
| forces | 956 | 152,130 | 4,780 |
| HVPs | 956 | 152,130 | 4,780 |
| energy-only (`mc`) | 16,616,448 | 13,597,440 | 14,503,936 |
| result | K_cross wrong by 0.38 to 0.71 | inside bar | inside bar |

The forces and HVPs of the kink are 15 slice builds of four levels with five passes each (956 x 5 x 15 = 71,700) plus the quadrature check (21 nodes x two finest levels x 5 passes = 80,430). They are 1 percent of the total. The `mc` count is `nodes x replicates x sum_l samples_l x (N_l + N_{l-1})`; it is dominated by level zero, the 64-bead level (1024 samples).

Ablation at V0 = 1, omega T = 10 (`scan_*.txt`), same seed, 8 replicates. The reference is the grid configuration. Errors are `ln K_cross` against -12.15253021158998.

| configuration | `mc` (kink) | forces = HVPs (kink) | ln K_cross | error | summed bar | stat part | inside |
|---|---:|---:|---:|---:|---:|---:|:---:|
| reference (QMC, MLMC, 4 wide modes, 4 Newton steps) | 13,597,440 | 152,130 | -12.15362 | -1.09e-03 | 3.26e-03 | 1.65e-03 | yes |
| no wide modes | 13,597,440 | 152,130 | -12.15654 | -4.01e-03 | 4.12e-03 | 2.49e-03 | yes (marginal) |
| pseudo-random instead of Sobol | 13,597,440 | 152,130 | -12.13827 | +1.43e-02 | 3.22e-02 | 3.06e-02 | yes |
| one quarter of the samples (log2 8,5,3,2) | 3,399,360 | 152,130 | -12.15536 | -2.83e-03 | 7.33e-03 | 5.71e-03 | yes |
| no Newton steps in the slice | 13,597,440 | 30,426 | -12.15374 | -1.21e-03 | 3.15e-03 | 1.61e-03 | yes |
| two Newton steps | 13,597,440 | 91,278 | -12.15362 | -1.09e-03 | 3.26e-03 | 1.65e-03 | yes |

Readings. Randomised Sobol cuts the statistical bar by 18 at equal cost. Four wide modes cut it by 1.5 and remove the heavy-tail bias. One quarter of the samples costs 4.0 times fewer energy calls for 2.2 times the summed bar (the floor is the Richardson residual). Newton steps inside the slice are not needed for correctness at this point: the mean slice is a valid decomposition with the unrefined reference path, and two steps give the same answer as four; the steps change the leading value (-12.1930 without, -12.2012 with) and the setup counters, not the corrected result. They would matter for a softer problem.

Not done from the task text. Reusing the orbit Hessians across bead levels would save only setup, which is 1 percent of the counts here, and the bead levels do not share beads. The harmonic-action control variate is unchanged from pimc-cv-1 (0 to 6 percent there); the grid runs use none. I did not build a bead hierarchy beyond the existing bead MLMC, and I did not reduce the Eckart or proton energy counts: those rate problems are refused (below), so they spend no energy calls beyond the cold solve.

## 3. Negative mode (A): refused, not solved

On the implementation branch, `NegativeMode::{Frozen, Contour}` and the complex-surface trait that Contour needed are removed. `estimate` returns `SiError::Pimc(PimcRefusal::NegativeModeUncertified { modes })` for any path with `negative_modes > 0` (display `pimc_refusal:negative_mode_uncertified:modes=1`), before any energy call. Unit test: `unstable_and_rigid_paths_are_refused`.

Why frozen cannot stay. Freezing the unstable coordinate drops the anharmonic correction along it. At Eckart b = 3 (pimc-cv-1, `ln R` 0.1690 against the 0.2018 the leading error implies) the result was 0.033 from the exact value with a bar of 0.004. The bias is outside the bar by construction.

What I tried, and why none certifies.

1. The straight imaginary line (Langer): `z = x* + E u + i s v`. `V` has `sech^2` poles at `Im z = +- pi a / 2`. The negative mode is soft (about 1.5 percent of omega_b^2 at b = 3), `sigma = 1/sqrt(|lambda|) = 6.7` against a first pole at `s = 6.59`, 0.98 sigma. The Gaussian factor is still `exp(-0.48)` there. `scripts/pimc_negmode_probe.py` (Eckart ring, N = 64, 300 positive-mode draws, deterministic) truncates the line at `cut x sigma` and divides by the Gaussian mass `erf(cut/sqrt 2)`. The ratio is the anharmonic factor `R` of the negative direction only if the integral over the whole line existed. It decreases monotonically with the cut and does not plateau; the standard error grows from 4 percent to 40 percent of the mean between 0.7 and 0.8 sigma at b = 3 (max |I| 2.9 to 17.9):

   Ratio of the truncated real mean to the Gaussian mass (`negmode_probe_b*.txt`; cut in units of sigma):

   | b | sigma | first pole | cut: ratio |
|---:|---:|---:|---|
   | 3 | 6.72 | 0.98 sigma | 0.2: 1.17, 0.3: 1.16, 0.4: 1.15, 0.5: 1.13, 0.6: 1.09, 0.7: 1.00, 0.8: 0.60 (se 0.24) |
   | 2 | 4.16 | 1.92 sigma | 0.2: 1.18, 0.4: 1.17, 0.6: 1.16, 0.8: 1.14, 1.0: 1.12, 1.2: 1.10, 1.4: 1.07, 1.6: 0.74 (se 1.2), 1.8: 6e11 (overflow) |
   | 6 | 8.77 | 0.53 sigma | 0.2: 1.23, 0.3: 1.16, 0.4: 0.49 (se 0.37), 0.5: -8e13 (overflow), beyond: nan |

   Raw outputs `negmode_probe_b{2,3,6}.txt`, `negmode_probe_b2_wide.txt`. At b = 6 the pole is at half a sigma and the integrand overflows at 0.5 sigma; at b = 2 the pole is at 1.9 sigma but the standard error is already larger than the mean at 1.6 sigma.
2. A generalised thimble (Alexandru et al.): upward flow of the mode coordinates `dc/dt = conj(M grad S)` with `M = 1/|lambda|`, the tangent map `dJ/dt = conj(M H J)` and the weight `det J exp(-dS) (1 + jvec . u)`, started at `exp(-T)` times the Gaussian scale (`exp/thimble.py`, RK4, b = 3, N = 64). The one saved run (`exp/thimble_b3_N64_T2.txt`, T = 2) returns NaN from the log-determinant; earlier exploratory runs with other T gave non-finite or exploding weights too, but I did not keep those logs. I did not establish whether the failure is the poles or my flow. I report it as not producing a certified number.
3. One-dimensional steepest-descent line along the negative eigenvector (`exp/one_d.py`, output `exp/one_d_b3_N64.txt`): the saved table of (t, imaginary action derivative, real value) passes through a pole between `t = 6` and `7` (value -159 at t = 6, +581 at 7, matching the first pole at 6.59 of the probe), so the line integral is not defined past it.
4. The real-line (Im F) route is not available for the Eckart ring: the barrier has no wells, so the real integral over ring space is dominated by the free centroid and diverges. The mean-slice integral of Section 1 is a convergent real integral and it is exactly what a real-line route needs for a double well; the rate problems here do not have that form.

So no unbiased treatment certifies in this lane, and the lane refuses. The ring estimator is retained for paths without an unstable direction (the reactant rings of the proton and CBE problems, any minimum) because that is where it is correct. A certified treatment is open; the probes above bound what a contour through the ring saddle can do.

## 4. Eckart and proton: refusal table

`si-pimc eckart --b B` (gamma = 12). The leading value is the base cold solver, unchanged. Errors are against the exact transmission integral.

| b | exact ln kappa | leading (cold solver) | leading error | pimc-cv-2 | linear RPI+PC error | cumulant error (beyond-rpi-9) |
|---:|---:|---:|---:|---|---:|---:|
| 4/3 | 3.4158164370 | 3.3641265356 | -0.0517 | refused (`negative_mode_uncertified`) | +0.1353 | +0.1539 |
| 1.5 | 4.4533460445 | 4.3052329037 | -0.1481 | refused | | |
| 2 | 8.3647542561 | 8.1613918578 | -0.2034 | refused | -0.0164 | +0.0023 |
| 3 | 18.1604608489 | 17.9586592866 | -0.2018 | refused | -0.0148 | +0.0038 |
| 6 | 51.7720229545 | 51.6120857118 | -0.1599 | refused | +0.0271 | +0.0457 |

The target of the task is not met: no beyond-instanton number is returned at any b, so nothing beats linear RPI+PC or the cumulant. The pimc-cv-1 frozen numbers at b = 2, 3, 6 are withdrawn, not superseded. Proton (`proton_refusals.txt`): leading 1114.3970944337, 2150.6218435737, 5274.9484167923 at 150, 100, 50 K, refused for the same reason.

## 5. CBE (C): not delivered

`si-pimc cbe --temp T` runs the base cold solver on the CBE surface through `build/libcbe.so` and then asks for the ring estimate, which is refused with `pimc_refusal:rigid_generators_unprojected:generators=6` (`PathProblem.rigid_generators`). The leading values reproduce the referees:

| T (K, nominal) | cold ln kappa | referee | difference | cold bar | cold forces / HVPs |
|---:|---:|---:|---:|---:|---:|
| 150 | 11.4502261868760 | 11.45022621209 | -2.5e-08 | 5.3e-05 | 2065 / 21458 |
| 100 | 28.5439037677403 | 28.543903951198 | -1.8e-07 | 5.8e-05 | 3947 / 51467 |

Projecting the six rigid generators of the transition-state ring (translations and rotations, with their Jacobian) and treating the reactant's free translation and rotation analytically is not implemented. It would also need a negative-mode treatment, so the CBE ring is refused twice. The base cold solver is unchanged.

## 6. Tests, lint, regression (implementation branch only)

Recorded on implementation HEAD `ef8fdb9a` (not replayable on this develop deposit):

* Seven `pimc` unit tests (three from pimc-cv-1): Sobol nets and scrambling, normal quantile, open chain against a dense transfer matrix, the same with 4 modes widened by 1.5 (`inflated_proposal_leaves_the_open_chain_exact`), Gauss-Legendre exactness, the kink mean-slice integral against the mpmath referee inside its bar, and the negative-mode and rigid refusals.
* Suite, rustc 1.88, `cargo test --release --no-fail-fast -- --test-threads=1`, `OPENBLAS_NUM_THREADS=1`: netlib 114 passed, 1 failed; OpenBLAS 114 passed, 1 failed; the failure is `quantum_rate::tests::crossover_roundoff_refuses_the_instanton` in both (the known base failure). `ldd-openblas.txt` shows `libopenblas.so.0` behind `liblapack.so.3`; `ldd-netlib.txt` shows reference `libblas.so.3` and `liblapack.so.3`. Logs: `suite-netlib.log`, `suite-openblas.log`.
* `cargo clippy --release --all-targets -- -A clippy::erasing_op`: no warning in `pimc.rs`, `si_pimc.rs`, `error.rs`. `rustfmt --check` is clean on `pimc.rs` and `si_pimc.rs`; no other file was reformatted.
* Banned constructs: none added (`unwrap_or`, clamps, `#[allow]`, `#[ignore]`, timing, `.max` floors). The added lines contain one Rust `.max` (`acc.max(v.abs())`) and two numpy `max` calls in `pimc_negmode_probe.py` (a pole-distance reduction and a printout); the Rust one appears because the pimc-cv-1 spectral-radius reduction in `build_level` was re-indented into the Newton loop; it is the scale of the roundoff-bound refusal, not a floor, and is unchanged. The `doublewell.rs` accessor added in pimc-cv-1 for the complex surface is not needed any more and was reverted (the file equals the base again).

## 7. Open points

* Negative mode: no certified treatment; refusal. A constrained-profile or thimble treatment that survives the poles is the missing piece, and every Eckart, proton and CBE rate depends on it.
* CBE: rigid-generator projection and the analytic reactant factors are not written.
* Kink: the one-sided residual of about -1e-3 below the bars (Section 1).
* `D(m)` assumes the mean functional is a global coordinate on the valley; it is for the double-well kink (the mean decreases monotonically with the kink centre, and ends are covered to 3/omega outside). Other problems need their own monotone linear functional.

Raw outputs in this deposit: `docs/measurements/pimc-cv-2/kink_grid.txt`, `ref_kink.txt`, `scan_*.txt`, `eckart_refusals.txt`, `proton_refusals.txt`, `cbe_refusals.txt`, `negmode_probe_*.txt`, `suite-*.log`, `ldd-*.txt`.

Reproduce on develop: `python3 scripts/pimc_negmode_probe.py 3 64 300`. Implementation-only reproduce commands: `si-pimc kink ...` as in §1; `python3 certify/pimc_referees.py kink 0.75 1 1.5 2`; `si-pimc eckart --b 3`; `si-pimc cbe --temp 150`.