# Kapitza predictor: measured closed

Base: `ac07197701646e98483d20933c544a384371b8cb` (`cold-shooting`).
Author: Rohit Goswami. The optical analogy is the high-repetition-rate pulse
shaping of S. Dinda, S. N. Bandyopadhyay, and D. Goswami, *OSA Continuum*
**2**, 1386 (2019), DOI `10.1364/OSAC.2.001386`. The averaging step is
Kapitza's: a fast oscillation is removed in favour of a slow effective
equation whose extra term is the ponderomotive contribution of that
oscillation.

The earlier bounce-average experiment replaced the Newton operator by the
averaged curvature and stalled before any rate. This measurement keeps that
operator. The exact bordered corrector, the residual, the basis test, the
Morse index, and the sector determinant are untouched. Averaging is used only
to build the corrector's initial point.

## Predictor

A chirped cosine mode is fast when its kinetic Rayleigh quotient
`K_kk / M_kk` exceeds every saddle curvature. `K` and `M` are the kinetic and
potential Gram matrices already used by the saddle preconditioner. Mode 0 is
always slow. On the proton continuation this cut leaves 2 to 5 slow modes.

The fast coefficients stay at the secant guess. They are not unknowns. Their
contribution to the slow residual is the force of the full path, which is the
ponderomotive piece at the predicted `β`. Newton on that slow block is
accepted only while the exact fine residual decreases. The exact corrector
then runs from the resulting point. Predictor iterations are not counted as
exact Newton steps. Their force and Hessian-vector products are counted,
because the surface is called.

Two cheaper variants of the same split were scored on the proton 150 K
branch without being allowed to move it. A coarse-grid model with the fast
contribution frozen, and a kinetic slaving of the fast block, are reported
with the stall table below.

## Why the slow block does not predict the fine residual

On the proton 150 K branch the secant residual that exact Newton actually
spends its work on sits in the slow modes, but the slow Newton does not
remove it. Three exact slow-block steps on the fine grid stall:

| secant residual | slow modes | after step 1 | after step 2 | after step 3 | Hessian products |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2.508 | 2 | 0.712 | 0.475 | 0.440 | 300 |
| 22.95 | 3 | 3.311 | 1.581 | 1.256 | 450 |
| 11.14 | 5 | 1.267 | 1.178 | 1.175 | 1,470 |

The third step does not move the residual. The same points are inside the
rung tolerance after the unchanged corrector. The fast residual left behind
is an `O(1)` piece of the fine equation, not a small ponderomotive
correction.

Freezing that contribution on a coarse grid drives the coarse residual from
11.14 to `4.3e-5` and from 22.95 to `1.3e-2`, and still leaves fine residuals
1.29 and 1.82. Kinetic slaving of the fast block then moves those fine
residuals to 1.19 and 1.94. The slaving uses the kinetic Gram only. It does
not cancel the potential coupling that the stall leaves behind.

## Integrated continuation

Wiring the slow-block predictor into every corrector call pulls the branch
off the instanton. No requested row returns a rate. Counts are the work
already spent at the typed refusal. Hessian products on an index refusal
include the Morse products formed before the refusal (26 on both proton
index rows below). They are not a determinant.

### Netlib, one thread

| row | base outcome | predictor outcome | base Newton | predictor Newton | base HVP | predictor HVP | base forces | predictor forces |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| proton 150 K | rate, 48 cosines | index 4, 6 cosines | 27 | 13 | 9,341 | 945 | 2,122 | 763 |
| proton 100 K | rate | `β` residual vanished | 35 | 269 | 35,900 | 140 | 4,424 | 3,808 |
| proton 50 K | rate | `β` residual vanished | 39 | 269 | 55,466 | 168 | 5,847 | 3,815 |
| proton 20 K | index | index 6, 6 cosines |  | 13 |  | 703 |  | 777 |
| proton 10 K |  | step below resolution, 6 cosines |  | 36 |  | 340 |  | 1,103 |
| proton 5 K |  | step below resolution, 6 cosines |  | 49 |  | 927 |  | 1,741 |
| CBE 150 K | rate, 48 cosines | step below resolution, 12 cosines | 24 | 45 | 21,458 | 26,708 | 2,065 | 3,137 |
| CBE 100 K | rate | step below resolution, 12 cosines | 34 | 32 | 51,467 | 16,216 | 3,947 | 1,860 |
| CBE 50 K | index | step below resolution, 12 cosines |  | 44 |  | 23,432 |  | 2,782 |
| CBE 40 K | index | step below resolution, 12 cosines |  | 50 |  | 41,932 |  | 3,851 |

Proton 150 K took 9 rungs and 3 rejected steps and doubled the basis once.
The base path at the same temperature takes 8 rungs, no rejected step, and
four doublings, and the corrector returns index 1. The smaller predictor
counts on that row bought an index-4 orbit. Proton 100 K and 50 K stop in
the bordered solve because the orbit residual no longer depends on `β`,
after 269 Newton steps. CBE 150 K spends more Newton steps, more products,
and more forces than the certified base row and still has no rate.

### OpenBLAS, one thread

OpenBLAS reproduces every typed refusal. Proton 150/100/50/20/5 K and CBE
100 K match the Netlib counts. The rows that differ, as Newton / products /
forces, are proton 10 K (35 / 340 / 1,077), CBE 150 K (42 / 20,658 / 2,715),
CBE 50 K (42 / 31,957 / 2,980), and CBE 40 K (41 / 20,832 / 2,730). The
negative result is not a Netlib trajectory accident.

A lower product count on a refused row is not a saving. The exact corrector
is what certifies the rate, and this predictor never hands it a point on the
certified branch.

## Decision

Closed as docs-only. The frequency split that makes the fast modes
ponderomotive leaves a slow block too small to predict the fine residual, and
following that block moves the continuation off the instanton. There is no
certified row on which to keep the predictor, and no opt-in that would
reduce exact Newton work without that failure.

## Suites on this tree

`rustc 1.88.0`, `cargo test --release --no-fail-fast -- --test-threads=1`,
one thread. The solver sources are the base commit. This file is the only
addition.

Netlib `ldd` resolved `libblas.so.3.12.0` and `liblapack.so.3.12.0`.
OpenBLAS `ldd` resolved `libopenblas.so.0` through the pthread alternative.
Both runs: 191 passed, 0 failed, 1 ignored
(`cpmd_ladder_runs_six_serial_samples`).
`quantum_rate::tests::crossover_roundoff_refuses_the_instanton` passed.
Library tests took 1060.34 s on Netlib and 715.93 s on OpenBLAS.
