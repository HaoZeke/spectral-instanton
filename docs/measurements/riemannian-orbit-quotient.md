# Riemannian orbit quotient

This measurement starts from
`d966a2fdc400de757aa540ecd81b1109d52220df`. It tests whether treating the
instanton as a critical point on loops modulo time translation reduces the
Newton or Hessian-vector-product count of the cold solver.

## The phase quotient is already a coordinate slice

The cold solver represents the full orbit by a chirped cosine series,

\[
x_c(\theta)=\sum_k c_k\cos(k\phi(\bar\theta)),\qquad
\bar\theta=\min(\theta,2\pi-\theta).
\]

The map and every coefficient variation are even about the turning points.
The infinitesimal time translation \(\dot x\) is odd. Consequently, for a
nonconstant orbit,

\[
T_c\mathcal C_{\rm cosine}\cap\operatorname{span}\{\dot x\}=\{0\}.
\]

The phase zero mode is therefore absent from every coefficient Newton system
exactly, rather than removed by an approximate projector. It remains in the
physical fluctuation problem and is removed there from the odd Dirichlet
sector. The `rigid_basis` projection in `cold.rs` removes molecular
translations and rotations; it is not the orbit phase treatment.

A nontrivial circle quotient would require adding sine coefficients or
unconstrained periodic samples. Translating a cosine orbit and projecting it
back to cosines is not a group action. The enlarged representation would
reintroduce the vertical phase direction and then project it out to recover
the existing slice. It is also singular at the continuation start: the
constant saddle has \(\dot x=0\), so the circle action is not free.

The deep-cold near-null direction documented by the continuation solver is
instead kink--antikink separation, with stiffness of order
\(\exp(-\omega\beta/2)\). It is an even physical mode and remains in the
cosine chart. A time-translation quotient cannot improve its conditioning.

The pinned `rgmin` exposes `Manifold`, built-in quotient geometries, and
projected truncated CG. Its session setter accepts only `ManifoldKind`, and
its projected Hessian is the Gauss--Newton part when the tangent projector
varies. The pinned `rgsaddle` saddle steppers are generic over `Manifold`.
Neither library needs a new manifold API for the flat cosine slice.

Steihaug--Toint truncated CG solves a descent trust-region subproblem. On the
index-1 action Hessian it follows negative curvature to the trust boundary,
away from the stationary saddle. Applying it unchanged is not an index-1
saddle solver; a minimum-mode reflection or partitioned RFO would first have
to identify and transport the negative eigenspace.

## Recycled horizontal-Newton trial

The measured trial was a code change that was later reverted, so it is not in history. The previous fixed-beta Newton
correction is projected into the current rigid-horizontal space. Its scalar
coefficient minimizes the preconditioned residual over that one-dimensional
subspace, and MINRES solves the remaining residual to the original inexact
Newton forcing term. This is the same exact recycled-subspace construction
used by the bordered continuation solve. It changes neither the stationary
equation nor the stopping criterion.

The trial saved 48 HVPs only at proton 150 K. It increased the HVP count on
the other four measured systems and did not reduce any Newton count. A
per-system switch is not admissible, so the following commit reverts the
trial.

| system | base Newton | trial Newton | base HVP | trial HVP | HVP change |
|---|---:|---:|---:|---:|---:|
| proton 150 K | 27 | 27 | 9341 | 9293 | -48 |
| proton 100 K | 35 | 35 | 35900 | 36672 | +772 |
| proton 50 K | 39 | 39 | 55466 | 58470 | +3004 |
| CBE 150 K | 24 | 24 | 21458 | 21605 | +147 |
| CBE 100 K | 34 | 34 | 51467 | 51662 | +195 |

All five trial runs retained the existing rate and certification assertions.

## Referee ladder on the retained tree

The final tree has the base solver. Errors are computed minus referee. Counts
on refused rows are the work consumed through the typed refusal. The proton
5 K HVP count includes the failed determinant extrapolation.

| system | outcome | Newton | HVP | error |
|---|---|---:|---:|---:|
| proton 150 K | `1114.3970944337459` | 27 | 9341 | `-8.8240e-8` |
| proton 100 K | `2150.6218435736514` | 35 | 35900 | `+2.9086e-8` |
| proton 50 K | `5274.9484167922601` | 39 | 55466 | `+1.3017e-6` |
| proton 20 K | `Err(Index(0))` | 53 | 106712 | n/a |
| proton 10 K | `Err(Index(0))` | 57 | 215637 | n/a |
| proton 5 K | `Err(sector extrapolation)` | 79 | 335425 | n/a |
| CBE 150 K | certified success | 24 | 21458 | no supplied referee |
| CBE 100 K | `28.543903767740318` | 34 | 51467 | `-1.8346e-7` |
| CBE 50 K | `Err(Index(3))` | 92 | 193130 | required refusal |
| CBE 40 K | `Err(Index(3))` | 112 | 304646 | required refusal |

The release suite was run serially with Rust 1.88 and
`OPENBLAS_NUM_THREADS=1`. Netlib and OpenBLAS each passed 150 tests and had
the known `crossover_roundoff_refuses_the_instanton` failure; the CPMD
integration test remained explicitly ignored.
