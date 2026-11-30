# Exact-curvature tangent deflation: measured closed

Base and retained implementation: `ac07197701646e98483d20933c544a384371b8cb`.

## Question

The continuation-tangent deflation trial used the branch relation

`J t_q + R_lambda t_lambda = 0`

to avoid applying the current Hessian to `t_q`. The vector was actually a
secant from an earlier continuation rung. At the fixed-period corrector it
was neither a tangent of the current branch point nor evaluated with the
current `J` and `R_lambda`. Direct measurement found

`||Bz_est - Bz_exact|| / ||Bz_exact|| = 0.56 ... 1.41`

and 48 different gate decisions among 146 comparisons. The apparent
proton/CBE separation therefore was not an operator property.

This follow-up replaced the estimate by the exact symmetrically
preconditioned product

`Bz = P^(-1/2) J P^(-1/2) z`, with `z = P^(1/2) t_q`.

The gate otherwise remained scale-free: positive Rayleigh curvature, with
the predicted fractional residual reduction larger than the
tangent--right-hand-side cosine. Exact symmetric Schur deflation restored
the coarse component and solved the original Newton equation to the
unchanged forcing term.

## Counts

The first trial restored the HVP counter after evaluating the gate. It is an
optimistic lower bound: it charges the exact product only when the deflated
solver recomputes it.

| system | base Newton / HVP | optimistic exact gate Newton / HVP | HVP change |
|---|---:|---:|---:|
| proton 150 K | 27 / 9341 | 27 / 9636 | +295 |
| proton 100 K | 35 / 35900 | 35 / 39181 | +3281 |
| proton 50 K | 39 / 55466 | 39 / 59543 | +4077 |
| CBE 150 K | 24 / 21458 | 24 / 21605 | +147 |
| CBE 100 K | 34 / 51467 | 34 / 48950 | -2517 |

The second trial counted every exact gate product. This is the honest cost
of deciding whether to use the direction:

| system | base Newton / HVP | counted exact gate Newton / HVP | HVP change |
|---|---:|---:|---:|
| proton 150 K | 27 / 9341 | 27 / 10222 | +881 |
| proton 100 K | 35 / 35900 | 35 / 40725 | +4825 |
| proton 50 K | 39 / 55466 | 39 / 62441 | +6975 |
| CBE 150 K | 24 / 21458 | 24 / 22191 | +733 |
| CBE 100 K | 34 / 51467 | 34 / 50306 | -1161 |

An exact gate already regresses four rows before charging its decision
product. Charging that product increases every regression. A
certifiably-bounded zero-HVP gate would need a bound tight enough to select
the useful CBE 100 K directions while rejecting the other four rows. The
available secant defect is order one, so it certifies no such decisions.
Conservatively declining all uncertain decisions recovers the base counts
but saves nothing.

## Referees and refusal type

The retained base and the exact-curvature trial pass the unchanged referee
checks:

| system | computed ln kappa | referee ln kappa | absolute error | summed bar |
|---|---:|---:|---:|---:|
| proton 150 K | 1114.3970944337459 | 1114.3970945219859 | 8.8240e-8 | 5.239e-5 |
| proton 100 K | 2150.6218435736514 | 2150.6218435445658 | 2.9086e-8 | 5.442e-5 |
| proton 50 K | 5274.9484167922601 | 5274.9484154905357 | 1.3017e-6 | 7.013e-5 |
| CBE 150 K | 11.450226186879965 | 11.450226212090000 | 2.5210e-8 | 5.296e-5 |
| CBE 100 K | 28.543903767740318 | 28.543903951198000 | 1.8346e-7 | 5.834e-5 |

Temporary typed tests confirmed that CBE 40 K returns `Err(Index(_))` on
the retained base and on the exact-curvature trial. The existing CBE 50 K
test also returns `Err(Index(_))`. No stale estimated product, gate, or new
failure path remains in the retained tree.

Degenerate curvature and zero right-hand sides must make any future optional
gate decline to ordinary MINRES. They are not reasons to abort a Newton
solve. The exact deflated solver and an original-equation residual test are
preserved in the attached trial patch for a future method that can select a
coarse direction without an unbounded secant estimate.

## Disposition

Measured closed. The exact operator removes the claimed universal saving,
and paying for the decision makes the result worse. No heuristic threshold,
system switch, floor, fallback, or altered convergence test is retained.
