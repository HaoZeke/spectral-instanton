# Exact-WKB / uniform correction: closed measurement record

Status: **measured and closed; no implementation is proposed for landing**.
The current-revision proton standard rows were measured on develop revision
`4128b39b35a1fb2b3dcd11f8d4bf26b8dc7c264e`; the older experimental rows name
their own revisions in the result record.

## What was tried

The experiment fitted an oriented asymmetric-Eckart comparison barrier to the
second through fourth directional derivatives of a generic `Pes` at a supplied
barrier top.  It integrated exact and Kemble transmissions against the same
thermal measure and added their log-integral difference to the standard
instanton center.

The numerical machinery passed symmetric and asymmetric one-dimensional
Eckart tests.  Those tests do not validate a molecular correction: for an
Eckart input, the fitted local comparison is the barrier that generated the
input.

No exact-WKB library or measurement binary is retained.  The independent
high-precision referee generator and a concise result record are retained.

## H + CH4 on CBE

The correction requires an interval proof that the supplied barrier top is
stationary along the fitted direction.  For the forward CBE saddle, the
measured first-directional-derivative enclosure (Netlib) was

`[1.7774370495570953e-13, 1.7822835354281256e-13]`

(or `[1.777e-13, 1.782e-13]` to four significant figures).  OpenBLAS gave
`[1.7774370495570955e-13, 1.7822835354281262e-13]`; the enclosures differ by
at most two ulp and both exclude zero.  The reverse enclosure for each backend
is its negative.  All ten
forward/reverse rows at 300, 250, 200, 150, and 100 K therefore return a typed
nonstationary refusal.  There is no corrected CBE rate or correction-only bar.
This is a proof failure, not a claim that the residual is physically large.

The sole independent real-system referee retained here is the H + CH4 300 K
value `2.27340607912810677`.  The values `11.45022621209` at 150 K and
`28.543903951198` at 100 K are repository code outputs, not independent
referees.  The refusal branch did not run a CBE containment check.

An earlier, pre-stationarity OpenBLAS experiment is retained in
`exact-wkb-uniform/scoreboards.log`.  Combining its forward corrections with
the standard/MCTDH ratios from `data/cbe-rate.json` gave:

| T (K) | standard / MCTDH from `cbe-rate.json` | corrected / MCTDH |
|---:|---:|---:|
| 300 | `2.195177665679156` | `3.1191547950734759` |
| 250 | `1.362728267089088` | `1.9815553752848347` |

The orientation dependence reported here is in the fitted barrier height only.
The forward and reverse corrections differed by `5.73e-6` at 300 K and
`6.51e-6` at 250 K, inside both corresponding correction bars.  The forward
fitted height was
`1.8703630842450331e-3` hartree (`1.1736705551836184` kcal/mol), while the
reverse fitted height was `6.6900334072338488e-3` hartree (about
`4.198` kcal/mol).  Both are below the `15.01428043861085` kcal/mol CBE
barrier recorded in `data/cbe-rate.json`.  What was measured is that the two
local fits differed and the forward correction moved both available MCTDH
comparisons farther away; no causal explanation was established.

## Coupled proton model

The standard calculation was rerun at revision `4128b39b` with serial Netlib
and OpenBLAS:

| T (K) | Netlib standard / bar | OpenBLAS standard / bar | independent Gelfand--Yaglom referee |
|---:|:---|:---|---:|
| 150 | `1114.3970944337459` / `5.2386508810283887e-5` | `1114.3970944337455` / `5.2386508824051364e-5` | `1114.397094521986` |
| 100 | `2150.6218435742658` / `5.4417447266916379e-5` | `2150.6218435742667` / `5.4417447795699126e-5` | `2150.6218435445658` |
| 50 | `5274.9484167922601` / `7.0130699366691113e-5` | `5274.9484167980454` / `7.0134919798807584e-5` | `5274.948415490536` |

The 100 K center moved by approximately `6.1e-10` after the #108 cold-rung
fix relative to the older lane-6 tree.  Every current center/referee gap is
smaller than its printed standard-bar estimate.

In the unmerged correction experiment, 150, 100, and 50 K refused because the
next thermal refinement requested 8,388,608 panels, above the
4,194,304-panel budget.  At 20 K the standard path refused with Morse index
zero instead of one, so the correction was not run.  No corrected proton rate
was produced.

Malonaldehyde was not attempted, so this negative record makes no claim about
that system.

## What a working version would need

A future proposal would need:

1. A generic saddle-refinement route that produces a first-derivative interval
   containing zero for real `Pes` implementations.
2. A comparison model whose barrier and reaction-path geometry represent the
   molecular PES rather than only a local four-jet.
3. A correction-owned enclosure containing truncation, quadrature, and
   rounding error without borrowing `ColdRate.bar`.
4. Thermal convergence within a finite panel budget below crossover.
5. Improvement against independent QM references on at least one real or
   semi-real system.
6. An opt-in interface that leaves the default instanton path bit-identical.

Until those conditions are met, the measured result is negative: the method
adds no demonstrated real-system capability.

## Reproducibility limits

`scripts/exact_wkb_referee.py` independently computes fitted-Eckart exact,
Kemble, and correction log-integrals with 80-digit `mpmath` arithmetic.
`docs/measurements/exact-wkb-uniform/scoreboards.log` contains the condensed
measured rows and suite totals.

The exact-WKB scoreboards cannot be rerun from this repository:
`si_exact_wkb` exists only in the unmerged lane-6 experimental tree based on
`f3a3a604`.  The current-revision proton standard rows can be reproduced from
the public `cold_ln_kappa` API, but no correction code is retained.
