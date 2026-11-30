# Closed measurement: monodromy column and arclength prefactor

Status: closed; neither route is used by the rate.

## Revisions

- Green parent control: `51f859ef42e912cd8a12e5c63f2a99c05f26ad37`.
- Collapsed-column candidate: `1ce8272aa319fe5432d57e63c0e34e396217dc51`;
  remote `6612801a1a29e2f1617f58417e9d01b00ed15249` has the same
  `959469dfa307f5295af5631a94b6fdae0ccd6397` tree.
- Matrix-free Hill candidate: `377248ce585bfc2d49663326013a50186aadf171`.
- Trace-class candidate: `2463ddfed0425483cede6ace0981e1534be2716c`.
- Held mean-curvature candidate: `fece7b148c096b36cc1ea1bd5cf3783f8421570d`.

## Closed measurements

All measurements were serial with one BLAS/OpenMP thread.

The Fourier-coupled Hill raw on the collapsed-column tree gave the following
accepted rate values:

| Temperature | ln kappa | Hill raw | Bar | Products | Wall |
|---:|---:|---:|---:|---:|---:|
| 150 K | 11.45022621403 | -88.86035348413 | 1.99e-7 | not recorded | not recorded |
| 100 K | 28.54390391423 | -131.4389706000 | 1.96e-7 | 64,566 | about 383 s |

The matrix-free candidate used 14,561,334 directional products at 100 K,
against `d * nodes = 18,432`: 790 times the intended budget. Its raw value was
`-131.438970485`, giving `ln kappa = 28.543904029`, a `1.15e-7` gap from Hill
raw. This was one sample (`n = 1`); the approximately `3e-7` error bar came
from a fitted three-cutoff tail, not a certified remainder.

The trace-class candidate stopped at `d - 1 = 17` Lanczos vectors. Its
Gauss-Radau remainder was not finite because the second well keeps
`Delta W` large:

| Temperature | Nodes | Products | `d * nodes` | Partial raw | Wall | Trace remainder |
|---:|---:|---:|---:|---:|---:|---:|
| 150 K | 128 | 2,212 | 2,304 | -98.917096706 | 135 s | not finite |
| 100 K | 256 | 4,388 | 4,608 | -148.085392886 | 281 s | not finite |

These are single serial samples. Products split into 36 well products plus
2,176/4,352 matvec products. The other-turning-point ratios
`norm(W(beta/2)-W(0)) / norm(W(0))` were 1.010 and 0.974, and the partial
raw values missed Hill raw by 10.06 and 16.65.

The held arclength/mean-curvature route was measured with six serial samples
(`n = 6`, one process):

| Temperature | ln det | Bar | Products | Nodes | Gap to 4,096-node oracle | Wall |
|---:|---:|---:|---:|---:|---:|---:|
| 150 K | -27.5249052 | 1.422e-10 | 378 | 192 | 3.084e-12 | 0.064 s |
| 50 K | -90.0632780 | 4.933e-10 | 378 | 192 | 2.525e-11 | not recorded |
| 5 K | -98.4565963 | 1.152e-7 | 378 | 192 | 4.013e-9 | not recorded |

## Failed acceptance checks

The collapsed-column candidate regressed both cold gates that were green on
`51f859ef`: the CBE kernel was not separated from roundoff, and the host
reported `a collapsed monodromy column has no growing partner to restore`.
The same collapse later reproduced for the 150 K proton certificate after
6,565 forces and 48 Krylov products, and for shared CBE continuation.

The held arclength route passed its cold comparison by taking a Matsubara
product of path-averaged curvature. It omits the off-diagonal Fourier blocks
whose inclusion fixed the i-PI gap, so that comparison was a method switch,
not agreement with Hill raw. The trace-class route had no finite certified
tail, and the matrix-free route exceeded its product budget by 790 times.

The replacement benchmark measures the analytic-border cyclic-shooting
prefactor against its doubled-grid oracle. Across six serial samples it used
3,584 products and 0.004139 s mean versus 4,096 products and 0.004431 s mean;
the log-determinant gap was `3.044e-8` inside a `1.542e-2` combined bar.
