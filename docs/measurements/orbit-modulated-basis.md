# Orbit-modulated basis: measured closed result

Base: `89c4e1737c7ebaf3d1d58a586b2ce5d31eb32bba`.

This is a negative-result record, not a library feature. The tested
orbit-modulated route is not included in the codebase: it regressed on the
runnable real H+CH4 system, while malonaldehyde supplied only a static
projection signal. The production basis and its defaults are unchanged.

## Question and prototype

Goodson, Goswami, Rabitz, and Warren derive an optimal recurrence field by
time-reversing the goal state on the actual potential. Near harmonicity the
field resembles a linear negative chirp, while a real anharmonic surface
requires irregular phase and amplitude modulation. This motivated a
prototype basis derived from the previous converged instanton orbit rather
than a fixed parametric chirp.

For a half orbit, the prototype formed

```text
rho(theta) = sum_a m_a |dx_a/dtheta|^2
q(theta) = sqrt(rho(theta) + 0.05 mean(rho))
dphi/dtheta = 1 + sum_n c_n cos(n theta)
A(phi) = sqrt(dphi/dtheta) exp(-gamma cos(phi)^2)
b_0 = 1
b_k = A(phi) cos(k phi), k > 0.
```

The eight `c_n` were normalized cosine moments of `q`. Their normalization
kept the phase rate positive using both an accumulated floating-point margin
and the orbit-derived monitor contrast `min(q)/max(q)`. The implementation
used direct synthesis, weighted two-pass modified Gram--Schmidt, and raw
sampled-Gram diagnostics. It was evaluated and then removed; no
GaussJacobiQuad extension is required by this record.

## Real-system rate result: H+CH4

Rows were run serially with one BLAS thread on both OpenBLAS and Netlib.
Temperatures use `pre_codata_kelvin(T)`. Cells are
`K / Newton steps / forces / total HVPs`; successful rows satisfy the
unchanged `1e-4` certified `ln kappa` bar.

| system / backend | plain cosine | arcsinh chirp | CosineDecay | orbit | orbit + Gaussian 0.25 |
|---|---:|---:|---:|---:|---:|
| H+CH4 300 K / OpenBLAS | 12 / 17 / 638 / 5,885 | 12 / 14 / 827 / 6,272 | 12 / 12 / 645 / 5,895 | 48 / 20 / 2,115 / 12,054 | 48 / 22 / 2,219 / 12,174 |
| H+CH4 300 K / Netlib | 12 / 17 / 638 / 5,885 | 12 / 14 / 827 / 6,272 | 12 / 12 / 645 / 5,895 | 48 / 20 / 2,115 / 12,054 | 48 / 22 / 2,219 / 12,174 |
| H+CH4 150 K / OpenBLAS | 48 / 24 / 2,353 / 24,745 | 48 / 24 / 2,065 / 21,458 | 48 / 25 / 1,802 / 18,806 | 48 / 25 / 2,822 / 25,729 | 48 / 25 / 2,822 / 25,923 |
| H+CH4 150 K / Netlib | 48 / 24 / 2,353 / 24,745 | 48 / 24 / 2,065 / 21,458 | 48 / 25 / 1,802 / 18,806 | 48 / 25 / 2,822 / 25,729 | 48 / 25 / 2,822 / 25,923 |

At 300 K, orbit modulation used 2.05 times as many HVPs and 3.31 times as
many forces as plain cosine. At 150 K it used 4.0% more HVPs and 19.9% more
forces than plain, and 36.8% more HVPs and 56.6% more forces than
CosineDecay. Gaussian apodization did not reverse either regression.

The corresponding orbit-arm rates were:

| system / backend | `ln kappa +/- bar` | phase normalization |
|---|---:|---:|
| H+CH4 300 K / OpenBLAS | `2.273406100011473 +/- 5.252966651915930e-5` | 0.12162613 |
| H+CH4 300 K / Netlib | `2.273406100011312 +/- 5.252966696401938e-5` | 0.12162613 |
| H+CH4 150 K / OpenBLAS | `11.45022609746153 +/- 5.502173470826562e-5` | 0.06103159 |
| H+CH4 150 K / Netlib | `11.45022609746125 +/- 5.502173552336001e-5` | 0.06103159 |

Thus the regression was measured even with a substantially reduced nonlinear
phase. Counts are not wall time; wall time was not measured.

## Malonaldehyde: static projection only

`docs/measurements/orbit-modulated-basis/scan.py` replays deposited
malonaldehyde coefficient snapshots with NumPy 2.4 or later. It compares the
smallest span satisfying the same `2e-6` position/velocity energy criterion.
The temperatures are snapshot labels; the script performs no Kelvin
conversion. Its `np.linalg.cond` value is an uncertified sampled raw-basis
diagnostic. These are not rate calculations and do not establish a solver
speedup.

| snapshot | plain cosine | orbit | orbit + Gaussian 0.25 | phase normalization |
|---|---:|---:|---:|---:|
| malonaldehyde 250 K | 3 | 6 | 6 | 0.20172 |
| malonaldehyde 200 K | 4 | 4 | 5 | 0.17824 |
| malonaldehyde 150 K | 6 | 4 | 5 | 0.11336 |
| malonaldehyde 100 K | 8 | 6 | 6 | 0.06240 |

The static projection improves from 6 to 4 modes at 150 K and from 8 to 6 at
100 K, ties at 200 K, and regresses at 250 K. Gaussian apodization raises the
200 K orbit span from 4 to 5 and provides no additional reduction.

Run the static replay with:

```text
python3 docs/measurements/orbit-modulated-basis/scan.py \
  --malonaldehyde /path/to/malonaldehyde \
  --gaussian 0
```

## Closure criterion

The orbit route should remain closed unless the malonaldehyde signal survives
a real rate experiment. That experiment must add the candidate only to an
isolated malo-rgpot test branch, construct it from the converged previous
rung, and run 250, 200, 150, and 100 K serially on both OpenBLAS and Netlib.
It must compare plain cosine, arcsinh, CosineDecay, orbit, and orbit plus
Gaussian 0.25 under the same potential, continuation schedule, and
`1e-4` certified `ln kappa` bar.

A real win requires reproducible agreement in `ln kappa` and its additive
error bar, no refusal or count regression at any of the four temperatures,
and strictly fewer HVPs and forces at 150 K or 100 K. A smaller static span
alone, or a smaller span with higher solver counts, is not sufficient.

## Evidence

The patch kit deposit contains the original final-tree OpenBLAS and Netlib
logs for the H+CH4 rows, both malonaldehyde static scans, and a table
cross-check. The measured prototype tree was
`4f6e31b61ded0f772dcefd26732d7fa14e26b680`; it is evidence only and is not
part of this patch.

## Source

B. M. Goodson, D. Goswami, H. Rabitz, and W. S. Warren,
*J. Chem. Phys.* **112**, 5081--5090 (2000),
[doi:10.1063/1.481062](https://doi.org/10.1063/1.481062).
