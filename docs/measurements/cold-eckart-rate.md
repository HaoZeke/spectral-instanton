# Chirped cold solver against exact Eckart transmission

Base revision: `aeaf0aaaf49a27522b2652676fe6097876926322`.

## Protocol

The benchmark made six serial calls per method and temperature with one
process, one core, and one thread:

```text
si-quantum-eckart --samples 6 --temperatures 50,20,10,5 \
  --opacity 12 --crossover 300 \
  --summary-csv docs/measurements/exact-eckart-cold-summary.csv \
  --samples-csv docs/measurements/exact-eckart-cold-samples.csv
```

Exact transmission, stable shooting, and the chirped cold solver use the same
Eckart surface, mass, atomic units, beta, and classical-TST scattering
normalization. For both instanton solvers,

\[
\ln\kappa_{\rm scatter}=\ln\kappa_{\rm QTST}
-\ln D_\parallel-\tfrac12\ln(\beta/\beta_c-1).
\]

The exact and instanton bars are derived as in
`exact-eckart-rate.md`. Neither solver forms a Hessian.

## Rates and timings

| T (K) | exact ln κ ± bar | stable ln κ ± bar | cold ln κ ± bar | cold − exact | relative cold log error | stable wall, IQR (s) | cold wall, IQR (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 51.7720229545 ± 2.70e-8 | 51.6120857138 ± 1.00e-7 | 51.6120857138 ± 1.00e-7 | -0.1599372407 | 3.089e-3 | 0.199390, 0.000502 | 0.203325, 0.000445 |
| 20 | 157.9298956282 ± 6.81e-8 | 157.9539403478 ± 1.00e-7 | 157.9539403478 ± 1.00e-7 | 0.0240447196 | 1.522e-4 | 10.846271, 0.016496 | 1.589331, 0.005109 |
| 10 | 336.9500994961 ± 9.07e-8 | 337.2073667575 ± 1.00e-7 | 337.2073667575 ± 1.00e-7 | 0.2572672615 | 7.635e-4 | 10.717687, 0.004842 | 1.778444, 0.011170 |
| 5 | 696.1184497469 ± 2.61e-8 | 696.6607931673 ± 1.00e-7 | 696.6607931673 ± 1.00e-7 | 0.5423434204 | 7.791e-4 | 82.843695, 0.114394 | 13.924252, 0.208118 |

The converted cold and stable results differ by at most
\(1.1\times10^{-12}\), far inside their derived bars. The remaining
exact-instanton difference is therefore the previously identified
semiclassical continuum-endpoint correction, not a cold-solver normalization
error.

## Work

| T (K) | stable forces | stable HVPs | cold forces | cold HVPs | cold cosines | rungs | rejected | Newton steps | determinant levels/panels |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 7,835 | 4,874 | 4,361 | 11,734 | 192 | 5 | 0 | 21 | 9 / 19 |
| 20 | 28,647 | 12,111 | 8,469 | 35,774 | 384 | 5 | 0 | 23 | 9 / 48 |
| 10 | 23,261 | 18,570 | 11,208 | 107,509 | 384 | 5 | 0 | 26 | 10 / 95 |
| 5 | 47,806 | 37,003 | 20,882 | 152,598 | 768 | 5 | 0 | 26 | 9 / 189 |

At 20, 10, and 5 K the chirped solver is respectively 6.82, 6.03, and
5.95 times faster by median wall time. It trades more HVPs for substantially
fewer force calls and avoids the uniform-grid growth that dominates stable
shooting at 5 K.

## CSV records

- `exact-eckart-cold-summary.csv` SHA-256:
  `ebbbb8e18a9c60d496e05bc19a8540d0f1679df9c6bdb140d72df11bd468516d`
- `exact-eckart-cold-samples.csv` SHA-256:
  `d832ff3a09f6f8fe2b86a505fac86c3333ee3a6061eb3cbc6541b1a84b513664`
