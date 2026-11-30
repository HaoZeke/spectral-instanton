# Net saddle

The symmetric Eckart comparison is the barrier itself. `eckart_comparison_rate` returns `exact_eckart_rate`. A gap on that barrier is the remainder of `sqrt(1 - π²/(4α²))`, not a comparison with Kemble or with RPI. One-dimensional RPI+PC on that barrier is `semiclassical_eckart_rate + eckart_penetration` below crossover. This net-saddle series leaves the existing crossover regression unchanged and makes no Higham round-trip claim for it; the derived formation-gap replacement is delivered separately.

`uniform_transmission` is the symmetric-Eckart image

`sinh²γ / (sinh²γ + cosh²φ)`, `γ = α - W0/2`, `α = -π²/(4 W2)`,

on the domain `γ > 0` and `α > π/2`. The image already lies in `[0, 1]`. Outside that domain the function returns `ComparisonRefusal`. A domain, opacity, or parabolic refusal is not replaced by another formula. The map does not define a thermal rate: `γ = 0` cuts the Boltzmann axis, and the missing piece is not filled in.

Signed gaps below are `ln κ_method - ln κ_exact` for methods that are defined on the axis or at the instanton. Gaussian and quartic exact values are a Gauss-Legendre quadrature of the left-incident transmission, checked against the symmetric Eckart closed form to `1e-13` (`certify/net_saddle_exact.py`). The panel refinement on those two barriers is a few `1e-15`. The piece below `E = 1e-22` and the piece above `E = 48` are bounded by `P ≤ 1` and are negligible beside the integral. Leading RPI is refused for `β/βc ≤ 1`. `Γ1 = -W2 - W''''/(8 (W'')²) + 5 (W''')²/(24 (W'')³)`. On the Gaussian barrier `W''''` is the derivative of the factored closed-orbit integrand. On the quartic barrier the turning point is a root, so `W''''` remains `mp.diff` of the orbit. The Gaussian derivative reproduces the gaps below.

## Asymmetric Eckart

`V = A y/(1+y) + B y/(1+y)²`, `A = 1/4`, `B = 7/4 + √3`, `α_B = 12`, `βc = 13.856406460551`. The comparison that splits `a1 + a2 = 2α - W0` in the ratio `sqrt(E) : sqrt(E-A)` is this barrier, so its gap is a quadrature remainder. The symmetric numerator does not vanish at `E → A+`. That column is the loss. The fourth derivative here is the closed form `15 c/16`.

| β/βc | exact ln κ | symmetric map | leading RPI | RPI+PC lin | RPI+PC cum |
|---:|---:|---:|---:|---:|---:|
| 1/2 | 0.457587508622 | +3.26e-7 | refused | refused | refused |
| 2/3 | 0.791701790340 | +1.59e-6 | refused | refused | refused |
| 1 | 1.797059729498 | +2.40e-5 | refused | refused | refused |
| 4/3 | 3.345874849710 | +1.92e-4 | -3.44e-2 | +1.48e-1 | +1.66e-1 |
| 2 | 8.001284446301 | +2.33e-3 | -1.81e-1 | -1.07e-2 | +4.75e-3 |
| 3 | 16.938122120740 | +1.21e-2 | -1.84e-1 | -1.75e-2 | -2.89e-3 |
| 6 | 46.732013755472 | +6.35e-2 | -1.99e-1 | -1.88e-2 | -1.60e-3 |
| 15 | 139.286398917899 | +2.13e-1 | -2.05e-1 | -1.93e-2 | -9.30e-4 |

The 60-digit `E = A + u²` calculation and an independent 80-digit `E = A + exp(t)` endpoint map agree within half of the last decimal printed here; the latter gives row 15 as `139.28639891789878045417981989756680494248`. The row-15 cumulant gap is `-0.00093005021947225744`. The table reports the asymmetric-barrier quadratures; it does not establish a general ordering between the symmetric map and RPI+PC.

## Gaussian `V = 4 e^{-q²}`

`βc = π/√2`. Kemble uses `1/(1+exp(W0))` with `W0` the closed orbit, continued above the barrier on the imaginary axis. `Γ1` is `0.270`, `0.403`, `0.597` at `β/βc = 4/3`, `2`, `3`, from the analytic `W''''`.

| β/βc | exact ln κ | Kemble | leading RPI | RPI+PC lin | RPI+PC cum |
|---:|---:|---:|---:|---:|---:|
| 1/2 | 0.4658303006 | -1.063e-1 | refused | refused | refused |
| 1 | 1.8089289591 | -2.167e-1 | refused | refused | refused |
| 4/3 | 3.3054807277 | -2.880e-1 | -1.054e-1 | +1.340e-1 | +1.650e-1 |
| 2 | 7.5363982709 | -3.782e-1 | -3.576e-1 | -1.913e-2 | +4.521e-2 |
| 3 | 15.2918019086 | -3.824e-1 | -3.777e-1 | +9.034e-2 | +2.191e-1 |

Near crossover, Kemble is low by about `0.11` to `0.29` and leading RPI at `4/3` is low by `0.105`. RPI+PC lin sits high by `0.134` there, then `-0.019` at `β/βc = 2` and `+0.090` at `β/βc = 3`. Those are the defined columns. The comparison map is not one of them.

## Quartic plus Gaussian `V = 4 (1 + 0.15 q⁴) e^{-q²}`

Same `βc`, because `V''(0) = -8`. Above the barrier, `W0` is the imaginary-axis orbit, not unit transmission. `Γ1` is `0.302`, `0.223`, `0.229` at `β/βc = 4/3`, `2`, `3`.

| β/βc | exact ln κ | Kemble | leading RPI | RPI+PC lin | RPI+PC cum |
|---:|---:|---:|---:|---:|---:|
| 1/2 | 0.4692456473 | -1.302e-1 | refused | refused | refused |
| 1 | 1.6899321653 | -2.199e-1 | refused | refused | refused |
| 4/3 | 2.9781624515 | -2.455e-1 | -4.234e-2 | +2.215e-1 | +2.596e-1 |
| 2 | 6.6826510968 | -2.651e-1 | -2.549e-1 | -5.364e-2 | -3.197e-2 |
| 3 | 13.9735802979 | -3.164e-1 | -2.691e-1 | -6.299e-2 | -4.021e-2 |

The same near-crossover ordering holds: Kemble is low by about `0.13` to `0.25`, leading RPI at `4/3` by `0.042`, and RPI+PC lin is high by `0.222`. At `β/βc = 2` and `3`, the cumulant errors (`-0.032`, `-0.040`) are smaller in magnitude than the linear errors (`-0.054`, `-0.063`). That is a statement about the saddle expansion. It is not a thermal rate of the comparison map.

Gaussian and quartic numbers are written by `certify/net_saddle_exact.py`. The asymmetric column is the closed form in `certify/net_saddle_scoreboard.py`.
