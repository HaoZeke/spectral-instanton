# Kemble transmission through the crossover

`kemble_ln_kappa` is the thermal average of a one-dimensional transmission
probability. The barrier action is the second-order vibrational perturbation
theory constant, continued to an imaginary barrier frequency. The same
formula is used above and below the crossover temperature.

## Action

Let `Omega` be the imaginary frequency of the single unstable mass-weighted
mode, and let `f3` and `f4` be the third and fourth derivatives of the
potential along that mode. The real-frequency anharmonic constant

```text
x = hbar^2 f4 / (16 omega^2) - 5 hbar^2 f3^2 / (48 omega^4)
```

continues on the principal branch `omega -> I Omega`
(`omega^2 -> -Omega^2`, `omega^4 -> Omega^4`) to

```text
x_FF = -f4 hbar^2 / (16 Omega^2) - 5 f3^2 hbar^2 / (48 Omega^4)
```

The barrier action at energy `E` is

```text
theta(E) = pi DeltaE / (hbar Omega)
DeltaE = 2 (V_ts - E) / (1 + sqrt(1 + 4 x_FF (V_ts - E) / (hbar Omega)^2))
```

`x_FF = 0` is the parabolic action. For a symmetric quartic barrier the
coefficient of `(V_ts - E)^2` matches the WKB integral through that order.
The transmission is `P(E) = 1 / (1 + exp(2 theta(E)))`.

## Thermal rate

With reactant energy `E_low`,

```text
kappa = beta * integral from E_low to infinity of P(E) exp(-beta (E - V_ts)) dE
```

The published value is `ln kappa`. The body is a composite two-point
Gauss-Legendre rule. Its remainder is a Bernstein-ellipse bound: the ellipse
stays clear of the poles of `P` and of the branch point of the radicand, and
the maximum modulus is an outward interval evaluation. The tail beyond
`V_ts + L` is at most `exp(-beta L) / beta`, since `P` is at most one.
Every arithmetic step that enters the enclosure is an outward `maryada`
interval. The bar is the width of `ln kappa`, rounded up. A proved width
above `1e-6` is refused.

A positive `x_FF` puts a real branch point above the barrier, so that call
is refused. A negative radicand returns a typed error that names the energy.
A curvature box with a negative radicand at one of its corners returns that
same error. A sliver whose radicand touches zero is bounded while that bound
meets the budget. Past the sliver panel cap the call returns
`kemble_refusal:sliver`. Spending the quadrature panel budget returns
`kemble_refusal:panels`.
