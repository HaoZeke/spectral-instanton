# rgpot directional jets through sixth order

This is a requirement for Saddle/rgpot. It is not implemented in
`spectral-instanton`.

## Required products

For each geometry `x` and direction `v`, extend the gradient jet with

```text
quintic_a = D^5 V(x)[e_a, v, v, v, v]
sextic_a  = D^6 V(x)[e_a, v, v, v, v, v].
```

The products must come from the canonical rgpot surface evaluation. A local
PES reconstruction or a finite-difference substitute is not sufficient.
Reactant and instanton calls require the same products and conventions.

Each returned vector needs:

- a componentwise or stated vector-norm floating-point enclosure;
- a separately identified analytic/truncation remainder;
- operation count and pre-cancellation scale for the floating-point term;
- the direction norm and coordinate units used by the remainder.

An `ops * eps * scale` field alone is insufficient when generated algebra
reports `ops = 0`, and it does not enclose later polarization arithmetic.

## Derived remainder

For component

```text
g_a(t) = partial_a V(x + t v),
```

the requested values are `g_a^(4)(0)` and `g_a^(5)(0)`. If rgpot obtains them
from a degree-`p` Taylor model on `|t| <= h`, its certificate must provide an
interval or norm bound `M_{a,p+1}` for `g_a^(p+1)` on that same segment. The
Taylor remainder is then derived as

```text
|R_a(t)| <= M_{a,p+1} |t|^(p+1) / (p+1)!.
```

Any coefficient-extraction remainder must be obtained by applying the exact
linear extraction weights to this interval remainder. It must not be inferred
from agreement between two step sizes. An interval forward-mode jet that
directly encloses the coefficients is also acceptable and avoids a step-size
choice.

## Polarization contract

Gamma2 reconstructs mixed symmetric tensors from diagonal directional
products. The fifth- and sixth-order interfaces must expose enough repeated
direction products for the corresponding polarization identities.

For a stencil

```text
T = sum_i w_i J(v_i),
```

the downstream enclosure is

```text
bar(T) <= sum_i |w_i| bar(J(v_i)) + bar_fp(sum_i w_i J(v_i)).
```

The first term propagates the rgpot jet and analytic remainders. The second
term encloses the weighted linear combination itself, including division by
the polarization denominator and conversion back to binary64. The stencil's
`l1` multiplier `sum_i |w_i|` must be generated from the actual weights, not
replaced by an empirical constant.

## Physics needed by the second cumulant

A generic connected correction at order `hbar^2` needs all fifth- and
sixth-derivative vertices, their reactant contractions, and the associated
collective-coordinate diagrams. These vertices are not determined by HVP,
`D^3 V`, and `D^4 V` products. The special symmetric-Eckart identity for one
rate-series coefficient is not a generic molecular second cumulant.

Before contracting these products, the orbit must have a certified
stationary-action residual and its time-translation generator must satisfy
the null-mode test for the same fluctuation operator.

Relevant literature: DOI `10.1063/5.0155579` and DOI
`10.1063/5.0300435`.
