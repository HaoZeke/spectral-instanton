# Energy-family Laplace ladder: structural closure

This lane investigated replacing one canonical instanton solve per
temperature with one periodic-orbit family in energy followed by numerical
Laplace integration.  It is closed without a production implementation.
The closure is structural, not a performance verdict.

The existing orbit does expose the Legendre data without another PES call.
For its stationary relative Euclidean action `S`, kinetic norm `B`, and
period `beta`,

```text
E - E_ts = (S - B) / beta
W(E) = S - beta (E - E_ts) = B
period(E) = beta
```

Those identities are not sufficient to construct and certify the requested
cumulative reaction probability.

## Structural blockers

1. The Laplace identity is for `k(beta) Q_r(beta)`, whereas the cold API
   returns `ln(k / k_QTST)`.  `ColdSystem` contains neither the reactant
   partition function `Q_r` nor the data needed for absolute rate
   normalisation.
2. The sector calculation returns a primed canonical determinant and its
   extrapolation bar.  It does not return enclosed monodromy stability
   exponents or a certified transverse density of states.  Consequently its
   canonical prefactor cannot be relabelled as a microcanonical `N(E)`.
3. A finite sampled family has no certified interpolation remainder with the
   current interfaces.  Given all coarse and refined energies `E_i`, a smooth
   non-negative bump proportional to

   ```text
   chi(E) product_i (E - E_i)^2
   ```

   agrees at every sampled point while changing the Laplace integral by an
   arbitrarily large amount.  The PES, orbit, and determinant interfaces
   provide no derivative enclosure or analytic-domain remainder that rules
   out this construction.  A nested-family difference is therefore an
   estimator, not the requested family-discretisation certificate.

## Reopening prerequisites

- Add reactant `Q_r` data and absolute `k Q_r` normalisation to the problem
  definition.
- Return certified stability exponents or a certified transverse density of
  states.
- Supply a proved family-interpolation remainder together with certified
  low- and high-energy tails.
- Then measure one family construction plus all Laplace quadratures against
  independent temperature solves and the separately reviewed beta-tangent
  control.

The beta-tangent implementation is not included in this closure patch.

Only the coupled proton model and CBE were exercised while establishing this
closure.  Nothing here supports a conclusion about malonaldehyde or
H+CH4, either positive or negative.
