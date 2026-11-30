# Morse index lane: literature and hypotheses

## Theorem targets

**Morse index theorem** (Milnor, *Morse Theory*, Princeton University Press, 1963): the
index of a non-degenerate critical point of a smooth function equals the number of
negative eigenvalues of its Hessian. For a periodic instanton of the Euclidean action,
the index is one: a single unstable imaginary-time direction.

**Sturm oscillation theorem** (Sturm, *Mémoire sur les équations différentielles
linéaires*, 1836): the number of zeros of a nontrivial solution of a second-order
linear ODE on an interval, with fixed initial data, equals the number of eigenvalues
below the associated spectral parameter. Along the Jacobi field `y'' = W(τ) y` with
`y(0) = 0`, `y'(0) = 1`, interior zeros are conjugate points; their count certifies
the negative index without an eigenvalue deflation.

**Maslov index** (Maslov, *Théorie des perturbations et méthode asymptotiques*, 1965;
Arnold, *Mathematical Methods of Classical Mechanics*, Springer, 1978, Ch. 10): each
conjugate point crossed in continuation contributes a `π/2` phase to the
semiclassical propagator. The implementation records one Maslov increment at each
sign change of `det Y(τ)` on the shooting grid.

## Hypotheses checked in this crate

1. The mass-weighted fluctuation operator sampled along the cosine orbit is represented
   by the same Gelfand–Yaglom shoots as [`shooting::primed_log_det`].
2. The analytic border removes exactly the phase zero mode (and rigid slots when
   `n_remove > 1`); Sturm counting applies to the kept vibrational block on half the
   period, matching the instanton reflection symmetry.
3. At production temperatures the certified counts are one negative and one zero mode
   when `n_remove = 1`.

## References (DOI)

| Topic | Citation | DOI |
| --- | --- | --- |
| Morse index | Milnor (1963) | [10.1515/9781400877931](https://doi.org/10.1515/9781400877931) |
| Sturm–Liouville | Åberg & Kjølhede, oscillation theory review | [10.1142/S0129055X2150038X](https://doi.org/10.1142/S0129055X2150038X) |
| Maslov index | Arnold (1978) | [10.1007/978-1-4757-1913-1](https://doi.org/10.1007/978-1-4757-1913-1) |
| Gelfand–Yaglom | Gelfand & Yaglom (1960) | [10.1016/0370-2691(87)90111-3](https://doi.org/10.1016/0370-2691(87)90111-3) |