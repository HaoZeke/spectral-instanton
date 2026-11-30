# Deterministic Gamma2 correction

Base: cold-shooting `265ae94c0d73af8e702bbc6de70b9bfc50aae74c`.

## Enclosed arithmetic

The fluctuation operator remains HVP-only. DGKS reorthogonalizes against both
the growing Ritz space and the exact-symmetry kernel. The implementation
encloses the full Ritz Gram matrix, every projected operator entry, the
projection residual, and the small eigensystem. All scalar operations used by
the final Schur/Temple comparison are directed outward.

For enclosed low-space gap `g`, omitted-block lower bound `h`, and coupling
upper bound `r`, the accepted lower gap is

`2 (g h - r^2) / (g + h + hypot(h - g, 2 r))`.

Acceptance requires `g > 0`, `h > 0`, and `r^2 < g h`. The old
`g - r^2/h` expression was invalid. A Rust adversarial test includes the
`[[1,sqrt(1/2)],[sqrt(1/2),2]]` counterexample and randomized blocks. The
100-digit mpmath check independently compares the same formula with exact
2-by-2 eigenvalues.

Green solves carry residual-based error norms using the global inverse bound.
The Fourier and reduced-eigenvector Gram matrices, reduced entries, and
reconstruction residual are enclosed. For true Green norm `M`, represented
norm `R`, and representation error `E`, the sunset omission is bounded by

`dt^2 ||T||_F^2 E (M^2 + M R + R^2) / 12`.

For a truncated Fourier space, the block inverse gives
`E <= 2(r/h)M + 1/h + (r/h)^2 M`; solve, Gram, and reduced-eigensystem
errors are then added outward. For a complete Fourier space only those
representation errors remain. The dense oracle exercises complete, truncated,
and perturbed-solve cases. There is no unexplained outer factor three.

The represented sunset's tensor and arithmetic errors are bounded bead block
by bead block. For local tensor norms `t_i`, local bars `e_i`, and Green block
norm `g_ij`, the tensor contribution is
`dt^2 sum_ij (e_i t_j + t_i e_j + e_i e_j) g_ij^3 / 12`.
Its arithmetic scale uses
`dt^2 sum_ij (t_i+e_i)(t_j+e_j)g_ij^3/12`. These fixed-limit Riemann sums
replace the bead-growing global
`dt^2 ||T||_F^2 ||G||_2^3` arithmetic majorant.

Static scalar paths use the complete circulant Green function. The independent
mpmath check evaluates the quartic, tadpole, and sunset diagrams at 128 and 256
beads with the spectral kinetic eigenvalues and checks the Richardson value
`-66.97565586480452`.

Fourth-derivative polarization evaluates every pair and triple stencil in
double-double arithmetic and adds the stencil arithmetic and final conversion
to the directional-jet bar. The sunset reconstructs the represented Green
matrix in `O((bd)^2 r)` work and contracts bead-local third derivatives in
`O(b^2 d^4)` work; it no longer materializes the rank-cubed tensor whose
reconstruction cost grew as `O(r^4)`.

## Estimates and refusals

The sharp Matsubara cutoff omits
`sum_{k>B/2} O(k^-2) = O(B^-1)`. Bead extrapolation therefore uses
`2 fine - coarse`, not the second-order `(4 fine - coarse)/3` rule. The
quantity `|fine-coarse| + 2 fine_inner + coarse_inner` is a heuristic
diagnostic. Two observed gaps do not dominate the unseen tail, and an exact
plateau does not prove a zero remainder. No modewise majorant
`|term_k| <= C k^-2` is formed from the enclosed kernels, because a raw tail
estimate is amplified by the sunset and collective contractions. A request
for a certified Gamma2 contribution is typed `AsymptoticRate` and the
diagnostic is not added to a rate.
The returned `stationarity_error` carries the measured node residual plus its
outward arithmetic radius, and the analogous accepted reactant residual. It is
a backward-error stopping contribution, summed into the final estimate; it is
not presented as the unavailable forward
`||L_perp^-1|| ||grad Gamma2||` sensitivity certificate. A residual larger
than its derived pre-cancellation arithmetic radius is refused.
Refinement of the diagnostic continues while both the outer difference and
inner enclosure decrease. A nondecreasing unresolved term returns typed
`NonConverged`. The public Wick functions do not turn a small diagnostic into
`Ok`. `si-gpridge-cpmd --gamma2`, `--gamma2-proton`, and `--gamma2-cbe` no
longer print a per-temperature Gamma2 JSON record and do not add the
diagnostic to a rate. A multi-temperature run exits 2 at the first Wick
diagnostic. The multidimensional blanket refusal is removed. A stationary
two-dimensional anharmonic diagnostic still meets the independent
one-dimensional value; that comparison is not a certificate.

There is no `bar/8` diagram split. The finite Matsubara basis is completed on
each bead grid because a raw tail estimate can be amplified by later
contractions. The diagnostic is not compared with `1e-4` in order to certify
the term.

The analytic general-`b` Eckart correction is

`-0.5 ln(b - 1) + pi^2/(4 gamma)`.

Its direct formula is tested at `b = 1.2, 1.5, 2.5, 3.0`; the log-domain
quadrature routine is explicitly named as an estimate.

Every dynamical path measures stationarity in the representation that the
diagrams differentiate. One periodic FFT operator supplies the kinetic
action, Green products, velocity, and acceleration of the sampled
trigonometric interpolant rather than a three-point bead stencil. Gamma2
directly evaluates
`g_b = dt V'(x_b) + kinetic_apply(x)_b` on every uniform bead grid and encloses
`||g||_2` with the gradient and FFT arithmetic bar. It does not infer this
quantity from the cold coefficient residual: the chain rule gives
`R = C^T g`, so components in `ker(C^T)` make that inverse implication
impossible. The gate accepts `||g||_2` only when it is no larger than the
pre-cancellation FFT/force arithmetic radius. The accepted residual and radius
are retained as the backward-error stopping contribution; larger finite
nonstationarity is a typed refusal. An exact inverted-harmonic orbit at 64
beads exercises positive-radius acceptance, and an exact nonlinear
two-dimensional orbit reaches the real collective-mode gate.

The time-translation or rigid vector proceeds when its directly evaluated
`||L v||_2` lies inside the arithmetic enclosure. The summed image enclosure
`rho = sum_i (||L v_i||_2 + bar_i)` enters a Davis--Kahan principal-angle
bound with `M = ||L_perp^-1||`: `sin(theta) <= M rho / (1 - M rho)`.
That projector error is added to the Gram projector defect and carried through
the Stewart resolvent bound for the primed inverse. Failure of `M rho < 1`
is typed. The resulting Green error is summed through the quartic, sunset,
tadpole, and production collective contractions. Molecular rigid generators
use the same path and therefore no longer refuse an exactly invariant static
minimum merely because its HVP has a positive arithmetic radius.
Reactant minimization uses pinned `rgmin` L-BFGS/Wolfe from an explicit seed;
CBE CLI use requires `--reactant`, and proton CLI use requires
`--proton-reactant`. A non-positive vacuum spectrum and a nonstationary action
path are typed refusals. The PES interface does not provide an interval
Hessian over a Newton ball, so no nonzero reactant displacement is claimed.
The rgmin search target is the outward-rounded arithmetic resolution of the
seed force batch; the measured final residual must lie inside it and its
accepted radius is summed with the orbit stationarity contribution. A larger
final force returns `ReactantOptimization`.

All Gamma2 refusals propagate to a nonzero CLI process outcome. Missing CBE
cubic/quartic jets remain empty and are refused when Gamma2 requests them;
older HVP-only CBE libraries still open for leading-order calculations.

## Honest verdict

The Schur expression, Ritz arithmetic, reduced Green arithmetic, sunset
contraction, high-Fourier bound, and general-`b` Eckart coefficient now have
direct correctness tests. The static harmonic and static anharmonic results
are internal diagnostic and contraction checks with no certified tail. The
two-dimensional static anharmonic regression is the same kind of check.

The sampled proton and CBE instantons are nonstatic. Their stationarity and
time-translation checks use the same spectral representation as the orbit.
An unresolved bead refinement or approximate time-translation mode is a typed
refusal. `si-gpridge-cpmd --gamma2`, `--gamma2-proton`, and `--gamma2-cbe`
print no per-temperature Gamma2 JSON record. A multi-temperature run exits 2
at the first Wick diagnostic.

For proton and CBE, driving the cold coefficient residual lower does not by
itself control uniform-node stationarity because `R = C^T g`. The public
correction remains a typed refusal while the measured node residual exceeds
its arithmetic radius. When that gate is met, rounding-sized collective
images are no longer blanket refusals: their Davis--Kahan/Stewart contribution
is summed into the diagram bar.

No timing campaign was run. This series adds no executable BenchBot rule and
does not delete or modify unrelated benchmark targets.
