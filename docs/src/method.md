# The method on one page

This page states what the code computes and the conventions it uses. The
derivations and the comparisons with other codes are in the manuscript.

## Units and conventions

- Hartree atomic units throughout: energies in Hartree, lengths in bohr,
  masses in electron masses, and `ħ = 1`. Geometry files are in ångström
  and daltons and are converted on input.
- `β = 1 / (k_B T)` with `k_B = 3.1668115634556e-6` Hartree per kelvin
  (CODATA 2018) by default. Every record of the manuscript was computed
  with `3.1668152e-6`, the kelvin unit of i-PI 3.3.1;
  `kb_convention = "pre_codata"` selects it here to reproduce their `β`.
  The `CONSTANTS.tsv` of the paper repository states which value each
  part uses.
- Hessians are mass-weighted, `H_ij / sqrt(m_i m_j)`, before any
  eigenvalue is taken.
- A gradient is the derivative of the energy, not the force.

## The orbit

Below the crossover temperature the stationary path of the Euclidean
action

\\[ S[x] = \int_0^{\beta} \left[ \tfrac{1}{2}\,\dot{x}^{\mathsf T} M \dot{x} + V(x) \right] d\tau \\]

with period `β` is the instanton. It is time-reversal symmetric, so it is
written as a cosine series over the full period,

\\[ x(\tau) = \sum_{k=0}^{K-1} c_k \cos\!\left(\frac{2\pi k \tau}{\beta}\right). \\]

The series spans the whole period `β`, not half of it, and every integral
below is a full-period integral. No factor of two is added for a half
orbit.

The coefficients solve the Galerkin projection of `M ẍ = ∇V(x)`. The
nonlinear term is evaluated on a Clenshaw–Curtis grid fine enough that the
projection of the retained modes is not aliased. Newton's method solves
for the coefficients; the number of cosines doubles until the action stops
changing within the orbit's share of the tolerance. Colder temperatures
are reached by continuation in `β` from an orbit just below the crossover,

\\[ \beta_c = \frac{2\pi}{\omega_b}, \\]

where `ω_b` is the magnitude of the imaginary frequency at the saddle.

## The rate formula

The code reports the tunnelling factor

\\[ \kappa = \frac{k_{\text{inst}}}{k_{\text{HQTST}}}, \\]

the instanton rate over quantum harmonic transition-state theory. In the
reference form with `ħ = 1`,

\\[ k_{\text{inst}}\,Q_r = \sqrt{\frac{B}{2\pi}}\;\left|\frac{\det{}'\,\Lambda}{\det \Lambda_r}\right|^{-1/2} e^{-S}, \\]

where `Λ` is the second variation of the action on the orbit, the prime
removes its zero modes, and the subscript `r` marks the reactant. Dividing
by the harmonic transition-state rate gives what is coded:

\\[ \ln \kappa \;=\; \ln D \;+\; \tfrac{1}{2}\ln(2\pi B) \;+\; \ln R \;+\; \sum_{j \in \text{TS}} \ln\!\left[2\sinh\!\left(\tfrac{1}{2}\beta\omega_j\right)\right] \;-\; \left(S - \beta V^{\ddagger}\right). \\]

Each term is a field of the output row:

| Term | Output field | Definition |
|---|---|---|
| \\(S - \beta V^{\ddagger}\\) | `components.action` | The action referenced to the saddle energy \\(V^{\ddagger}\\): the full-period integral of \\(V - V^{\ddagger}\\) plus the kinetic term. It is negative below the crossover. |
| \\(\tfrac12\ln(2\pi B)\\) | `components.phase` | The factor of the time-translation zero mode, with \\(B = \int_0^\beta \dot x^{\mathsf T} M \dot x\, d\tau\\) over the full period. It combines the zero-mode Jacobian \\(\sqrt{B/2\pi}\\) with the \\(2\pi\\) of \\(k_B T / h\\). |
| \\(\ln D\\) | `components.log_determinant` | The fluctuation factor, described below. |
| \\(\ln R\\) | `components.rotation` | For a molecule, half the logarithm of the ratio of the orbit-averaged inertia determinant to the saddle's. |
| \\(\sum_j \ln[2\sinh(\beta\omega_j/2)]\\) | `components.stable_modes` | The sum over the stable vibrations of the saddle, after translations and rotations are projected out of a molecule. |

The reactant does not appear in `ln κ`. Its partition function enters only
through the harmonic transition-state rate,

\\[ k_{\text{HQTST}} = \frac{1}{2\pi\beta}\; \frac{\prod_{j \in r} 2\sinh(\beta\omega^{r}_j/2)}{\prod_{j \in \text{TS}} 2\sinh(\beta\omega_j/2)}\; e^{-\beta\,\Delta V}, \\]

with \\(\Delta V\\) the barrier from the reactant minimum to the saddle,
and cancels in the rate \\(k = \kappa\,k_{\text{HQTST}}\\). The action
referenced to the reactant is the output `action` plus
\\(\beta\,\Delta V\\).

## The fluctuation factor

The fluctuation operator on the orbit is a matrix Hill operator,
\\(-M\,d^2/d\tau^2 + \nabla\nabla V(x(\tau))\\), with period `β`. Its
determinant is evaluated as a Hill determinant: the ratio to the
free-particle operator, whose Matsubara product is known in closed form
and whose high-frequency tail is summed analytically. That ratio is
normalised against the free ring, not against the reactant:

\\[ \ln D = -\tfrac{1}{2}\,\ln\frac{\det{}'\Lambda}{\det \Lambda_{\text{free}}} \;-\; (d - n_{\text{removed}})\,\ln\beta, \\]

with `d` the number of coordinates and \\(n_{\text{removed}}\\) the number
of modes taken out. The \\(\ln\beta\\) belonging to the zero mode is
carried here, not in the phase.

Two points of convention matter when comparing with other codes:

- **The negative mode.** The orbit is a saddle of the action with exactly
  one negative direction. The code takes \\(\ln|\det|\\) and counts the
  negative eigenvalues separately. A rate is returned only when that count
  is one on the routes that count it; the `orbit.morse_index` field
  carries the count.
- **Zero modes.** Time translation always gives one. A free molecule has
  six more from translation and rotation, so seven modes are removed for
  a molecule.

## Stopping

One tolerance, `1e-7` in `ln κ`, serves every system. The orbit receives
half of it. The fluctuation determinant is refined until its extrapolation
step falls under its share. The `stopping_bar` fields of the output record
what each part reached. The [limitations](limitations.md) page says what
those numbers do and do not cover.

## The bead-space companion

`generic-pes-rate` computes the same factor from a discretised ring
polymer: a finite number of beads at the same `β`, with the ring-polymer
determinant on the instanton and on the collapsed reactant. It does not
use the cosine series or the Hill determinant, and serves as an
independent route.
