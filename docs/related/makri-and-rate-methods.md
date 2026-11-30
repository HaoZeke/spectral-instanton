# Makri and quantum-rate methods relevant to spectral instantons

Survey cutoff: 17 November 2026. “Exact” below means numerically exact for a
specified model Hamiltonian after all discretization, memory, basis, boundary,
thermal-trace, and propagation limits have been converged; it does not mean
exact for an ab initio molecular Hamiltonian that was reduced to that model.
Statements labelled *synthesis* are implementation judgments rather than
claims made by one paper.

## Recommendation

The strongest exact low-dimensional reference is the
Miller--Schwartz--Tromp (MST) thermal flux correlation evaluated with a DVR or
spectral grid, low-rank Boltzmannized-flux Lanczos vectors, matrix-free
Chebyshev propagation, and converged absorbing boundaries
([10.1063/1.445581](https://doi.org/10.1063/1.445581),
[10.1063/1.469053](https://doi.org/10.1063/1.469053),
[10.1063/1.474109](https://doi.org/10.1063/1.474109)). Makri's QuAPI rate is
the corresponding best choice after a reaction coordinate has been coupled to
a harmonic bath: its converged flux--flux integral is numerically exact for
that mapped system
([10.1016/0009-2614(93)89135-5](https://doi.org/10.1016/0009-2614(93)89135-5),
[10.1063/1.468244](https://doi.org/10.1063/1.468244)).

Neither route can certify the present 18-dimensional CBE surface cheaply.
Direct-product exact dynamics has primitive dimension
\(G=\prod_i n_i\), while QuAPI needs a defensible system--bath mapping and is
exponential in retained memory; MCTDH changes the representation but not the
need to demonstrate basis convergence
([10.1063/1.474109](https://doi.org/10.1063/1.474109),
[10.1063/1.469509](https://doi.org/10.1063/1.469509),
[10.1002/wcms.87](https://doi.org/10.1002/wcms.87)). The practical hierarchy
is therefore:

1. exact 1D transmission and low-rank MST propagation as numerical oracles;
2. converged MCTDH flux correlation for genuinely low-dimensional coupled
   models;
3. bead-extrapolated ring-polymer instanton (RPI) as the primary like-for-like
   semiclassical competitor;
4. perturbatively corrected RPI and all-temperature/microcanonical instanton
   as the next competitors; and
5. RPMD when recrossing dynamics, rather than a strictly exact reference, is
   the question
   ([10.1063/1.445581](https://doi.org/10.1063/1.445581),
   [10.1063/1.2189223](https://doi.org/10.1063/1.2189223),
   [10.1063/1.4943866](https://doi.org/10.1063/1.4943866),
   [10.1063/5.0300435](https://doi.org/10.1063/5.0300435),
   [10.1063/1.1850093](https://doi.org/10.1063/1.1850093)).

## Nancy Makri

### Exact rates and real-time path integrals

Topaler and Makri compute a flux--flux correlation and integrate it to obtain
the thermal rate of a double well coupled to a harmonic bath. After convergence
in system grid, time step, influence-memory length, and propagation time, no
dynamical approximation remains. Their calculations span activation, Kramers
turnover, weak-friction structure, and coherent deep tunnelling
([10.1016/0009-2614(93)89135-5](https://doi.org/10.1016/0009-2614(93)89135-5),
[10.1063/1.468244](https://doi.org/10.1063/1.468244)). A two-diabatic-surface
extension treats nonadiabatic condensed-phase rates, including the golden-rule
regime and low-friction resonances
([10.1021/jp951673k](https://doi.org/10.1021/jp951673k)).

Required inputs are a small system Hamiltonian (normally a DVR), a coupling
operator and harmonic-bath spectral density, temperature, flux/dividing
surface, and reactant normalization. Conventional iterative QuAPI propagation
is linear in requested time but its augmented density has approximately
\(d^{2K}\) entries for system dimension \(d\) and \(K\) remembered slices;
slow or low-temperature baths increase \(K\)
([10.1063/1.469508](https://doi.org/10.1063/1.469508),
[10.1063/1.469509](https://doi.org/10.1063/1.469509)).

**Use here:** an exact reference below 100 K only after an explicit
reaction-coordinate/bath mapping. It is not an exact reference for the
unreduced CBE PES. The transferable ideas are a finite-memory convergence
ladder and direct flux-correlation integration
([10.1063/1.468244](https://doi.org/10.1063/1.468244)).

### QuAPI and iterative tensor propagation

Makarov and Makri reorganize the finite-memory Feynman influence functional
as iterative tensor multiplication; the augmented density is Markovian once
the retained history exceeds the bath memory
([10.1016/0009-2614(94)00275-4](https://doi.org/10.1016/0009-2614(94)00275-4),
[10.1063/1.469508](https://doi.org/10.1063/1.469508)). The numerical
factorization is nearly linear in augmented-tensor size, but that size itself
is exponential in memory. Low temperature is not a formal failure, although
long memory can make it computationally inaccessible
([10.1063/1.469509](https://doi.org/10.1063/1.469509)).

**Use here:** exact mapped-model reference and an idea for explicitly
certifying memory, not a direct competitor on an isolated molecular PES
([10.1063/1.469509](https://doi.org/10.1063/1.469509)).

### Blip summation

The blip decomposition groups real-time paths by off-diagonal excursions and
can accelerate strongly damped dynamics exponentially. Iterative BSPI is
numerically exact when both memory and maximum blip number are converged; a
reported long-memory example retained three blips in 100 slices with about
\(1.3\times10^6\) elements
([10.1063/1.4896736](https://doi.org/10.1063/1.4896736),
[10.1063/1.4979197](https://doi.org/10.1063/1.4979197)). Weak damping,
coherence, or lower temperature raises the required blip order and erodes the
advantage
([10.1021/acs.jctc.0c00987](https://doi.org/10.1021/acs.jctc.0c00987)).

**Use here:** sparse-history/compressed-path idea; exact reference only in the
strongly dissipative regime where the blip hierarchy demonstrably converges
([10.1063/1.4979197](https://doi.org/10.1063/1.4979197)).

### QCPI

QCPI propagates a small subsystem quantum mechanically while the polyatomic
environment follows classical trajectories; increasing retained quantum
memory systematically corrects short-time nonlocality
([10.1063/1.4767931](https://doi.org/10.1063/1.4767931),
[10.1063/1.4767980](https://doi.org/10.1063/1.4767980)). Its cost is a
trajectory ensemble times a path-memory calculation. Classical bath nuclear
quantum effects, rare subsystem hops, long memory, and sampling variance are
the principal limitations
([10.1063/1.4767980](https://doi.org/10.1063/1.4767980)).

A near-equilibrium flux formulation approximately includes initial
system--solvent thermal correlations, reduces initial transients, and can
reach a rate plateau earlier
([10.1002/qua.26618](https://doi.org/10.1002/qua.26618)).

**Use here:** approximate condensed-phase competitor; not the preferred
isolated-PES oracle below 100 K
([10.1002/qua.26618](https://doi.org/10.1002/qua.26618)).

### SMatPI

Small-matrix disentanglement recursively moves temporal entanglement into
matrices with the bare-system dimension, avoiding storage of the full
augmented tensor. The exact short entanglement block still has exponential
path-sum cost, while propagation after constructing it is inexpensive
([10.1063/1.5139473](https://doi.org/10.1063/1.5139473),
[10.1021/acs.jctc.0c00039](https://doi.org/10.1021/acs.jctc.0c00039)).
Extended-memory SMatPI incorporates residual influence tails and reaches
longer memories than unfiltered QuAPI
([10.1021/acs.jctc.0c00987](https://doi.org/10.1021/acs.jctc.0c00987)).

**Use here:** the most useful Makri implementation idea for an exact
harmonic-bath oracle: separate expensive local temporal entanglement from
cheap long-time propagation
([10.1063/1.5139473](https://doi.org/10.1063/1.5139473)).

### Modular path integrals

Modular PI links short necklaces for locally coupled modules sequentially.
For one-dimensional/local-interaction assemblies this changes system-size
growth from an exponential many-body representation to linear or sublinear
linking; dense long-range coupling and large internally correlated modules
remove the advantage
([10.1063/1.5024411](https://doi.org/10.1063/1.5024411),
[10.1063/1.5058223](https://doi.org/10.1063/1.5058223)).

**Use here:** domain-decomposition idea for a future structured bath, not a
standalone tunnelling-rate competitor
([10.1063/1.5058223](https://doi.org/10.1063/1.5058223)).

### Makri--Miller semiclassics

The Makri--Miller trajectory tunnelling model inserts a multidimensional
semiclassical correction into classical trajectory simulations and was tested
on model isomerization and dissociation problems
([10.1063/1.456833](https://doi.org/10.1063/1.456833)). It requires a global
PES, trajectories, and local action/stability information. Caustics, multiple
paths, interference, and strong corner cutting are uncontrolled in the
leading model (*synthesis*), so it is a competitor rather than an exact
deep-tunnelling reference
([10.1063/1.456833](https://doi.org/10.1063/1.456833)).

The coherent-state semiclassical IVR treatment of the Boltzmann operator uses
imaginary-time trajectories and Monte Carlo phase-space sampling for thermal
correlations. Its practical risks are phase cancellation and unstable
stability matrices (*synthesis*)
([10.1063/1.1472518](https://doi.org/10.1063/1.1472518)).

The often-associated “Reactive flux correlation functions and Monte Carlo
evaluation of real-time path integrals” is by Miller alone, not Makri and
Miller
([10.1063/1.36889](https://doi.org/10.1063/1.36889)).

### Available implementation

PathSum provides C++ and Fortran implementations of i-QuAPI, SMatPI, blip
sums, QCPI, TEMPO, and modular PI. Distribution is registration-based; the
paper does not establish an open-source license
([10.1063/5.0151748](https://doi.org/10.1063/5.0151748)).

## Other exact and approximate rate methods

| Method | Required information and dominant cost | Validity and failure | Code | Role |
|---|---|---|---|---|
| MST flux-side/flux-flux | Global PES, kinetic operator, dividing surface, reactant partition, DVR/basis, CAP, thermal filtering and real-time propagation. With retained thermal-flux rank \(r\), memory is \(O(rG)\) and work is \(O(rN_t\,\mathrm{cost}(H\psi))\), but \(G\) remains exponentially dimensional (*synthesis*). | Exact for the represented Hamiltonian after basis, CAP, trace and plateau/integral convergence; long complexes need long propagation. [10.1063/1.445581](https://doi.org/10.1063/1.445581), [10.1063/1.469053](https://doi.org/10.1063/1.469053), [10.1063/1.474109](https://doi.org/10.1063/1.474109) | Custom DVR/wave-packet programs | **Exact low-D reference; highest-value next implementation.** |
| Miller SCTST | Saddle/reactant data, Hessians, cubic and selected quartic derivatives; derivative generation and state enumeration dominate. [10.1063/1.430676](https://doi.org/10.1063/1.430676), [10.1021/acs.jctc.8b01286](https://doi.org/10.1021/acs.jctc.8b01286) | Local saddle expansion; misses long corner cutting and strongly varying transverse modes (*synthesis*). | `parsctst`/MultiWell | Competitor, especially for transverse anharmonicity. |
| Canonical RPI | \(P\) energies/gradients per path iteration and traditionally a Hessian per final bead. Dense algebra is \(O((Pd)^3)\); block-cyclic algebra is about \(O(Pd^3)\), with \(P\propto\beta\omega_{\max}\) (*synthesis*). [10.1063/1.4943866](https://doi.org/10.1063/1.4943866) | Leading semiclassical asymptotic; best well below crossover with one path and harmonic transverse fluctuations; nonuniform near crossover. [10.1080/0144235X.2018.1472353](https://doi.org/10.1080/0144235X.2018.1472353) | i-PI, DL-FIND/ChemShell | **Primary fair competitor**, not exact. |
| Microcanonical/DoS instanton | A temperature/energy family of instantons, stability parameters or transverse density of states, then energy integration. [10.1039/C6FD00119J](https://doi.org/10.1039/C6FD00119J), [10.1039/D2FD00063F](https://doi.org/10.1039/D2FD00063F) | Repairs canonical crossover behavior and rapidly changing transverse frequencies, but remains semiclassical. | Research implementations | Next competitor near crossover and for RRKM data. |
| RPI+PC | Standard RPI plus third and fourth PES derivatives along the path; naive tensors approach \(O(Pd^4)\), making directional contractions essential (*synthesis*). [10.1063/5.0300435](https://doi.org/10.1063/5.0300435) | Next \(\hbar\)-asymptotic term for transverse anharmonicity; multiple paths, bifurcations and a divergent asymptotic series remain possible. | No public code found | **Recommended next accuracy competitor.** |
| Kryvohuz instanton | Continuous orbit, energies/gradients and monodromy/stability information; PES calls scale with path nodes and dense stability algebra cubically with \(d\) (*synthesis*). [10.1063/1.3565425](https://doi.org/10.1063/1.3565425), [10.1063/1.4769195](https://doi.org/10.1063/1.4769195) | All-temperature semiclassical method; reported factors of about 1.5--2 against exact collinear results, not exact. | No maintained public implementation found | Historical competitor and monodromy comparison. |
| RPMD rate | Ring-polymer free-energy sampling plus real-time ring-polymer trajectories, \(O(P)\) forces per step times windows and trajectories (*synthesis*). [10.1063/1.1850093](https://doi.org/10.1063/1.1850093) | Exact for a parabolic barrier, approximate generally; coherence, resonances and recrossing matter. Deep tunnelling tends to underpredict symmetric and overpredict asymmetric barriers. [10.1063/1.1954769](https://doi.org/10.1063/1.1954769), [10.1063/1.3267318](https://doi.org/10.1063/1.3267318) | RPMDrate, i-PI components | Dynamics-inclusive competitor, not exact below 100 K. |
| Hele--Althorpe QTST/RPMD-TST | Positive-statistics \(t\to0^+\) ring-polymer flux with a cyclically invariant dividing surface. [10.1063/1.4792697](https://doi.org/10.1063/1.4792697) | Equals the exact rate only without recrossing of both the dividing surface and orthogonal surfaces. [10.1063/1.4819076](https://doi.org/10.1063/1.4819076) | RPMD implementations | Theoretical comparator and dividing-surface diagnostic. |
| Kästner/DL-FIND instanton | Energies, gradients and final bead Hessians; adaptive grids reduce low-temperature beads and sparse solves replace some dense stability algebra. [10.1021/ct100658y](https://doi.org/10.1021/ct100658y), [10.1063/1.3587240](https://doi.org/10.1063/1.3587240), [10.1021/acs.jctc.8b00565](https://doi.org/10.1021/acs.jctc.8b00565) | Same semiclassical limits as RPI. The cited papers do **not** establish an HVP-only prefactor. | DL-FIND/ChemShell | Important implementation baseline; adaptive-grid/sparse-solve ideas. |
| Pollak QTST | Symmetrized thermal flux and a local parabolic product projection. [10.1063/1.475665](https://doi.org/10.1063/1.475665) | Exact for the parabolic barrier; perturbative projection corrections work best above crossover, not as a deep-tunnelling oracle. [10.1063/1.476446](https://doi.org/10.1063/1.476446) | No general package identified | Local spectral/projection idea. |
| Centroid QTST | Centroid-constrained imaginary-time free energy and optional dynamical correction; sampling cost resembles ring-polymer statics. [10.1063/1.457242](https://doi.org/10.1063/1.457242) | Static centroid TST is not exact; a centroid surface can miss a non-centroid deep-tunnelling path (*synthesis*). | PIMD packages | Historical competitor, largely superseded by RPMD-TST. |
| MCTDH flux correlation | Global sum-of-products PES, coordinates, flux surface, primitive grids, SPFs, CAP and thermal-flux states. Coefficient storage is \(O(\prod_\kappa n_\kappa)\). [10.1002/wcms.87](https://doi.org/10.1002/wcms.87) | Numerically exact after basis/SPF/CAP/\(J\) convergence; exponential configuration growth is the limit, not low temperature itself. [10.1063/1.2189223](https://doi.org/10.1063/1.2189223), [10.1063/1.3304920](https://doi.org/10.1063/1.3304920) | Heidelberg MCTDH, Quantics | **Exact small-system reference.** |

## 2024--2026 developments

- Lawrence's uniform all-temperature instanton removes the ordinary
  crossover divergence at no higher formal cost than standard instanton
  theory. It assumes smooth collapse to the transition state, so bifurcating
  or first-order crossover branches still need separate treatment
  ([10.1063/5.0237368](https://doi.org/10.1063/5.0237368)).
- Numerically exact MCTDH rates with spatially varying friction map where RPI,
  RPMD and classical dynamics work; RPMD misses very-low-friction coherent
  tunnelling and RPI cannot reproduce every real-time dissipative regime
  ([10.1063/5.0216823](https://doi.org/10.1063/5.0216823)).
- Fourth-order semiclassical transmission corrections reproduce the exact
  thermal expansion through \(O(\hbar^4)\), and the fourth/second-order ratio
  is an internal error indicator
  ([10.1063/5.0211675](https://doi.org/10.1063/5.0211675)).
- LI-NEB plus GPR removes Hessians from path search and predicts most final
  bead Hessians, but it still constructs selected Hessians and has cubic GPR
  training cost
  ([10.1021/acs.jctc.5c00673](https://doi.org/10.1021/acs.jctc.5c00673)).
- New nonadiabatic RPI bridges Born--Oppenheimer and golden-rule limits but can
  require several separately optimized instantons
  ([10.1063/5.0279454](https://doi.org/10.1063/5.0279454)); near-barrier
  golden-rule instantons address nonconvex crossings
  ([10.1021/acs.jctc.5c01040](https://doi.org/10.1021/acs.jctc.5c01040)).
- RPI+PC adds cubic and quartic fluctuations as postprocessing and is the most
  direct 2026 accuracy competitor for this solver
  ([10.1063/5.0300435](https://doi.org/10.1063/5.0300435)).
- Nonadiabatic ImF instanton uses one path and removes unphysical zero-hop
  terms, but remains an approximate deep-tunnelling theory
  ([10.1063/5.0294049](https://doi.org/10.1063/5.0294049)).
- Projected-flux RPI extends tunnelling-splitting calculations to asymmetric
  wells and was checked against 1D/2D DVR calculations
  ([10.1063/5.0310667](https://doi.org/10.1063/5.0310667)).
- The 2026 ML-RPI manuscript proposes HVP/Lanczos prefactors but still forms
  Hessians in the implemented method; it is a preprint, not evidence of an
  existing matrix-free chemical-instanton code
  ([10.48550/arXiv.2602.16962](https://doi.org/10.48550/arXiv.2602.16962)).

## Implemented choice in this branch

The first implementation is the exact canonical transmission integral for the
one-dimensional symmetric Eckart barrier. Eckart's continuum transmission is
analytic, so this gives an independent exact quantum rate without a dense
Hamiltonian or Hessian
([10.1103/PhysRev.35.1303](https://doi.org/10.1103/PhysRev.35.1303)). The code
integrates

\[
\ln\kappa = \beta V^\ddagger +
\ln\int_0^\infty e^{-u}P(u/\beta)\,du
\]

with a nested midpoint ladder, a rigorous \(P\le1\) omitted-tail bound,
compensated summation, and a positive-summation roundoff bound. It uses the
same opacity-12 barrier family used to test semiclassical instantons
([10.1063/1.4996339](https://doi.org/10.1063/1.4996339)).

This was chosen ahead of a real-time propagator because it exposes rate
normalization errors before CAP, plateau, stochastic-trace, or propagation
errors can obscure them. It is exact only for this 1D barrier and therefore
does **not** certify the two-coordinate bound proton model or full CBE. The
bound proton model has coherent recurrences rather than an irreversible
flux-side plateau unless a bath or scattering boundary condition is added;
the distinction between coherent tunnelling dynamics and a thermal rate is
precisely why converged dissipative QuAPI and MST references specify the
Hamiltonian and boundary model
([10.1063/1.468244](https://doi.org/10.1063/1.468244),
[10.1063/1.445581](https://doi.org/10.1063/1.445581)).

The two compared scattering quantities now have one definition. With
\(\hbar=1\),

\[
kQ_r={1\over2\pi}\int_0^\infty e^{-\beta E}P(E)\,dE,\qquad
k_{\rm TST}^{\rm cl}Q_r={e^{-\beta V^\ddagger}\over2\pi\beta},
\]

so their ratio is the \(\kappa\) above. The surface uses
\(\omega_b=\sqrt{2V^\ddagger/(ma^2)}\) and
\(\alpha=2\pi V^\ddagger/\omega_b\); the benchmark constructs \(a\) from the
same mass, barrier, and crossover beta used by the orbit solver. Thus no
independent length, mass, \(\hbar\), or kelvin conversion remains
([10.1103/PhysRev.35.1303](https://doi.org/10.1103/PhysRev.35.1303),
[10.1063/1.430676](https://doi.org/10.1063/1.430676)).

The earlier comparison incorrectly used the molecular
\(k_{\rm inst}/k_{\rm QTST}\) expression
\(\ln\kappa_{\rm QTST}=\ln D_\parallel+\frac12\ln(2\pi B)-S\).
For a one-dimensional scattering reactant, division by the translational
partition removes the longitudinal primed determinant. The canonical
energy-saddle Jacobian also replaces the molecular path-norm factor; for the
Eckart orbit their ratio is \(1/\sqrt{b-1}\):
\[
\ln\kappa_{\rm scatter}
=\ln\kappa_{\rm QTST}-\ln D_\parallel
-\tfrac12\ln(b-1)
=\tfrac12\ln(2\pi B)-S-\tfrac12\ln(b-1).
\]
There are no transverse modes in one dimension. This converted expression
reproduces the analytic steepest-descent Eckart instanton
\[
\ln\kappa_{\rm SCI}=
\ln\!\left(2\sqrt{\pi\alpha/b}\right)
+{\alpha(b-1)^2\over b},\qquad b=\beta/\beta_c,
\]
within the orbit-derived numerical bar
([10.1063/1.4996339](https://doi.org/10.1063/1.4996339)).

The remaining exact-minus-semiclassical difference is not an unaccounted
normalization. At fixed opacity the thermal steepest-descent saddle approaches
the continuum endpoint \(E=0\) as temperature vanishes, while the exact
transmission obeys \(P(E)\propto E\) there. A uniform endpoint
correction is therefore required for exact prefactors at arbitrarily low
temperature; leading instanton theory still captures the growing tunnelling
exponent, so the relative error in \(\ln\kappa\) becomes small
([10.1063/5.0237368](https://doi.org/10.1063/5.0237368),
[10.1063/5.0302538](https://doi.org/10.1063/5.0302538)). The benchmark is
retained as an open normalization and endpoint-correction oracle, not marked
closed. Its measured record is `docs/measurements/exact-eckart-rate.md`.

On the updated cold-solver base, the chirped continuation gives the same
converted semiclassical result as stable shooting within \(1.1\times10^{-12}\)
at 50, 20, 10, and 5 K. Its median wall time is about six times lower at the
three coldest points. This is an implementation comparison, not a new
physical approximation; the serial measurements and derived bars are in
`docs/measurements/cold-eckart-rate.md`.

## Next competitor

Implement bead-extrapolated canonical RPI first, because it is the closest
independent implementation of the same leading semiclassical approximation
and has maintained workflows in i-PI/DL-FIND
([10.1063/1.4943866](https://doi.org/10.1063/1.4943866),
[10.1080/0144235X.2018.1472353](https://doi.org/10.1080/0144235X.2018.1472353)).
Then add the RPI+PC postprocessor through directional third/fourth derivatives,
without materializing full derivative tensors
([10.1063/5.0300435](https://doi.org/10.1063/5.0300435)). In parallel, the next
exact-reference feature should be matrix-free MST flux--flux propagation with
a deterministic low-rank thermal-flux basis, not a stochastic trace at the
requested \(10^{-7}\)-scale accuracy
([10.1063/1.474109](https://doi.org/10.1063/1.474109)).
