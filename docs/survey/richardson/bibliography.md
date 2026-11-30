# Richardson-group instanton bibliography, 2009–2026

Cutoff: 19 November 2026. Scope includes papers authored by Jeremy O.
Richardson that derive, implement, assess, or substantively apply instanton
theory. Closely connected group-lineage papers needed to define regimes that
the repository must match are in a separate table. The search combined the
Richardson-group publication page, the 2018 review bibliography, ETH and
institutional repositories, DOI searches by year and topic, and backward
citations in the 2024 and 2026 reviews/theory papers.

“No exact-QM number” means the paper did not provide, or this audit did not
verify, a numerical exact-quantum error. Experimental agreement and agreement
with another semiclassical method are not relabelled exact.

## Shared equations and terminology

These equations avoid repeating the full derivation in every application row.
Each row below identifies which specialization it uses.

### Adiabatic canonical rate

For a single Born–Oppenheimer surface,

\[
S[x]=\int_0^{\beta\hbar}
\left[\tfrac12\dot x^{\mathsf T}M\dot x+V(x)\right]d\tau,\qquad
M\ddot x=\nabla V(x),\qquad x(0)=x(\beta\hbar).
\]

The rate is obtained by steepest descent over the exact flux-correlation
expression: the position/time saddle is summarized in Eqs. (18), (27), and
(28) of the 2018 review, DOI
[10.1080/0144235X.2018.1472353](https://doi.org/10.1080/0144235X.2018.1472353).
The ring-polymer discretization is the stationary point of the bead action,
with the time-shift zero mode removed from the fluctuation product. The
finite-bead formula used by this repository is the 2009 expression discussed
in `crates/generic-pes-rate/THEORY.md`.

### Symmetric tunnelling splitting

The splitting comes from the ratio of off-diagonal and diagonal imaginary-time
propagators evaluated by steepest descent about a kink and a collapsed well.
The 2018 review gives the RPI formula in Sec. VII and the analytic quartic
example in Eqs. (108)–(112), DOI
[10.1080/0144235X.2018.1472353](https://doi.org/10.1080/0144235X.2018.1472353).
Multiple minima are assembled with a tunnelling matrix/graph.

### Golden-rule rate

\[
kZ_0={2\pi\over\hbar}\sum_{\mu\nu}
|\langle\nu|\Delta|\mu\rangle|^2
\delta(E_\mu-E_\nu)e^{-\beta E_\mu}.
\]

The continuous instanton joins a trajectory on each diabatic surface at two
hops. Position stationarity matches momenta; hopping-time stationarity makes
the segment energies equal. The exact energy integral is Eq. (3), the
sum-over-states rate Eq. (8), and the Green-function expression Eq. (11) in
DOI [10.1063/1.4932361](https://doi.org/10.1063/1.4932361). The discretized
two-surface action is Eq. (12), hopping-time curvature Eq. (24), and
ring-polymer rate Eq. (25) in DOI
[10.1063/1.4932362](https://doi.org/10.1063/1.4932362). In the inverted regime
one segment has negative imaginary time; the contour is obtained by analytic
continuation, not by replacing a duration with its absolute value.

### Microcanonical route

\[
k(\beta)Z_r={1\over2\pi\hbar}\int_0^\infty
P(E)e^{-\beta E}\,dE .
\]

The exact \(P(E)\) is Eq. (3), thermal transform Eq. (5), leading
semiclassical \(P_{\rm SC1}\) Eq. (11), and numerically integrated
all-temperature formula Eq. (19) in DOI
[10.1039/C6FD00119J](https://doi.org/10.1039/C6FD00119J). Later
density-of-states variants use a stationary-phase inverse Laplace transform
rather than an explicit state sum.

## Richardson-authored theory and methods

| Year | Paper and DOI | Regime and equation/stationary-phase content | Validation and verified accuracy |
|---:|---|---|---|
| 2009 | Richardson and Althorpe, “Ring-polymer molecular dynamics rate-theory in the deep-tunneling regime: Connection with semiclassical instanton theory,” [10.1063/1.3267318](https://doi.org/10.1063/1.3267318) | Canonical deep-tunnelling rate; periodic bead orbit on the inverted surface; optimal dividing-surface TST and Im-\(F\) connection. Uses the adiabatic equations above and a Gaussian fluctuation product with the phase mode omitted. | One-dimensional symmetric/asymmetric barriers. The abstract reports the qualitative RPMD trend—underestimate symmetric and overestimate asymmetric deep-tunnelling rates—but this audit did not recover a paper-local numeric error table; numeric accuracy **unverified**. |
| 2011 | Richardson and Althorpe, “Ring-polymer instanton method for calculating tunneling splittings,” [10.1063/1.3530589](https://doi.org/10.1063/1.3530589) | Symmetric-well splitting; open kink between degenerate minima, well and kink determinants, zero-mode collective coordinate, and graph extension. Equations are summarized by the splitting block above and the paper's steepest-descent path-integral derivation. | Quartic one-dimensional model and malonaldehyde. The 2018 review Table IV reproduces exact-QM errors of 6%, 13%, 35%, and 91% for its four barrier heights, and Table V gives molecular comparisons; DOI and locators: 2018 review, Tables IV–V. |
| 2012 | Richardson, *Ring-polymer approaches to instanton theory* (PhD thesis), [10.17863/CAM.16289](https://doi.org/10.17863/CAM.16289) | Archival derivations of the 2009 rate and 2011 splitting formulations, including saddle-point and fluctuation algebra. | Thesis consolidates the published model tests; it is not counted as an independent validation paper. |
| 2015 | Richardson, Bauer, and Thoss, “Semiclassical Green's functions and an instanton formulation of electron-transfer rates in the nonadiabatic limit,” [10.1063/1.4932361](https://doi.org/10.1063/1.4932361) | Golden-rule normal regime. Exact Eqs. (3), (8), (11) are reduced by semiclassical forbidden-region Green functions and position/energy steepest descent to two equal-energy trajectories joined into a periodic orbit. | Exact Airy Green function for a linear potential (Fig. 2), linear crossing and spin-boson/Marcus limits. No single aggregate exact-rate error verified. |
| 2015 | Richardson, “Ring-polymer instanton theory of electron transfer in the nonadiabatic limit,” [10.1063/1.4932362](https://doi.org/10.1063/1.4932362) | Practical golden-rule RPI. Eqs. (12), (24), and (25) give the split bead action, hopping-time curvature, determinant, and rate. The orbit has \(N_0\) beads on \(V_0\), \(N_1\) on \(V_1\), and is periodic only after the pieces are joined. | Analytic model plus a 12-dimensional system-bath example and bead convergence. Paper-specific exact-QM percentage **unverified**. |
| 2016 | Richardson, “Derivation of instanton rate theory from first principles,” [10.1063/1.4943866](https://doi.org/10.1063/1.4943866) | Flux-correlation derivation of the adiabatic rate; simultaneous steepest descent in dividing-surface coordinates and time produces the periodic orbit and fluctuation prefactor without taking Im \(F\) as a premise. | Theoretical equivalence/limits rather than a new numerical benchmark; no exact-QM number. |
| 2016 | Richardson, “Microcanonical and thermal instanton rate theory for chemical reactions at all temperatures,” [10.1039/C6FD00119J](https://doi.org/10.1039/C6FD00119J) | Microcanonical/all-temperature SC1/SC3. Eqs. (3), (5), (11), (17), and (19) define exact \(P(E)\), thermalization, instanton transmission, Kemble/parabolic uniformization, and numerical energy integration. | Symmetric Eckart and a multidimensional model; figures compare exact and semiclassical rates. Values were not extracted as a table, so numeric errors are **unverified**. |
| 2018 | Richardson, “Ring-polymer instanton theory,” [10.1080/0144235X.2018.1472353](https://doi.org/10.1080/0144235X.2018.1472353) | Comprehensive derivation/review of canonical rates, electron-transfer limit, and splittings; Eqs. (1)–(17) cover path/semiclassical/discrete kernels, Eqs. (18), (27), (28) the flux/time saddle, and Sec. VII splittings. | Tables IV–V provide exact-QM/experiment comparisons. Review limitation: ordinary instanton is not directly applicable to liquids (Sec. I and Conclusions). |
| 2018 | Richardson, “Perspective: Ring-polymer instanton theory,” [10.1063/1.5028352](https://doi.org/10.1063/1.5028352) | Perspective on the same canonical/splitting equations and computational landscape. | Review/perspective; no independent exact-QM number. |
| 2018 | Mattiat and Richardson, “Effects of tunnelling and asymmetry for system-bath models of electron transfer,” [10.1063/1.5001116](https://doi.org/10.1063/1.5001116) | Golden-rule normal regime on anharmonic asymmetric free-energy surfaces; derives asymmetric classical Marcus limit and compares it with the two-segment instanton. | System-bath models; the abstract reports comparisons over the studied asymmetry range and order-of-magnitude quantum effects, but exact numeric errors are **unverified**. |
| 2019 | Winter and Richardson, “Divide-and-Conquer Method for Instanton Rate Theory,” [10.1021/acs.jctc.8b01267](https://doi.org/10.1021/acs.jctc.8b01267) | Canonical prefactor algorithm. Recursively composes short-trajectory van Vleck determinants; Eq. (14) is the four-segment composition. | Three reactions on analytic, fitted, and on-the-fly PESs. Paper text reports well below 1% at 600 K and convergence of DaC4/DaC8 at 100 K; DOI 10.1021/acs.jctc.8b01267, results discussion of Fig. 4. These are numerical-method comparisons, not exact quantum rates. |
| 2019 | Vaillant, Thapa, Vaníček, and Richardson, “Semiclassical analysis of the quantum instanton approximation,” [10.1063/1.5123800](https://doi.org/10.1063/1.5123800) | Semiclassical analysis of the QI time saddle. Symmetric barriers join the two paths into an SCI orbit; asymmetric barriers can select a spurious low-energy path. | Symmetric/asymmetric Eckart barriers against exact quantum mechanics; abstract states order-of-magnitude QI errors for very asymmetric cases, but a numeric table value was not verified. |
| 2020 | Heller and Richardson, “Instanton formulation of Fermi's golden rule in the Marcus inverted regime,” [10.1063/1.5137823](https://doi.org/10.1063/1.5137823) | Analytic continuation of golden-rule instanton. One surface segment runs in negative imaginary time; high-\(T\) Eq. (18) gives classical golden-rule TST/Marcus, and spin-boson Eqs. (32)–(33) reduce to stationary phase. | 12-mode spin-boson and anharmonic predissociation models. Maximum relative error 0.1% for the predissociation model is stated in Sec. V B with Fig. 7. |
| 2020 | Heller and Richardson, “Semiclassical instanton formulation of Marcus–Levich–Jortner theory,” [10.1063/5.0013521](https://doi.org/10.1063/5.0013521) | Reduced instanton: anharmonic multidimensional subsystem treated by golden-rule instanton, harmonic bath integrated analytically. Marcus Eq. (13) and MLJ convolution are recovered as limits. | Model subsystems/baths; the abstract's “orders of magnitude” comparison lacks an equation/table locator in this audit and is therefore **unverified**. |
| 2020 | Jahr, Laude, and Richardson, “Instanton theory of tunneling in molecules with asymmetric isotopic substitutions,” [10.1063/5.0021831](https://doi.org/10.1063/5.0021831) | Equal-depth but unequal-curvature double wells. Generalizes the kink prefactor to an asymmetric tunnelling matrix element and combines it with zero-point mismatch in a two-level Hamiltonian. | One- and two-dimensional exact-QM models and full-dimensional malonaldehyde isotopomers; the abstract reports comparisons, but numeric errors are **unverified**. |
| 2021 | Fang, Winter, and Richardson, “Microcanonical Tunneling Rates from Density-of-States Instanton Theory,” [10.1021/acs.jctc.0c01118](https://doi.org/10.1021/acs.jctc.0c01118) | Microcanonical DoS method. Applies stationary phase to inverse Laplace transforms of instanton/reactant partition factors, avoids explicit state sums, then Boltzmann-averages to thermal rates. | Atom–diatom quantum scattering, Criegee experiment, and CH\(_3\)OH+OH with a prereactive complex. The abstract reports comparisons; numeric exact-QM errors are **unverified**. |
| 2022 | Lawrence and Richardson, “Improved microcanonical instanton theory,” [10.1039/D2FD00063F](https://doi.org/10.1039/D2FD00063F) | First-principles microcanonical prefactor that repairs rapidly varying transverse frequencies, recovers canonical instanton under energy integration, separable limit, and RRKM-like form. | Separable and nonseparable models plus thermal recovery. Numeric errors **unverified**. |
| 2022 | Ansari, Heller, Trenins, and Richardson, “Instanton theory for Fermi's golden rule and beyond,” [10.1098/rsta.2020.0378](https://doi.org/10.1098/rsta.2020.0378) | Review plus fourth-order bridge/superexchange instanton. Replaces an infinite bridge-state sum by a stationary multi-segment trajectory; also treats translation/rotation factors. | Three coupled quantum dots against benchmark quantum calculations; exact numeric errors **unverified**. |
| 2023 | Lawrence, Dušek, and Richardson, “Perturbatively corrected ring-polymer instanton theory for accurate tunneling splittings,” [10.1063/5.0155579](https://doi.org/10.1063/5.0155579) | Splitting RPI+PC. Eq. (19) is the post-Gaussian expansion, Eqs. (35)–(37) include the kink collective-coordinate Jacobian, and Eq. (42) gives \(\Delta_{\rm RPI+PC}=\Delta_{\rm RPI}[1+\hbar(\Gamma_1^--\Gamma_1^+)]\). | 1-D quartic, 2-D anharmonic model, and full-dimensional malonaldehyde. Table I text reports 0.3% error for the highest tested quartic barrier; abstract reports H-transfer error reduced from −11% to 2%. |
| 2024 | Richardson, “Nonadiabatic Tunneling in Chemical Reactions,” [10.1021/acs.jpclett.4c01098](https://doi.org/10.1021/acs.jpclett.4c01098) | Review of normal/inverted golden-rule instantons, spin crossover, conical intersections, and branch-point cases. | Review summarizes nitrene, thiophosgene, and singlet-oxygen experiment comparisons. It is not an independent referee. |
| 2025 | Zarotiadis, Lawrence, and Richardson, “Nonadiabatic ring-polymer instanton rate theory: A generalized dividing-surface approach,” [10.1063/5.0279454](https://doi.org/10.1063/5.0279454) | Arbitrary electronic coupling. Variational generalized dividing surface measures both nuclear and electronic flux and bridges golden-rule and Born–Oppenheimer instantons; several stationary instantons can contribute. | Exact rates for proof-of-principle model systems. Paper-local numeric error table **unverified**. |
| 2025 | Ye, Heller, Zhang, Richardson, and Fang, “Instanton Theory for Nonadiabatic Tunneling through Near-Barrier Crossings,” [10.1021/acs.jctc.5c01040](https://doi.org/10.1021/acs.jctc.5c01040) | Golden-rule nonconvex regime near a barrier; competing sequential and concerted paths require new saddle/contour handling. | Model systems against exact FGR calculations; the abstract reports comparisons, but numeric errors are **unverified**. |
| 2026 | Dušek, Lawrence, and Richardson, “Perturbatively corrected ring-polymer instanton rate theory rigorously captures anharmonicity and deep tunneling,” [10.1063/5.0300435](https://doi.org/10.1063/5.0300435) | Thermal RPI+PC. Eqs. (7)–(12) define spatial + temporal − reactant corrections; Eqs. (28a–c) give quartic/cubic/prefactor contractions. It is dividing-surface independent only after all pieces are summed. | Asymptotic Eckart test, analytic models, collinear H+H\(_2\) isotopologues against exact quantum rates. Exact table values **unverified** in this audit. |
| 2026 | Zarotiadis and Richardson, “Nonadiabatic ImF instanton rate theory,” [10.1063/5.0294049](https://doi.org/10.1063/5.0294049) | New Im-\(F\) nonadiabatic theory; designed to repair incorrect weak/strong-coupling limits of prior mean-field variants and examines high-\(T\) crossover. | Asymmetric and multidimensional models; the paper reports deep-tunnelling results and high-temperature limitations. Numeric errors are **unverified**. |
| 2026 | Fiechter, Laude, and Richardson, “Ring-polymer instanton theory for tunneling between asymmetric wells,” [10.1063/5.0310667](https://doi.org/10.1063/5.0310667) | Projected-flux correlation splitting for nondegenerate minima, where no ordinary periodic orbit connects the wells. | Exact one- and two-dimensional models and \(\alpha\)-fenchol experiment. Abstract reports accuracy similar to symmetric RPI; numeric errors **unverified**. |
| 2026 | Andreichev, Dušek, Meuwly, and Richardson, “High-Accuracy Molecular Simulations with Machine-Learning Potentials and Semiclassical Approximations to Quantum Dynamics,” [10.2533/CHIMIA.2026.292](https://doi.org/10.2533/CHIMIA.2026.292) | Review of transfer-learned/ML PESs with semiclassical dynamics, including RPI+PC. No new saddle formula. | Review/perspective; no independent exact-QM number. |

## Richardson-authored applications and implementation papers

These papers usually inherit the parent rate/splitting equations above.
“Equation” therefore records the implemented parent theory and any substantive
new model term.

| Year | Paper and DOI | Regime/equation | Systems and referee |
|---:|---|---|---|
| 2011 | Richardson, Althorpe, and Wales, “Instanton calculations of tunneling splittings for water dimer and trimer,” [10.1063/1.3640429](https://doi.org/10.1063/1.3640429) | Symmetric splitting RPI plus graph-theory assembly of multiple permutation-inversion paths. | Water dimer/trimer pathways; experimental splitting patterns. Better agreement for deuterated clusters is attributed to neglected transverse anharmonicity; no exact-QM number verified. |
| 2013 | Richardson *et al.*, “Investigation of Terahertz Vibration–Rotation Tunneling Spectra for the Water Octamer,” [10.1021/jp311306a](https://doi.org/10.1021/jp311306a) | Splitting RPI and tunnelling matrix \(W\), described after Eq. (1). | Full-dimensional \(S_4\)/\(D_{2d}\) octamers and 1.4-THz spectroscopy; predicted splittings below experimental resolution. |
| 2016 | Richardson *et al.*, “Concerted hydrogen-bond breaking by quantum tunneling in the water hexamer prism,” [10.1126/science.aae0012](https://doi.org/10.1126/science.aae0012) | Splitting RPI plus permutation-inversion network and nuclear-spin/symmetry assignment. | Water-hexamer rotational spectra; quantitative exact-QM error not applicable/verified. |
| 2016 | Beyer *et al.*, “Quantum Tunneling Rates of Gas-Phase Reactions from On-the-Fly Instanton Calculations,” [10.1021/acs.jpclett.6b02115](https://doi.org/10.1021/acs.jpclett.6b02115) | Canonical RPI implemented in Molpro with on-the-fly energies, gradients, and bead Hessians. | H+CH\(_4\); Table 3 gives instanton/MCTDH/RPMD/CVT rates. At 250 K the text preceding Table 3 says CBE-MCTDH is about 20% below WWM, but surfaces differ, so this is not a pure instanton error. |
| 2017 | Richardson, “Full- and reduced-dimensionality instanton calculations of the tunnelling splitting in the formic acid dimer,” [10.1039/C6CP07808G](https://doi.org/10.1039/C6CP07808G) | Symmetric splitting RPI with systematic mode inclusion. | Four isotopomers; exact reduced-dimensional results where available and experiment. The full-dimensional result is reported within about 20% of experiment in the abstract and Conclusions. |
| 2017 | Fang *et al.*, “Simultaneous Deep Tunneling and Classical Hopping for Hydrogen Diffusion on Metals,” [10.1103/PhysRevLett.119.126001](https://doi.org/10.1103/PhysRevLett.119.126001) | Surface canonical instanton plus classical hopping; broad-top barriers can support simultaneous mechanisms and invalidate a single local crossover picture. | Hydrogen diffusion barriers on metals; DFT/application study, no exact-QM error verified. |
| 2017 | Karandashev *et al.*, “Kinetic isotope effects and how to describe them,” [10.1063/1.4996339](https://doi.org/10.1063/1.4996339) | Review/comparison of SCI, QI, isotope ratios, on-the-fly and fitted PES calculations. | H+H\(_2\), H+CH\(_4\), malonaldehyde; exact quantum dynamics comparisons. Numeric errors should be read from paper tables; not transcribed here. |
| 2018 | Laude, Calderini, Tew, and Richardson, “Ab initio instanton rate theory made efficient using Gaussian process regression,” [10.1039/C8FD00085A](https://doi.org/10.1039/C8FD00085A) | Local GPR PES around the canonical instanton, including Hessian information and rotational invariance; converged to the on-the-fly RPI rate. | H+CH\(_4\) benchmark and full-dimensional H+C\(_2\)H\(_6\) at UCCSD(T)-F12b/cc-pVTZ-F12. Exact-QM rate error not claimed; referee is converged on-the-fly instanton. |
| 2019 | Litman, Richardson, Kumagai, and Rossi, “Elucidating the Nuclear Quantum Dynamics of Intramolecular Double Hydrogen Transfer in Porphycene,” [10.1021/jacs.8b12471](https://doi.org/10.1021/jacs.8b12471) | Canonical RPI combined with path-integral simulation to resolve stepwise/concerted transfer. | Porphycene experiment and first-principles PES; exact-QM number unverified. |
| 2020 | Laude *et al.*, “Calculations of quantum tunnelling rates for muonium reactions with methane, ethane and propane,” [10.1039/D0CP01346C](https://doi.org/10.1039/D0CP01346C) | GPR-assisted ab initio canonical instanton. | Mu/H + methane, ethane, propane; experiment and MCTDH for Mu+CH\(_4\). The abstract reports agreement except the anomalously fast 300-K Mu+propane measurement; numeric errors unverified. |
| 2020 | Fang *et al.*, “Origins of fast diffusion of water dimers on surfaces,” [10.1038/S41467-020-15377-8](https://doi.org/10.1038/S41467-020-15377-8) | Ab initio canonical instanton for donor–acceptor exchange on Pd(111), alongside classical barriers on a wider surface set. | Water monomer/dimer diffusion on metal, salt, and oxide surfaces; Pd(111) experiment is the application referee. The paper identifies tunnelling-assisted dimer diffusion below 40 K (Results discussion of Fig. 4); no exact-QM error. |
| 2021 | Sahu, Richardson, and Berger, “Instanton calculations of tunneling splittings in chiral molecules,” [10.1002/JCC.26447](https://doi.org/10.1002/JCC.26447) | On-the-fly splitting RPI with MP2 and coupled-cluster single-point corrections. | H\(_2\)X\(_2\), HSOH, S\(_2\)Cl\(_2\); generally same order as prior values, with the S\(_2\)Cl\(_2\) exception discussed in Sec. 4. Not an exact-QM validation set. |
| 2021 | Heller and Richardson, “Spin Crossover of Thiophosgene via Multidimensional Heavy-Atom Quantum Tunneling,” [10.1021/JACS.1C10088](https://doi.org/10.1021/JACS.1C10088) | Inverted golden-rule instanton with on-the-fly multireference perturbation theory; one segment travels backward in imaginary time. | Thiophosgene lifetimes/experiment. Review DOI 10.1021/acs.jpclett.4c01098 reports a room-temperature tunnelling factor about 600 and a predicted \(^{12}\)C/\(^{13}\)C KIE 2.3; source locator: review discussion around Fig. 7 and Table 1. |
| 2022 | Heller and Richardson, “Heavy-Atom Quantum Tunnelling in Spin Crossovers of Nitrenes,” [10.1002/ANIE.202206314](https://doi.org/10.1002/ANIE.202206314) | Normal-regime golden-rule instanton with double-hybrid DFT and multireference coupling/electronic structure. | Two cryogenic matrix-isolation nitrenes; rates and KIEs compared with experiment. Exact-QM number not applicable. |
| 2023 | Nandi *et al.* including Richardson, “Ring-Polymer Instanton Tunneling Splittings of Tropolone and Isotopomers using a \(\Delta\)-Machine Learned CCSD(T) Potential: Theory and Experiment Shake Hands,” [10.1021/JACS.3C00769](https://doi.org/10.1021/JACS.3C00769) | Splitting RPI on a \(\Delta\)-ML correction from DFT to near-CCSD(T), including heavy-atom corner cutting. | Tropolone isotopomer spectroscopy; experiment is the referee. No exact-QM error verified. |
| 2023 | Fang, Heller, and Richardson, “Competing quantum effects in heavy-atom tunnelling through conical intersections,” [10.1039/D3SC03706A](https://doi.org/10.1039/D3SC03706A) | CI extension of golden-rule instanton with a two-point correlation/geometric-phase factor. | Bis(methylene)-adamantyl cation and model benchmarks. Table 2 discussion reports near-order-of-magnitude tunnelling enhancement at room temperature, while geometric phase reduces the rate by a factor 2 at room temperature and 4 at 150 K; these are mechanism factors, not exact-QM errors. |
| 2024 | Ansari, Heller, Trenins, and Richardson, “Heavy-atom tunnelling in singlet oxygen deactivation predicted by instanton theory with branch-point singularities,” [10.1038/S41467-024-48463-2](https://doi.org/10.1038/S41467-024-48463-2) | Branch-point-dominated golden-rule/ISC instanton with multireference electronic structure. | Singlet oxygen in water; abstract reports a pathway 27 orders faster than classical MECP and H\(_2\)O/D\(_2\)O KIE about 20 in agreement with experiment. These are abstract-located application numbers, not exact-QM errors. |
| 2024 | Fang *et al.*, “Robust Gaussian Process Regression Method for Efficient Tunneling Pathway Optimization: Application to Surface Processes,” [10.1021/ACS.JCTC.4C00158](https://doi.org/10.1021/ACS.JCTC.4C00158) | Transformed-coordinate GPR optimizer and mixed internal/Cartesian descriptor for condensed-phase and surface instanton paths; accelerates path location rather than changing the rate equation. | Eleven instanton optimizations in three representative systems; abstract says ab initio optimization becomes comparable in expense to classical TST. Exact-QM rate error is not claimed. |
| 2025 | Manae and Richardson, “Temperature-Dependent Mechanistic Control of Nonadiabatic Tunnelling in Triplet Carbenes,” [10.1002/ANIE.202503066](https://doi.org/10.1002/ANIE.202503066) | Competing sequential adiabatic/ISC and concerted hydrogen-transfer–intersystem-crossing instantons; rates are summed/compared as distinct stationary mechanisms. | Three triplet carbenes in matrix-isolation experiments; the mechanism switches with temperature. Exact-QM error is not applicable. |

## Closely connected regime-defining work without Richardson as author

These are included because the requested comparison explicitly spans the
Lawrence interpolation/uniform line and because they define fair referees.

| Year | Paper and DOI | Why it belongs in the gap study |
|---:|---|---|
| 2019 | Lawrence, Fletcher, Lindoy, and Manolopoulos, “On the calculation of quantum mechanical electron transfer rates,” [10.1063/1.5116800](https://doi.org/10.1063/1.5116800) | Interpolates golden-rule and Born–Oppenheimer rates at arbitrary coupling; validated against 1-D exact scattering and spin-boson HEOM. It is a two-endpoint interpolation, not a single NRPI orbit. |
| 2020 | Lawrence and Manolopoulos, “A general non-adiabatic quantum instanton approximation,” [10.1063/5.0009109](https://doi.org/10.1063/5.0009109) | Arbitrary-coupling flux-correlation saddle; reduces to Wolynes in the golden-rule limit and projected QI in the adiabatic limit; exact 1-D scattering referee. |
| 2020 | Ranya and Ananth, “Multistate ring polymer instantons and nonadiabatic reaction rates,” [10.1063/1.5132807](https://doi.org/10.1063/1.5132807) | Mean-field and mapping-variable multistate RP instantons over adiabatic-to-nonadiabatic model couplings. It is an important comparator, but the 2026 n-Im-\(F\) paper explains why earlier mean-field forms do not have the correct golden-rule limit. |
| 2024 | Lawrence, “Semiclassical instanton theory for reaction rates at any temperature,” [10.1063/5.0237368](https://doi.org/10.1063/5.0237368) | Uniform crossover theory. Eq. (47) gives the Bleistein uniform pair and Eq. (51) the multidimensional multi-orbit result, joining modified parabolic-barrier and ordinary instanton rates with erfc terms. |
| 2025 | Zhang *et al.*, “Accelerating Instanton Theory with the Line Integral Nudged Elastic Band Method and Gaussian Process Regression,” [10.1021/ACS.JCTC.5C00673](https://doi.org/10.1021/ACS.JCTC.5C00673) | Independent GPR/LI-NEB implementation benchmarked on gas-phase proton transfer and molecular splittings. It is a fair algorithmic comparator for surrogate path optimization, not a new rate regime. |

## Coverage cautions

- Richardson's 2013 nonadiabatic RPMD and 2014 nonoscillatory-flux papers are
  important precursors but are not instanton methods, so they are not counted
  as core implementations.
- The surface/condensed-phase rows do not show that ordinary instanton theory
  treats liquids. The 2018 review explicitly says rough liquid free-energy
  landscapes violate the isolated steepest-descent saddle assumption.
- “Machine learning” can mean a local GPR accelerator or a global
  \(\Delta\)-ML PES. Reproducing the parent instanton result validates the
  surrogate, not the instanton approximation against exact quantum dynamics.
- Nuclear-spin effects enter the interpretation of permutation-inversion
  splitting patterns in water clusters. No Richardson paper located in this
  audit derives a separate nuclear-spin instanton action.
