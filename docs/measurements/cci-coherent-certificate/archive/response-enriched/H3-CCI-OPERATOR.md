# Molecular H3 CCI: positive operator Goswami factor, spectral jets and exact isotope reuse
2026-12-11. Private research/reference code; no upstream changes. Full finite-model calculations, not merely build tests.

## Provenance and scientific target

Original POTLIB source: https://comp.chem.umn.edu/potlib/src/H3/cci.f, SHA256 63c7b99ff21a4245168c2121d35d8fc0e4ae97f6cd4dace790ed0080dfd122ba. Source identifies the Mielke–Garrett–Peterson JCP 116, 4142 (2002) CCI surface, energies relative to classical H+H2 minimum, distances bohr. Not BKMP or BH. Compiled original Fortran with GCC 14.2.0; the source is fetched by setup.sh rather than redistributed. The published independent comparator is Dušek–Lawrence–Richardson, JCP 164 024104 (2026), DOI https://doi.org/10.1063/5.0300435, preprint with supplementary tables https://arxiv.org/html/2509.01454v1#A2. Rates below are collinear, cm/(molecule s); not full 3D molecular dynamics. Published exact references use sinc-DVR flux correlation, whereas this independent reference uses outgoing Green functions.

## 1. Analytic derivative jets without steps, and spectral stationary paths

For ordered collinear bond lengths r1,r2, r3=r1+r2. Orthogonal COM-free coordinates x=(r1-r2)/sqrt(6), y=(r1+r2)/sqrt(2) have mass m_X in both dimensions. With rho_i=exp(-beta(r_i-2)), rho3=e^(-2beta)rho1 rho2. Every symmetric polynomial monomial in the source collapses exactly to a two-variable exponential polynomial. Group coefficients by exponent pair; derivative multipliers in x,y are simply [-beta sqrt(6)(i-j)/2]^p [-beta sqrt(2)(i+j)/2]^q. Compose the remaining London, damped, reciprocal, square-root and exponential terms in the total-degree four Taylor coefficient algebra. This is analytic differentiation of the original fit, not double finite differences or numerical fitted constants. Local analytic jets are valid in r_i>0.72 bohr (the branch used by the actual orbit). At all orbit nodes both bonds >1.4 bohr.

Original compiled Fortran vs independent collapsed long-double polynomial evaluation: 256 random bond pairs in [1.2,4.2]^2, worst absolute PES difference 3.82e-11 Hartree. All 15 derivatives through degree four vs independent complex Cauchy quadrature (257 test geometries, radius .08, 16^2 angles): worst fourth derivative discrepancy 3.31e-11 in physical-coordinate units. Taylor jets took .057 s vs Cauchy 1.35–1.53 s (23–27x on this analytic fixture; not a generic PES or electronic structure speedup). Taylor algebra avoids a numerical derivative radius. No interval roundoff proof.

H atomic mass 1837.152647 a.u.; saddle x=0,y=2.48504543, V=0.0153011011549 Ha, unstable frequency before mass weighting .2932589244; crossover 343.85593563 K, matching published 343.86. Stationary orbit continuation uses the fundamental cosine amplitude as a continuation coordinate and solves for thermal period as an unknown. Reaction-reflection symmetry: x odd cosine modes, y even. At beta=2 beta_c, harmonic degree 15 action S=23.0466344514; degree 31 S=23.04663255516; degree 63 S=23.046632555157. Residual of projected equation 5.4e-14 in unweighted action-gradient units. Degree-31/63 agreement 7.3e-12 in action. The spectral orbit seeds the independent bead saddle optimizations. High-order derivative and fluctuation/convergence errors are separate from path-action accuracy.

## 2. All NLO contractions and normalization; isotope scaling theorem

Fixed equal-split path integral is pinned at the two x=0 crossings; no phase zero mode remains. We retain signed split-time scalar plus all spatial variables in the local action log-jet. Exact block conditional Wick reductions avoid constructing global cubic/quartic tensors. Formula for leading rate:
A=|v_L v_R|/(8 pi) dt^{-N} |det H_x|^{-1/2},
k0= A sqrt(2 pi / S_tt) exp(-S)/Zr0, hbar=1.
Here v_L,v_R are the sums of adjacent arc crossing momenta divided by dt; S_tt is the positive real-time curvature, obtained from sign-corrected scalar Schur complement of the imaginary split-time derivative. Local kinetic and potential normalization derivatives and flux derivatives are included in the joint Gaussian jet. One negative joint mode, no negative spatial modes. 32/64-node independent dense Wick check agrees within floating-point residuals. Reactant oscillator derivatives evaluated analytically from the H2 singlet curve; translational reduced mass 2m/3, stretch m/2. The continuum first correction follows from harmonic covariance G(t):
Gamma_r = -beta V'''' G(0)^2/8
          + beta (V''')^2 G(0)^2/(8 V'')
          + beta (V''')^2 int_0^beta G(t)^3 dt/12.
No truncated vibrational levels for LO. The exact quantum scattering denominator uses converged lowest asymptotic vibrational levels; the negligible tail isn't rigorously enclosed here.

**Uniform isotope reuse:** Let m_B=a² m_A for every atom, beta_B=a beta_A and set mass-weighted path q_B=a q_A at fixed normalized imaginary-time parameter. Then S_B=a S_A, the same physical stationary orbit and all potential derivatives in physical coordinates can be reused. Upon scaling Gaussian fluctuations by a^{-1/2} in physical coordinates (and using normalized split time), coefficient of perturbation order n scales a^{-n}. This follows term by term from each Gaussian contraction introducing 1/a and each action vertex introducing a. All orders, not just first. The harmonic reactant oscillator frequencies scale 1/a, and beta omega remains constant. For collinear bimolecular rates, translational Zr0 scales sqrt(a), numerator prefactor scales a^{-1/2}, hence k0,B=a^{-1} k0,A exp[-(a-1) S_A]. The precise translational power changes with dimensionality; the action and normalized jet scaling do not. Does not apply when different atoms have different mass ratios. Reuse one orbit, derivative ledger, and Gaussian contraction for the entire uniformly mass-scaled family.

Numerical results at beta=2 beta_c. N=1024 (finite bead, H path residual 7.7e-13, spatial Morse index0, split joint index1):
| Isotope | T (K) | k0 | k1 | k1c | independently computed outgoing rate | published DVR rate |
| H |171.92797| .00794508 | .01135223 | .01219945 | .01439973 | .0144 |
| D |121.61815| 4.06747e-7 | 5.30134e-7 | 5.50893e-7 | 6.20646e-7 | 6.22e-7 |
| T |99.38478| 2.27132e-10 | 2.83436e-10 | 2.91029e-10 | 3.14335e-10 | 3.16e-10 |

Reference first-order/cumulant rates are close to the literature but not identical (for H, published .01128/.01209; D .5274/.5474e-6; T 2.821/2.895e-10). The remaining small correction discrepancy (~0.8–1% rate) should be resolved before claiming equation-by-equation reproduction; continuum vs finite ring reactant correction or convention may matter. The physical error remains substantial: leading -44.8%,-34.5%,-27.7%; cumulant NLO -15.3%,-11.2%,-7.4%. NLO is not full physical solution.

The 128/256-node second-order Richardson extrapolation gives H k0=.007940862 (0.053% vs 1024), Gamma=.42897514 (0.032% vs 1024), k1c=.012195507 (0.032% vs 1024). This is observed convergence, not a validated remainder enclosure. The 1024-node local joint contraction took .57 s, build .32 s, and total ~1.85 s after spectral seed on one CPU/one BLAS thread, computing all isotopes from shared contraction. No claim of measured production or i-PI runtime comparison.

## 3. A real molecular falsification: unresummed uniform NLO not sufficient

The entire spectral orbit family was continued to beta/beta_c=5.2876; 29 direct double-time joint log-jets give microcanonical A0 and A1. No fitted derivative or Eckart shape. Saddle QNF through degree four (unweighted coordinates) has A=2.712168126, B=-5.348620852, C=-.2086458471, D=-1.584158283 (ordering included). Boundary constants A0top=.0136756782, A0p_depth=-6.37681176, A1top=-.428053948. Local endpoint A1 h_eff/A0=-.7303 for H; deeper microcanonical expansion becomes negative. The previously validated matched scalar asymptotic method on analytic curved potentials fails for physical H3: negative thermal rate 180–260 K, at 300 K LO 22.2025, NLO 7.11468 versus published exact 6.06, residual +17.4%; 340 K NLO 26.7425 vs18.2, +46.9%. Near endpoint results persist after coarsening family interpolation. This is a genuine counterexample to claiming the generic uniform NLO asymptotic is numerically sufficient at physical molecular masses. NO clamp or empirical magic constants. Reject scalar approximation as the operator-level answer in this regime. Full positive channel dynamics rather than truncated transverse-energy Taylor expansions is required. It doesn't invalidate formal small-h asymptotics.

## 4. Positive channel operator, exact finite-domain sparse/Schur scattering

Take real Hermitian grid H and disjoint positive absorber matrices W_L, W_R. Define A=H-E I-i(W_L+W_R). Exact finite-model outgoing Green G=A^{-1}. Cumulative reaction probability P=||sqrt(2 W_R) G sqrt(2 W_L)||_F² >=0. This remains a coherent operator (channel interference retained before squaring), not a scalar factor. Eliminating the left and right grids gives center A_c=H_c-E-Sigma_L-Sigma_R where Sigma_R=C_R^T A_R^{-1}C_R and Sigma_L similarly. Optical identity
Sigma_R-Sigma_R^*=2i C_R^T A_R^{-1}W_R A_R^{-*}C_R,
so F_R=2 Im Sigma_R >=0; likewise F_L. Therefore the identical transmission trace is
P=||F_R^{1/2} A_c^{-1} F_L^{1/2}||_F².
Derive from direct block inverse cross Green and CAP factors. A_c-A_c^*=-i(F_L+F_R); the general scattering matrix built from both channel factors is unitary in exact arithmetic. Thus singular values of transmission <=1, and rank bounds apply. Exact in finite model, not automatically a continuum CAP error certificate.

Implementation uses 4th-order centered kinetic FD with two-neighbor blocks, groups two x slices and eliminates outward to a 3-slice symmetric center. Keep y only where PES below specified cutoff and geometrically allowed, validate cutoff variation; no periodic FFT artifact. Reflection symmetry halves half-domain recurrence. Fourth-order stencil coefficients derived from Taylor cancellation: diag per dimension 5t/2, +-1 -4t/3, +-2 t/12 (t=1/(2m dx²)). Independent full-domain sparse LU and all 382 CAP input columns at dx=.15 (1818 grid variables) agree with center Schur result at E=.014,.020,.032 to relative 2.4e-14. Channel positivity numerical eigenspectrum tiny negative below 2e-17 due to IEEE roundoff.

**Critical numerical result:** at H T=180,200,250,300,340 K, dx=.08, Vcut=.16, L=8, 481 energy samples:
0.0248284,0.0857306,1.0122536,6.0604132,18.1981557.
Published exact .0248,.0856,1.01,6.06,18.2; deviations <=0.23% on these five rounded-reference comparisons. At dx=.1, L8, Vcut=.13:
.02484169,.08580648,1.01355824,6.06838977,18.22084216.
L8→10 at fixed dx=.1,Vcut=.13 changes rates at most 0.0015%; 481→961 energy nodes max relative change 2.9e-6. Raising Vcut .13→.16 modest changes (~0.26% at lower temperatures); record as finite grid/cutoff sensitivity. Second-order dx=.05, L8,Vcut=.13 gave .02559013,.08792499,1.03087734,6.14879231,18.42693714; fourth-order dx=.1 is substantially more accurate with 2666 half-domain DOF vs 10862, 481-energy times ~8 vs26 s although other jobs ran in parallel, not a controlled performance ratio. For exact quantum reference at beta=2 beta_c, H/D/T deviations from rounded published rates <0.6%, reported above. D/T use one mesh each (dx .07/.06), need independent finer validation for a continuum claim. At high T exact reference comparison limited by their rounded values. Energy interval starts at independent asymptotic quantum ground vibrational level; fixed Emax=.045 in tests, tails tiny for this temperature range. Need explicit tail/roundoff/absorber/domain validation for strict certificate.

## 5. Channel compression without modifying the coherent dynamics

For PSD F_L, F_R choose spectral factors F_L=F_{L,k}+F_{L,tail}, each PSD; same for R. Let G=A_c^{-1}, P_k=tr(F_{R,k} G F_{L,k} G*). Expand three omitted positive terms. Combining the L-tail with full R, then the R-tail with retained L,
0 <= P-P_k <= ||G||² [tr(F_L,tail)||F_R|| + tr(F_R,tail)||F_L||].
This is an observable-specific tail criterion, not ad hoc channel count or modifying self energy. If bound <= eps P_k, relative error to full <= eps. All center self energies remain intact. No arbitrary rank cutoff; rank driven by desired numerical accuracy. Can avoid full inverse in production using certified s_min or norm estimator bounds. Also general optical factor propagation: for a block A_i=D_i-E-iW_i-C^T A_{i-1}^{-1} C, define G_i=A_i^{-1}. If Q_{i-1} Q_{i-1}*= -2 Im A_{i-1}, then Q_i=[sqrt(2W_i), C^T G_{i-1} Q_{i-1}] has Q_i Q_i*= -2 Im A_i. Compress columns with retained/residual PSD factors; positive discarded error propagates as M R M*, M=C^T G. This supplies a route to avoid tiny imaginary-part differences and use batched factorizations, but current numerical trace compression keeps full self energies. Full production timing including low-rank Schur compression remains future work.

Actual H3 center dimension 96, dx=.1,L8,Vcut=.13. At 8 sampled energies .011-.024, rank1 both sides suffices for relative requested 1e-6, conditional discarded norm bound ~3e-14 to 4.2e-13; at .030,.035 rank2. Reconstructed trace differs by <=2.5e-16 relative in source-detection fixture; not interval-certified. Largest transmission singular <=.999904 below first excited channel. Final center solve RHS count falls 96→1 or2 (48–96x fewer RHS), but not equivalent to 48–96x total solver speed; eliminating slabs is still dominant. Low-rank channels arise naturally from open vibrational physics; no hardcoded scalar ansatz.

The Goswami factor can now be defined relative to LO as the positive thermal transmission trace normalized by base rate using identical reactant convention. At matched H/D/T beta=2 beta_c total G = 1.81241,1.52588,1.38393; cumulant NLO times nonperturbative residual gives residual 1.18036,1.12662,1.08008. Decomposition compositional, not independent ad hoc factors. The positive operator is the real scientific route beyond a scalar fit. Precise comparison to i-PI requires same PES, isotope, observables, constraints, error targets and oracle counts. This is a quantum comparator for collinear molecular system, not a measured i-PI wall-clock benchmark or proof of performance at high dimension.

## Reproduce

Install gfortran, gcc, Python (NumPy 2.3.5, SciPy 1.17.0, SymPy 1.14.0, mpmath). Run setup.sh in this folder to fetch/check pinned original potential and build. Set OPENBLAS_NUM_THREADS=1. Run:
- python provenance_check.py; python analytic_jet.py
- python orbit_cauchy.py (independent derivative reference), or python orbit.py (analytic derivatives)
- python molecular_rate.py 32 64 128 256 512 1024
- python endpoint.py; python family.py; python uniform.py
- python cap_scattering.py .05 8 4.5 .13 .03 481
- python cap4.py .1 8 4.5 .13 .03 481
- python cap4.py .08 8 4.5 .16 .03 481
- python isotope_scattering.py D .07 8 4.5 .13 .03 481
- python isotope_scattering.py T .06 8 4.5 .13 .03 481
- python sparse_check.py; python compress.py
JSON results and logs included. These are private reference algorithms, not edits to the solver or manuscript and not a substitute for independent author validation.

Additional refinement: H dx=.065, L8, Vcut=.16 (481 energies) gives rates at 172,180,200,250,300,340 of .014440910,.024786750,.085603671,1.011156712,6.055350020,18.185344223. The .08→.065 maximum relative shift is .176%, supporting the quoted benchmark agreement but not certifying continuum error.
