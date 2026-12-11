# Response-enriched passive channels for a nonperturbative Goswami factor
11 December 2026. Private supplementary research, no repository changes.

## Numerical advance

The CCI collinear H3 molecular test established that scalar uniform NLO becomes negative in parts of the physical-temperature range. A positive coherent transmission operator fixes that physical representation, but final-trace low-rank truncation alone leaves expensive full transverse Schur elimination. This research reduces the **whole transverse Hamiltonian**, not simply the terminal RHS count.

Original CCI PES source https://comp.chem.umn.edu/potlib/src/H3/cci.f, SHA256 63c7b99ff21a4245168c2121d35d8fc0e4ae97f6cd4dace790ed0080dfd122ba. The physical comparison uses the same fourth-order finite-difference CAP domain and same PES as the earlier independent quantum-grid reference (see H3-CCI-OPERATOR.md). dx=.08 bohr, L8, CAP start4.5, Vcut=.16 Ha, CAP strength .03 Ha, 481 points E0 through .045 Ha. Six temperatures 172,180,200,250,300,340 K. Reference thermal rates .01446626635,.02482839903,.08573064609,1.01225356235,6.06041323985,18.19815570738 cm/(molecule s). Direct full repeat matches archived rates at printed precision and takes 34.2614 s (one BLAS thread, same process/domain). Basis setup and energy evaluation included in all reduced solve timings; common domain/PES assembly excluded equally. Timings sequential within each ladder, not a separately controlled GPU or i-PI benchmark. The reference is finite-domain numerical, not continuum-exact; earlier grid/CAP comparison gave ~0.2% approximation to published rounded quantum references, DOI https://doi.org/10.1063/5.0300435.

## Representation

Write the finite system A(E)=T_x+T_y+V-E-iW. For an x-slice j, solve the real transverse eigenproblem h_j U_j = U_jΛ_j with h_j=T_y+V(x_j,y) and Dirichlet restriction. Longitudinal stencil links slices through discrete overlap J_{ij}; include every retained cross overlap exactly: C_ij=t_ij U_i^T J_ij U_j. A direct sum of local columns defines an orthonormal global isometry P, and H_r=P^T H P, W_r=P^T W P. This is a Hermitian Hamiltonian plus passive absorber, not a fit of reaction probabilities. Exact complex-symmetric block elimination and center optical factors are unchanged in form. Local eigenfunction bases/sector coupling are long-established in scattering (e.g. https://ora.ox.ac.uk/objects/uuid%3Ac208375d-8004-453e-bea8-a80a7688b835); neither Galerkin channel contraction nor sector decomposition is itself novel. The new development here is the specific response-enriched and residual-directed operator route for the Goswami-factor pipeline, with strong molecular finite-domain evidence.

Let U_j=[U_l,U_h]. Closed modes far above the collision energy are still forced by changes in the low eigenbasis across slices. Pure eigenvalue ordering misses this. At each j form the one-hop response matrix

    X_j(E*) = (Λ_h+T_x,jj-E*)^-1 [t_{ji} U_{h,j}^T J_{ji} U_{l,i}]_{i~j}.

Choose E*=E0 (ground vibrational threshold). Enrich U_l with U_h times leading left singular vectors of X_j. Keep the original H and W projected into the enriched basis, including all cross couplings between enriched modes. The singular values give the optimal Euclidean rank-truncation residual for this local response (Eckart–Young). Unlike an isolated Schur approximation, the final solve is an actual global Galerkin projection, so retained modes propagate coherently. No empirical weight, clipping, or transmission-rescaling parameter. Initial seed rank can be set deterministically, retaining every transverse mode below Emax, plus the response directions. On the present domain maximal count is 5; m=5 guarantees discarded real high-block spectral gap at least 0.0057685552 Ha over all energies because T_x is positive semidefinite. Use rank ladders to test convergence; no full rate certificate has yet been established for a rank threshold. The m=6/4/2 alternatives are explicit sensitivity experiments, not fitted constants claimed universal.

### Algebraic guarantees

For the excluded block D=H_QQ-E-iW_QQ, with Hermitian real part >=gI, ||D^-1||<=1/g by Cauchy–Schwarz. For real C and real orthonormal V spanning a response approximation, let Z=V(V^T D V)^-1 V^T C, R=C-DZ. Complex symmetry implies V^T R=0 and

    Σ-Σ_r = C^T D^-1 C - C^T Z = R^T D^-1 R,
    ||Σ-Σ_r||_2 <= ||R||_2²/g.

Proof: expand (DZ+R)^T D^-1 (DZ+R), with cross terms zero by orthogonality. The Schur correction also preserves passivity exactly because using C=DZ+R and Z*R=0 gives Im_H Σ_r=Z* W_QQ Z>=0. For real SPD D the residual identity is stronger: 0<=Σ-Σ_r<=R^T R/g in Loewner order. These statements apply to a common Galerkin subspace, not independently fitted columns; approximate inverse errors may violate passivity otherwise. Exact rational 2x2 complex SymPy check included. For shift interval if D(E*) is real SPD and |E-E*|<g*, D(E)^-1 = Σ_{n>=0} (E-E*)^n D(E*)^{-(n+1)}. A deterministic expansion of the response basis follows by including resolvent moments, with geometric tail bounded using g*. For larger intervals use several shifts determined by the gapped bound. This is a future opportunity rather than a tested full-interval certificate.

A local Schrödinger sector eigenbasis at the reaction coordinate is just a small-dimensional carrier. In a general curved reaction path, use the collective mass-metric normal projector and include connections/metric, genuine high-dimensional transverse tensor/TT operators rather than dense grids. A global rigorous full-rate control must propagate residual through the high-block coupling, include the optical source corrections and direct omitted-sector bypass, then bound the resolvent near resonances and thermal quadrature. The local bound is not a proof of the entire rate error. In particular, projecting out an energetic closed channel can be grossly wrong despite formally closed channels, because virtual transitions alter tunneling. Overlap response enrichment targets that mechanism.

## Controlled comparison of complete thermal calculation

Full half-domain lead 5761 degrees of freedom; center 170. Relative thermal error across six temperatures, relative weighted L1 spectrum error an additional cancellation-resistant measure. The comparison measures the finite-model reduction error, separate from continuum or PES error.

| Method | Seed | Retained/slab | Lead DOF | Max thermal rel. error | Max weighted spectrum error | Total s | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| pure transverse | 1 | 1 | 99 | 0.616 | 0.625 | .471 | 72.7 |
| pure transverse | 6 | 6 | 594 | 0.0911 | .0912 | .756 | 45.3 |
| pure transverse | 12 |12|1188 | .00749 | .00755 | 1.409 |24.3|
| pure transverse | 16 |16|1584 | .00209 | .00211 |2.311|14.8|
| pure transverse | 24 |24|2376 | .000399 |.000434|4.677|7.33|
| local closed Schur closure | 8 | 8 |784 | .00565 | .00567 |4.588|7.47|
| local closed Schur closure |12|12|1176|.000137|.000473|7.866|4.36|
| response enriched |4|8|792|.000464|.000543|1.060|32.3|
| response enriched |5|9|891|.000279|.000285|1.070|32.0|
| response enriched |5|11|1089|6.53e-6|1.09e-5|1.313|26.1|
| response enriched |5|13|1287|2.97e-7|5.35e-6|1.618|21.2|
| response enriched |6|12|1188|5.04e-6|5.60e-6|1.423|24.1|
| response enriched |6|16|1584|4.09e-9|3.60e-7|2.123|16.1|

The same lead dimension 1188 with ordinary eigenbasis has 0.749% thermal error versus 0.000504% with response basis, an approximately 1486-fold improvement at essentially equal runtime. At 16 channels ordinary eigenbasis still has .209% error; response basis reaches 4.09e-9 relative integrated error but larger 3.60e-7 weighted spectral difference, so do not claim uniform pointwise error. At 8 enriched channels accuracy comparable to 24 pure modes, ~4.4x less reduced solve time. Fixed physics seed count 5 also gives robust results at 9/11/13. No claim of blanket quantum or i-PI performance, only same finite CCI reference, no fit to Eckart. This actually reduces Schur blocks and all energy solves, unlike earlier terminal trace compression.

The local closed closure deliberately drops high-high interslice links, retains low-high couplings and eliminates local high states exactly; it is passive but not necessarily better at fixed cost. Tested and rejected as primary carrier: it required more time than global response-enriched basis at comparable error. Keep it as diagnostic, not a new default.

## Local certificate test

On all 101 positive x slices and 9 energies from E0 to Emax, same seed m=5, evaluate direct auxiliary local SPD closed Schur subtraction independently from residual formula. At total ranks 9,11,13,16: max relative local Schur errors 6.38e-5,1.58e-7,1.18e-8,1.37e-11; max relative analytic upper bounds 8.71e-5,3.89e-7,2.51e-8,2.49e-11. Residual identity agrees ~1.6e-15 and the maximum numerical Loewner violation ~1.2e-15 relative (roundoff), not a validated IEEE interval. This supports deterministic error-controlled low-order response, not a thermal global bound. The full operator high gap is valid in exact finite discretization, but actual residual for full high-high interaction must be evaluated or certified rather than replacing it by the local test.

## Reproduction

Use prior `h3-cci-operator-evidence.zip` archive or these included scripts; original Fortran not redistributed. Run setup.sh to fetch/check/compile original POTLIB surface, single BLAS thread. `python channel_projection.py`, `python local_closed.py`, `python enriched_channels.py`, `python enriched_threshold.py`, `python local_certificate.py`, `python schur_symbolic.py`. `fd4-.08-8-4.5-.16-.03-481.json` is the prior direct molecular reference. Full repeat in `channel_projection.py` verifies same rates and produces same-process reference timing; later runs use recorded timing, thus not an isolated repeated speed benchmark. All scripts use the same archived domain/parameters. 
