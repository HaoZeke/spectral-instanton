# Global coherent-channel error enclosure and weighted inertia on CCI H3
Private research, 11 December 2026. This continuation uses exactly the CCI finite-domain scattering grid of the earlier response-enriched operator work. It distinguishes a numerical error enclosure within a specified discrete model from a physical-accuracy or IEEE interval certificate. No source repository changes.

## 1. Why the unweighted inertia condition fails, and a sharper certificate

For real symmetric H and PSD W define L(E)=H−EI−iW. Let P be a real orthonormal retained channel basis, Q an orthonormal complement, with blocks S=P^T LP, B=Q^T LP, D=Q^T LQ. Assume S invertible and K=D−BS^-1 B^T. Real part of K is Hermitian (for complex symmetric K, its Hermitian part equals elementwise real part). If Herm(K)≥γI then the omitted resolvent has ||K^-1||≤1/γ, without requiring a small absolute ||S^-1||.

A uniform floor D_Re≥gI and criterion Re(BS^-1B^T)≺(g−γ)I is too pessimistic on the physical CCI model. With p=2412 retained DOF, 12 enriched channels × 201 slices, the unweighted Haynsworth count failed at all 17 trial energies E0 through .045 Ha. Even 16 channels only passes six low-energy sample points. The fix is to retain **the entire positive block-diagonal transverse metric**, not its smallest eigenvalue.

Let A_j=Q_j^T h_j Q_j, where h_j=T_y+V restricted to slice j; longitudinal T_x is PSD with the fourth-order Dirichlet stencil. In exact arithmetic

    D_Re(E) >= A(E) = direct_sum_j A_j − E I.

For gamma such that M=A(E)−γI ≻0, define J0=[[Re S, Im S], [Im S, −Re S]], F=[Re B, Im B]. Because S is complex symmetric, J0 anticommutes with the complex structure; if nonsingular its inertia is (p,p,0), eigenvalues are ± singular values of S. Its inverse is [[Re S^-1, −Im S^-1], [−Im S^-1, −Re S^-1]]. Consequently Re(BS^-1 B^T)=F J0^-1 F^T. Let

    J = J0 − F^T M^-1 F.                                    (1)

If J has inertia (p,p,0), J0≥J and the symmetry imply J0 is nonsingular. Applying Haynsworth's inertia additivity to the real symmetric bordered matrix [[M,F],[F^T,J0]], either eliminating M or J0, proves M−F J0^-1 F^T ≻0. Therefore Herm(K)≥γI. This is a sharper sufficient condition than uniform g; weighted Gram is sparse block-banded and computed slice by slice. Reference for inertia additivity: Haynsworth, Linear Algebra Appl. 1968, https://doi.org/10.1016/0024-3795(68)90050-5. Prior primal-dual reduced basis output bounds e.g. https://doi.org/10.1137/090760271; the application to coherent reactive transmission with transverse physical metric is the development here.

Physical CCI: full domain 11,692 DOF; m=6 transverse seed, k=12 enriched rank per slice retained p=2,412. Physical gap lower bound g(E)=.0590795900333−E. In contrast to uniform metric, weighted inertia passes all 17 energies, with bisected certified gamma close to physical gap and gamma=.01281119 at E=.045. These are binary64 numerical inertia counts. No fitted physical parameter.

## 2. Whole energy interval, not merely sampled gap checks

For fixed P/Q and energy-independent H,W, B and transverse A_j are independent of energy. On a panel [Ec−δ,Ec+δ], use M_min=A(Ec+δ)−γI. Set J_c=J0(Ec)−F^T M_min^-1 F. Since J0(E)−J0(Ec)=diag(−(E−Ec)I,+(E−Ec)I), its norm ≤δ. If both J_c−δI and J_c+δI have inertia (p,p,0), the actual J(E) is at least J_c−δI because the weighted Gram at E is no larger than the endpoint Gram. It therefore has at least p positive eigenvalues, while J(E)≤J0(E) and the latter has ± symmetry and at most p positive eigenvalues. Hence J0(E) is nonsingular and J(E) also has at least p negative eigenvalues, exactly p of each. (The plus-shift test is redundant for the exact theorem, useful as a diagnostic.) Thus (1) holds across the panel, composition certifies the entire energy window. This proof permits refining panels only where shift checks fail. It does not prove the energy quadrature accuracy of P(E).

Starting from the entire physical interval [0.009932133502545301, 0.045] Ha, gamma fixed by half the positive global high-mode gap at the maximum energy, .007039795016649739 Ha, 155 accepted dyadic panels from 618 sign checks (309 tested panels, including rejected splits). Entire interval covered, no failed cells. Smallest width 2.14037e-6 Ha, largest 5.47935e-4 Ha; 40.47 s single-thread Python/C++ process while other calculations ran. This is a proof conditional on valid inertia signs, not a full directed-rounding interval implementation. The fixed basis is exactly the earlier all-channel reduced model, not the separate hybrid below.

## 3. Global transmission residual, including lead optics

Write transmission for real optical factors F_J (normalized with sqrt(2W)) as T=F_R^T L^-1 F_L. Retained reference T0=(P^T F_R)^T S^-1(P^T F_L). Let x_J=S^-1P^T F_J, r_J=Q^T F_J−B x_J. Then block inverse and reciprocity give the exact optical correction

    T−T0 = r_R^T K^-1 r_L.                                    (2)

The omitted source term Q^T F_J is essential; an arbitrary projection of CAP ports cannot be silently removed. For approximate U_J≈K^-1 r_J, define e_J=r_J−KU_J. Bilinear primal-dual correction C=r_R^T U_L+U_R^T r_L−U_R^T K U_L; exact remainder T−T0−C=e_R^T K^-1 e_L. (No conjugate on reciprocity transpose; norms still Hermitian.) Thus

    ||T−(T0+C)||_F <= ||e_R||_F ||e_L||_F / gamma = rho,
    ||T||_F² in [||T0+C||_F²−2||T0+C||_F rho−rho²,
                  ||T0+C||_F²+2||T0+C||_F rho+rho²].

Intersect lower bound with zero. Corrected center is for error enclosure only, not assumed itself a passive model. The original Galerkin T0 remains passive. Full discrete integral enclosure follows by positive quadrature weights; continuum/CAP/grid error separate.

### Exact wing elimination reduces port size without ignoring omitted sources

In the molecular calculation the CAP absorber has thousands of physical source rows. Full-resolution Schur elimination of exterior wings produces exactly the smaller interface factors. Partition physical x slices at +/-30 (2.4 bohr), retaining the entire two-slice interface on each side (no omitted CAP source: all optical ports belong to P). Outside each interface, full original grid and CAP are retained and eliminated exactly. For right wing L_w and interface coupling C_w, Z=L_w^-1 C_w, Sigma=C_w^T Z, F=2 Im_H Sigma=2 Z* W_w Z. Compute real PSD factor by SVD of stacked Re/Im of sqrt(2W_w) Z, keeping all 112 rows. Left wing by reflection. The interior Hermitian part receives self-energy supported entirely in P, so D_Re lower bound and B coupling remain valid with the weighted metric. Interior physical dimension 3,536, retained 918, omitted 2,618, full boundary interfaces 112. Hybrid Galerkin result differs from earlier all-slice projected result, but (2) encloses the full original model on the common physical domain, so we can directly compare **the earlier all-slice result** against that interval. No direct optical source or bypass loss in exterior, and no need to solve all exterior CAP source columns. Cut position is an experimental split, not a fitted physical constant or mandatory algorithm setting.

An alternative positive optical factor recursion carries QR-compressed rectangular square roots along exact wing elimination. For A_i=H_i−E−iW_i−Sigma_{i−1}, Z_i=A_i^-1 C_i, and Y_{i−1}*Y_{i−1}=2 Im Sigma_{i−1}, set stack X_i=[sqrt(2W_i) Z_i; Y_{i−1} Z_i] and let Y_i be the thin QR R factor. Then Y_i*Y_i=2 Im Sigma_i. No rank drop is needed. This is exact factor propagation without subtracting nearly equal imaginary parts, with 8-energy comparison to direct sparse LU and direct Gram. See optical-wing.json. 

### Output-directed low-rank residual certificate

All interface directions are retained in T0. Rather than arbitrary truncation of CAP channels, factor r_L=U diag(s) V*, use symmetry for r_R. Keep first j singular directions with a tail bound. If r_L,k=R_k V_k*, then (by submultiplicative norms on each omitted term)

    ||r_R^T K^-1 r_L − r_R,k^T K^-1 r_L,k||_F <= 2 s1 sqrt(sum_{i>k} s_i²)/gamma.

Choose minimal rank satisfying half the requested amplitude error budget (error allocation, not a physical constant) and add this tail bound to the post-iteration residual radius. Retain full T0 optical matrix in the output. Correct only rank columns of R_k with preconditioned global GMRES using Frobenius inner product, matrix-free K actions via sparse D/B and factored S, exact D sparse factor as preconditioner in this experiment. Under reflection, U_R and e_R are reflected U_L/e_L. Each K action needs one retained S solve for each of the rank residual directions. The true reference P(E) is not used to select rank, gamma or stopping; only the approximate T0 norm, input tolerance and algebraic bound. The corrected trace center is compared against archived independent full Schur reference only afterward. The current exact D factor and full wing solve are intentionally conservative, making certification more expensive than simply solving original low-dimensional grid. Target for high-dimensional TT/HPC is cheap gapped D preconditioning and shared shift bases; do not claim certificate speedup yet.

## 4. Complete discrete thermal-rate enclosure, not a sample or fixture

481/481 independent full-grid transmission probabilities lie inside the conditional residual intervals. Maximum relative pointwise enclosure radius 9.88798e-8, corrected-center observed error ≤1.45638e-9. All source ports are present in the retained reference; residual compression uses only 1 direction at 229 energies, 2 at 214, 3 at 38. Global GMRES takes 2 iterations at 196 points, 3 at 267, 4 at 18. No refusal; minimum omitted-resolvent gap .007039795 Ha. Positive Simpson quadrature yields the following six rate intervals. Relative error bound on the original fast all-slice response-enriched result uses the interval endpoints, without the reference. Relative errors are normalized to the lower endpoint when constructing the bound.

| T (K) | Original fast result | Discrete full-grid enclosure center | Absolute radius | Relative radius | Bound on original relative error |
|---:|---:|---:|---:|---:|---:|
|172|.0144661934047|.0144662663510|1.747e-10|1.208e-8|5.055e-6|
|180|.0248282884742|.0248283990266|2.765e-10|1.114e-8|4.464e-6|
|200|.0857303504967|.0857306460854|7.667e-10|8.944e-9|3.457e-6|
|250|1.01225125974|1.01225356230|5.545e-9|5.478e-9|2.281e-6|
|300|6.06040273675|6.06041323964|2.385e-8|3.935e-9|1.737e-6|
|340|18.1981291734|18.1981557069|6.046e-8|3.322e-9|1.462e-6|

All six independent full-grid reference rates lie inside these intervals. The worst-case bound 5.05459e-6 is just 0.238% looser than the actual previous worst error 5.04259e-6. This certifies the fast model relative to the finite-domain discrete reference under the arithmetic assumptions, rather than simply comparing it to a full solve. It still uses full boundary wing elimination and exact high-block factor as preconditioner; certification took 175.75 s total, versus original 1.54 s and earlier full direct reference 34.26 s, with other jobs running intermittently. **Certification overhead is not competitive at this small dimensionality.** The practical contribution is a tight observable-directed enclosure and 1–3 residual columns independent of number of physical ports; real performance gains need replacing high direct factors with gap-controlled matrix-free TT/multilevel preconditioning or reusing energy shifts. The exact positive optical QR wing algorithm tested at eight energies was 1.4–2× faster than sparse-LU port construction in that sample (not integrated into the 481-run); full self-energies match ≤1e-14 relative and flux Gram ≤4.835e-14. Future implementation should use it to reduce overhead.

## 5. Floating-point inertia audit

Unpivoted band LDL evaluates signs quickly, but counting floating pivots alone is not a machine certificate. Independently reconstruct the represented matrix from computed L,D in 80-bit long double, bound each dot product forward error by conservative gamma_m (IEEE nearest, no exceptional underflow/overflow of nonzero terms at these scales), and bound spectral residual by row-sum norm. With shifts ±s greater than residual bounds, computed factors for J−sI and J+sI lie below and above J respectively in Loewner order. If both have p positive and p negative pivots, J has the same inertia. This yields a verified sign for the **represented binary64 assembled matrix**, not for the exact projection/physical inputs before assembly. Eight representative actual hybrid energies pass both shifted checks, largest residual bound 1.251e-13. Code uses wide dot residual with conservative error envelope; need audit rounding assumptions, bound assembly/mass metric/FD/PES basis errors, interval optical factor residual and full floating transfer before claiming end-to-end rigorous IEEE certificate. Panel and full 481 counts remain numerical, not separately wide-verified at every point.

## 6. Stronger comparison class

Beyond i-PI, WISE (Jozwiak, Rahman, Tscherbul, 2026), https://arxiv.org/html/2601.01159v2, DOI https://doi.org/10.1126/sciadv.aef1257, derives a quadratic channel-scaling iterative solver for a *single incoming S-matrix column* with closed-channel resonances, demonstrated He+CO and CO+N2. Its contour spectral regularization is useful inspiration for guaranteed defect correction near resonances. Distinct from whole reactive thermal trace and from instanton; no same-problem performance claim. Prins–Tscherbul R-dependent basis truncation, https://arxiv.org/abs/2511.22045, reports 15–30× propagation speedup in different nonreactive systems and error regimes. Both are stronger operator comparisons than merely standard dense coupled-channel or old GP-LI path search. Compare equal trace and state-to-state accuracy at actual molecular dimension, not point count or abstract O() alone.

## Reproduction

Use the prior CCI response-enriched archive or this standalone package, original Fortran retrieved using `setup.sh` and pinned SHA256 as before. `c++ -O3 -shared -fPIC inertia.cpp -o inertia.so` and `c++ -O3 -shared -fPIC inertia_verify.cpp -o inertia_verify.so`. Then `OPENBLAS_NUM_THREADS=1 python global_cci.py 6 12 [weighted]`; `python global_cci.py 6 16`; `python energy_panels.py`; `python hybrid_full_ports.py 12 30 0 15 50 100 150 250 350 480`; `python hybrid_certificate.py 12 30 all`; `python thermal_enclosure.py`; `python verify_inertia.py`; `python optical_wing.py`. All source scripts, records, sample data included except POTLIB Fortran source (fetched and checked); no source repo changes. Full hybrid and compressed variants included so future optimization can compare residual effects and walltime.
