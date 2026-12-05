# Pulse-shaping maps

Base: `e6574bb656104a5a1cf0f618ae5394032cd8d795` (`develop`).

`crates/spectral-instanton/src/pulse.rs` holds three arcsinh fits and a
truncation diagnostic. `PulseBasis::LinearChirp` calls `chirp::fitted_map`.
`PulseBasis::WkbChirp` refits `(θ*, σ)` from kinetic-density moments.
`PulseBasis::OptimalControl` continues from that map by a two-parameter
Gauss–Newton fit of the upper-half spectral tail. The exported jet is
`SpectralTailJet`. It is not the Khaneja propagator iteration. The cold
solver does not call this module, so the default cold path is unchanged.

## Citations

D. Goswami and W. S. Warren, *J. Chem. Phys.* **99**, 4509–4517 (1993),
[doi:10.1063/1.466050](https://doi.org/10.1063/1.466050).

D. Goswami and W. S. Warren, *Phys. Rev. A* **50**, 5190–5196 (1994),
[doi:10.1103/PhysRevA.50.5190](https://doi.org/10.1103/PhysRevA.50.5190).

J. S. Melinger, S. R. Gandhi, A. Hariharan, D. Goswami, and W. S. Warren,
*J. Chem. Phys.* **101**, 6439–6454 (1994),
[doi:10.1063/1.468368](https://doi.org/10.1063/1.468368).

B. M. Goodson, D. Goswami, H. Rabitz, and W. S. Warren, *J. Chem. Phys.*
**112**, 5081–5090 (2000),
[doi:10.1063/1.481062](https://doi.org/10.1063/1.481062).

Debabrata Goswami, *Phys. Rev. Lett.* **88**, 177901 (2002),
[doi:10.1103/PhysRevLett.88.177901](https://doi.org/10.1103/PhysRevLett.88.177901).

Debabrata Goswami, *Phys. Rep.* **374**, 385–481 (2003),
[doi:10.1016/S0370-1573(02)00480-5](https://doi.org/10.1016/S0370-1573(02)00480-5).

N. Khaneja, T. Reiss, C. Kehlet, T. Schulte-Herbrüggen, and S. J. Glaser,
*J. Magn. Reson.* **172**, 296–305 (2005),
[doi:10.1016/j.jmr.2004.11.004](https://doi.org/10.1016/j.jmr.2004.11.004).

None of those papers defines the half-period arcsinh cosine map in
`chirp.rs` or the two-parameter spectral fit in `pulse.rs`.

The recurrence field in Goodson, Goswami, Rabitz, and Warren is the
orbit-modulated basis closed in `orbit-modulated-basis.md`. This module
does not build that basis. The exact-WKB uniform correction closed in
`exact-wkb-uniform.md` is a different object, and this module does not add
it. `odd_wkb` is unchanged. The fixed-width chirp measured in
`lowt-scaling-negative.md` is not this fit and is not restored.

## Why an exact cosine expansion requires pulse-shaped chirping

Expanding a low-temperature bounce `q(τ)` in exact cosines `cos(k θ)` of the
uniform angle `θ = 2π τ / β ∈ [0, π]` is limited by complex singularity
pinching: a barrier-crossing kink `q(τ) ~ tanh((τ − τ*) / τ_0)` with core
timescale `τ_0 ~ ω_b^{-1}` has complex poles at `τ − τ* = ±i(π/2) τ_0`. In
the uniform angle `θ`, the strip of analyticity shrinks as
`η = (π² / β) τ_0 = O((β ω_b)^{-1})`, so `|c_k| ∝ exp(−η k)` and `K = O(β ω_b)`.

In `pulse.rs`, along a classical bounce with kinetic density
`ρ(τ) = |q̇(τ)|² ∝ sech⁴((τ − τ*) / τ_0)`, the unweighted first-order
participation width in `LinearChirp` is
`w_1 = (∫ ρ dτ)² / ∫ ρ² dτ = (35 / 18) τ_0 ≈ 1.944 τ_0 > (π / 2) τ_0`,
which places the arcsinh branch point outside the nearest kink pole. Using
the second-order participation width
`w_2 = (∫ ρ² dτ)² / ∫ ρ⁴ dτ = (1287 / 980) τ_0 ≈ 1.313 τ_0`, the geometric
WKB extrapolation in `WkbChirp`,
`w_WKB = w_2² / w_1 = (18 · 1287²) / (35 · 980²) τ_0 ≈ 0.887 τ_0 < (π / 2) τ_0`,
places the arcsinh branch point strictly inside the kink pole and widens the
analyticity strip in the warped phase `φ`, while `ρ(τ)⁴` centroid weighting
locks `θ*` onto the barrier crossing.

## Deformed-cosine + hyperbolic schedules and Euclidean action / path metric (`chirped_hill.rs`)

In optical pulse shaping (Goswami 1993, 1994, 2002, 2003; Melinger et al.
1994; Goodson et al. 2000), an exact sinusoidal phase modulation has rigid
curvature at its extrema and zero second derivative at its inflection points,
coupling the sweep rate across resonance to the turnaround in the wings.
`crates/spectral-instanton/src/chirped_hill.rs` implements the Euclidean
half-period analogue `ChirpSchedule::DeformedCosineSinh` (`ChirpSchedule::goswami`),
composing the deformed harmonic phase
`ϑ(u) = u − (δ_1 / π) sin(π u) − (δ_2 / (2π)) sin(2π u)` (`|δ_1| + |δ_2| < 1`)
with the hyperbolic sweep `τ(ϑ) = T_half sinh(α ϑ) / sinh α` on `u ∈ [0, 1]`.
Because `ϑ'(0) = 1 − δ_1 − δ_2` and `ϑ'(1) = 1 + δ_1 − δ_2`, choosing
`δ_1 + δ_2 > 0` matches the barrier core step `J(0) = τ_core = π√3 / ω_ref`
with a strictly smaller hyperbolic exponent `α` than an undeformed
`BarrierSinh` sweep (`δ_1 = δ_2 = 0`), while the second harmonic `δ_2 > δ_1`
compresses both turning points (`u = 0` and `u = 1`) relative to mid-transit
(`u = 1/2`) and lowers the global Jacobian aspect ratio `J_max / J_min`.

Under `τ = τ(u)` with `J(u) = dτ/du > 0`:
- **Euclidean action and virial identity**:
  `S_half[Q] = T_kin[Q] + V_pot[Q] = ∫_0^1 [|Q'(u)|² / (2 J(u)) + J(u) V(Q(u))] du`,
  with `V_pot[Q] − T_kin[Q] = ½ β (∂S/∂β)|_{Q(u)}` and abbreviated half-action
  `W_half[Q] = 2 T_kin[Q] = ½ B`.
- **Euler–Lagrange Christoffel drift**:
  `R_u(u) = −(Q'(u) / J(u))' + J(u) ∇V(Q(u)) = −Q''(u)/J(u) + (J'(u)/J(u)²) Q'(u) + J(u) ∇V(Q(u)) = J(u) R_τ(u)`,
  where `+(J'(u)/J(u)²) Q'(u)` is the 1D Riemannian affine-connection drift force.
- **Feynman path integral and metric congruence**:
  Comparing the fluctuation path integral around `q_cl` against the reference
  harmonic path integral on the same nonuniform Trotter time partition
  `Δτ_j = J(u_j) Δu` cancels the local Wiener measure factors
  `∏_j (2π ħ Δτ_j)^{−D/2}` identically and induces the physical-time Gram
  matrix `G = I_D ⊗ G_{1D}` with `(G_{1D})_{ij} = ∫_0^1 J(u) φ_i(u) φ_j(u) du`.
  Symmetric whitening `H̃ = G^{−1/2} A G^{−1/2}` preserves the Morse index by
  Sylvester's law of inertia, and deflating zero modes (`deflate_zero_modes > 0`
  in `ChirpedHillConfig`) removes the physical-metric zero mode of `H̃` using
  `ln det H̃_0 = ln det A_0 − D ln det G_{1D}`.

## Chirped GP kernels, DLPack interchange, and HPC scaling (`chirped_kernel.rs`, `dlpack.rs`, `hpc.rs`)

### 1. Goswami chirped GP kernels (`chirped_kernel.rs` and `gpridge.instanton.chirped_kernel`)

- **`ChirpedPathHessianKernel` (Rust) / `ChirpedPathHessianGP` (Python `gpridge.instanton`)**:
  Replaces the uniform circle cosine coordinate `cos(2π τ / β)` in `PathHessianGP`
  with the Goswami chirped coordinate `ξ(τ) = cos(π u(τ))` where
  `u(τ) = τ⁻¹(τ)` is the inverse of `ChirpSchedule::goswami`. Because
  `ξ(τ)` stretches the `O(τ_0)` barrier kink into an `O(1)` interval on
  `ξ ∈ [−1, 1]` while preserving exact bounce reflection symmetry, the GP
  covariance remains stationary across the kink at arbitrarily low temperature.
  On the `T_half = 18.0` (`β = 36`, `ω_ref = 2`) Pöschl–Teller bounce kink
  `W(τ) = 4 − 6 sech²(τ)` with only `11` training nodes:
  - Uniform cosine kernel: `max |W_GP(τ) − W(τ)| = 3.9320 × 10⁰` (misses the barrier kink).
  - Goswami chirped kernel: `max |W_GP(τ) − W(τ)| = 3.1061 × 10⁻⁵` (`1.266 × 10⁵×` accuracy improvement).
- **`ChirpedPhaseSpaceKernel` and `ChirpedGpPes<O>`**:
  Kink-anisotropic metric-warped joint Energy–Gradient–Hessian SE cokriging
  kernel with exact 2nd-, 3rd-, and 4th-order Fréchet polynomial blocks
  (`cov_e_hform`, `cov_grad_hform`, `cov_hh_form`), analytical 4th-order
  trace-curvature variance `Var[Tr(A H(q))]`, and closed-form Bayesian
  quadrature `chirped_action_bayesian_quadrature` for the posterior mean and
  variance of the chirped potential half-action
  `S_V = ∫_0^1 J(u) V(Q(u)) du`, yielding a metric-weighted active-learning
  acquisition score `w_m J(u_m) √Var[V(Q(u_m))]`.

### 2. Zero-copy DLPack (`dlpk`) and `scimap` ecosystem bridges (`dlpack.rs`)

- Zero-copy `dlpk::DLPackTensor` (`DLManagedTensorVersioned`, DLPack 1.0 ABI)
  export and view import for `PesDeriv` (`PesDerivDlpack`), chirped Lobatto
  trajectories (`ChirpedOrbitDlpack`), and `readcon_core::types::ConFrame`
  atomistic trajectories (`con_frames_to_dlpack` / `dlpack_to_con_frames`).
- Minimum-image periodic unwrapping and spatial neighbor sparsity via
  `minimage::Cell`, `linkcell::pairs_within`, and `rgsaddle::SparsityPattern`
  (`chirped_periodic_sparsity`).
- Direct `eindir_core::{Objective, Gradient, DifferentiableObjective}` and
  `rgmin::Solver` (`L-BFGS`, `FIRE 2.0`, `Newton-PCG`) bridges for the chirped
  Euclidean half-action (`ChirpedActionObjective`, `chirped_action_solver_step`).

### 3. Hybrid `MPI + OpenMP + Rayon` strong and weak scaling (`hpc.rs`, `si-hpc-scaling`)

`chirped_cosine_hill_hpc` and `chirped_temperature_ladder_hpc` combine runtime
`MPI` (`libmpi.so` OpenMPI/MPICH or deterministic in-process multi-rank execution)
with `OpenMP` (`omp_set_num_threads`) and scoped `Rayon` thread pools while
preserving `THREAD_POLICY = "serial"` when `ranks == 1 && threads == 1` and
guaranteeing bit-exact IEEE-754 reproducibility (`max_abs_diff_from_serial = 0.0`)
via canonical node/mode reduction order.

Measured on `rg.terra` via Slurm (`si-hpc-scaling`, `D = 6`, `N = 36`, `M = 73`
Lobatto nodes, `N_WKB = 32768`, coupled 6D bounce + `ChirpedPhaseSpaceKernel`
surrogate):

| MPI ranks | OpenMP/Rayon threads | Total workers | Policy | Strong wall (s) | Strong speedup | Max abs diff vs serial | Weak rungs (`2/worker`) | Weak wall (s) | Weak efficiency |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | `serial` | 0.1485 | 1.00× | `0.0` | 2 | 0.0359 | 100.0% |
| 1 | 2 | 2 | `openmp+rayon(threads=2)` | 0.0842 | 1.76× | `0.0` | 4 | 0.0374 | 96.0% |
| 2 | 2 | 4 | `mpi+openmp+rayon(ranks=2,threads=2)` | 0.0563 | 2.64× | `0.0` | 8 | 0.0379 | 94.6% |
| 2 | 4 | 8 | `mpi+openmp+rayon(ranks=2,threads=4)` | 0.0476 | 3.12× | `0.0` | 16 | 0.0906 | 39.6% |
| 4 | 2 | 8 | `mpi+openmp+rayon(ranks=4,threads=2)` | 0.0501 | 2.96× | `0.0` | 16 | 0.0787 | 45.6% |

Multi-process OpenMPI verification (`OMP_NUM_THREADS=2 RAYON_NUM_THREADS=2 mpirun -np 4 ./target/release/si-hpc-scaling`):
`MPI_COMM_WORLD (openmpi) size=4 threads/rank=2: strong_sec=0.068858 log_det_ratio=-9.990353513975 weak_rungs=16 weak_sec=0.138828`.

### 4. Enzyme and forward-over-reverse Taylor-jet automatic differentiation (`enzyme_ad.rs`)

- **`TaylorJet<const K: usize>` and `IntervalTaylorJet<const K: usize>`**:
  Arbitrary-order univariate Taylor-series recurrences (`+`, `-`, `*`, `/`,
  `powi`, `sqrt`, `exp`, `ln`, `sin_cos`, `sinh_cosh`, `tanh`) over `f64` and
  outward-rounded `maryada::Interval` enclosures.
- **`DifferentiableTaylorField`, `EnzymeTaylorPes<F>`, and `EnzymeCAbiSurface`**:
  Evaluating a multidimensional gradient `∇V(x + t v)` on a truncated Taylor jet
  simultaneously yields the energy `V(x)`, exact gradient `∇V(x)`, exact
  Hessian-vector product `H(x) v` (`order = 2`), exact cubic directional contraction
  `D³V(x)[v, v] = 2! g_2` (`order = 3`), and exact quartic directional contraction
  `D⁴V(x)[v, v, v] = 3! g_3` (`order = 4`) in a single pass with zero
  finite-difference step-size error (`h → 0` truncation or `O(ε_mach / h²)`
  cancellation) and certified `maryada::Interval` bounds via `Pes::enclosed_product`
  and `Pes::taylor_jet`. `EnzymeCAbiSurface` loads external C/C++/Fortran/Julia
  potentials compiled with LLVM Enzyme (`__enzyme_autodiff`, `__enzyme_fwddiff`)
  via `libloading`.
- **Matrix-free chirped Hill operators (`chirped_hill_matvec_ad`, `chirped_whitened_hill_matvec_ad`) and two-loop anharmonic vertex (`chirped_anharmonic_action_jet_ad`)**:
  Applies the `(N D) × (N D)` chirped stiffness matrix `A` and whitened
  physical-metric operator `H̃ = G^{−1/2} A G^{−1/2}` using only `2N + 1`
  node-wise AD Hessian-vector products distributed across `MpiComm` ranks and
  `HpcThreadPool` threads with zero `D × D` Hessian storage, and eliminates the
  `O(1/M)` midpoint-node finite-difference Hessian defect.
  `goswami_schedule_ad_sensitivities` computes exact forward-mode derivatives of
  the Goswami schedule `τ(u; α, δ_1, δ_2)` and Jacobian `J(u; α, δ_1, δ_2)`.
- **Implicit & adjoint instanton differentiation (`solve_chirped_instanton_ad`, `chirped_instanton_implicit_mass_sensitivities`)**:
  Combines the variational envelope theorem, the implicit orbit tangent
  `dc*/dm_a = −H_S⁻¹ (∂R/∂m_a)`, and a single adjoint solve
  `H_S μ_adj = ∇_c ln|det H_S|` contracted against 3rd-order AD directional
  derivatives `D³V(x(u_m))[ψ^(r)(u_m), ψ^(r)(u_m)]` to compute exact single-shot
  mass sensitivities `dS_half/dm_a`, `d²S_half/(dm_a dm_b)`, `d ln|det A / det A_0|/dm_a`,
  and `d ln κ_sc / dm_a` without re-optimizing the instanton at perturbed masses.

## Truncation bar

`TruncationBar::total` is the sum of `quadrature_action`,
`quadrature_phase`, `spectral_tail`, and `newton_solve`. A non-finite
caller buffer is `SiError::Value`. A component that is not finite and
non-negative makes `derive_truncation_bar` return `SiError::Runtime`. The
sum does not replace an orbit tolerance. No cold rate reads the diagnostic
in this tree.

No cold rate row was run for these fits here. Nothing in this note is
certified past `1e-4` in `ln κ`.
