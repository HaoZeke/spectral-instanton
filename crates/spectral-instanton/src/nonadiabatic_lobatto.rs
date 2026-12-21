//! Two-panel Gauss--Lobatto spectral-element nonadiabatic golden-rule instanton
//! and log-scaled Dirichlet--to--Neumann (DtN) fluctuation determinant.
//!
//! # Formulation
//!
//! A golden-rule nonadiabatic bounce trajectory of period `B = beta * hbar`
//! spends imaginary time `tau_0 = tau` on the reactant diabatic surface `V_0`
//! and `tau_1 = B - tau` on the product surface `V_1`, hopping at a shared
//! geometry `x_hop = x(0) = x(tau)` with a velocity kink
//! `M xdot_0(0^+) + M xdot_1(0^+) = 0`. Both normal (`0 < tau < B`) and
//! Heller--Richardson inverted (`tau < 0` or `tau > B`) regimes are handled
//! uniformly with signed folded half-durations `T_0 = tau / 2`,
//! `T_1 = (B - tau) / 2`.
//!
//! Each folded half-panel `[0, T_alpha]` (`alpha in {0, 1}`) is partitioned
//! into `E_alpha >= 1` spectral elements of signed length `h_alpha = T_alpha / E_alpha`,
//! discretized in the degree-`p` hierarchical Gauss--Lobatto--Legendre basis
//! (vertex hats + kinetically orthonormal integrated Legendre bubbles).
//! Because the basis imposes no artificial `x''(0) = 0` constraint at the hop,
//! the action, hop geometry, time split, and fluctuation determinant converge
//! exponentially `O(exp(-gamma p))` rather than algebraically `O(n^-3)` or
//! `O(N^-2)`.
//!
//! # Exact Two-Panel DtN Determinant and Rigid-Mode Theorem
//!
//! Sweeping each folded panel inward from its turning point (`u = T_alpha`)
//! to the hop (`u = 0`) produces the mass-weighted Neumann (`Lambda_N^(alpha)`)
//! and Dirichlet (`Lambda_D^(alpha)`) boundary DtN operators, while
//! accumulating `ln |det(-Delta^(alpha))|` (`Delta^(alpha) = Lambda_N^(alpha) - Lambda_D^(alpha)`)
//! multiplicatively from single-element `K_oi` QR log-determinants and
//! symmetric pivot (`K_oo`, `P_D`, `P_N`) log-determinants/inertias via
//! `rgsafemath_core::exact_sum_f64` so it neither underflows at
//! `beta * omega = 1e4` nor collapses stiff-to-soft multi-mode singular values.
//!
//! In the exact Richardson--Bauer--Thoss (2015) / Heller--Richardson (2020)
//! golden-rule prefactor,
//! ```text
//! C_0 C_1 / det H_end
//!   = 2^(-2d) * det(-Delta^(0)) det(-Delta^(1))
//!             / [ det(Lambda_N^(0) + Lambda_N^(1)) det(Lambda_D^(0) + Lambda_D^(1)) ].
//! ```
//! For a free Cartesian molecule with `r` rigid translation/rotation zero modes
//! (`r = 6` nonlinear, `r = 5` linear, `r = 3` periodic), the bordered Schur
//! identity on the full-orbit rigid nullspace proves that
//! ```text
//! det(Z_orbit^T Z_orbit) / det'(H_orbit)
//!   = 2^(r - 2d) * det(-Delta^(0)) det(-Delta^(1)) det(G_rigid(x_hop))
//!                / [ det'(S_+) det(S_-) ]
//! ```
//! exactly even for curved, large-amplitude tunneling orbits, where
//! `S_+ = Lambda_N^(0) + Lambda_N^(1)`, `S_- = Lambda_D^(0) + Lambda_D^(1)`,
//! and `G_rigid(x_hop) = Psi_rigid(x_hop)^T Psi_rigid(x_hop)`.

use ndarray::Array2;
use rgsafemath_core::{
    blue_norm2, exact_dot_f64, exact_sum_f64, log_sinh_positive, ndarray_ext::gemm_dot2_nd,
};

use crate::error::SiError;
use crate::golden::DiabaticPair;
use crate::linalg;
use crate::pes::{dense_hessian, Pes, Phase};
use crate::quad::{gauss_legendre_rule, lobatto_shapes_at, LobattoShapes};
use crate::spectral::{molecule_is_linear, principal_inertia};

const PI: f64 = std::f64::consts::PI;

/// Options for [`lobatto_golden_rule_rate`].
#[derive(Debug, Clone)]
pub struct LobattoGoldenOptions {
    /// Spectral elements on the folded reactant half-panel `[0, tau/2]`.
    pub elements_reactant: usize,
    /// Spectral elements on the folded product half-panel `[0, (beta*hbar - tau)/2]`.
    pub elements_product: usize,
    /// Polynomial degree `p >= 2` of the hierarchical Lobatto basis per element.
    pub degree: usize,
    /// Extra Gauss--Legendre quadrature nodes beyond `degree + 1` per element.
    pub extra_quad_nodes: usize,
    /// Infinity-norm stopping tolerance on the stationary gradient `grad S(c, tau)`.
    pub newton_tolerance: f64,
    /// Maximum damped Newton iterations.
    pub max_iterations: usize,
    /// If true, treat coordinates as a free 3D Cartesian molecule (`d = 3 * n_atoms`),
    /// project rigid translations/rotations in the Newton solve, and apply the
    /// exact bordered-Schur rigid-mode theorem in the DtN determinant and `Z_R`.
    pub free_cartesian: bool,
    /// Electronic spin degeneracy `g_R` of the reactant state (e.g., `3.0` for
    /// triplet -> singlet ISC, `1.0` for spinless models).
    pub spin_degeneracy_reactant: f64,
    /// Optional precomputed reactant Hessian (`d * d` row-major) to avoid
    /// re-evaluating `V_0''(x_R)`.
    pub reactant_hessian_override: Option<Vec<f64>>,
    /// Optional minimum absolute value of `tau` and `beta*hbar - tau`.
    pub min_abs_tau: f64,
    /// Optional subdivision factor per orbit element during the post-convergence
    /// DtN sweep (`>= 1`). Refining the DtN mesh along the converged continuum
    /// polynomial trajectory resolves stiff spectator modes (`|h_dtn| * omega_max <= 2.5`)
    /// without increasing the orbit optimization mesh.
    pub dtn_subdivide_per_element: usize,
    /// Optional Lobatto polynomial degree override for the post-convergence DtN sweep.
    pub dtn_degree_override: Option<usize>,
    /// If true, switch both diabatic surfaces to `Phase::Surrogate` during the
    /// post-convergence DtN sweep so trained GP surrogates supply analytical
    /// posterior Hessians along the refined DtN mesh without extra oracle calls.
    pub dtn_use_surrogate_phase: bool,
}

impl Default for LobattoGoldenOptions {
    fn default() -> Self {
        Self {
            elements_reactant: 2,
            elements_product: 2,
            degree: 8,
            extra_quad_nodes: 3,
            newton_tolerance: 1e-11,
            max_iterations: 60,
            free_cartesian: false,
            spin_degeneracy_reactant: 1.0,
            reactant_hessian_override: None,
            min_abs_tau: 1e-8,
            dtn_subdivide_per_element: 1,
            dtn_degree_override: None,
            dtn_use_surrogate_phase: false,
        }
    }
}

/// Options for [`lobatto_golden_rule_surrogate_rate`].
///
/// Mirrors the surrogate-first outer loop of [`crate::surrogate_orbit`]: each
/// outer pass converges the two-panel Lobatto orbit on the smooth surrogate in
/// `Phase::Surrogate` (zero oracle calls), then evaluates one batched
/// `Phase::Orbit` pass on the true surfaces to fold all quadrature points into
/// the surrogates and measure the true rigid-projected stationarity residual.
#[derive(Debug, Clone)]
pub struct LobattoSurrogateOptions {
    /// Base Lobatto mesh, physics, and DtN options (`base.newton_tolerance` is
    /// the stopping tolerance on the true oracle's rigid-projected gradient).
    pub base: LobattoGoldenOptions,
    /// Maximum outer surrogate-solve -> single-oracle-batch-evaluate passes.
    pub max_surrogate_passes: usize,
    /// Inner Newton stopping tolerance on the smooth surrogate (`Phase::Surrogate`).
    pub surrogate_tolerance: f64,
    /// Maximum inner Newton iterations per surrogate pass.
    pub surrogate_max_iterations: usize,
    /// Maximum per-coordinate displacement (bohr) accepted in a single outer
    /// surrogate pass so under-trained surrogates cannot send the oracle to
    /// unphysical geometries.
    pub max_pass_coord_step: f64,
    /// Stall ratio: stop surrogate passes after two consecutive passes that fail
    /// to reduce the true projected residual below `stall_ratio * best_so_far`.
    pub stall_ratio: f64,
    /// Maximum direct `Phase::Orbit` damped Newton fallback iterations if
    /// surrogate passes stop above `base.newton_tolerance` (`0` disables fallback).
    pub direct_fallback_iterations: usize,
}

impl Default for LobattoSurrogateOptions {
    fn default() -> Self {
        Self {
            base: LobattoGoldenOptions::default(),
            max_surrogate_passes: 12,
            surrogate_tolerance: 1e-9,
            surrogate_max_iterations: 40,
            max_pass_coord_step: 0.75,
            stall_ratio: 0.85,
            direct_fallback_iterations: 4,
        }
    }
}

/// Seed geometry and time split for [`lobatto_golden_rule_rate`].
#[derive(Debug, Clone)]
pub struct LobattoGoldenSeed {
    /// Initial guess for the hopping geometry `x_hop` (length `d`).
    pub hop: Vec<f64>,
    /// Initial guess for the reactant imaginary-time duration `tau` (may be `< 0`
    /// or `> beta * hbar` in the Heller--Richardson inverted regime).
    pub tau: f64,
    /// Reactant equilibrium geometry `x_R` (length `d`).
    pub reactant: Vec<f64>,
    /// Optional override for `V_0(x_R)` (e.g. when reactant minimum energy is zeroed).
    pub reactant_energy_override: Option<f64>,
    /// Optional initial guess for the reactant turning point `x_0(T_0)`.
    pub turning_reactant: Option<Vec<f64>>,
    /// Optional initial guess for the product turning point `x_1(T_1)`.
    pub turning_product: Option<Vec<f64>>,
}

/// Exact two-panel Lobatto Dirichlet--to--Neumann determinant breakdown.
#[derive(Debug, Clone)]
pub struct DtnTwoPanelResult {
    /// `0.5 * ln(2^(r - 2d) * |det(-Delta^(0)) det(-Delta^(1))| * det G_rigid(x_hop) / (|det'(S_+)| |det(S_-)|))`.
    pub log_prefactor_ratio: f64,
    /// Sign parity check: `true` when the overall prefactor under the square root is strictly positive.
    pub prefactor_positive: bool,
    /// `ln |det(-Delta^(alpha))|` for reactant (`0`) and product (`1`).
    pub log_det_neg_delta: [f64; 2],
    /// Mean per-DOF log-scale exponent `ln |det(-Delta^(alpha))| / d` per panel.
    pub delta_log_scale: [f64; 2],
    /// `ln |det'(Lambda_N^(0) + Lambda_N^(1))|` (after removing `rigid_modes` zero modes).
    pub log_det_s_plus: f64,
    /// `ln |det(Lambda_D^(0) + Lambda_D^(1))|`.
    pub log_det_s_minus: f64,
    /// Sign parity (`0` or `1`) of `det(-Delta^(alpha))` per panel (accumulated mod 2 across element pivots).
    pub neg_delta: [usize; 2],
    /// Negative eigenvalue counts of bubble blocks (each panel).
    pub neg_bubbles: [usize; 2],
    /// Negative eigenvalue count of `S_+` on the non-rigid complement.
    pub neg_s_plus: usize,
    /// Negative eigenvalue count of `S_-`.
    pub neg_s_minus: usize,
    /// Total negative parity mismatch `(neg_delta[0] + neg_delta[1] + neg_s_plus + neg_s_minus) % 2`.
    pub sign_parity: usize,
    /// Number of removed global rigid modes `r`.
    pub rigid_modes: usize,
    /// `ln det G_rigid(x_hop)` (`0.0` if `rigid_modes == 0`).
    pub log_det_g_rigid_hop: f64,
    /// Total dense Hessian evaluations performed during the DtN sweep.
    pub hessian_evals: usize,
}

/// Result of [`lobatto_golden_rule_rate`].
#[derive(Debug, Clone)]
pub struct LobattoGoldenRate {
    /// Golden-rule instanton rate `k_inst = (k_inst Z_R) / Z_R`.
    pub rate: f64,
    /// `ln k_inst`.
    pub log_rate: f64,
    /// Unnormalized thermal rate `k_inst * Z_R_tilde`.
    pub rate_times_zr: f64,
    /// `ln(k_inst * Z_R_tilde)`.
    pub log_rate_times_zr: f64,
    /// Full-period Euclidean action `S`.
    pub action: f64,
    /// Stationary reactant duration `tau*`.
    pub tau: f64,
    /// Exact total second derivative `d^2 S / d tau^2` (negative for a physical instanton).
    pub tau_curvature: f64,
    /// Converged hopping geometry `x_hop`.
    pub hop: Vec<f64>,
    /// Converged reactant turning point `x_0(T_0)`.
    pub turning_reactant: Vec<f64>,
    /// Converged product turning point `x_1(T_1)`.
    pub turning_product: Vec<f64>,
    /// Converged folded reactant panel node samples `(u, x)` along `[0, T_0]`.
    pub path_reactant: Vec<(f64, Vec<f64>)>,
    /// Converged folded product panel node samples `(u, x)` along `[0, T_1]`.
    pub path_product: Vec<(f64, Vec<f64>)>,
    /// Converged full Lobatto DOF vector `(c, tau)` (for warm-start or post-reanchor DtN re-evaluation).
    pub dofs: Vec<f64>,
    /// `ln Z_R_tilde` (excluding the canceling translational/rotational volume prefactor).
    pub log_partition: f64,
    /// Detailed two-panel DtN determinant diagnostics.
    pub dtn: DtnTwoPanelResult,
    /// Newton iterations used.
    pub iterations: usize,
    /// Final infinity norm of the stationary gradient.
    pub gradient_norm: f64,
    /// Total `Pes::evaluate` point evaluations (energies + gradients) on both surfaces.
    pub energy_grad_evals: usize,
    /// Total Hessian evaluations across Newton + DtN + reactant.
    pub hessian_evals: usize,
}

/// Result of [`na_tst_and_wc_rate`] at a minimum energy crossing point (MECP).
#[derive(Debug, Clone)]
pub struct NaTstWcRate {
    /// Nonadiabatic transition-state theory rate `k_NA-TST`.
    pub na_tst_rate: f64,
    /// `ln k_NA-TST`.
    pub log_na_tst_rate: f64,
    /// Weak-coupling (Airy / crossed-linear) tunneling-corrected rate `k_WC = kappa_WC * k_NA-TST`.
    pub wc_rate: f64,
    /// `kappa_WC = exp((T_o / T)^3) = exp((beta * k_B T_o)^3)`.
    pub kappa_wc: f64,
    /// Dimensionless crossover ratio `T_o / T = beta * (k_B T_o)`.
    pub t_onset_over_t: f64,
    /// Onset energy `k_B T_o` in the same energy units as `V` (divide by `k_B` to get Kelvin).
    pub kb_t_onset: f64,
    /// Barrier height `V_mecp - V_reactant`.
    pub barrier: f64,
    /// Mass-weighted gradient norm difference `|g_R - g_P|`.
    pub delta_grad_mw: f64,
    /// Signed mass-weighted slopes `(g_R, g_P)` along the seam normal.
    pub slopes_mw: (f64, f64),
    /// Seam-projected harmonic frequencies at the MECP (`d - r - 1` modes).
    pub seam_frequencies: Vec<f64>,
    /// Reactant harmonic frequencies (`d - r` modes).
    pub reactant_frequencies: Vec<f64>,
}

/// Result of [`rpi_golden_rule_rate`] (primitive `N`-bead comparator).
#[derive(Debug, Clone)]
pub struct RpiGoldenRate {
    pub rate: f64,
    pub log_rate: f64,
    pub rate_times_zr: f64,
    pub log_rate_times_zr: f64,
    pub action: f64,
    pub tau: f64,
    pub tau_curvature: f64,
    pub hop: Vec<f64>,
    pub log_partition: f64,
    pub n_beads_reactant: usize,
    pub n_beads_product: usize,
    pub iterations: usize,
    pub energy_grad_evals: usize,
    pub hessian_evals: usize,
}

/// Result of [`dtn_scaling_stability_probe`] comparing raw unscaled `f64` DtN
/// propagation against multiplicative element-wise log-determinant propagation.
#[derive(Debug, Clone)]
pub struct DtnStabilityRow {
    pub beta_omega: f64,
    pub exact_log_prefactor: f64,
    pub scaled_log_prefactor: f64,
    pub scaled_rel_err: f64,
    pub raw_log_prefactor: Option<f64>,
    pub raw_rel_err: Option<f64>,
    pub delta_log_scale: f64,
}

/// Precomputed reference Lobatto basis on `[-1, 1]`.
#[derive(Debug, Clone)]
pub struct LobattoRef {
    degree: usize,
    nodes: Vec<f64>,
    weights: Vec<f64>,
    shapes: Vec<LobattoShapes>,
}

impl LobattoRef {
    pub fn new(degree: usize, extra_quad_nodes: usize) -> Result<Self, SiError> {
        if degree < 2 {
            return Err(SiError::value(
                "Lobatto spectral-element degree must be at least 2",
            ));
        }
        let n_quad = degree
            .checked_add(1)
            .and_then(|v| v.checked_add(extra_quad_nodes))
            .ok_or_else(|| SiError::value("quadrature order overflow"))?;
        let rule = gauss_legendre_rule(n_quad)?;
        let mut shapes = Vec::with_capacity(n_quad);
        for &xi in &rule.nodes {
            shapes.push(lobatto_shapes_at(degree, xi)?);
        }
        Ok(Self {
            degree,
            nodes: rule.nodes,
            weights: rule.weights,
            shapes,
        })
    }
}

/// DOF indexing for the folded two-panel Lobatto mesh.
///
/// Layout:
/// - `0..d`: shared hop vertex `x_hop = v_{0,0} = v_{1,0}`
/// - panel 0 (`E_0` elements):
///   - `E_0` vertices `v_{0,1}..v_{0,E_0}` (`E_0 * d` DOFs)
///   - `E_0 * (p - 1)` bubbles (`E_0 * (p - 1) * d` DOFs)
/// - panel 1 (`E_1` elements):
///   - `E_1` vertices `v_{1,1}..v_{1,E_1}` (`E_1 * d` DOFs)
///   - `E_1 * (p - 1)` bubbles (`E_1 * (p - 1) * d` DOFs)
/// - final index `n_coord`: scalar `tau`
#[derive(Debug, Clone, Copy)]
pub struct PanelLayout {
    dim: usize,
    elements: [usize; 2],
    degree: usize,
    n_coord: usize,
}

impl PanelLayout {
    pub fn new(dim: usize, e0: usize, e1: usize, degree: usize) -> Result<Self, SiError> {
        if dim == 0 || e0 == 0 || e1 == 0 || degree < 2 {
            return Err(SiError::value(
                "invalid two-panel Lobatto layout dimensions",
            ));
        }
        let n_nodes = 1 + (e0 + e1) * degree;
        let n_coord = n_nodes
            .checked_mul(dim)
            .ok_or_else(|| SiError::value("Lobatto DOF count overflow"))?;
        Ok(Self {
            dim,
            elements: [e0, e1],
            degree,
            n_coord,
        })
    }

    fn panel_offset(&self, alpha: usize) -> usize {
        if alpha == 0 {
            self.dim
        } else {
            self.dim + self.elements[0] * self.degree * self.dim
        }
    }

    /// Global coordinate offset of vertex `v` (`0..=E_alpha`) on panel `alpha`.
    fn vertex_offset(&self, alpha: usize, v: usize) -> usize {
        if v == 0 {
            0
        } else {
            self.panel_offset(alpha) + (v - 1) * self.dim
        }
    }

    /// Global coordinate offset of bubble `b` (`0..degree-1`) on element `e` of panel `alpha`.
    fn bubble_offset(&self, alpha: usize, e: usize, b: usize) -> usize {
        let bubbles_per_el = self.degree - 1;
        self.panel_offset(alpha)
            + self.elements[alpha] * self.dim
            + (e * bubbles_per_el + b) * self.dim
    }

    /// Local-to-global block offsets (length `degree + 1`) for element `e` on panel `alpha`.
    fn element_offsets(&self, alpha: usize, e: usize) -> Vec<usize> {
        let mut offs = Vec::with_capacity(self.degree + 1);
        offs.push(self.vertex_offset(alpha, e));
        offs.push(self.vertex_offset(alpha, e + 1));
        for b in 0..(self.degree - 1) {
            offs.push(self.bubble_offset(alpha, e, b));
        }
        offs
    }
}

fn symmetrize(a: &Array2<f64>) -> Array2<f64> {
    (a + &a.t()) * 0.5
}

fn row_major(a: &Array2<f64>) -> Vec<f64> {
    a.iter().copied().collect()
}

fn frobenius(a: &Array2<f64>) -> f64 {
    if let Some(s) = a.as_slice() {
        blue_norm2(s)
    } else {
        let v: Vec<f64> = a.iter().copied().collect();
        blue_norm2(&v)
    }
}

fn solve_mat(a: &Array2<f64>, b: &Array2<f64>) -> Result<Array2<f64>, SiError> {
    let n = a.nrows();
    let nrhs = b.ncols();
    let sol = linalg::solve_columns(&row_major(a), n, &row_major(b), nrhs)?;
    Array2::from_shape_vec((n, nrhs), sol)
        .map_err(|_| SiError::runtime("matrix solve reshape failed"))
}

fn sym_logabs_inertia(a: &Array2<f64>, label: &str) -> Result<(f64, usize, Vec<f64>), SiError> {
    let n = a.nrows();
    if n == 0 {
        return Ok((0.0, 0, Vec::new()));
    }
    let sym = symmetrize(a);
    let evals = linalg::eigvalsh_values(&row_major(&sym), n)?;
    let scale = frobenius(&sym);
    let tol = (n as f64).max(1.0) * 64.0 * f64::EPSILON * scale.max(1e-300);
    let mut neg = 0usize;
    let mut logs = Vec::with_capacity(n);
    for &ev in &evals {
        if !ev.is_finite() {
            return Err(SiError::runtime(format!("{label}: non-finite eigenvalue")));
        }
        if ev.abs() <= tol {
            return Err(SiError::runtime(format!(
                "{label}: singular or near-zero eigenvalue {ev:.3e} (tol {tol:.3e})"
            )));
        }
        if ev < 0.0 {
            neg += 1;
        }
        logs.push(ev.abs().ln());
    }
    Ok((exact_sum_f64(&logs), neg, evals))
}

/// Evaluate `Pes` values + gradients at `n_geom` points, falling back cleanly if needed.
fn eval_batch_eg<P: Pes>(
    pes: &mut P,
    xs: &[f64],
    n_geom: usize,
    d: usize,
    eval_counter: &mut usize,
) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    *eval_counter += n_geom;
    let res = pes.try_evaluate(xs, n_geom, d, 1)?;
    if res.energy.len() != n_geom {
        return Err(SiError::runtime("PES energy batch length mismatch"));
    }
    let grad = res
        .gradient
        .ok_or_else(|| SiError::runtime("PES did not return gradient for deriv=1"))?;
    if grad.len() != n_geom * d {
        return Err(SiError::runtime("PES gradient batch length mismatch"));
    }
    if res.energy.iter().any(|v| !v.is_finite()) || grad.iter().any(|v| !v.is_finite()) {
        return Err(SiError::runtime(
            "PES returned non-finite energy or gradient",
        ));
    }
    Ok((res.energy, grad))
}

/// Evaluate `Pes` values, gradients, and dense Hessians at `n_geom` points.
fn eval_batch_egh<P: Pes>(
    pes: &mut P,
    xs: &[f64],
    n_geom: usize,
    d: usize,
    eg_counter: &mut usize,
    h_counter: &mut usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<Vec<f64>>), SiError> {
    *eg_counter += n_geom;
    let res = pes.try_evaluate(xs, n_geom, d, 2)?;
    if res.energy.len() != n_geom {
        return Err(SiError::runtime("PES energy batch length mismatch"));
    }
    let grad = res
        .gradient
        .ok_or_else(|| SiError::runtime("PES did not return gradient for deriv=2"))?;
    if grad.len() != n_geom * d {
        return Err(SiError::runtime("PES gradient batch length mismatch"));
    }
    if res.energy.iter().any(|v| !v.is_finite()) || grad.iter().any(|v| !v.is_finite()) {
        return Err(SiError::runtime(
            "PES returned non-finite energy or gradient",
        ));
    }
    let mut hessians = Vec::with_capacity(n_geom);
    if let Some(h_all) = res.hessian {
        if h_all.len() != n_geom * d * d {
            return Err(SiError::runtime("PES Hessian batch length mismatch"));
        }
        *h_counter += n_geom;
        for g in 0..n_geom {
            let slice = &h_all[g * d * d..(g + 1) * d * d];
            if slice.iter().any(|v| !v.is_finite()) {
                return Err(SiError::runtime("PES returned non-finite Hessian"));
            }
            hessians.push(slice.to_vec());
        }
    } else {
        for g in 0..n_geom {
            let pt = &xs[g * d..(g + 1) * d];
            let h = dense_hessian(pes, pt)?;
            *h_counter += 1;
            hessians.push(h);
        }
    }
    Ok((res.energy, grad, hessians))
}

/// Evaluate only dense Hessians at `n_geom` points.
fn eval_batch_hessians<P: Pes>(
    pes: &mut P,
    xs: &[f64],
    n_geom: usize,
    d: usize,
    h_counter: &mut usize,
) -> Result<Vec<Vec<f64>>, SiError> {
    let res = pes.try_evaluate(xs, n_geom, d, 2)?;
    let mut hessians = Vec::with_capacity(n_geom);
    if let Some(h_all) = res.hessian {
        if h_all.len() != n_geom * d * d {
            return Err(SiError::runtime("PES Hessian batch length mismatch"));
        }
        *h_counter += n_geom;
        for g in 0..n_geom {
            let slice = &h_all[g * d * d..(g + 1) * d * d];
            if slice.iter().any(|v| !v.is_finite()) {
                return Err(SiError::runtime("PES returned non-finite Hessian"));
            }
            hessians.push(slice.to_vec());
        }
    } else {
        for g in 0..n_geom {
            let pt = &xs[g * d..(g + 1) * d];
            let h = dense_hessian(pes, pt)?;
            *h_counter += 1;
            hessians.push(h);
        }
    }
    Ok(hessians)
}

/// Build mass-weighted rigid-body generator matrix `Psi(x)` (`d x r`) and
/// `ln det G_rigid(x) = ln det(Psi^T Psi)` for a free 3D Cartesian molecule.
///
/// Columns:
/// - 3 translations: `Psi_{3a+mu, mu} = sqrt(m_a)` (norm^2 = `M_tot`)
/// - 3 (nonlinear) or 2 (linear) rotations about principal axes through COM:
///   `Psi_{3a+:, 3+gamma} = sqrt(m_a) * (e_gamma x (x_a - com))` (norm^2 = `I_gamma`).
pub fn rigid_generator_matrix(
    x: &[f64],
    masses: &[f64],
) -> Result<(Array2<f64>, Array2<f64>, f64, usize), SiError> {
    let d = x.len();
    if d == 0 || d % 3 != 0 || masses.len() != d {
        return Err(SiError::value(
            "free Cartesian molecule requires d = 3 * n_atoms and matching masses",
        ));
    }
    let n_atoms = d / 3;
    if x.iter().any(|v| !v.is_finite()) {
        return Err(SiError::value(
            "rigid_generator_matrix received non-finite coordinates",
        ));
    }
    for a in 0..n_atoms {
        let m = masses[3 * a];
        if !(m.is_finite() && m > 0.0) {
            return Err(SiError::value("atomic masses must be finite and positive"));
        }
        for c in 1..3 {
            let mc = masses[3 * a + c];
            if !(mc.is_finite() && mc > 0.0) || (mc - m).abs() > 1e-12 * m {
                return Err(SiError::value(
                    "free Cartesian rigid-body reduction requires isotropic positive atomic masses",
                ));
            }
        }
    }
    let linear = molecule_is_linear(x, masses)?;
    let n_rot = if n_atoms <= 1 {
        0
    } else if linear {
        2
    } else {
        3
    };
    let r = 3 + n_rot;
    let mut m_tot = 0.0;
    let mut com = [0.0_f64; 3];
    for a in 0..n_atoms {
        let m = masses[3 * a];
        m_tot += m;
        for c in 0..3 {
            com[c] += m * x[3 * a + c];
        }
    }
    for c in 0..3 {
        com[c] /= m_tot;
    }

    let mut psi = Array2::<f64>::zeros((d, r));
    for a in 0..n_atoms {
        let sm = masses[3 * a].sqrt();
        for mu in 0..3 {
            psi[[3 * a + mu, mu]] = sm;
        }
    }

    let mut log_det_terms = vec![m_tot.ln(); 3];
    if n_rot > 0 {
        let inertia = principal_inertia(x, masses)?;
        let mut active: Vec<(f64, [f64; 3])> = inertia
            .moments
            .iter()
            .copied()
            .zip(inertia.axes.iter().copied())
            .filter(|(m, _)| *m > inertia.floor)
            .collect();
        active.sort_by(|a, b| b.0.total_cmp(&a.0));
        if active.len() < n_rot {
            return Err(SiError::runtime(
                "insufficient non-zero principal moments of inertia",
            ));
        }
        for (k, &(moment, axis)) in active.iter().take(n_rot).enumerate() {
            log_det_terms.push(moment.ln());
            for a in 0..n_atoms {
                let sm = masses[3 * a].sqrt();
                let rx = x[3 * a] - com[0];
                let ry = x[3 * a + 1] - com[1];
                let rz = x[3 * a + 2] - com[2];
                // axis x r
                let cx = axis[1] * rz - axis[2] * ry;
                let cy = axis[2] * rx - axis[0] * rz;
                let cz = axis[0] * ry - axis[1] * rx;
                psi[[3 * a, 3 + k]] = sm * cx;
                psi[[3 * a + 1, 3 + k]] = sm * cy;
                psi[[3 * a + 2, 3 + k]] = sm * cz;
            }
        }
    }
    let gram = gemm_dot2_nd(psi.t(), psi.view());
    let log_det_g = exact_sum_f64(&log_det_terms);
    Ok((psi, gram, log_det_g, r))
}

/// Orthonormal basis `Q` (`d x r`) of `Psi` and its orthonormal complement `U` (`d x (d-r)`).
fn rigid_subspace_complement(psi: &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>), SiError> {
    let (d, r) = psi.dim();
    if r == 0 {
        return Ok((Array2::zeros((d, 0)), Array2::eye(d)));
    }
    let (q_vec, rank) = linalg::orthonormal_span(&row_major(psi), d, r)?;
    if rank != r {
        return Err(SiError::runtime(
            "rigid-body generators are rank-deficient at geometry",
        ));
    }
    let q = Array2::from_shape_vec((d, r), q_vec)
        .map_err(|_| SiError::runtime("rigid span reshape failed"))?;
    let proj = symmetrize(&(Array2::<f64>::eye(d) - gemm_dot2_nd(q.view(), q.t())));
    let (_, evecs) = linalg::eigh(&row_major(&proj), d)?;
    let evecs = Array2::from_shape_vec((d, d), evecs)
        .map_err(|_| SiError::runtime("rigid complement reshape failed"))?;
    let kept = d - r;
    let u = evecs.slice(ndarray::s![.., d - kept..]).to_owned();
    Ok((q, u))
}

/// Compute `ln Z_R_tilde` (excluding the canceling translational/rotational volume prefactor)
/// and the reactant harmonic vibrational frequencies.
///
/// ```text
/// ln Z_R_tilde = ln g_R - (r/2) ln(beta * hbar) + 0.5 ln det G_rigid(x_R)
///              - sum_{j=1}^{d-r} ln(2 sinh(beta * hbar * omega_j / 2))
///              - beta * V_R
/// ```
pub fn reactant_log_partition(
    x_r: &[f64],
    v_r: f64,
    h_r: &[f64],
    masses: &[f64],
    beta: f64,
    hbar: f64,
    free_cartesian: bool,
    spin_degeneracy: f64,
) -> Result<(f64, Vec<f64>, usize), SiError> {
    let d = masses.len();
    if d == 0
        || x_r.len() != d
        || d.checked_mul(d) != Some(h_r.len())
        || !v_r.is_finite()
        || !(beta.is_finite() && beta > 0.0)
        || !(hbar.is_finite() && hbar > 0.0)
    {
        return Err(SiError::value(
            "reactant_log_partition: invalid dimensions or non-positive beta/hbar",
        ));
    }
    if masses.iter().any(|&m| !(m.is_finite() && m > 0.0))
        || x_r.iter().any(|v| !v.is_finite())
        || h_r.iter().any(|v| !v.is_finite())
    {
        return Err(SiError::value(
            "reactant_log_partition: non-finite geometry, Hessian, or non-positive mass",
        ));
    }
    if !(spin_degeneracy.is_finite() && spin_degeneracy > 0.0) {
        return Err(SiError::value("spin degeneracy must be positive"));
    }
    let inv_sqrt_m: Vec<f64> = masses.iter().map(|m| 1.0 / m.sqrt()).collect();
    let mut w = Array2::<f64>::zeros((d, d));
    for i in 0..d {
        for j in 0..d {
            w[[i, j]] = 0.5 * (h_r[i * d + j] + h_r[j * d + i]) * inv_sqrt_m[i] * inv_sqrt_m[j];
        }
    }
    let (r, log_det_g, u) = if free_cartesian {
        let (psi, _, log_det_g, r) = rigid_generator_matrix(x_r, masses)?;
        let (_, u) = rigid_subspace_complement(&psi)?;
        (r, log_det_g, u)
    } else {
        (0, 0.0, Array2::eye(d))
    };

    let w_vib = symmetrize(&gemm_dot2_nd(
        gemm_dot2_nd(u.t(), w.view()).view(),
        u.view(),
    ));
    let n_vib = d - r;
    let evals = linalg::eigvalsh_values(&row_major(&w_vib), n_vib)?;
    let mut freqs = Vec::with_capacity(n_vib);
    let mut log_terms = Vec::with_capacity(n_vib + 4);
    log_terms.push(spin_degeneracy.ln());
    log_terms.push(-beta * v_r);
    if r > 0 {
        log_terms.push(-0.5 * (r as f64) * (beta * hbar).ln());
        log_terms.push(0.5 * log_det_g);
    }
    for &ev in &evals {
        if !(ev.is_finite() && ev > 0.0) {
            return Err(SiError::runtime(format!(
                "reactant minimum has non-positive vibrational curvature {ev:.3e}"
            )));
        }
        let omega = ev.sqrt();
        freqs.push(omega);
        let arg = 0.5 * beta * hbar * omega;
        let ln_two_sinh = std::f64::consts::LN_2 + log_sinh_positive(arg);
        log_terms.push(-ln_two_sinh);
    }
    Ok((exact_sum_f64(&log_terms), freqs, r))
}

/// Evaluate the full-period two-panel Lobatto action `S`, gradient `grad`, and
/// exact Hessian `hess` with respect to `(c, tau)`.
struct ActionEval {
    action: f64,
    grad: Vec<f64>,
    hess: Option<Array2<f64>>,
}

fn evaluate_two_panel_action<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    layout: PanelLayout,
    lref: &LobattoRef,
    z: &[f64],
    need_hessian: bool,
    eg_counter: &mut usize,
    h_counter: &mut usize,
) -> Result<ActionEval, SiError> {
    let d = layout.dim;
    let n_var = layout.n_coord + 1;
    let tau = z[layout.n_coord];
    let taus = [tau, pair.period - tau];
    let shapes_per_el = lref.degree + 1;
    let n_quad = lref.nodes.len();

    let mut action_terms: Vec<f64> = Vec::new();
    let mut grad = vec![0.0_f64; n_var];
    let mut hess = if need_hessian {
        Some(Array2::<f64>::zeros((n_var, n_var)))
    } else {
        None
    };

    let mut d_s_d_tau_terms: Vec<f64> = Vec::new();
    let mut d2_s_d_tau2_terms: Vec<f64> = Vec::new();

    for alpha in 0..2 {
        let e_cnt = layout.elements[alpha];
        let tau_a = taus[alpha];
        let h_a = 0.5 * tau_a / (e_cnt as f64);
        let sign_a = if alpha == 0 { 1.0 } else { -1.0 };
        let dh_dtau = sign_a / (2.0 * e_cnt as f64);

        // Gather all quadrature geometries for panel `alpha` in one batch.
        let mut batch_x = Vec::with_capacity(e_cnt * n_quad * d);
        let mut batch_xp = Vec::with_capacity(e_cnt * n_quad * d);
        let mut el_offsets = Vec::with_capacity(e_cnt);

        for e in 0..e_cnt {
            let offs = layout.element_offsets(alpha, e);
            for q in 0..n_quad {
                let sh = &lref.shapes[q];
                for a in 0..d {
                    let mut xv = 0.0;
                    let mut xpv = 0.0;
                    for i in 0..shapes_per_el {
                        let c = z[offs[i] + a];
                        xv += sh.values[i] * c;
                        xpv += sh.derivatives[i] * c;
                    }
                    batch_x.push(xv);
                    batch_xp.push(xpv);
                }
            }
            el_offsets.push(offs);
        }

        let total_pts = e_cnt * n_quad;
        let (energies, grads, hessians) = if need_hessian {
            let (e_vec, g_vec, h_vec) = if alpha == 0 {
                eval_batch_egh(
                    &mut pair.reactant,
                    &batch_x,
                    total_pts,
                    d,
                    eg_counter,
                    h_counter,
                )?
            } else {
                eval_batch_egh(
                    &mut pair.product,
                    &batch_x,
                    total_pts,
                    d,
                    eg_counter,
                    h_counter,
                )?
            };
            (e_vec, g_vec, Some(h_vec))
        } else {
            let (e_vec, g_vec) = if alpha == 0 {
                eval_batch_eg(&mut pair.reactant, &batch_x, total_pts, d, eg_counter)?
            } else {
                eval_batch_eg(&mut pair.product, &batch_x, total_pts, d, eg_counter)?
            };
            (e_vec, g_vec, None)
        };

        for e in 0..e_cnt {
            let offs = &el_offsets[e];
            let mut k_el = 0.0;
            let mut u_el = 0.0;
            for q in 0..n_quad {
                let pt_idx = e * n_quad + q;
                let wq = lref.weights[q];
                let sh = &lref.shapes[q];
                let xp = &batch_xp[pt_idx * d..(pt_idx + 1) * d];
                let gp = &grads[pt_idx * d..(pt_idx + 1) * d];

                let mut kin_q = 0.0;
                for a in 0..d {
                    kin_q += pair.masses[a] * xp[a] * xp[a];
                }
                k_el += wq * (2.0 / h_a) * kin_q;
                u_el += wq * h_a * energies[pt_idx];

                let c_kin = 4.0 * wq / h_a;
                let c_pot = wq * h_a;
                let c_kin_tau = -4.0 * wq * dh_dtau / (h_a * h_a);
                let c_pot_tau = wq * dh_dtau;

                for i in 0..shapes_per_el {
                    let gi_base = offs[i];
                    let vi = sh.values[i];
                    let dvi = sh.derivatives[i];
                    for a in 0..d {
                        grad[gi_base + a] +=
                            c_kin * dvi * pair.masses[a] * xp[a] + c_pot * vi * gp[a];
                    }
                    if let Some(ref mut hmat) = hess {
                        for a in 0..d {
                            let h_ct =
                                c_kin_tau * dvi * pair.masses[a] * xp[a] + c_pot_tau * vi * gp[a];
                            hmat[[gi_base + a, layout.n_coord]] += h_ct;
                            hmat[[layout.n_coord, gi_base + a]] += h_ct;
                        }
                        if let Some(ref h_list) = hessians {
                            let hp = &h_list[pt_idx];
                            for j in 0..shapes_per_el {
                                let gj_base = offs[j];
                                let vj = sh.values[j];
                                let dvj = sh.derivatives[j];
                                let k_ij = c_kin * dvi * dvj;
                                let m_ij = c_pot * vi * vj;
                                for a in 0..d {
                                    hmat[[gi_base + a, gj_base + a]] += k_ij * pair.masses[a];
                                    for b in 0..d {
                                        hmat[[gi_base + a, gj_base + b]] += m_ij * hp[a * d + b];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            action_terms.push(k_el);
            action_terms.push(u_el);
            d_s_d_tau_terms.push(dh_dtau * (u_el - k_el) / h_a);
            d2_s_d_tau2_terms.push(2.0 * (dh_dtau / h_a).powi(2) * k_el);
        }
    }

    grad[layout.n_coord] = exact_sum_f64(&d_s_d_tau_terms);
    if let Some(ref mut hmat) = hess {
        hmat[[layout.n_coord, layout.n_coord]] = exact_sum_f64(&d2_s_d_tau2_terms);
        *hmat = symmetrize(hmat);
    }

    Ok(ActionEval {
        action: exact_sum_f64(&action_terms),
        grad,
        hess,
    })
}

/// Build the `n_coord x r` Cartesian rigid-motion basis on ALL Lobatto DOFs
/// (vertex coordinates shift by `t + omega x (v - com)`, bubbles shift by `omega x b`).
fn build_orbit_rigid_basis(
    layout: PanelLayout,
    z: &[f64],
    masses: &[f64],
) -> Result<(Array2<f64>, usize), SiError> {
    let d = layout.dim;
    let n_atoms = d / 3;
    let hop = &z[..d];
    let linear = molecule_is_linear(hop, masses)?;
    let n_rot = if n_atoms <= 1 {
        0
    } else if linear {
        2
    } else {
        3
    };
    let r = 3 + n_rot;
    let mut m_tot = 0.0;
    let mut com = [0.0_f64; 3];
    for a in 0..n_atoms {
        let m = masses[3 * a];
        m_tot += m;
        for c in 0..3 {
            com[c] += m * hop[3 * a + c];
        }
    }
    for c in 0..3 {
        com[c] /= m_tot;
    }

    let axes: Vec<[f64; 3]> = if n_rot == 0 {
        Vec::new()
    } else if n_rot == 3 {
        vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    } else {
        let inertia = principal_inertia(hop, masses)?;
        let mut active: Vec<(f64, [f64; 3])> = inertia
            .moments
            .iter()
            .copied()
            .zip(inertia.axes.iter().copied())
            .filter(|(m, _)| *m > inertia.floor)
            .collect();
        active.sort_by(|a, b| b.0.total_cmp(&a.0));
        active.into_iter().take(n_rot).map(|(_, ax)| ax).collect()
    };

    let mut basis = Array2::<f64>::zeros((layout.n_coord, r));
    // Helper to stamp a vertex block (shifts by translation + rotation)
    let stamp_vertex = |basis: &mut Array2<f64>, off: usize| {
        for a in 0..n_atoms {
            for mu in 0..3 {
                basis[[off + 3 * a + mu, mu]] = 1.0;
            }
            let rx = z[off + 3 * a] - com[0];
            let ry = z[off + 3 * a + 1] - com[1];
            let rz = z[off + 3 * a + 2] - com[2];
            for (k, axis) in axes.iter().enumerate() {
                basis[[off + 3 * a, 3 + k]] = axis[1] * rz - axis[2] * ry;
                basis[[off + 3 * a + 1, 3 + k]] = axis[2] * rx - axis[0] * rz;
                basis[[off + 3 * a + 2, 3 + k]] = axis[0] * ry - axis[1] * rx;
            }
        }
    };
    // Helper to stamp a bubble block (translation = 0, rotation = axis x b)
    let stamp_bubble = |basis: &mut Array2<f64>, off: usize| {
        for a in 0..n_atoms {
            let bx = z[off + 3 * a];
            let by = z[off + 3 * a + 1];
            let bz = z[off + 3 * a + 2];
            for (k, axis) in axes.iter().enumerate() {
                basis[[off + 3 * a, 3 + k]] = axis[1] * bz - axis[2] * by;
                basis[[off + 3 * a + 1, 3 + k]] = axis[2] * bx - axis[0] * bz;
                basis[[off + 3 * a + 2, 3 + k]] = axis[0] * by - axis[1] * bx;
            }
        }
    };

    stamp_vertex(&mut basis, 0);
    for alpha in 0..2 {
        for v in 1..=layout.elements[alpha] {
            stamp_vertex(&mut basis, layout.vertex_offset(alpha, v));
        }
        for e in 0..layout.elements[alpha] {
            for b in 0..(layout.degree - 1) {
                stamp_bubble(&mut basis, layout.bubble_offset(alpha, e, b));
            }
        }
    }
    // Orthonormalize columns for clean conditioning of the bordered Newton matrix.
    let (q_vec, rank) = linalg::orthonormal_span(&row_major(&basis), layout.n_coord, r)?;
    if rank != r {
        return Err(SiError::runtime(
            "orbit rigid basis is rank-deficient in Newton solve",
        ));
    }
    let q = Array2::from_shape_vec((layout.n_coord, r), q_vec)
        .map_err(|_| SiError::runtime("orbit rigid basis reshape failed"))?;
    Ok((q, r))
}

/// Condensed vertex block of one mass-weighted element `K` (`2d x 2d`), oriented
/// `(outer, inner)` where outer is closer to the turning point `u = T_alpha`
/// and inner is closer to the hop `u = 0`.
struct ElementCondensed {
    oo: Array2<f64>,
    oi: Array2<f64>,
    ii: Array2<f64>,
    neg_bubbles: usize,
}

/// Condense interior Lobatto bubbles on one mass-weighted element of signed length `h`.
///
/// For the half-panel second variation `int_0^{T} [0.5 |ydot|^2 + 0.5 y^T W y] du`,
/// the Galerkin matrix on `[-1, 1]` is
/// `A_{ij} = (2/h) int phi_i' phi_j' dxi I_d + (h/2) int phi_i phi_j W(xi) dxi`.
/// Vertex 0 is inner (closer to hop), vertex 1 is outer (closer to turning point).
fn condense_mass_weighted_element(
    lref: &LobattoRef,
    h: f64,
    dim: usize,
    curvatures: &[Array2<f64>],
) -> Result<ElementCondensed, SiError> {
    let shapes = lref.degree + 1;
    let n = shapes * dim;
    let mut a = Array2::<f64>::zeros((n, n));
    for (q, &wq) in lref.weights.iter().enumerate() {
        let sh = &lref.shapes[q];
        let w_mat = &curvatures[q];
        for i in 0..shapes {
            for j in 0..shapes {
                let kin = (2.0 / h) * wq * sh.derivatives[i] * sh.derivatives[j];
                let pot = 0.5 * h * wq * sh.values[i] * sh.values[j];
                for x in 0..dim {
                    a[[i * dim + x, j * dim + x]] += kin;
                    for y in 0..dim {
                        a[[i * dim + x, j * dim + y]] += pot * w_mat[[x, y]];
                    }
                }
            }
        }
    }
    let a = symmetrize(&a);
    let hats = 2 * dim;
    let a_hh = a.slice(ndarray::s![..hats, ..hats]).to_owned();
    let a_hb = a.slice(ndarray::s![..hats, hats..]).to_owned();
    let a_bb = a.slice(ndarray::s![hats.., hats..]).to_owned();
    let (_, neg_bubbles, _) = sym_logabs_inertia(&a_bb, "Lobatto DtN bubble block")?;
    let x = solve_mat(&a_bb, &a_hb.t().to_owned())?;
    let k = symmetrize(&(&a_hh - &gemm_dot2_nd(a_hb.view(), x.view())));
    // Vertex 0 is inner (left/hop side), vertex 1 is outer (right/turning-point side).
    let ii = k.slice(ndarray::s![..dim, ..dim]).to_owned();
    let io = k.slice(ndarray::s![..dim, dim..]).to_owned();
    let oo = k.slice(ndarray::s![dim.., dim..]).to_owned();
    let oi = io.t().to_owned();
    Ok(ElementCondensed {
        oo,
        oi,
        ii,
        neg_bubbles,
    })
}

/// Inward DtN sweep state from turning point (`u = T_alpha`) to hop (`u = 0`).
///
/// When `use_log_scaling` is true, accumulates `ln |det(-Delta^(alpha))|` and its
/// sign parity multiplicatively in log space across well-conditioned element blocks
/// (`K_oo`, `K_oi`, `P_D`, `P_N`), avoiding both scalar IEEE-754 underflow and
/// multi-mode singular-value collapse when stiff and soft modes coexist.
struct PanelDtnSweep {
    lambda_d: Array2<f64>,
    lambda_n: Array2<f64>,
    log_det_neg_delta: f64,
    neg_delta_parity: usize,
    delta_log_scale: f64,
    raw_delta: Option<Array2<f64>>,
    neg_bubbles: usize,
}

fn sweep_panel_inward(
    elements_outer_to_inner: &[ElementCondensed],
    use_log_scaling: bool,
) -> Result<PanelDtnSweep, SiError> {
    if elements_outer_to_inner.is_empty() {
        return Err(SiError::value("DtN panel sweep needs at least one element"));
    }
    let mut neg_bubbles = 0usize;
    for el in elements_outer_to_inner {
        neg_bubbles += el.neg_bubbles;
    }

    // First element (touching the turning point `u = T_alpha`):
    // - Dirichlet at turning point: fix outer vertex => Lambda_D = K_ii
    // - Neumann at turning point: eliminate outer vertex => Lambda_N = K_ii - K_oi^T K_oo^{-1} K_oi
    // - -Delta_0 = K_oi^T K_oo^{-1} K_oi => det(-Delta_0) = (det K_oi)^2 / det K_oo
    let first = &elements_outer_to_inner[0];
    let d = first.oo.nrows();
    let f0 = solve_mat(&first.oo, &first.oi)?;
    let mut lambda_d = symmetrize(&first.ii);
    let delta0 = symmetrize(&(-gemm_dot2_nd(first.oi.t(), f0.view())));
    let mut lambda_n = symmetrize(&(&lambda_d + &delta0));

    if use_log_scaling {
        let mut log_terms = Vec::with_capacity(3 * elements_outer_to_inner.len());
        let (ld_oo, neg_oo, _) = sym_logabs_inertia(&first.oo, "DtN K_oo block")?;
        let ld_oi0 = linalg::log_abs_det_qr(&row_major(&first.oi), d)?;
        log_terms.push(2.0 * ld_oi0);
        log_terms.push(-ld_oo);
        let mut neg_delta_parity = neg_oo % 2;

        // Sweep remaining elements inward toward the hop `u = 0`:
        // -Delta_e = F_n^T (-Delta_{e-1}) F_d with F_{n,d} = P_{n,d}^{-1} K_oi,
        // so det(-Delta_e) = det(-Delta_{e-1}) * (det K_oi)^2 / (det P_n * det P_d).
        for el in &elements_outer_to_inner[1..] {
            let p_d = symmetrize(&(&lambda_d + &el.oo));
            let p_n = symmetrize(&(&lambda_n + &el.oo));
            let (ld_pd, neg_pd, _) = sym_logabs_inertia(&p_d, "DtN P_D pivot")?;
            let (ld_pn, neg_pn, _) = sym_logabs_inertia(&p_n, "DtN P_N pivot")?;
            let ld_oi = linalg::log_abs_det_qr(&row_major(&el.oi), d)?;
            log_terms.push(2.0 * ld_oi);
            log_terms.push(-ld_pd);
            log_terms.push(-ld_pn);
            neg_delta_parity = (neg_delta_parity + neg_pd + neg_pn) % 2;

            let f_d = solve_mat(&p_d, &el.oi)?;
            let f_n = solve_mat(&p_n, &el.oi)?;
            lambda_d = symmetrize(&(&el.ii - &gemm_dot2_nd(el.oi.t(), f_d.view())));
            lambda_n = symmetrize(&(&el.ii - &gemm_dot2_nd(el.oi.t(), f_n.view())));
        }

        let log_det_neg_delta = exact_sum_f64(&log_terms);
        if !log_det_neg_delta.is_finite() {
            return Err(SiError::runtime("DtN multiplicative log-det is not finite"));
        }
        let delta_log_scale = if d > 0 {
            log_det_neg_delta / (d as f64)
        } else {
            0.0
        };
        Ok(PanelDtnSweep {
            lambda_d,
            lambda_n,
            log_det_neg_delta,
            neg_delta_parity,
            delta_log_scale,
            raw_delta: None,
            neg_bubbles,
        })
    } else {
        // Raw unscaled product-form matrix propagation (used only by the B1b underflow probe).
        let mut raw_delta = delta0;
        for el in &elements_outer_to_inner[1..] {
            let p_d = symmetrize(&(&lambda_d + &el.oo));
            let p_n = symmetrize(&(&lambda_n + &el.oo));
            let f_d = solve_mat(&p_d, &el.oi)?;
            let f_n = solve_mat(&p_n, &el.oi)?;
            lambda_d = symmetrize(&(&el.ii - &gemm_dot2_nd(el.oi.t(), f_d.view())));
            lambda_n = symmetrize(&(&el.ii - &gemm_dot2_nd(el.oi.t(), f_n.view())));
            let mid = gemm_dot2_nd(f_n.t(), raw_delta.view());
            raw_delta = symmetrize(&gemm_dot2_nd(mid.view(), f_d.view()));
        }
        Ok(PanelDtnSweep {
            lambda_d,
            lambda_n,
            log_det_neg_delta: 0.0,
            neg_delta_parity: 0,
            delta_log_scale: 0.0,
            raw_delta: Some(raw_delta),
            neg_bubbles,
        })
    }
}

/// Evaluate the exact two-panel Lobatto DtN fluctuation determinant ratio at a
/// converged golden-rule instanton `(z, tau)`, optionally subdividing each
/// orbit element into `subdivide >= 1` DtN sub-elements of degree `dtn_degree`
/// along the exact continuum piecewise-polynomial orbit.
pub fn two_panel_diabatic_dtn_refined<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    layout: PanelLayout,
    orbit_ref: &LobattoRef,
    z: &[f64],
    free_cartesian: bool,
    subdivide: usize,
    dtn_degree: usize,
    dtn_extra_quad: usize,
) -> Result<DtnTwoPanelResult, SiError> {
    if subdivide <= 1
        && dtn_degree == orbit_ref.degree
        && dtn_extra_quad + dtn_degree + 1 == orbit_ref.nodes.len()
    {
        return two_panel_diabatic_dtn(pair, layout, orbit_ref, z, free_cartesian);
    }
    let sub = subdivide.max(1);
    let dtn_ref = LobattoRef::new(dtn_degree, dtn_extra_quad)?;
    let d = layout.dim;
    let tau = z[layout.n_coord];
    let taus = [tau, pair.period - tau];
    let orbit_shapes_per_el = orbit_ref.degree + 1;
    let n_quad = dtn_ref.nodes.len();
    let inv_sqrt_m: Vec<f64> = pair.masses.iter().map(|m| 1.0 / m.sqrt()).collect();

    // Precompute orbit Lobatto basis values at mapped sub-element quadrature nodes.
    let mut sub_orbit_shapes: Vec<Vec<LobattoShapes>> = Vec::with_capacity(sub);
    for s in 0..sub {
        let mut s_shapes = Vec::with_capacity(n_quad);
        for &xi_sub in &dtn_ref.nodes {
            // Map sub-element s in [0, sub) reference xi_sub in [-1, 1] -> parent element xi in [-1, 1].
            let frac = ((s as f64) + 0.5 * (xi_sub + 1.0)) / (sub as f64);
            let xi_parent = 2.0 * frac - 1.0;
            s_shapes.push(lobatto_shapes_at(orbit_ref.degree, xi_parent)?);
        }
        sub_orbit_shapes.push(s_shapes);
    }

    let mut sweeps: Vec<PanelDtnSweep> = Vec::with_capacity(2);
    let mut hessian_evals = 0usize;

    for alpha in 0..2 {
        let e_orbit = layout.elements[alpha];
        let e_dtn = e_orbit * sub;
        let h_dtn = 0.5 * taus[alpha] / (e_dtn as f64);
        let mut batch_x = Vec::with_capacity(e_dtn * n_quad * d);
        for e in 0..e_orbit {
            let offs = layout.element_offsets(alpha, e);
            for s in 0..sub {
                for q in 0..n_quad {
                    let sh = &sub_orbit_shapes[s][q];
                    for a in 0..d {
                        let mut xv = 0.0;
                        for i in 0..orbit_shapes_per_el {
                            xv += sh.values[i] * z[offs[i] + a];
                        }
                        batch_x.push(xv);
                    }
                }
            }
        }
        let total_pts = e_dtn * n_quad;
        let hess_list = if alpha == 0 {
            eval_batch_hessians(
                &mut pair.reactant,
                &batch_x,
                total_pts,
                d,
                &mut hessian_evals,
            )?
        } else {
            eval_batch_hessians(
                &mut pair.product,
                &batch_x,
                total_pts,
                d,
                &mut hessian_evals,
            )?
        };

        let mut condensed = Vec::with_capacity(e_dtn);
        for e_idx in (0..e_dtn).rev() {
            let mut curvs = Vec::with_capacity(n_quad);
            for q in 0..n_quad {
                let hp = &hess_list[e_idx * n_quad + q];
                let mut w = Array2::<f64>::zeros((d, d));
                for i in 0..d {
                    for j in 0..d {
                        w[[i, j]] =
                            0.5 * (hp[i * d + j] + hp[j * d + i]) * inv_sqrt_m[i] * inv_sqrt_m[j];
                    }
                }
                curvs.push(w);
            }
            condensed.push(condense_mass_weighted_element(&dtn_ref, h_dtn, d, &curvs)?);
        }
        sweeps.push(sweep_panel_inward(&condensed, true)?);
    }

    let s_plus = symmetrize(&(&sweeps[0].lambda_n + &sweeps[1].lambda_n));
    let s_minus = symmetrize(&(&sweeps[0].lambda_d + &sweeps[1].lambda_d));

    let (rigid_modes, log_det_g_rigid_hop, u_plus) = if free_cartesian {
        let hop = &z[..d];
        let (psi, _, log_det_g, r) = rigid_generator_matrix(hop, &pair.masses)?;
        let (_, u) = rigid_subspace_complement(&psi)?;
        (r, log_det_g, u)
    } else {
        (0, 0.0, Array2::eye(d))
    };

    let s_plus_reduced = if rigid_modes > 0 {
        symmetrize(&gemm_dot2_nd(
            gemm_dot2_nd(u_plus.t(), s_plus.view()).view(),
            u_plus.view(),
        ))
    } else {
        s_plus
    };

    let (log_det_s_plus, neg_s_plus, _) = sym_logabs_inertia(&s_plus_reduced, "DtN S_+ block")?;
    let (log_det_s_minus, neg_s_minus, _) = sym_logabs_inertia(&s_minus, "DtN S_- block")?;

    let log_det_neg_delta = [sweeps[0].log_det_neg_delta, sweeps[1].log_det_neg_delta];
    let neg_delta = [sweeps[0].neg_delta_parity, sweeps[1].neg_delta_parity];

    let sign_parity = (neg_delta[0] + neg_delta[1] + neg_s_plus + neg_s_minus) % 2;
    let prefactor_positive = sign_parity == 0;

    let ratio_terms = [
        ((rigid_modes as f64) - 2.0 * (d as f64)) * std::f64::consts::LN_2,
        log_det_neg_delta[0],
        log_det_neg_delta[1],
        log_det_g_rigid_hop,
        -log_det_s_plus,
        -log_det_s_minus,
    ];
    let log_prefactor_ratio = 0.5 * exact_sum_f64(&ratio_terms);

    Ok(DtnTwoPanelResult {
        log_prefactor_ratio,
        prefactor_positive,
        log_det_neg_delta,
        delta_log_scale: [sweeps[0].delta_log_scale, sweeps[1].delta_log_scale],
        log_det_s_plus,
        log_det_s_minus,
        neg_delta,
        neg_bubbles: [sweeps[0].neg_bubbles, sweeps[1].neg_bubbles],
        neg_s_plus,
        neg_s_minus,
        sign_parity,
        rigid_modes,
        log_det_g_rigid_hop,
        hessian_evals,
    })
}

/// Evaluate the exact two-panel Lobatto DtN fluctuation determinant ratio at a
/// converged golden-rule instanton `(z, tau)`.
pub fn two_panel_diabatic_dtn<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    layout: PanelLayout,
    lref: &LobattoRef,
    z: &[f64],
    free_cartesian: bool,
) -> Result<DtnTwoPanelResult, SiError> {
    let d = layout.dim;
    let tau = z[layout.n_coord];
    let taus = [tau, pair.period - tau];
    let shapes_per_el = lref.degree + 1;
    let n_quad = lref.nodes.len();
    let inv_sqrt_m: Vec<f64> = pair.masses.iter().map(|m| 1.0 / m.sqrt()).collect();

    let mut sweeps: Vec<PanelDtnSweep> = Vec::with_capacity(2);
    let mut hessian_evals = 0usize;

    for alpha in 0..2 {
        let e_cnt = layout.elements[alpha];
        let h_a = 0.5 * taus[alpha] / (e_cnt as f64);
        let mut batch_x = Vec::with_capacity(e_cnt * n_quad * d);
        for e in 0..e_cnt {
            let offs = layout.element_offsets(alpha, e);
            for q in 0..n_quad {
                let sh = &lref.shapes[q];
                for a in 0..d {
                    let mut xv = 0.0;
                    for i in 0..shapes_per_el {
                        xv += sh.values[i] * z[offs[i] + a];
                    }
                    batch_x.push(xv);
                }
            }
        }
        let total_pts = e_cnt * n_quad;
        let hess_list = if alpha == 0 {
            eval_batch_hessians(
                &mut pair.reactant,
                &batch_x,
                total_pts,
                d,
                &mut hessian_evals,
            )?
        } else {
            eval_batch_hessians(
                &mut pair.product,
                &batch_x,
                total_pts,
                d,
                &mut hessian_evals,
            )?
        };

        // Condense each element (stored outer -> inner: e = e_cnt - 1 down to 0).
        let mut condensed = Vec::with_capacity(e_cnt);
        for e in (0..e_cnt).rev() {
            let mut curvs = Vec::with_capacity(n_quad);
            for q in 0..n_quad {
                let hp = &hess_list[e * n_quad + q];
                let mut w = Array2::<f64>::zeros((d, d));
                for i in 0..d {
                    for j in 0..d {
                        w[[i, j]] =
                            0.5 * (hp[i * d + j] + hp[j * d + i]) * inv_sqrt_m[i] * inv_sqrt_m[j];
                    }
                }
                curvs.push(w);
            }
            condensed.push(condense_mass_weighted_element(lref, h_a, d, &curvs)?);
        }
        sweeps.push(sweep_panel_inward(&condensed, true)?);
    }

    let s_plus = symmetrize(&(&sweeps[0].lambda_n + &sweeps[1].lambda_n));
    let s_minus = symmetrize(&(&sweeps[0].lambda_d + &sweeps[1].lambda_d));

    let (rigid_modes, log_det_g_rigid_hop, u_plus) = if free_cartesian {
        let hop = &z[..d];
        let (psi, _, log_det_g, r) = rigid_generator_matrix(hop, &pair.masses)?;
        let (_, u) = rigid_subspace_complement(&psi)?;
        (r, log_det_g, u)
    } else {
        (0, 0.0, Array2::eye(d))
    };

    let s_plus_reduced = if rigid_modes > 0 {
        symmetrize(&gemm_dot2_nd(
            gemm_dot2_nd(u_plus.t(), s_plus.view()).view(),
            u_plus.view(),
        ))
    } else {
        s_plus
    };

    let (log_det_s_plus, neg_s_plus, _) = sym_logabs_inertia(&s_plus_reduced, "DtN S_+ block")?;
    let (log_det_s_minus, neg_s_minus, _) = sym_logabs_inertia(&s_minus, "DtN S_- block")?;

    let log_det_neg_delta = [sweeps[0].log_det_neg_delta, sweeps[1].log_det_neg_delta];
    let neg_delta = [sweeps[0].neg_delta_parity, sweeps[1].neg_delta_parity];

    // Overall sign of [det(-Delta_0) * det(-Delta_1)] / [det'(S_+) * det(S_-)]:
    let sign_parity = (neg_delta[0] + neg_delta[1] + neg_s_plus + neg_s_minus) % 2;
    let prefactor_positive = sign_parity == 0;

    let ratio_terms = [
        ((rigid_modes as f64) - 2.0 * (d as f64)) * std::f64::consts::LN_2,
        log_det_neg_delta[0],
        log_det_neg_delta[1],
        log_det_g_rigid_hop,
        -log_det_s_plus,
        -log_det_s_minus,
    ];
    let log_prefactor_ratio = 0.5 * exact_sum_f64(&ratio_terms);

    Ok(DtnTwoPanelResult {
        log_prefactor_ratio,
        prefactor_positive,
        log_det_neg_delta,
        delta_log_scale: [sweeps[0].delta_log_scale, sweeps[1].delta_log_scale],
        log_det_s_plus,
        log_det_s_minus,
        neg_delta,
        neg_bubbles: [sweeps[0].neg_bubbles, sweeps[1].neg_bubbles],
        neg_s_plus,
        neg_s_minus,
        sign_parity,
        rigid_modes,
        log_det_g_rigid_hop,
        hessian_evals,
    })
}

/// Build the initial two-panel Lobatto DOF vector from a [`LobattoGoldenSeed`].
fn init_lobatto_vector(
    layout: PanelLayout,
    seed: &LobattoGoldenSeed,
    period: f64,
    min_abs_tau: f64,
) -> Result<Vec<f64>, SiError> {
    let d = layout.dim;
    if seed.hop.len() != d || seed.reactant.len() != d {
        return Err(SiError::value(
            "LobattoGoldenSeed geometry length must match masses",
        ));
    }
    if !(seed.tau.is_finite()
        && seed.tau.abs() >= min_abs_tau
        && (period - seed.tau).abs() >= min_abs_tau)
    {
        return Err(SiError::value(
            "seed tau is too close to degenerate split 0 or beta*hbar",
        ));
    }
    let tp0 = seed.turning_reactant.as_deref().unwrap_or(&seed.hop);
    let tp1 = seed.turning_product.as_deref().unwrap_or(&seed.hop);
    if tp0.len() != d || tp1.len() != d {
        return Err(SiError::value(
            "turning point seed length must match masses",
        ));
    }

    let n_var = layout.n_coord + 1;
    let mut z = vec![0.0_f64; n_var];
    z[..d].copy_from_slice(&seed.hop);
    for (alpha, tp) in [(0usize, tp0), (1usize, tp1)] {
        let e_cnt = layout.elements[alpha];
        for v in 1..=e_cnt {
            let frac = (v as f64) / (e_cnt as f64);
            let off = layout.vertex_offset(alpha, v);
            for a in 0..d {
                z[off + a] = seed.hop[a] + frac * (tp[a] - seed.hop[a]);
            }
        }
    }
    z[layout.n_coord] = seed.tau;
    Ok(z)
}

/// Project out a precomputed orthonormal rigid-body basis `Q_rig` (`n_coord x r`)
/// from the Lobatto gradient, returning `(grad_proj, proj_inf, raw_inf, rig_inf, max_proj_idx)`.
fn project_orbit_grad_with_basis(
    layout: PanelLayout,
    q_rig: Option<&Array2<f64>>,
    grad: &[f64],
) -> (Vec<f64>, f64, f64, f64, usize) {
    let mut raw_inf = 0.0_f64;
    let mut raw_max_idx = 0usize;
    for (i, &v) in grad.iter().enumerate() {
        if v.abs() > raw_inf {
            raw_inf = v.abs();
            raw_max_idx = i;
        }
    }
    let Some(q_rig) = q_rig else {
        return (grad.to_vec(), raw_inf, raw_inf, 0.0, raw_max_idx);
    };

    let nc = layout.n_coord;
    let r = q_rig.ncols();
    let mut rig_coeffs = vec![0.0_f64; r];
    for c in 0..r {
        let mut dot = 0.0;
        for i in 0..nc {
            dot += q_rig[[i, c]] * grad[i];
        }
        rig_coeffs[c] = dot;
    }
    let rig_inf = rig_coeffs.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));

    let mut grad_proj = grad.to_vec();
    let mut proj_inf = grad[nc].abs();
    let mut max_proj_idx = nc;
    for i in 0..nc {
        let mut gi = grad[i];
        for c in 0..r {
            gi -= q_rig[[i, c]] * rig_coeffs[c];
        }
        grad_proj[i] = gi;
        if gi.abs() > proj_inf {
            proj_inf = gi.abs();
            max_proj_idx = i;
        }
    }
    (grad_proj, proj_inf, raw_inf, rig_inf, max_proj_idx)
}

/// Project out the global rigid-body modes `Q_rig(z)` from the Lobatto gradient
/// when `free_cartesian` is enabled, returning `(grad_proj, proj_inf, raw_inf, rig_inf, max_proj_idx)`.
///
/// For rotationally and translationally invariant analytic potentials,
/// `Q_rig^T grad == 0` to machine precision so `grad_proj == grad`. On finite
/// DFT quadrature grids (which break rotational invariance by `~1e-5 Eh/bohr`),
/// projecting `Q_rig` prevents artificial rigid-torque drift from polluting the
/// line-search merit norm and stationarity criterion.
fn project_orbit_grad(
    layout: PanelLayout,
    z: &[f64],
    masses: &[f64],
    free_cartesian: bool,
    grad: &[f64],
) -> Result<(Vec<f64>, f64, f64, f64, usize), SiError> {
    if !free_cartesian {
        return Ok(project_orbit_grad_with_basis(layout, None, grad));
    }
    let (q_rig, _) = build_orbit_rigid_basis(layout, z, masses)?;
    Ok(project_orbit_grad_with_basis(layout, Some(&q_rig), grad))
}

/// Form the symmetric scaled and rigid-projected Hessian `P_0 (D H D) P_0`,
/// where `D = diag(1, ..., 1, tau_scale)` rescales `tau` to dimensionless units
/// and `P_0 = diag(I - Q_0 Q_0^T, 1)` projects out the affine rigid-body gauge.
fn build_scaled_projected_hessian(
    hmat: &Array2<f64>,
    nc: usize,
    tau_scale: f64,
    q_fixed: Option<&Array2<f64>>,
) -> Array2<f64> {
    let mut a = hmat.clone();
    for i in 0..nc {
        a[[i, nc]] *= tau_scale;
        a[[nc, i]] *= tau_scale;
    }
    a[[nc, nc]] *= tau_scale * tau_scale;

    let Some(q) = q_fixed else {
        return symmetrize(&a);
    };
    let r = q.ncols();
    if r == 0 {
        return symmetrize(&a);
    }

    // W = A_cc * Q (nc x r), M = Q^T * W (r x r), u = Q^T * A_{c,tau} (r).
    let a_cc = a.slice(ndarray::s![..nc, ..nc]);
    let w = gemm_dot2_nd(a_cc, q.view());
    let m_mat = gemm_dot2_nd(q.t(), w.view());
    let qw = gemm_dot2_nd(q.view(), w.t());
    let qm = gemm_dot2_nd(q.view(), m_mat.view());
    let qmq = gemm_dot2_nd(qm.view(), q.t());

    for i in 0..nc {
        for j in 0..nc {
            a[[i, j]] = a[[i, j]] - qw[[i, j]] - qw[[j, i]] + qmq[[i, j]];
        }
    }
    let mut u = vec![0.0_f64; r];
    for c in 0..r {
        let mut dot = 0.0;
        for i in 0..nc {
            dot += q[[i, c]] * a[[i, nc]];
        }
        u[c] = dot;
    }
    for i in 0..nc {
        let mut corr = 0.0;
        for c in 0..r {
            corr += q[[i, c]] * u[c];
        }
        let v = a[[i, nc]] - corr;
        a[[i, nc]] = v;
        a[[nc, i]] = v;
    }
    symmetrize(&a)
}

/// Solve the exact trust-region Levenberg--Marquardt step
/// `d_tilde(mu) = -sum_k [lam_k / (lam_k^2 + mu)] (v_k^T g_tilde) v_k`
/// with `||d_tilde(mu)||_2 <= delta_tr` using the precomputed active eigenpairs
/// `(lam_k, ck = v_k^T g_tilde, col_idx)`.
///
/// Returns `(mu, d_tilde, norm_d_tilde, predicted_reduction)`.
fn solve_lm_trust_step(
    active: &[(f64, f64, usize)],
    evecs: &[f64],
    n_var: usize,
    delta_tr: f64,
) -> (f64, Vec<f64>, f64, f64) {
    let lam_max = active
        .iter()
        .fold(0.0_f64, |acc, &(lam, _, _)| acc.max(lam.abs()));
    let sing_floor = 1e-12 * lam_max.max(1.0);

    let step_norm_at = |mu: f64| -> f64 {
        let mut s2 = 0.0_f64;
        for &(lam, ck, _) in active {
            let denom = lam * lam + mu;
            if denom > 0.0 {
                let coeff = (lam * ck) / denom;
                s2 += coeff * coeff;
            }
        }
        s2.sqrt()
    };

    let pure_ok = active.iter().all(|&(lam, _, _)| lam.abs() > sing_floor);
    let mu = if pure_ok {
        let norm0 = step_norm_at(0.0);
        if norm0.is_finite() && norm0 <= delta_tr {
            0.0
        } else {
            let grad_phi_norm = active
                .iter()
                .map(|&(lam, ck, _)| (lam * ck).powi(2))
                .sum::<f64>()
                .sqrt();
            if !(grad_phi_norm.is_finite() && grad_phi_norm > 0.0) {
                0.0
            } else {
                let mut hi = (grad_phi_norm / delta_tr).max(1e-30);
                for _ in 0..80 {
                    if step_norm_at(hi) <= delta_tr {
                        break;
                    }
                    hi *= 4.0;
                }
                let mut lo = (1e-24 * lam_max * lam_max).min(hi * 1e-12).max(1e-300);
                for _ in 0..80 {
                    if step_norm_at(lo) >= delta_tr {
                        break;
                    }
                    lo *= 0.01;
                    if lo <= 1e-300 {
                        break;
                    }
                }
                for _ in 0..64 {
                    let mid = (lo * hi).sqrt();
                    if !(mid > lo && mid < hi) {
                        break;
                    }
                    if step_norm_at(mid) > delta_tr {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                hi
            }
        }
    } else {
        let grad_phi_norm = active
            .iter()
            .map(|&(lam, ck, _)| (lam * ck).powi(2))
            .sum::<f64>()
            .sqrt();
        if !(grad_phi_norm.is_finite() && grad_phi_norm > 0.0) {
            1.0
        } else {
            let mut hi = (grad_phi_norm / delta_tr).max(1e-30);
            for _ in 0..80 {
                if step_norm_at(hi) <= delta_tr {
                    break;
                }
                hi *= 4.0;
            }
            let mut lo = (1e-18 * lam_max * lam_max).min(hi * 1e-12).max(1e-300);
            for _ in 0..80 {
                if step_norm_at(lo) >= delta_tr {
                    break;
                }
                lo *= 0.01;
                if lo <= 1e-300 {
                    break;
                }
            }
            for _ in 0..64 {
                let mid = (lo * hi).sqrt();
                if !(mid > lo && mid < hi) {
                    break;
                }
                if step_norm_at(mid) > delta_tr {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            hi
        }
    };

    let mut d_tilde = vec![0.0_f64; n_var];
    let mut pred = 0.0_f64;
    let mut norm2_sq = 0.0_f64;
    for &(lam, ck, col) in active {
        let l2 = lam * lam;
        let denom = l2 + mu;
        if denom <= 0.0 {
            continue;
        }
        let coeff = -(lam * ck) / denom;
        norm2_sq += coeff * coeff;
        // Exact cancellation-free predicted reduction: 0.5 * ck^2 * (1 - (mu / (l2 + mu))^2)
        // = 0.5 * ck^2 * l2 * (l2 + 2*mu) / (l2 + mu)^2.
        pred += 0.5 * ck * ck * l2 * (l2 + 2.0 * mu) / (denom * denom);
        for row in 0..n_var {
            d_tilde[row] += coeff * evecs[row * n_var + col];
        }
    }
    (mu, d_tilde, norm2_sq.sqrt(), pred)
}

/// Core scaled Levenberg--Marquardt trust-region Newton solver on the two-panel
/// Lobatto action.
///
/// Rescales `tau` by `B = pair.period` to remove `O(B^2)` coordinate-vs-time
/// ill-conditioning, fixes an affine rigid-body gauge `Q_0 = Q_rig(z_init)` when
/// `free_cartesian` is true so `P_0 H P_0` is the exact symmetric Jacobian of
/// `P_0 grad S(z)` (even on non-rotationally-invariant Cartesian-prior surrogates),
/// and uses spectral Levenberg--Marquardt trust-region damping so indefinite
/// saddle Hessians cross near-singular manifolds (`det H = 0`) cleanly while
/// preserving exact quadratic Newton convergence (`mu = 0`) near the solution.
#[allow(clippy::too_many_arguments)]
fn run_two_panel_newton<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    layout: PanelLayout,
    lref: &LobattoRef,
    z: &mut [f64],
    tol: f64,
    max_iterations: usize,
    free_cartesian: bool,
    min_abs_tau: f64,
    trace_tag: Option<&str>,
    eg_evals: &mut usize,
    h_evals: &mut usize,
) -> Result<(ActionEval, usize, f64), SiError> {
    let nc = layout.n_coord;
    let n_var = nc + 1;
    let tau_scale = pair.period.abs().max(1.0);
    let mut q_fixed = if free_cartesian {
        let (q, _) = build_orbit_rigid_basis(layout, z, &pair.masses)?;
        Some(q)
    } else {
        None
    };
    let mut gauge_refreshed = false;

    let mut iterations = 0usize;
    let mut last_eval = evaluate_two_panel_action(pair, layout, lref, z, true, eg_evals, h_evals)?;
    let (mut cur_grad_proj, mut grad_inf, init_raw_inf, init_rig_inf, init_max_idx) =
        project_orbit_grad_with_basis(layout, q_fixed.as_ref(), &last_eval.grad);

    if let Some(tag) = trace_tag {
        eprintln!(
            "[{tag}] init n_coord={nc} tau/B={:.5} S={:.6} |gp|_inf={grad_inf:.3e} |g|_inf={init_raw_inf:.3e} |gr|_inf={init_rig_inf:.3e} g_tau={:.3e} max_i={init_max_idx}",
            z[nc] / pair.period,
            last_eval.action,
            last_eval.grad[nc]
        );
    }

    let delta_max = if free_cartesian { 8.0_f64 } else { 64.0_f64 };
    let mut delta_tr = if free_cartesian { 1.5_f64 } else { 4.0_f64 };

    while grad_inf > tol && iterations < max_iterations {
        let hmat = last_eval
            .hess
            .as_ref()
            .ok_or_else(|| SiError::runtime("missing Newton Hessian"))?;

        // Build scaled projected Hessian H_tilde_P = P_0 (D H D) P_0 and its eigendecomposition.
        let h_tilde_p = build_scaled_projected_hessian(hmat, nc, tau_scale, q_fixed.as_ref());
        let (evals, evecs) = linalg::eigh(&row_major(&h_tilde_p), n_var)?;

        // Scaled projected gradient g_tilde = D * cur_grad_proj.
        let mut g_tilde = cur_grad_proj.clone();
        g_tilde[nc] *= tau_scale;
        let cur_norm2 = blue_norm2(&g_tilde);

        // Identify active (non-rigid) eigenmodes and project g_tilde onto them.
        let mut active: Vec<(f64, f64, usize)> = Vec::with_capacity(n_var);
        for (col, &lam) in evals.iter().enumerate() {
            if let Some(ref q) = q_fixed {
                let r = q.ncols();
                let mut overlap_sq = 0.0_f64;
                for c in 0..r {
                    let mut dot = 0.0;
                    for row in 0..nc {
                        dot += q[[row, c]] * evecs[row * n_var + col];
                    }
                    overlap_sq += dot * dot;
                }
                if overlap_sq > 0.5 {
                    continue;
                }
            }
            let mut ck = 0.0_f64;
            for row in 0..n_var {
                ck += evecs[row * n_var + col] * g_tilde[row];
            }
            active.push((lam, ck, col));
        }

        let grad_phi_norm = active
            .iter()
            .map(|&(lam, ck, _)| (lam * ck).powi(2))
            .sum::<f64>()
            .sqrt();
        if !(grad_phi_norm.is_finite() && grad_phi_norm > 1e-30 * cur_norm2.max(1.0)) {
            if let Some(tag) = trace_tag {
                eprintln!(
                    "[{tag}] stopping at it={iterations}: ||H_P g_tilde||={grad_phi_norm:.3e} (singular merit minimum)"
                );
            }
            break;
        }

        let mut accepted = false;
        let mut next_z = z.to_vec();
        let mut tr_tries = 0usize;
        let mut last_mu = 0.0_f64;
        let mut last_rho = f64::NAN;
        let mut last_trial_n2 = f64::NAN;
        let mut last_max_coord_step = 0.0_f64;
        let mut last_dtau = 0.0_f64;

        for _ in 0..20 {
            let (mu, d_tilde, step_tilde_norm, pred) =
                solve_lm_trust_step(&active, &evecs, n_var, delta_tr);
            last_mu = mu;

            let mut step = d_tilde;
            step[nc] *= tau_scale;
            if let Some(ref q) = q_fixed {
                let r = q.ncols();
                for c in 0..r {
                    let mut dot = 0.0;
                    for i in 0..nc {
                        dot += q[[i, c]] * step[i];
                    }
                    for i in 0..nc {
                        step[i] -= q[[i, c]] * dot;
                    }
                }
            }

            let dtau = step[nc];
            let max_coord_step = step[..nc].iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
            last_max_coord_step = max_coord_step;
            last_dtau = dtau;

            for i in 0..n_var {
                next_z[i] = z[i] + step[i];
            }
            let next_tau = next_z[nc];
            if dtau.abs() > 0.45 * pair.period
                || next_tau.abs() < min_abs_tau
                || (pair.period - next_tau).abs() < min_abs_tau
                || (free_cartesian && max_coord_step > 0.75)
            {
                delta_tr = (0.5 * step_tilde_norm.min(delta_tr)).max(1e-12);
                continue;
            }

            tr_tries += 1;
            let trial =
                evaluate_two_panel_action(pair, layout, lref, &next_z, false, eg_evals, h_evals)?;
            let (trial_grad_proj, trial_proj_inf, _, _, _) =
                project_orbit_grad_with_basis(layout, q_fixed.as_ref(), &trial.grad);
            let mut trial_g_tilde = trial_grad_proj;
            trial_g_tilde[nc] *= tau_scale;
            let trial_norm2 = blue_norm2(&trial_g_tilde);
            last_trial_n2 = trial_norm2;

            let actual = 0.5 * (cur_norm2 * cur_norm2 - trial_norm2 * trial_norm2);
            let rho = if pred > 0.0 {
                actual / pred
            } else if trial_norm2 < cur_norm2 {
                1.0
            } else {
                -1.0
            };
            last_rho = rho;

            if trial_norm2.is_finite() && (rho > 1e-4 || trial_proj_inf <= tol || trial_norm2 < tol)
            {
                z.copy_from_slice(&next_z);
                if rho > 0.75 && mu > 0.0 {
                    delta_tr = (2.0 * delta_tr).min(delta_max);
                } else if rho < 0.25 {
                    delta_tr = (0.5 * step_tilde_norm.min(delta_tr)).max(1e-12);
                }
                accepted = true;
                break;
            }
            delta_tr = (0.25 * step_tilde_norm.min(delta_tr)).max(1e-12);
            if delta_tr <= 1e-12 {
                break;
            }
        }

        if !accepted {
            if let Some(tag) = trace_tag {
                eprintln!(
                    "[{tag}] it={} TR rejected (tries={tr_tries}, mu={last_mu:.2e}, delta={delta_tr:.2e}, rho={last_rho:.2e}, n2={cur_norm2:.3e}->{last_trial_n2:.3e}); stopping",
                    iterations + 1
                );
            }
            break;
        }

        iterations += 1;
        last_eval = evaluate_two_panel_action(pair, layout, lref, z, true, eg_evals, h_evals)?;
        let (proj_vec, proj_inf, raw_inf, rig_inf, max_idx) =
            project_orbit_grad_with_basis(layout, q_fixed.as_ref(), &last_eval.grad);
        cur_grad_proj = proj_vec;
        grad_inf = proj_inf;
        if let Some(tag) = trace_tag {
            eprintln!(
                "[{tag}] it={iterations:2} tr={tr_tries:2} mu={last_mu:.2e} d={delta_tr:.2e} rho={last_rho:+.2} |step|={last_max_coord_step:.3e} dtau={last_dtau:.3e} n2={cur_norm2:.3e}->{last_trial_n2:.3e} | tau/B={:.5} S={:.6} |gp|={grad_inf:.3e} |g|={raw_inf:.3e} |gr|={rig_inf:.3e} gt={:.3e} max_i={max_idx} eg={}",
                z[nc] / pair.period,
                last_eval.action,
                last_eval.grad[nc],
                *eg_evals
            );
        }
        if free_cartesian && grad_inf <= tol && !gauge_refreshed && iterations < max_iterations {
            let (q_live, _) = build_orbit_rigid_basis(layout, z, &pair.masses)?;
            let (live_vec, live_inf, _, _, _) =
                project_orbit_grad_with_basis(layout, Some(&q_live), &last_eval.grad);
            q_fixed = Some(q_live);
            cur_grad_proj = live_vec;
            grad_inf = live_inf;
            gauge_refreshed = true;
        }
    }

    if free_cartesian {
        let (_, live_inf, _, _, _) =
            project_orbit_grad(layout, z, &pair.masses, true, &last_eval.grad)?;
        grad_inf = live_inf;
    }

    Ok((last_eval, iterations, grad_inf))
}

/// Assemble the exact `d^2 S / d tau^2`, two-panel log-scaled DtN fluctuation
/// determinant, reactant partition function, and rate at a converged orbit `z`.
#[allow(clippy::too_many_arguments)]
fn finalize_golden_rule_rate<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    layout: PanelLayout,
    lref: &LobattoRef,
    seed: &LobattoGoldenSeed,
    options: &LobattoGoldenOptions,
    z: &[f64],
    true_action: f64,
    hmat: &Array2<f64>,
    iterations: usize,
    grad_inf: f64,
    mut eg_evals: usize,
    mut h_evals: usize,
) -> Result<LobattoGoldenRate, SiError> {
    let d = layout.dim;
    let nc = layout.n_coord;

    // Compute exact total derivative `d^2 S / d tau^2` via bordered Schur complement of `H`.
    let h_cc = hmat.slice(ndarray::s![..nc, ..nc]).to_owned();
    let h_ct: Vec<f64> = (0..nc).map(|i| hmat[[i, nc]]).collect();
    let h_tt = hmat[[nc, nc]];
    let u_vec: Vec<f64> = if options.free_cartesian {
        let (q_rig, r) = build_orbit_rigid_basis(layout, z, &pair.masses)?;
        let m = nc + r;
        let mut aug = Array2::<f64>::zeros((m, m));
        aug.slice_mut(ndarray::s![..nc, ..nc]).assign(&h_cc);
        aug.slice_mut(ndarray::s![..nc, nc..]).assign(&q_rig);
        aug.slice_mut(ndarray::s![nc.., ..nc]).assign(&q_rig.t());
        let mut rhs = vec![0.0_f64; m];
        rhs[..nc].copy_from_slice(&h_ct);
        let sol = linalg::solve(&row_major(&aug), m, &rhs)?;
        sol[..nc].to_vec()
    } else {
        linalg::solve(&row_major(&h_cc), nc, &h_ct)?
    };
    let tau_curvature = h_tt - exact_dot_f64(&h_ct, &u_vec);
    if !(tau_curvature.is_finite() && tau_curvature < 0.0) {
        return Err(SiError::runtime(format!(
            "golden-rule instanton requires d^2S/dtau^2 < 0, got {tau_curvature:.6e}"
        )));
    }

    // Two-panel log-scaled DtN fluctuation determinant.
    if options.dtn_use_surrogate_phase {
        pair.reactant.set_phase(Phase::Surrogate);
        pair.product.set_phase(Phase::Surrogate);
    }
    let dtn_res = two_panel_diabatic_dtn_refined(
        pair,
        layout,
        lref,
        z,
        options.free_cartesian,
        options.dtn_subdivide_per_element.max(1),
        options.dtn_degree_override.unwrap_or(options.degree),
        options.extra_quad_nodes,
    );
    if options.dtn_use_surrogate_phase {
        pair.reactant.set_phase(Phase::Orbit);
        pair.product.set_phase(Phase::Orbit);
    }
    let dtn = dtn_res?;
    h_evals += dtn.hessian_evals;
    if !dtn.prefactor_positive {
        return Err(SiError::runtime(format!(
            "golden-rule DtN fluctuation prefactor is imaginary (parity mismatch: neg_delta={:?}, neg_s+={}, neg_s-={})",
            dtn.neg_delta, dtn.neg_s_plus, dtn.neg_s_minus
        )));
    }

    // Reactant partition function `ln Z_R_tilde`.
    let beta = pair.period / pair.hbar;
    let v_r = match seed.reactant_energy_override {
        Some(v) => v,
        None => {
            eg_evals += 1;
            let res = pair.reactant.try_evaluate(&seed.reactant, 1, d, 0)?;
            res.energy[0]
        }
    };
    let h_r = match options.reactant_hessian_override {
        Some(ref h) => h.clone(),
        None => {
            let list = eval_batch_hessians(&mut pair.reactant, &seed.reactant, 1, d, &mut h_evals)?;
            list.into_iter()
                .next()
                .ok_or_else(|| SiError::runtime("missing reactant Hessian in batch evaluation"))?
        }
    };
    let (log_partition, _, r_reactant) = reactant_log_partition(
        &seed.reactant,
        v_r,
        &h_r,
        &pair.masses,
        beta,
        pair.hbar,
        options.free_cartesian,
        options.spin_degeneracy_reactant,
    )?;
    if options.free_cartesian && dtn.rigid_modes != r_reactant {
        return Err(SiError::runtime(format!(
            "rigid-body mode count mismatch between hop ({}) and reactant ({r_reactant})",
            dtn.rigid_modes
        )));
    }

    let hop_slice = &z[..d];
    let delta = pair.resolve_coupling(hop_slice)?;

    let log_rate_times_zr = exact_sum_f64(&[
        0.5 * (2.0 * PI * pair.hbar).ln(),
        2.0 * (delta.abs() / pair.hbar).ln(),
        -0.5 * (-tau_curvature).ln(),
        dtn.log_prefactor_ratio,
        -true_action / pair.hbar,
    ]);
    let log_rate = log_rate_times_zr - log_partition;

    // Sample the converged folded trajectories for diagnostics and plotting.
    let mut path_reactant = Vec::new();
    let mut path_product = Vec::new();
    let tau_star = z[layout.n_coord];
    for (alpha, dest) in [(0usize, &mut path_reactant), (1usize, &mut path_product)] {
        let e_cnt = layout.elements[alpha];
        let tau_a = if alpha == 0 {
            tau_star
        } else {
            pair.period - tau_star
        };
        let h_a = 0.5 * tau_a / (e_cnt as f64);
        for e in 0..e_cnt {
            let offs = layout.element_offsets(alpha, e);
            for (q, &xi) in lref.nodes.iter().enumerate() {
                let u = (e as f64) * h_a + 0.5 * (xi + 1.0) * h_a;
                let sh = &lref.shapes[q];
                let mut pt = vec![0.0_f64; d];
                for a in 0..d {
                    let mut xv = 0.0;
                    for i in 0..=lref.degree {
                        xv += sh.values[i] * z[offs[i] + a];
                    }
                    pt[a] = xv;
                }
                dest.push((u, pt));
            }
        }
    }

    let hop = z[..d].to_vec();
    let tp0_off = layout.vertex_offset(0, layout.elements[0]);
    let tp1_off = layout.vertex_offset(1, layout.elements[1]);
    let turning_reactant = z[tp0_off..tp0_off + d].to_vec();
    let turning_product = z[tp1_off..tp1_off + d].to_vec();

    Ok(LobattoGoldenRate {
        rate: log_rate.exp(),
        log_rate,
        rate_times_zr: log_rate_times_zr.exp(),
        log_rate_times_zr,
        action: true_action,
        tau: tau_star,
        tau_curvature,
        hop,
        turning_reactant,
        turning_product,
        path_reactant,
        path_product,
        dofs: z.to_vec(),
        log_partition,
        dtn,
        iterations,
        gradient_norm: grad_inf,
        energy_grad_evals: eg_evals,
        hessian_evals: h_evals,
    })
}

/// Solve the golden-rule nonadiabatic instanton on two folded Gauss--Lobatto
/// spectral-element panels and compute the exact rate via the log-scaled
/// two-panel DtN determinant.
pub fn lobatto_golden_rule_rate<R, P>(
    pair: &mut DiabaticPair<R, P>,
    seed: &LobattoGoldenSeed,
    options: &LobattoGoldenOptions,
) -> Result<LobattoGoldenRate, SiError>
where
    R: Pes,
    P: Pes,
{
    let d = pair.masses.len();
    if !(options.newton_tolerance.is_finite() && options.newton_tolerance > 0.0) {
        return Err(SiError::value("newton_tolerance must be positive"));
    }

    let layout = PanelLayout::new(
        d,
        options.elements_reactant,
        options.elements_product,
        options.degree,
    )?;
    let lref = LobattoRef::new(options.degree, options.extra_quad_nodes)?;
    let mut z = init_lobatto_vector(layout, seed, pair.period, options.min_abs_tau)?;

    let trace = std::env::var_os("SI_TRACE_LOBATTO").is_some();
    let trace_tag = if trace { Some("lobatto") } else { None };
    let mut eg_evals = 0usize;
    let mut h_evals = 0usize;
    let (last_eval, iterations, grad_inf) = run_two_panel_newton(
        pair,
        layout,
        &lref,
        &mut z,
        options.newton_tolerance,
        options.max_iterations,
        options.free_cartesian,
        options.min_abs_tau,
        trace_tag,
        &mut eg_evals,
        &mut h_evals,
    )?;

    if !grad_inf.is_finite() || grad_inf > 10.0 * options.newton_tolerance.max(1e-10) {
        return Err(SiError::runtime(format!(
            "two-panel Lobatto golden-rule Newton did not converge (||grad_proj||_inf = {grad_inf:.3e} after {iterations} iters)"
        )));
    }

    let hmat = last_eval
        .hess
        .as_ref()
        .ok_or_else(|| SiError::runtime("missing final Hessian for d2S/dtau2"))?;

    finalize_golden_rule_rate(
        pair,
        layout,
        &lref,
        seed,
        options,
        &z,
        last_eval.action,
        hmat,
        iterations,
        grad_inf,
        eg_evals,
        h_evals,
    )
}

/// Solve the golden-rule nonadiabatic instanton with a surrogate-first outer
/// loop: each pass solves the two-panel Lobatto Newton problem to tight
/// tolerance on the smooth GP surrogate (`Phase::Surrogate`, zero oracle calls),
/// then evaluates one batched `Phase::Orbit` pass on the true surfaces to fold
/// all quadrature points into the surrogates and check the true rigid-projected
/// stationarity residual.
///
/// The final action `S` is always evaluated from the true oracle (`Phase::Orbit`),
/// while `d^2 S / d tau^2` and the refined DtN fluctuation determinant use the
/// trained surrogate Hessians when `options.base.dtn_use_surrogate_phase` is true.
pub fn lobatto_golden_rule_surrogate_rate<R, P>(
    pair: &mut DiabaticPair<R, P>,
    seed: &LobattoGoldenSeed,
    options: &LobattoSurrogateOptions,
) -> Result<LobattoGoldenRate, SiError>
where
    R: Pes,
    P: Pes,
{
    let base = &options.base;
    let d = pair.masses.len();
    if !(base.newton_tolerance.is_finite() && base.newton_tolerance > 0.0) {
        return Err(SiError::value("newton_tolerance must be positive"));
    }
    if options.max_surrogate_passes == 0 {
        return Err(SiError::value("max_surrogate_passes must be at least 1"));
    }
    if !(options.surrogate_tolerance.is_finite() && options.surrogate_tolerance > 0.0) {
        return Err(SiError::value("surrogate_tolerance must be positive"));
    }
    if !(options.max_pass_coord_step.is_finite() && options.max_pass_coord_step > 0.0) {
        return Err(SiError::value("max_pass_coord_step must be positive"));
    }

    let layout = PanelLayout::new(
        d,
        base.elements_reactant,
        base.elements_product,
        base.degree,
    )?;
    let lref = LobattoRef::new(base.degree, base.extra_quad_nodes)?;
    let z0 = init_lobatto_vector(layout, seed, pair.period, base.min_abs_tau)?;

    let trace = std::env::var_os("SI_TRACE_LOBATTO").is_some();
    let tol_true = base.newton_tolerance;
    let mut eg_evals = 0usize;
    let mut h_evals = 0usize;

    // Pass 0: evaluate true oracle once at the initial orbit seed in one batch
    // so both surrogates immediately see the true anharmonic profile along the
    // initial panels (and warm-started orbits already at tolerance finish in 0 passes).
    pair.reactant.set_phase(Phase::Orbit);
    pair.product.set_phase(Phase::Orbit);
    let eval0 =
        evaluate_two_panel_action(pair, layout, &lref, &z0, false, &mut eg_evals, &mut h_evals)?;
    let (_, proj_inf0, raw_inf0, rig_inf0, max_idx0) =
        project_orbit_grad(layout, &z0, &pair.masses, base.free_cartesian, &eval0.grad)?;

    if trace {
        eprintln!(
            "[lobatto-surr] seed tau/B={:.5} S={:.6} |gp|={proj_inf0:.3e} |g|={raw_inf0:.3e} |gr|={rig_inf0:.3e} gt={:.3e} max_i={max_idx0} eg={eg_evals}",
            z0[layout.n_coord] / pair.period,
            eval0.action,
            eval0.grad[layout.n_coord]
        );
    }

    let mut best_z = z0;
    let mut best_action = eval0.action;
    let mut best_proj_inf = proj_inf0;
    let mut final_hmat: Option<Array2<f64>> = None;
    let mut outer_iters = 0usize;
    let mut stalled_passes = 0usize;
    let mut pass_step_cap = options.max_pass_coord_step;

    if best_proj_inf > tol_true {
        for pass in 1..=options.max_surrogate_passes {
            pair.reactant.set_phase(Phase::Surrogate);
            pair.product.set_phase(Phase::Surrogate);
            let mut z_cand = best_z.clone();
            let mut surr_eg = 0usize;
            let mut surr_h = 0usize;
            let surr_tag = if std::env::var_os("SI_TRACE_SURR").is_some() {
                Some("surr")
            } else {
                None
            };
            let surr_res = run_two_panel_newton(
                pair,
                layout,
                &lref,
                &mut z_cand,
                options.surrogate_tolerance,
                options.surrogate_max_iterations,
                base.free_cartesian,
                base.min_abs_tau,
                surr_tag,
                &mut surr_eg,
                &mut surr_h,
            );
            let (surr_iters, surr_grad) = match surr_res {
                Ok((_, it, g)) => (it, g),
                Err(e) => {
                    if trace {
                        eprintln!("[lobatto-surr] pass={pass} surrogate solve failed ({e}); stopping surrogate loop");
                    }
                    break;
                }
            };

            // Adaptive trust-region cap per outer pass to keep oracle queries physical.
            let mut dx_max = 0.0_f64;
            for i in 0..layout.n_coord {
                dx_max = dx_max.max((z_cand[i] - best_z[i]).abs());
            }
            let dtau = z_cand[layout.n_coord] - best_z[layout.n_coord];
            let mut scale = 1.0_f64;
            if dx_max > pass_step_cap {
                scale = scale.min(pass_step_cap / dx_max);
            }
            if dtau.abs() > 0.35 * pair.period {
                scale = scale.min((0.35 * pair.period) / dtau.abs());
            }
            if scale < 1.0 {
                for i in 0..=layout.n_coord {
                    z_cand[i] = best_z[i] + scale * (z_cand[i] - best_z[i]);
                }
            }
            // Ensure tau remains strictly away from degenerate endpoints.
            let tau_cand = z_cand[layout.n_coord];
            if tau_cand.abs() < base.min_abs_tau
                || (pair.period - tau_cand).abs() < base.min_abs_tau
            {
                z_cand[layout.n_coord] = best_z[layout.n_coord];
            }

            // One batched true-oracle evaluation teaches both GPs and measures
            // the exact true rigid-projected gradient at `z_cand`.
            pair.reactant.set_phase(Phase::Orbit);
            pair.product.set_phase(Phase::Orbit);
            let true_eval = evaluate_two_panel_action(
                pair,
                layout,
                &lref,
                &z_cand,
                false,
                &mut eg_evals,
                &mut h_evals,
            )?;
            let (_, proj_inf, raw_inf, rig_inf, max_idx) = project_orbit_grad(
                layout,
                &z_cand,
                &pair.masses,
                base.free_cartesian,
                &true_eval.grad,
            )?;
            outer_iters += 1;

            if trace {
                eprintln!(
                    "[lobatto-surr] pass={pass:2} surr_it={surr_iters:2} |g_s|={surr_grad:.2e} |dx|={dx_max:.3e} scale={scale:.2} | tau/B={:.5} S={:.6} |gp|={proj_inf:.3e} |g|={raw_inf:.3e} |gr|={rig_inf:.3e} gt={:.3e} max_i={max_idx} eg={eg_evals}",
                    z_cand[layout.n_coord] / pair.period,
                    true_eval.action,
                    true_eval.grad[layout.n_coord]
                );
            }

            if proj_inf < best_proj_inf {
                let improved_enough = proj_inf <= options.stall_ratio * best_proj_inf;
                best_z = z_cand;
                best_action = true_eval.action;
                best_proj_inf = proj_inf;
                pass_step_cap = (1.5 * pass_step_cap).min(options.max_pass_coord_step);
                stalled_passes = if improved_enough {
                    0
                } else {
                    stalled_passes + 1
                };
            } else {
                pass_step_cap = (0.5 * pass_step_cap).max(0.08);
                stalled_passes += 1;
            }

            if best_proj_inf <= tol_true {
                break;
            }
            if stalled_passes >= 3 {
                if trace {
                    eprintln!(
                        "[lobatto-surr] stalled after pass {pass} at |gp|={best_proj_inf:.3e} (tol={tol_true:.3e})"
                    );
                }
                break;
            }
        }
    }

    // Optional direct Phase::Orbit fallback steps starting from the best orbit.
    if best_proj_inf > tol_true && options.direct_fallback_iterations > 0 {
        pair.reactant.set_phase(Phase::Orbit);
        pair.product.set_phase(Phase::Orbit);
        let mut z_fb = best_z.clone();
        let fb_tag = if trace { Some("lobatto-fb") } else { None };
        let (fb_eval, fb_iters, fb_proj_inf) = run_two_panel_newton(
            pair,
            layout,
            &lref,
            &mut z_fb,
            tol_true,
            options.direct_fallback_iterations,
            base.free_cartesian,
            base.min_abs_tau,
            fb_tag,
            &mut eg_evals,
            &mut h_evals,
        )?;
        outer_iters += fb_iters;
        if fb_proj_inf < best_proj_inf {
            best_z = z_fb;
            best_action = fb_eval.action;
            best_proj_inf = fb_proj_inf;
            final_hmat = fb_eval.hess;
        }
    }

    if !best_proj_inf.is_finite() || best_proj_inf > 10.0 * tol_true.max(1e-10) {
        return Err(SiError::runtime(format!(
            "two-panel Lobatto golden-rule surrogate solver did not converge (||grad_proj||_inf = {best_proj_inf:.3e} after {outer_iters} outer passes)"
        )));
    }

    // Obtain final Hessian for exact `d^2 S / d tau^2` while keeping `best_action`
    // from the true oracle evaluation.
    let hmat = match final_hmat {
        Some(h) => h,
        None => {
            if base.dtn_use_surrogate_phase {
                pair.reactant.set_phase(Phase::Surrogate);
                pair.product.set_phase(Phase::Surrogate);
            } else {
                pair.reactant.set_phase(Phase::Orbit);
                pair.product.set_phase(Phase::Orbit);
            }
            let mut dummy_eg = 0usize;
            let eval_h_res = evaluate_two_panel_action(
                pair,
                layout,
                &lref,
                &best_z,
                true,
                if base.dtn_use_surrogate_phase {
                    &mut dummy_eg
                } else {
                    &mut eg_evals
                },
                &mut h_evals,
            );
            pair.reactant.set_phase(Phase::Orbit);
            pair.product.set_phase(Phase::Orbit);
            eval_h_res?
                .hess
                .ok_or_else(|| SiError::runtime("missing final Hessian for d2S/dtau2"))?
        }
    };

    finalize_golden_rule_rate(
        pair,
        layout,
        &lref,
        seed,
        base,
        &best_z,
        best_action,
        &hmat,
        outer_iters,
        best_proj_inf,
        eg_evals,
        h_evals,
    )
}

/// Re-evaluate the exact bordered Schur `d^2 S / d tau^2` and refined two-panel
/// DtN prefactor on an already-converged orbit `prev` using an updated curvature
/// model in `pair` (for example after re-anchoring a diabatic GP at the converged
/// corner-cut hop `x_hop`), preserving the exact converged true action `prev.action`
/// and consuming zero additional oracle energy/gradient calls when
/// `options.dtn_use_surrogate_phase` is enabled.
pub fn lobatto_golden_rule_reeval_rate<R, P>(
    pair: &mut DiabaticPair<R, P>,
    seed: &LobattoGoldenSeed,
    options: &LobattoGoldenOptions,
    prev: &LobattoGoldenRate,
) -> Result<LobattoGoldenRate, SiError>
where
    R: Pes,
    P: Pes,
{
    let d = pair.masses.len();
    let layout = PanelLayout::new(
        d,
        options.elements_reactant,
        options.elements_product,
        options.degree,
    )?;
    if prev.dofs.len() != layout.n_coord + 1 {
        return Err(SiError::value(format!(
            "lobatto_golden_rule_reeval_rate: dof length {} != expected {}",
            prev.dofs.len(),
            layout.n_coord + 1
        )));
    }
    let lref = LobattoRef::new(options.degree, options.extra_quad_nodes)?;
    let mut eg_evals = prev.energy_grad_evals;
    let mut h_evals = prev.hessian_evals;

    if options.dtn_use_surrogate_phase {
        pair.reactant.set_phase(Phase::Surrogate);
        pair.product.set_phase(Phase::Surrogate);
    } else {
        pair.reactant.set_phase(Phase::Orbit);
        pair.product.set_phase(Phase::Orbit);
    }
    let mut dummy_eg = 0usize;
    let eval_h_res = evaluate_two_panel_action(
        pair,
        layout,
        &lref,
        &prev.dofs,
        true,
        if options.dtn_use_surrogate_phase {
            &mut dummy_eg
        } else {
            &mut eg_evals
        },
        &mut h_evals,
    );
    pair.reactant.set_phase(Phase::Orbit);
    pair.product.set_phase(Phase::Orbit);
    let hmat = eval_h_res?
        .hess
        .ok_or_else(|| SiError::runtime("missing final Hessian for d2S/dtau2"))?;

    finalize_golden_rule_rate(
        pair,
        layout,
        &lref,
        seed,
        options,
        &prev.dofs,
        prev.action,
        &hmat,
        prev.iterations,
        prev.gradient_norm,
        eg_evals,
        h_evals,
    )
}

/// Exact multidimensional NA-TST and Weak-Coupling (Airy / crossed-linear)
/// tunneling rate at an MECP (Mukherjee, Petryczkiewicz & Richardson 2026, Eqs. 1--4).
#[allow(clippy::too_many_arguments)]
pub fn na_tst_and_wc_rate(
    x_mecp: &[f64],
    v_mecp: f64,
    grad_r: &[f64],
    grad_p: &[f64],
    hess_r: &[f64],
    hess_p: &[f64],
    x_reactant: &[f64],
    v_reactant: f64,
    hess_reactant: &[f64],
    masses: &[f64],
    delta: f64,
    beta: f64,
    hbar: f64,
    free_cartesian: bool,
    spin_degeneracy_reactant: f64,
) -> Result<NaTstWcRate, SiError> {
    let d = masses.len();
    if d == 0
        || x_mecp.len() != d
        || grad_r.len() != d
        || grad_p.len() != d
        || x_reactant.len() != d
        || d.checked_mul(d) != Some(hess_r.len())
        || d.checked_mul(d) != Some(hess_p.len())
        || d.checked_mul(d) != Some(hess_reactant.len())
        || !v_mecp.is_finite()
        || !v_reactant.is_finite()
        || !(delta.is_finite() && delta != 0.0)
        || !(beta.is_finite() && beta > 0.0)
        || !(hbar.is_finite() && hbar > 0.0)
    {
        return Err(SiError::value(
            "na_tst_and_wc_rate: invalid slice lengths or non-finite scalar arguments",
        ));
    }
    if masses.iter().any(|&m| !(m.is_finite() && m > 0.0))
        || x_mecp
            .iter()
            .chain(grad_r)
            .chain(grad_p)
            .chain(hess_r)
            .chain(hess_p)
            .any(|v| !v.is_finite())
    {
        return Err(SiError::value(
            "na_tst_and_wc_rate: non-finite MECP input or non-positive mass",
        ));
    }
    let inv_sqrt_m: Vec<f64> = masses.iter().map(|m| 1.0 / m.sqrt()).collect();
    let gr_mw: Vec<f64> = (0..d).map(|i| grad_r[i] * inv_sqrt_m[i]).collect();
    let gp_mw: Vec<f64> = (0..d).map(|i| grad_p[i] * inv_sqrt_m[i]).collect();
    let diff_mw: Vec<f64> = (0..d).map(|i| gr_mw[i] - gp_mw[i]).collect();
    let delta_grad_mw = blue_norm2(&diff_mw);
    if !(delta_grad_mw.is_finite() && delta_grad_mw > 0.0) {
        return Err(SiError::value(
            "NA-TST requires distinct reactant and product gradients at the MECP",
        ));
    }
    let normal: Vec<f64> = diff_mw.iter().map(|v| v / delta_grad_mw).collect();
    let slope_r = exact_dot_f64(&normal, &gr_mw);
    let slope_p = exact_dot_f64(&normal, &gp_mw);
    // Seam Lagrange multiplier lambda = -g_P / (g_R - g_P) so lambda * g_R + (1 - lambda) * g_P = 0.
    let lambda = -slope_p / (slope_r - slope_p);

    // Effective mass-weighted seam Hessian W_eff = lambda W_R + (1 - lambda) W_P.
    let mut w_eff = Array2::<f64>::zeros((d, d));
    for i in 0..d {
        for j in 0..d {
            let hr_ij = 0.5 * (hess_r[i * d + j] + hess_r[j * d + i]);
            let hp_ij = 0.5 * (hess_p[i * d + j] + hess_p[j * d + i]);
            w_eff[[i, j]] =
                (lambda * hr_ij + (1.0 - lambda) * hp_ij) * inv_sqrt_m[i] * inv_sqrt_m[j];
        }
    }

    // Build orthonormal basis of excluded subspace: rigid modes (if free) + seam normal `n`.
    let (r, log_det_g_mecp, excluded) = if free_cartesian {
        let (psi, _, log_det_g, r) = rigid_generator_matrix(x_mecp, masses)?;
        let mut ex = Array2::<f64>::zeros((d, r + 1));
        ex.slice_mut(ndarray::s![.., ..r]).assign(&psi);
        for i in 0..d {
            ex[[i, r]] = normal[i];
        }
        (r, log_det_g, ex)
    } else {
        let mut ex = Array2::<f64>::zeros((d, 1));
        for i in 0..d {
            ex[[i, 0]] = normal[i];
        }
        (0, 0.0, ex)
    };

    let n_ex = r + 1;
    let (q_ex_vec, rank) = linalg::orthonormal_span(&row_major(&excluded), d, n_ex)?;
    if rank != n_ex {
        return Err(SiError::runtime(
            "MECP seam normal lies inside rigid-body subspace",
        ));
    }
    let q_ex = Array2::from_shape_vec((d, n_ex), q_ex_vec)
        .map_err(|_| SiError::runtime("MECP excluded basis reshape failed"))?;
    let n_seam = d - n_ex;
    let mut seam_frequencies = Vec::with_capacity(n_seam);
    let mut log_z_mecp_terms = Vec::with_capacity(n_seam + 3);
    if r > 0 {
        log_z_mecp_terms.push(-0.5 * (r as f64) * (beta * hbar).ln());
        log_z_mecp_terms.push(0.5 * log_det_g_mecp);
    }
    if n_seam > 0 {
        let proj = symmetrize(&(Array2::<f64>::eye(d) - gemm_dot2_nd(q_ex.view(), q_ex.t())));
        let (_, evecs) = linalg::eigh(&row_major(&proj), d)?;
        let evecs = Array2::from_shape_vec((d, d), evecs)
            .map_err(|_| SiError::runtime("MECP seam basis reshape failed"))?;
        let u_seam = evecs.slice(ndarray::s![.., d - n_seam..]).to_owned();
        let w_seam = symmetrize(&gemm_dot2_nd(
            gemm_dot2_nd(u_seam.t(), w_eff.view()).view(),
            u_seam.view(),
        ));
        let evals = linalg::eigvalsh_values(&row_major(&w_seam), n_seam)?;
        for &ev in &evals {
            if !(ev.is_finite() && ev > 0.0) {
                return Err(SiError::runtime(format!(
                    "MECP seam Hessian has non-positive mode {ev:.3e}"
                )));
            }
            let omega = ev.sqrt();
            seam_frequencies.push(omega);
            log_z_mecp_terms
                .push(-(std::f64::consts::LN_2 + log_sinh_positive(0.5 * beta * hbar * omega)));
        }
    }
    let log_z_mecp = exact_sum_f64(&log_z_mecp_terms);

    let (log_z_r, reactant_frequencies, r_reactant) = reactant_log_partition(
        x_reactant,
        v_reactant,
        hess_reactant,
        masses,
        beta,
        hbar,
        free_cartesian,
        spin_degeneracy_reactant,
    )?;
    if free_cartesian && r != r_reactant {
        return Err(SiError::runtime(format!(
            "NA-TST rigid-body mode count mismatch between MECP ({r}) and reactant ({r_reactant})"
        )));
    }

    let log_na_tst_rate = exact_sum_f64(&[
        0.5 * (2.0 * PI / (beta * hbar * hbar)).ln(),
        2.0 * delta.abs().ln() - hbar.ln() - delta_grad_mw.ln(),
        log_z_mecp - log_z_r,
        -beta * v_mecp,
    ]);
    let na_tst_rate = log_na_tst_rate.exp();

    // WC onset energy: (k_B T_o)^3 = (hbar^2 / 24) * (g_R g_P / (g_R - g_P))^2.
    let g_eff = (slope_r * slope_p) / (slope_r - slope_p);
    let kb_t_onset = ((hbar * hbar / 24.0) * g_eff * g_eff).cbrt();
    let t_onset_over_t = beta * kb_t_onset;
    let kappa_wc = (t_onset_over_t.powi(3)).exp();
    let wc_rate = na_tst_rate * kappa_wc;

    Ok(NaTstWcRate {
        na_tst_rate,
        log_na_tst_rate,
        wc_rate,
        kappa_wc,
        t_onset_over_t,
        kb_t_onset,
        barrier: v_mecp - v_reactant,
        delta_grad_mw,
        slopes_mw: (slope_r, slope_p),
        seam_frequencies,
        reactant_frequencies,
    })
}

/// Primitive `N`-bead nonadiabatic ring-polymer golden-rule instanton comparator
/// (Richardson, Bauer & Thoss 2015, Eqs. 39--51), supporting both anchored systems
/// and free 3D Cartesian molecules with exact rigid-mode removal.
///
/// Used as a head-to-head `O(N^-2)` discretization comparator and as an independent
/// full-ring check of the two-panel Lobatto DtN rigid-mode theorem.
#[allow(clippy::too_many_arguments)]
pub fn rpi_golden_rule_rate<R, P>(
    pair: &mut DiabaticPair<R, P>,
    seed: &LobattoGoldenSeed,
    n_beads_reactant: usize,
    n_beads_product: usize,
    free_cartesian: bool,
    spin_degeneracy_reactant: f64,
    newton_tolerance: f64,
    max_iterations: usize,
) -> Result<RpiGoldenRate, SiError>
where
    R: Pes,
    P: Pes,
{
    let d = pair.masses.len();
    if n_beads_reactant < 2 || n_beads_product < 2 {
        return Err(SiError::value("RPI requires at least 2 beads per surface"));
    }
    // Folded half-ring:
    // Surface 0: `n0` segments of step `eps_0 = tau / (2 * n0)` from bead 0 (hop) to bead `n0` (turning point 0).
    // Surface 1: `n1` segments of step `eps_1 = (B - tau) / (2 * n1)` from bead 0 (hop) to bead `n1` (turning point 1).
    // Note: full ring has `N_0 = 2 * n0` beads on surface 0 and `N_1 = 2 * n1` beads on surface 1.
    //Wait: to match standard Richardson-Bauer-Thoss convention where `N_0` is total beads on surface 0
    // (even, `N_0 = 2 * half_0`), take `half_0 = n_beads_reactant / 2`, `half_1 = n_beads_product / 2`!
    // Even simpler: use the FULL unfolded `N = N_0 + N_1` ring directly for the determinant so there is
    // ZERO assumption of folding in the determinant check! That independently tests the folding + rigid-mode theorem!
    let n0 = n_beads_reactant;
    let n1 = n_beads_product;
    let n_tot = n0 + n1;
    let nc = n_tot * d;
    let n_var = nc + 1;

    // Initialize ring linearly from hop (bead 0, bead n0) to turning points (bead n0/2, bead n0 + n1/2).
    let tp0 = seed.turning_reactant.as_deref().unwrap_or(&seed.hop);
    let tp1 = seed.turning_product.as_deref().unwrap_or(&seed.hop);
    let mut z = vec![0.0_f64; n_var];
    for j in 0..n0 {
        let s = (j as f64) / (n0 as f64); // 0 -> 0.5 -> 1
        let tri = 1.0 - (2.0 * s - 1.0).abs();
        for a in 0..d {
            z[j * d + a] = seed.hop[a] + tri * (tp0[a] - seed.hop[a]);
        }
    }
    for j in 0..n1 {
        let s = (j as f64) / (n1 as f64);
        let tri = 1.0 - (2.0 * s - 1.0).abs();
        for a in 0..d {
            z[(n0 + j) * d + a] = seed.hop[a] + tri * (tp1[a] - seed.hop[a]);
        }
    }
    z[nc] = seed.tau;

    // Ring action:
    // S_N = sum_{j=0}^{n0-1} [ (1/(2 eps0)) ||M^{1/2}(x_{j+1}-x_j)||^2 + (eps0/2)(V_0(x_j) + V_0(x_{j+1})) ]
    //     + sum_{j=n0}^{n_tot-1} [ (1/(2 eps1)) ||M^{1/2}(x_{j+1}-x_j)||^2 + (eps1/2)(V_1(x_j) + V_1(x_{j+1})) ]
    // where x_{n_tot} = x_0, hop beads are x_0 and x_{n0}.
    let eval_ring = |pair: &mut DiabaticPair<R, P>,
                     z: &[f64],
                     need_hess: bool,
                     eg_cnt: &mut usize,
                     h_cnt: &mut usize|
     -> Result<ActionEval, SiError> {
        let tau = z[nc];
        let eps0 = tau / (n0 as f64);
        let eps1 = (pair.period - tau) / (n1 as f64);
        let deps0 = 1.0 / (n0 as f64);
        let deps1 = -1.0 / (n1 as f64);

        // Surface 0 evaluates beads 0..=n0 (n0 + 1 beads: 0..n0 plus bead n0).
        // Surface 1 evaluates beads n0..n_tot plus bead 0 (n1 + 1 beads).
        let mut xs0 = Vec::with_capacity((n0 + 1) * d);
        for j in 0..=n0 {
            let idx = j % n_tot;
            xs0.extend_from_slice(&z[idx * d..(idx + 1) * d]);
        }
        let mut xs1 = Vec::with_capacity((n1 + 1) * d);
        for j in 0..=n1 {
            let idx = (n0 + j) % n_tot;
            xs1.extend_from_slice(&z[idx * d..(idx + 1) * d]);
        }

        let (e0, g0, h0) = if need_hess {
            let (e, g, h) = eval_batch_egh(&mut pair.reactant, &xs0, n0 + 1, d, eg_cnt, h_cnt)?;
            (e, g, Some(h))
        } else {
            let (e, g) = eval_batch_eg(&mut pair.reactant, &xs0, n0 + 1, d, eg_cnt)?;
            (e, g, None)
        };
        let (e1, g1, h1) = if need_hess {
            let (e, g, h) = eval_batch_egh(&mut pair.product, &xs1, n1 + 1, d, eg_cnt, h_cnt)?;
            (e, g, Some(h))
        } else {
            let (e, g) = eval_batch_eg(&mut pair.product, &xs1, n1 + 1, d, eg_cnt)?;
            (e, g, None)
        };

        let mut action = 0.0;
        let mut grad = vec![0.0_f64; n_var];
        let mut hess = if need_hess {
            Some(Array2::<f64>::zeros((n_var, n_var)))
        } else {
            None
        };

        let mut add_segment_chain =
            |n_seg: usize,
             start_bead: usize,
             eps: f64,
             deps: f64,
             e_arr: &[f64],
             g_arr: &[f64],
             h_arr: Option<&[Vec<f64>]>| {
                let mut k_sum = 0.0;
                let mut u_sum = 0.0;
                for j in 0..n_seg {
                    let b_a = (start_bead + j) % n_tot;
                    let b_b = (start_bead + j + 1) % n_tot;
                    let mut sq = 0.0;
                    for a in 0..d {
                        let diff = z[b_b * d + a] - z[b_a * d + a];
                        sq += pair.masses[a] * diff * diff;
                        let f = pair.masses[a] * diff / eps;
                        grad[b_a * d + a] -= f;
                        grad[b_b * d + a] += f;
                        if let Some(ref mut hm) = hess {
                            let ft = -pair.masses[a] * diff * deps / (eps * eps);
                            hm[[b_a * d + a, nc]] -= ft;
                            hm[[nc, b_a * d + a]] -= ft;
                            hm[[b_b * d + a, nc]] += ft;
                            hm[[nc, b_b * d + a]] += ft;
                            let k = pair.masses[a] / eps;
                            hm[[b_a * d + a, b_a * d + a]] += k;
                            hm[[b_b * d + a, b_b * d + a]] += k;
                            hm[[b_a * d + a, b_b * d + a]] -= k;
                            hm[[b_b * d + a, b_a * d + a]] -= k;
                        }
                    }
                    k_sum += 0.5 * sq / eps;
                }
                for j in 0..=n_seg {
                    let w = if j == 0 || j == n_seg { 0.5 } else { 1.0 };
                    let bead = (start_bead + j) % n_tot;
                    u_sum += w * eps * e_arr[j];
                    for a in 0..d {
                        grad[bead * d + a] += w * eps * g_arr[j * d + a];
                    }
                    if let Some(ref mut hm) = hess {
                        for a in 0..d {
                            let pt = w * deps * g_arr[j * d + a];
                            hm[[bead * d + a, nc]] += pt;
                            hm[[nc, bead * d + a]] += pt;
                        }
                        if let Some(hl) = h_arr {
                            let hp = &hl[j];
                            for a in 0..d {
                                for b in 0..d {
                                    hm[[bead * d + a, bead * d + b]] += w * eps * hp[a * d + b];
                                }
                            }
                        }
                    }
                }
                action += k_sum + u_sum;
                grad[nc] += deps * (u_sum - k_sum) / eps;
                if let Some(ref mut hm) = hess {
                    hm[[nc, nc]] += 2.0 * (deps / eps).powi(2) * k_sum;
                }
            };

        add_segment_chain(n0, 0, eps0, deps0, &e0, &g0, h0.as_deref());
        add_segment_chain(n1, n0, eps1, deps1, &e1, &g1, h1.as_deref());
        if let Some(ref mut hm) = hess {
            *hm = symmetrize(hm);
        }
        Ok(ActionEval { action, grad, hess })
    };

    // Build global rigid-body basis on the full N-bead ring (if free_cartesian).
    let ring_masses = pair.masses.clone();
    let ring_rigid_basis = |z: &[f64]| -> Result<(Array2<f64>, usize, f64), SiError> {
        let n_atoms = d / 3;
        let hop = &z[..d];
        let linear = molecule_is_linear(hop, &ring_masses)?;
        let n_rot = if n_atoms <= 1 {
            0
        } else if linear {
            2
        } else {
            3
        };
        let r = 3 + n_rot;
        let mut m_tot = 0.0;
        let mut com = [0.0; 3];
        for a in 0..n_atoms {
            let m = ring_masses[3 * a];
            m_tot += m;
            for c in 0..3 {
                com[c] += m * hop[3 * a + c];
            }
        }
        for c in 0..3 {
            com[c] /= m_tot;
        }
        let axes: Vec<[f64; 3]> = if n_rot == 0 {
            Vec::new()
        } else if n_rot == 3 {
            vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        } else {
            let inertia = principal_inertia(hop, &ring_masses)?;
            let mut active: Vec<(f64, [f64; 3])> = inertia
                .moments
                .iter()
                .copied()
                .zip(inertia.axes.iter().copied())
                .filter(|(m, _)| *m > inertia.floor)
                .collect();
            active.sort_by(|a, b| b.0.total_cmp(&a.0));
            active.into_iter().take(n_rot).map(|(_, ax)| ax).collect()
        };
        // Mass-weighted `Z_orbit` (`nc x r`) for exact `det(Z_orbit^T Z_orbit)` AND Cartesian basis for Newton.
        let mut z_mw = Array2::<f64>::zeros((nc, r));
        for bead in 0..n_tot {
            for a in 0..n_atoms {
                let sm = ring_masses[3 * a].sqrt();
                for mu in 0..3 {
                    z_mw[[bead * d + 3 * a + mu, mu]] = sm;
                }
                let rx = z[bead * d + 3 * a] - com[0];
                let ry = z[bead * d + 3 * a + 1] - com[1];
                let rz = z[bead * d + 3 * a + 2] - com[2];
                for (k, axis) in axes.iter().enumerate() {
                    z_mw[[bead * d + 3 * a, 3 + k]] = sm * (axis[1] * rz - axis[2] * ry);
                    z_mw[[bead * d + 3 * a + 1, 3 + k]] = sm * (axis[2] * rx - axis[0] * rz);
                    z_mw[[bead * d + 3 * a + 2, 3 + k]] = sm * (axis[0] * ry - axis[1] * rx);
                }
            }
        }
        let gram = gemm_dot2_nd(z_mw.t(), z_mw.view());
        let (log_det_g_orbit, _, _) = sym_logabs_inertia(&gram, "RPI Z_orbit Gram")?;
        Ok((z_mw, r, log_det_g_orbit))
    };

    let mut eg_evals = 0usize;
    let mut h_evals = 0usize;
    let mut iterations = 0usize;
    let mut last = eval_ring(pair, &z, true, &mut eg_evals, &mut h_evals)?;
    let mut grad_inf = last.grad.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));

    while grad_inf > newton_tolerance && iterations < max_iterations {
        let hmat = last
            .hess
            .as_ref()
            .ok_or_else(|| SiError::runtime("missing RPI Newton Hessian"))?;
        let step: Vec<f64> = if free_cartesian {
            let (z_mw, r, _) = ring_rigid_basis(&z)?;
            // Convert mass-weighted rigid basis to Cartesian (`M^{-1/2} z_mw`) and orthonormalize.
            let mut z_cart = z_mw.clone();
            for bead in 0..n_tot {
                for a in 0..d {
                    let isqm = 1.0 / pair.masses[a].sqrt();
                    for col in 0..r {
                        z_cart[[bead * d + a, col]] *= isqm;
                    }
                }
            }
            let (q_vec, _) = linalg::orthonormal_span(&row_major(&z_cart), nc, r)?;
            let q_rig = Array2::from_shape_vec((nc, r), q_vec)
                .map_err(|_| SiError::runtime("RPI rigid basis reshape failed"))?;
            let m = n_var + r;
            let mut aug = Array2::<f64>::zeros((m, m));
            aug.slice_mut(ndarray::s![..n_var, ..n_var]).assign(hmat);
            aug.slice_mut(ndarray::s![..nc, n_var..]).assign(&q_rig);
            aug.slice_mut(ndarray::s![n_var.., ..nc]).assign(&q_rig.t());
            let mut rhs = vec![0.0_f64; m];
            for i in 0..n_var {
                rhs[i] = -last.grad[i];
            }
            let sol = linalg::solve(&row_major(&aug), m, &rhs)?;
            sol[..n_var].to_vec()
        } else {
            let rhs: Vec<f64> = last.grad.iter().map(|v| -*v).collect();
            linalg::solve(&row_major(hmat), n_var, &rhs)?
        };
        let cur_n2 = blue_norm2(&last.grad);
        let mut alpha_ls = 1.0_f64;
        if step[nc].abs() > 0.45 * pair.period {
            alpha_ls = (0.45 * pair.period) / step[nc].abs();
        }
        if free_cartesian {
            let max_coord_step = step[..nc].iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
            if max_coord_step > 0.45 {
                alpha_ls = alpha_ls.min(0.45 / max_coord_step);
            }
        }
        let alpha_cap = alpha_ls;
        let mut accepted = false;
        let mut next_z = z.clone();
        for _ in 0..20 {
            for i in 0..n_var {
                next_z[i] = z[i] + alpha_ls * step[i];
            }
            let nt = next_z[nc];
            if nt.abs() < 1e-8 || (pair.period - nt).abs() < 1e-8 {
                alpha_ls *= 0.5;
                continue;
            }
            let trial = eval_ring(pair, &next_z, false, &mut eg_evals, &mut h_evals)?;
            let tn2 = blue_norm2(&trial.grad);
            if tn2.is_finite() && (tn2 < (1.0 - 1e-4 * alpha_ls) * cur_n2 || tn2 < newton_tolerance)
            {
                z = next_z;
                accepted = true;
                break;
            }
            alpha_ls *= 0.5;
        }
        if !accepted {
            let mut damp = 0.125 * alpha_cap;
            let mut damped_ok = false;
            for _ in 0..20 {
                let nt = z[nc] + damp * step[nc];
                if nt.abs() >= 1e-8 && (pair.period - nt).abs() >= 1e-8 {
                    for i in 0..n_var {
                        z[i] += damp * step[i];
                    }
                    damped_ok = true;
                    break;
                }
                damp *= 0.5;
            }
            if !damped_ok {
                break;
            }
        }
        iterations += 1;
        last = eval_ring(pair, &z, true, &mut eg_evals, &mut h_evals)?;
        grad_inf = last.grad.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    }
    if !grad_inf.is_finite() || grad_inf > 10.0 * newton_tolerance.max(1e-10) {
        return Err(SiError::runtime(format!(
            "RPI golden-rule Newton did not converge (||grad||_inf = {grad_inf:.3e})"
        )));
    }

    // Mass-weight the `nc x nc` bead Hessian `H_mw = M^{-1/2} H_cc M^{-1/2}`.
    let hmat = last
        .hess
        .as_ref()
        .ok_or_else(|| SiError::runtime("missing final RPI Hessian"))?;
    let mut h_mw = Array2::<f64>::zeros((nc, nc));
    let inv_sm: Vec<f64> = pair.masses.iter().map(|m| 1.0 / m.sqrt()).collect();
    for i in 0..nc {
        let si = inv_sm[i % d];
        for j in 0..nc {
            h_mw[[i, j]] = hmat[[i, j]] * si * inv_sm[j % d];
        }
    }
    h_mw = symmetrize(&h_mw);

    // Exact `d^2 S / d tau^2`.
    let h_ct_mw: Vec<f64> = (0..nc).map(|i| hmat[[i, nc]] * inv_sm[i % d]).collect();
    let h_tt = hmat[[nc, nc]];
    let (r, log_det_g_orbit, log_det_h_prime, neg_h_prime) = if free_cartesian {
        let (z_mw, r, log_det_g_orbit) = ring_rigid_basis(&z)?;
        let (q_vec, _) = linalg::orthonormal_span(&row_major(&z_mw), nc, r)?;
        let q = Array2::from_shape_vec((nc, r), q_vec)
            .map_err(|_| SiError::runtime("RPI q reshape failed"))?;
        let proj = symmetrize(&(Array2::<f64>::eye(nc) - gemm_dot2_nd(q.view(), q.t())));
        let (_, evecs) = linalg::eigh(&row_major(&proj), nc)?;
        let evecs = Array2::from_shape_vec((nc, nc), evecs)
            .map_err(|_| SiError::runtime("RPI complement reshape failed"))?;
        let u = evecs.slice(ndarray::s![.., r..]).to_owned();
        let h_red = symmetrize(&gemm_dot2_nd(
            gemm_dot2_nd(u.t(), h_mw.view()).view(),
            u.view(),
        ));
        let (ld, neg, _) = sym_logabs_inertia(&h_red, "RPI reduced ring Hessian")?;
        (r, log_det_g_orbit, ld, neg)
    } else {
        let (ld, neg, _) = sym_logabs_inertia(&h_mw, "RPI full ring Hessian")?;
        (0, 0.0, ld, neg)
    };

    let u_tau: Vec<f64> = if free_cartesian {
        let (z_mw, r, _) = ring_rigid_basis(&z)?;
        let (q_vec, _) = linalg::orthonormal_span(&row_major(&z_mw), nc, r)?;
        let q = Array2::from_shape_vec((nc, r), q_vec)
            .map_err(|_| SiError::runtime("RPI q_tau reshape failed"))?;
        let m = nc + r;
        let mut aug = Array2::<f64>::zeros((m, m));
        aug.slice_mut(ndarray::s![..nc, ..nc]).assign(&h_mw);
        aug.slice_mut(ndarray::s![..nc, nc..]).assign(&q);
        aug.slice_mut(ndarray::s![nc.., ..nc]).assign(&q.t());
        let mut rhs = vec![0.0_f64; m];
        rhs[..nc].copy_from_slice(&h_ct_mw);
        let sol = linalg::solve(&row_major(&aug), m, &rhs)?;
        sol[..nc].to_vec()
    } else {
        linalg::solve(&row_major(&h_mw), nc, &h_ct_mw)?
    };
    let tau_curvature = h_tt - exact_dot_f64(&h_ct_mw, &u_tau);
    if !(tau_curvature.is_finite() && tau_curvature < 0.0) {
        return Err(SiError::runtime(format!(
            "RPI golden-rule requires d^2S/dtau^2 < 0, got {tau_curvature:.6e}"
        )));
    }

    let tau_star = z[nc];
    let eps0 = tau_star / (n0 as f64);
    let eps1 = (pair.period - tau_star) / (n1 as f64);
    // Verify fluctuation determinant sign parity: eps0^{n0*d} * eps1^{n1*d} * det'(H_mw) > 0.
    let neg_eps = (if eps0 < 0.0 { n0 * d } else { 0 }) + (if eps1 < 0.0 { n1 * d } else { 0 });
    if (neg_eps + neg_h_prime) % 2 != 0 {
        return Err(SiError::runtime(format!(
            "RPI golden-rule fluctuation prefactor is imaginary (neg_eps={neg_eps}, neg_h={neg_h_prime})"
        )));
    }
    // Exact path-integral prefactor:
    // sqrt( det(Z_orbit^T Z_orbit) / (|eps0|^{n0*d} |eps1|^{n1*d} |det' H_mw|) )
    let log_eps_prod = (n0 * d) as f64 * eps0.abs().ln() + (n1 * d) as f64 * eps1.abs().ln();
    let log_fluct = 0.5 * (log_det_g_orbit - log_eps_prod - log_det_h_prime);

    let beta = pair.period / pair.hbar;
    let v_r = match seed.reactant_energy_override {
        Some(v) => v,
        None => {
            eg_evals += 1;
            pair.reactant.try_evaluate(&seed.reactant, 1, d, 0)?.energy[0]
        }
    };
    let h_r = eval_batch_hessians(&mut pair.reactant, &seed.reactant, 1, d, &mut h_evals)?
        .into_iter()
        .next()
        .ok_or_else(|| SiError::runtime("missing reactant Hessian in RPI evaluation"))?;
    let (log_partition, _, r_reactant) = reactant_log_partition(
        &seed.reactant,
        v_r,
        &h_r,
        &pair.masses,
        beta,
        pair.hbar,
        free_cartesian,
        spin_degeneracy_reactant,
    )?;
    if free_cartesian && r != r_reactant {
        return Err(SiError::runtime(format!(
            "RPI rigid-body mode count mismatch between orbit ({r}) and reactant ({r_reactant})"
        )));
    }

    let delta = pair.resolve_coupling(&z[..d])?;
    let log_rate_times_zr = exact_sum_f64(&[
        0.5 * (2.0 * PI * pair.hbar).ln(),
        2.0 * (delta.abs() / pair.hbar).ln(),
        -0.5 * (-tau_curvature).ln(),
        log_fluct,
        -last.action / pair.hbar,
    ]);
    let log_rate = log_rate_times_zr - log_partition;

    Ok(RpiGoldenRate {
        rate: log_rate.exp(),
        log_rate,
        rate_times_zr: log_rate_times_zr.exp(),
        log_rate_times_zr,
        action: last.action,
        tau: tau_star,
        tau_curvature,
        hop: z[..d].to_vec(),
        log_partition,
        n_beads_reactant: n0,
        n_beads_product: n1,
        iterations,
        energy_grad_evals: eg_evals,
        hessian_evals: h_evals,
    })
}

/// Stability probe comparing raw unscaled binary64 DtN product propagation against
/// multiplicative element-wise log-determinant DtN propagation across extreme
/// `beta * omega` values on the exact 1D symmetric harmonic spin-boson model.
///
/// Exact prefactor ratio: `0.5 * ln(C_0 C_1 / det H_end) = -ln(2 sinh(beta * omega / 2))`.
pub fn dtn_scaling_stability_probe(
    beta_omega_values: &[f64],
    degree: usize,
) -> Result<Vec<DtnStabilityRow>, SiError> {
    let lref = LobattoRef::new(degree, 3)?;
    let mut rows = Vec::with_capacity(beta_omega_values.len());
    for &bw in beta_omega_values {
        if !(bw.is_finite() && bw > 0.0) {
            return Err(SiError::value("beta_omega must be positive"));
        }
        // Symmetric split: T_0 = T_1 = bw / 4, omega = 1.
        // Choose elements so h <= 1.0 (coercive bubbles everywhere).
        let t_half = 0.25 * bw;
        let e_cnt = t_half.ceil().max(1.0) as usize;
        let h = t_half / (e_cnt as f64);
        let curv = vec![Array2::from_elem((1, 1), 1.0); lref.nodes.len()];
        let el_proto = condense_mass_weighted_element(&lref, h, 1, &curv)?;
        let mut chain = Vec::with_capacity(e_cnt);
        for _ in 0..e_cnt {
            chain.push(ElementCondensed {
                oo: el_proto.oo.clone(),
                oi: el_proto.oi.clone(),
                ii: el_proto.ii.clone(),
                neg_bubbles: el_proto.neg_bubbles,
            });
        }
        let exact = -(std::f64::consts::LN_2 + log_sinh_positive(0.5 * bw));

        // Scaled path (exact multiplicative log-determinant accumulation)
        let sw_scaled = sweep_panel_inward(&chain, true)?;
        let s_plus = 2.0 * sw_scaled.lambda_n[[0, 0]];
        let s_minus = 2.0 * sw_scaled.lambda_d[[0, 0]];
        let ld_delta = sw_scaled.log_det_neg_delta;
        let scaled = 0.5
            * (-2.0 * std::f64::consts::LN_2 + 2.0 * ld_delta
                - s_plus.abs().ln()
                - s_minus.abs().ln());
        let scaled_rel_err = ((scaled - exact) / exact.abs().max(1.0)).abs();

        // Raw unscaled path
        let sw_raw = sweep_panel_inward(&chain, false)?;
        let raw_delta = -sw_raw.raw_delta.as_ref().expect("raw_delta")[[0, 0]];
        let (raw_log_prefactor, raw_rel_err) = if raw_delta.is_finite() && raw_delta > 0.0 {
            let s_p = 2.0 * sw_raw.lambda_n[[0, 0]];
            let s_m = 2.0 * sw_raw.lambda_d[[0, 0]];
            let val = 0.5
                * (-2.0 * std::f64::consts::LN_2 + 2.0 * raw_delta.ln()
                    - s_p.abs().ln()
                    - s_m.abs().ln());
            if val.is_finite() {
                (
                    Some(val),
                    Some(((val - exact) / exact.abs().max(1.0)).abs()),
                )
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        rows.push(DtnStabilityRow {
            beta_omega: bw,
            exact_log_prefactor: exact,
            scaled_log_prefactor: scaled,
            scaled_rel_err,
            raw_log_prefactor,
            raw_rel_err,
            delta_log_scale: sw_scaled.delta_log_scale,
        });
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::{CallbackPes, PesDeriv};

    fn harmonic_pair(
        xi: f64,
        omega: f64,
        mass: f64,
        epsilon: f64,
        delta: f64,
        hbar: f64,
        beta: f64,
    ) -> DiabaticPair<
        CallbackPes<impl FnMut(&[f64], usize, usize, u8) -> PesDeriv>,
        CallbackPes<impl FnMut(&[f64], usize, usize, u8) -> PesDeriv>,
    > {
        let mk = move |centre: f64, shift: f64| {
            CallbackPes::new(move |xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8| {
                let mut e = vec![0.0; n_geom];
                let mut g = if deriv >= 1 {
                    Some(vec![0.0; n_geom * n_dof])
                } else {
                    None
                };
                let mut h = if deriv >= 2 {
                    Some(vec![0.0; n_geom * n_dof * n_dof])
                } else {
                    None
                };
                let k = mass * omega * omega;
                for i in 0..n_geom {
                    let dx = xs[i * n_dof] - centre;
                    e[i] = 0.5 * k * dx * dx + shift;
                    if let Some(ref mut gv) = g {
                        gv[i * n_dof] = k * dx;
                    }
                    if let Some(ref mut hv) = h {
                        hv[i * n_dof * n_dof] = k;
                    }
                }
                PesDeriv {
                    energy: e,
                    gradient: g,
                    hessian: h,
                }
            })
        };
        DiabaticPair::new(
            mk(-xi, 0.0),
            mk(xi, -epsilon),
            delta,
            hbar,
            vec![mass],
            beta * hbar,
        )
        .expect("harmonic pair")
    }

    fn spin_boson_exact(
        beta: f64,
        epsilon: f64,
        xi: f64,
        omega: f64,
        mass: f64,
        delta: f64,
        hbar: f64,
    ) -> (f64, f64, f64, f64) {
        let period = beta * hbar;
        let gamma = 2.0 * mass * omega * xi * xi;
        let u = 0.5 * period * omega;
        let target = epsilon / (gamma * omega);
        let mut z = if epsilon == 0.0 {
            u
        } else {
            u - epsilon / gamma
        };
        for _ in 0..60 {
            let res = z.cosh() - z.sinh() / u.tanh() - target;
            let slope = z.sinh() - z.cosh() / u.tanh();
            let step = res / slope;
            z -= step;
            if step.abs() <= 1e-14 * (1.0 + z.abs()) {
                break;
            }
        }
        let tau1 = z / omega;
        let action = -epsilon * tau1 + gamma * ((1.0 - z.cosh()) / u.tanh() + z.sinh());
        let curv = gamma * omega * omega * (z.sinh() - z.cosh() / u.tanh());
        let rate = (delta * delta / (hbar * hbar))
            * (2.0 * PI * hbar / -curv).sqrt()
            * (-action / hbar).exp();
        let hop = -xi * (0.5 * omega * (period - 2.0 * tau1)).sinh() / u.sinh();
        (rate, action, period - tau1, hop)
    }

    #[test]
    fn spin_boson_normal_and_inverted_reach_machine_precision() {
        // Normal (eps=0, eps=0.5) AND inverted (eps=6.0, where lambda=2*1*1*1=2 < eps => tau > beta*hbar!).
        for &(beta, eps) in &[(2.0, 0.0), (4.0, 0.0), (8.0, 0.0), (4.0, 0.5), (4.0, 6.0)] {
            let (exact_rate, exact_action, exact_tau, exact_hop) =
                spin_boson_exact(beta, eps, 1.0, 1.0, 1.0, 0.05, 1.0);
            let mut pair = harmonic_pair(1.0, 1.0, 1.0, eps, 0.05, 1.0, beta);
            let seed = LobattoGoldenSeed {
                hop: vec![exact_hop + 0.15],
                tau: exact_tau + 0.15,
                reactant: vec![-1.0],
                reactant_energy_override: None,
                turning_reactant: None,
                turning_product: None,
            };
            let opts = LobattoGoldenOptions {
                elements_reactant: 2,
                elements_product: 2,
                degree: 8,
                ..Default::default()
            };
            let got = lobatto_golden_rule_rate(&mut pair, &seed, &opts).expect("solve");
            let rel_rate = ((got.rate - exact_rate) / exact_rate).abs();
            let rel_action = (got.action - exact_action).abs() / exact_action.abs().max(1.0);
            assert!(
                rel_rate < 1e-12,
                "beta={beta} eps={eps}: rel_rate={rel_rate:.3e} got={} exact={} tau={} exact_tau={}",
                got.rate,
                exact_rate,
                got.tau,
                exact_tau
            );
            assert!(
                rel_action < 1e-13,
                "beta={beta} eps={eps}: rel_action={rel_action:.3e}"
            );
        }
    }

    #[test]
    fn predissociation_normal_and_inverted_converge_exponentially() {
        // Richardson & Thoss (2014) anharmonic predissociation: V0 = 0.5 x^2, V1 = 2 exp(-0.4(x-5)) - eps
        for &(eps, init_hop, init_tau) in &[(0.0_f64, 2.3, 1.2), (20.0_f64, -1.5, 4.2)] {
            let mk_pair = |epsilon: f64| {
                let r = CallbackPes::new(move |xs: &[f64], n: usize, _d: usize, deriv: u8| {
                    let mut e = vec![0.0; n];
                    let mut g = if deriv >= 1 { Some(vec![0.0; n]) } else { None };
                    let mut h = if deriv >= 2 { Some(vec![0.0; n]) } else { None };
                    for i in 0..n {
                        let x = xs[i];
                        e[i] = 0.5 * x * x;
                        if let Some(ref mut gv) = g {
                            gv[i] = x;
                        }
                        if let Some(ref mut hv) = h {
                            hv[i] = 1.0;
                        }
                    }
                    PesDeriv {
                        energy: e,
                        gradient: g,
                        hessian: h,
                    }
                });
                let p = CallbackPes::new(move |xs: &[f64], n: usize, _d: usize, deriv: u8| {
                    let mut e = vec![0.0; n];
                    let mut g = if deriv >= 1 { Some(vec![0.0; n]) } else { None };
                    let mut h = if deriv >= 2 { Some(vec![0.0; n]) } else { None };
                    for i in 0..n {
                        let w = (-0.4 * (xs[i] - 5.0)).exp();
                        e[i] = 2.0 * w - epsilon;
                        if let Some(ref mut gv) = g {
                            gv[i] = -0.8 * w;
                        }
                        if let Some(ref mut hv) = h {
                            hv[i] = 0.32 * w;
                        }
                    }
                    PesDeriv {
                        energy: e,
                        gradient: g,
                        hessian: h,
                    }
                });
                DiabaticPair::new(r, p, 0.01, 1.0, vec![1.0], 3.0).unwrap()
            };
            let seed = LobattoGoldenSeed {
                hop: vec![init_hop],
                tau: init_tau,
                reactant: vec![0.0],
                reactant_energy_override: None,
                turning_reactant: None,
                turning_product: None,
            };
            let mut p_ref = mk_pair(eps);
            let ref_rate = lobatto_golden_rule_rate(
                &mut p_ref,
                &seed,
                &LobattoGoldenOptions {
                    elements_reactant: 4,
                    elements_product: 4,
                    degree: 12,
                    ..Default::default()
                },
            )
            .expect("ref predissociation");
            let mut p8 = mk_pair(eps);
            let r8 = lobatto_golden_rule_rate(
                &mut p8,
                &seed,
                &LobattoGoldenOptions {
                    elements_reactant: 1,
                    elements_product: 1,
                    degree: 8,
                    ..Default::default()
                },
            )
            .expect("p=8 predissociation");
            let rel_err = ((r8.rate - ref_rate.rate) / ref_rate.rate).abs();
            assert!(
                rel_err < 1e-10,
                "eps={eps}: single-element p=8 rel_err={rel_err:.3e} got={} ref={} tau={}",
                r8.rate,
                ref_rate.rate,
                r8.tau
            );
            if eps > 10.0 {
                assert!(
                    r8.tau > 3.0,
                    "inverted regime must have tau > beta*hbar, got {}",
                    r8.tau
                );
            }
        }
    }

    #[test]
    fn free_3d_triatomic_rigid_mode_theorem_matches_full_rpi() {
        // Free 3D nonlinear triatomic (3 atoms = 9 Cartesian DOF, 6 rigid zero modes, 3 internal DOF)
        // with large-amplitude bond stretching + bending between reactant V0 and product V1!
        // V_alpha(x) depends ONLY on pairwise distances r01, r02, r12 => strictly translation+rotation invariant!
        let masses = vec![12.0, 12.0, 12.0, 1.0, 1.0, 1.0, 16.0, 16.0, 16.0];
        let mk_triatomic =
            |r01_eq: f64, r02_eq: f64, r12_eq: f64, k01: f64, k02: f64, k12: f64, shift: f64| {
                CallbackPes::new(move |xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8| {
                    let mut energies = vec![0.0; n_geom];
                    let mut grads = if deriv >= 1 {
                        Some(vec![0.0; n_geom * n_dof])
                    } else {
                        None
                    };
                    let mut hess = if deriv >= 2 {
                        Some(vec![0.0; n_geom * n_dof * n_dof])
                    } else {
                        None
                    };
                    let pairs = [
                        (0usize, 1usize, r01_eq, k01),
                        (0, 2, r02_eq, k02),
                        (1, 2, r12_eq, k12),
                    ];
                    for g in 0..n_geom {
                        let x = &xs[g * n_dof..(g + 1) * n_dof];
                        let mut e = shift;
                        let mut gr = vec![0.0; 9];
                        let mut hm = vec![0.0; 81];
                        for &(i, j, req, k) in &pairs {
                            let dx = [
                                x[3 * i] - x[3 * j],
                                x[3 * i + 1] - x[3 * j + 1],
                                x[3 * i + 2] - x[3 * j + 2],
                            ];
                            let r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
                            let r = r2.sqrt();
                            let dr = r - req;
                            // Anharmonic Morse-like bond: 0.5 k dr^2 + 0.05 k dr^3
                            e += 0.5 * k * dr * dr + 0.05 * k * dr * dr * dr;
                            let vp = k * dr + 0.15 * k * dr * dr;
                            let vpp = k + 0.30 * k * dr;
                            let u = [dx[0] / r, dx[1] / r, dx[2] / r];
                            for c in 0..3 {
                                gr[3 * i + c] += vp * u[c];
                                gr[3 * j + c] -= vp * u[c];
                            }
                            if deriv >= 2 {
                                for a in 0..3 {
                                    for b in 0..3 {
                                        let delta_ab = if a == b { 1.0 } else { 0.0 };
                                        let block =
                                            vpp * u[a] * u[b] + (vp / r) * (delta_ab - u[a] * u[b]);
                                        hm[(3 * i + a) * 9 + (3 * i + b)] += block;
                                        hm[(3 * j + a) * 9 + (3 * j + b)] += block;
                                        hm[(3 * i + a) * 9 + (3 * j + b)] -= block;
                                        hm[(3 * j + a) * 9 + (3 * i + b)] -= block;
                                    }
                                }
                            }
                        }
                        energies[g] = e;
                        if let Some(ref mut gv) = grads {
                            gv[g * 9..(g + 1) * 9].copy_from_slice(&gr);
                        }
                        if let Some(ref mut hv) = hess {
                            hv[g * 81..(g + 1) * 81].copy_from_slice(&hm);
                        }
                    }
                    PesDeriv {
                        energy: energies,
                        gradient: grads,
                        hessian: hess,
                    }
                })
            };

        // Reactant equilibrium: r01=1.5, r02=2.0, r12=2.6 (nonlinear triangle)
        // Product equilibrium: r01=2.2, r02=2.3, r12=2.0 (large-amplitude bend + stretch, changing I(x)!)
        let x_r = vec![0.0, 0.0, 0.0, 1.5, 0.0, 0.0, -0.17, 1.9927619024861, 0.0];
        // Midpoint hop guess
        let x_hop = vec![0.0, 0.0, 0.0, 1.85, 0.0, 0.0, 0.40, 2.05, 0.0];
        let beta = 4.0;
        let delta = 0.02;

        let make_pair = || {
            DiabaticPair::new(
                mk_triatomic(1.5, 2.0, 2.6, 2.0, 1.5, 1.2, 0.0),
                mk_triatomic(2.2, 2.3, 2.0, 1.8, 1.6, 1.4, -0.1),
                delta,
                1.0,
                masses.clone(),
                beta,
            )
            .unwrap()
        };

        let seed = LobattoGoldenSeed {
            hop: x_hop.clone(),
            tau: 2.0,
            reactant: x_r.clone(),
            reactant_energy_override: None,
            turning_reactant: Some(x_r.clone()),
            turning_product: Some(x_hop.clone()),
        };

        let mut pair_lob = make_pair();
        let lob = lobatto_golden_rule_rate(
            &mut pair_lob,
            &seed,
            &LobattoGoldenOptions {
                elements_reactant: 2,
                elements_product: 2,
                degree: 8,
                free_cartesian: true,
                spin_degeneracy_reactant: 3.0,
                ..Default::default()
            },
        )
        .expect("3D free triatomic Lobatto");
        assert_eq!(lob.dtn.rigid_modes, 6);

        let mut pair_rpi16 = make_pair();
        let rpi16 = rpi_golden_rule_rate(&mut pair_rpi16, &seed, 16, 16, true, 3.0, 1e-10, 60)
            .expect("RPI 16");
        let mut pair_rpi32 = make_pair();
        let rpi32 = rpi_golden_rule_rate(&mut pair_rpi32, &seed, 32, 32, true, 3.0, 1e-10, 60)
            .expect("RPI 32");

        // Richardson-extrapolate O(N^-2) RPI(16) and RPI(32) to N -> infinity!
        let rpi_extrap = (4.0 * rpi32.log_rate - rpi16.log_rate) / 3.0;
        let diff_raw = (lob.log_rate - rpi32.log_rate).abs();
        let diff_extrap = (lob.log_rate - rpi_extrap).abs();
        assert!(
            diff_extrap < 5e-5,
            "Theorem 2 mismatch! lob.log_rate={} rpi16={} rpi32={} extrap={} diff_raw={:.3e} diff_extrap={:.3e}",
            lob.log_rate,
            rpi16.log_rate,
            rpi32.log_rate,
            rpi_extrap,
            diff_raw,
            diff_extrap
        );
    }

    #[test]
    fn log_scaled_dtn_survives_extreme_beta_omega_where_raw_f64_fails() {
        let rows = dtn_scaling_stability_probe(&[10.0, 100.0, 1000.0, 5000.0], 8).expect("probe");
        for row in &rows {
            assert!(
                row.scaled_rel_err < 1e-12,
                "bw={}: scaled_rel_err={:.3e}",
                row.beta_omega,
                row.scaled_rel_err
            );
        }
        // At bw = 5000, exp(-2500) underflows IEEE-754 binary64 (~1e-1086 < 5e-324),
        // so raw unscaled DtN must fail while log-scaled stays accurate to < 1e-12!
        assert!(rows.last().unwrap().raw_log_prefactor.is_none());
    }

    #[test]
    fn multimode_stiff_soft_dtn_preserves_full_precision() {
        // Rotated 2D harmonic pair mixing a soft reactive mode (omega_1 = 1.0, xi = 1.0)
        // with an undisplaced stiff spectator (omega_2 = 30.0) at beta = 4.0 (beta*omega_2 = 120).
        // The -Delta eigenvalues span ~exp(116) ~ 2e50, which destroys scalar Frobenius scaling
        // of -Delta, while multiplicative element log-determinant accumulation stays exact.
        let beta = 4.0;
        let eps = 0.5;
        let delta = 0.05;
        let omega1 = 1.0;
        let omega2 = 30.0;
        let theta = 0.6_f64;
        let (ct, st) = (theta.cos(), theta.sin());
        let (exact_rate, exact_action, exact_tau, exact_hop1) =
            spin_boson_exact(beta, eps, 1.0, omega1, 1.0, delta, 1.0);

        let mk = move |centre1: f64, shift: f64| {
            CallbackPes::new(move |xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8| {
                let mut e = vec![0.0; n_geom];
                let mut g = if deriv >= 1 {
                    Some(vec![0.0; n_geom * n_dof])
                } else {
                    None
                };
                let mut h = if deriv >= 2 {
                    Some(vec![0.0; n_geom * n_dof * n_dof])
                } else {
                    None
                };
                let k1 = omega1 * omega1;
                let k2 = omega2 * omega2;
                let h00 = k1 * ct * ct + k2 * st * st;
                let h01 = (k1 - k2) * ct * st;
                let h11 = k1 * st * st + k2 * ct * ct;
                for i in 0..n_geom {
                    let x0 = xs[i * n_dof];
                    let x1 = xs[i * n_dof + 1];
                    let u1 = ct * x0 + st * x1 - centre1;
                    let u2 = -st * x0 + ct * x1;
                    e[i] = 0.5 * (k1 * u1 * u1 + k2 * u2 * u2) + shift;
                    if let Some(ref mut gv) = g {
                        let g1 = k1 * u1;
                        let g2 = k2 * u2;
                        gv[i * n_dof] = ct * g1 - st * g2;
                        gv[i * n_dof + 1] = st * g1 + ct * g2;
                    }
                    if let Some(ref mut hv) = h {
                        hv[i * n_dof * n_dof] = h00;
                        hv[i * n_dof * n_dof + 1] = h01;
                        hv[i * n_dof * n_dof + 2] = h01;
                        hv[i * n_dof * n_dof + 3] = h11;
                    }
                }
                PesDeriv {
                    energy: e,
                    gradient: g,
                    hessian: h,
                }
            })
        };
        let mut pair = DiabaticPair::new(
            mk(-1.0, 0.0),
            mk(1.0, -eps),
            delta,
            1.0,
            vec![1.0, 1.0],
            beta,
        )
        .expect("rotated 2D stiff-soft pair");
        let seed = LobattoGoldenSeed {
            hop: vec![ct * (exact_hop1 + 0.1), st * (exact_hop1 + 0.1)],
            tau: exact_tau + 0.1,
            reactant: vec![-ct, -st],
            reactant_energy_override: None,
            turning_reactant: None,
            turning_product: None,
        };
        let opts = LobattoGoldenOptions {
            elements_reactant: 2,
            elements_product: 2,
            degree: 8,
            dtn_subdivide_per_element: 16,
            dtn_degree_override: Some(8),
            ..Default::default()
        };
        let got = lobatto_golden_rule_rate(&mut pair, &seed, &opts).expect("stiff-soft solve");
        let rel_rate = ((got.rate - exact_rate) / exact_rate).abs();
        let rel_action = (got.action - exact_action).abs() / exact_action.abs().max(1.0);
        assert!(
            rel_rate < 1e-11,
            "stiff-soft 2D DtN rel_rate={rel_rate:.3e} got={} exact={}",
            got.rate,
            exact_rate
        );
        assert!(
            rel_action < 1e-12,
            "stiff-soft 2D rel_action={rel_action:.3e}"
        );
    }

    #[test]
    fn spin_degeneracy_divides_golden_rule_rate_exactly() {
        let (exact_g1, _, exact_tau, exact_hop) =
            spin_boson_exact(4.0, 0.5, 1.0, 1.0, 1.0, 0.05, 1.0);
        let seed = LobattoGoldenSeed {
            hop: vec![exact_hop + 0.1],
            tau: exact_tau + 0.1,
            reactant: vec![-1.0],
            reactant_energy_override: None,
            turning_reactant: None,
            turning_product: None,
        };
        let mut p3 = harmonic_pair(1.0, 1.0, 1.0, 0.5, 0.05, 1.0, 4.0);
        let opts3 = LobattoGoldenOptions {
            elements_reactant: 2,
            elements_product: 2,
            degree: 8,
            spin_degeneracy_reactant: 3.0,
            ..Default::default()
        };
        let r3 = lobatto_golden_rule_rate(&mut p3, &seed, &opts3).expect("g=3 solve");
        let expected = exact_g1 / 3.0;
        let rel = ((r3.rate - expected) / expected).abs();
        assert!(
            rel < 1e-12,
            "g=3 rate mismatch: rel={rel:.3e} got={} expected={}",
            r3.rate,
            expected
        );
    }

    #[test]
    fn lobatto_golden_rule_honors_coordinate_dependent_coupling_field() {
        let delta0 = 0.05;
        let (exact_const, _, exact_tau, exact_hop) =
            spin_boson_exact(4.0, 0.5, 1.0, 1.0, 1.0, delta0, 1.0);
        let alpha = 0.4;
        let mut pair = harmonic_pair(1.0, 1.0, 1.0, 0.5, delta0, 1.0, 4.0)
            .with_coupling_field(move |hop| Ok(delta0 * (1.0 + alpha * hop[0])));
        let seed = LobattoGoldenSeed {
            hop: vec![exact_hop + 0.1],
            tau: exact_tau + 0.1,
            reactant: vec![-1.0],
            reactant_energy_override: None,
            turning_reactant: None,
            turning_product: None,
        };
        let opts = LobattoGoldenOptions {
            elements_reactant: 2,
            elements_product: 2,
            degree: 8,
            ..Default::default()
        };
        let got = lobatto_golden_rule_rate(&mut pair, &seed, &opts).expect("coupling field solve");
        let expected_scale = (1.0 + alpha * exact_hop).powi(2);
        let expected = exact_const * expected_scale;
        let rel = ((got.rate - expected) / expected).abs();
        assert!(
            rel < 1e-11,
            "coupling_field rate mismatch: rel={rel:.3e} got={} expected={expected}",
            got.rate
        );
    }

    #[test]
    fn project_orbit_grad_removes_rigid_torque_noise() {
        let masses = vec![12.0, 12.0, 12.0, 16.0, 16.0, 16.0, 1.0, 1.0, 1.0];
        let layout = PanelLayout::new(9, 1, 1, 4).expect("layout");
        let mut z = vec![0.0_f64; layout.n_coord + 1];
        // Non-collinear 3-atom geometry at every vertex, small bubbles.
        let geom = [0.0, 0.0, 0.0, 2.2, 0.0, 0.0, 0.6, 1.9, 0.3];
        z[..9].copy_from_slice(&geom);
        for alpha in 0..2 {
            let off = layout.vertex_offset(alpha, 1);
            for a in 0..9 {
                z[off + a] = geom[a] + if alpha == 0 { 0.05 } else { -0.05 } * ((a % 3) as f64);
            }
        }
        z[layout.n_coord] = 2.0;

        let (q_rig, r) = build_orbit_rigid_basis(layout, &z, &masses).expect("rigid basis");
        assert_eq!(r, 6);
        let mut grad = vec![0.0_f64; layout.n_coord + 1];
        let coeffs = [1.5e-2, -2.0e-2, 0.8e-2, 3.1e-2, -1.2e-2, 0.5e-2];
        for i in 0..layout.n_coord {
            for c in 0..r {
                grad[i] += q_rig[[i, c]] * coeffs[c];
            }
        }

        let (_, proj_inf, raw_inf, rig_inf, _) =
            project_orbit_grad(layout, &z, &masses, true, &grad).expect("project");
        assert!(raw_inf > 1e-3, "expected nonzero rigid gradient");
        assert!((rig_inf - 3.1e-2).abs() < 1e-12, "rig_inf={rig_inf:.3e}");
        assert!(
            proj_inf < 1e-14,
            "rigid projection should eliminate pure rigid torque, got {proj_inf:.3e}"
        );
    }

    #[test]
    fn surrogate_outer_loop_matches_direct_rate_with_phase_split() {
        use std::cell::Cell;

        struct PhaseBiasHarmonic {
            x0: f64,
            shift: f64,
            k: f64,
            phase: Phase,
            orbit_calls: Cell<usize>,
            surr_calls: Cell<usize>,
            learned: usize,
        }

        impl Pes for PhaseBiasHarmonic {
            fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
                let mut e = vec![0.0; n];
                let mut g = if deriv >= 1 {
                    Some(vec![0.0; n * d])
                } else {
                    None
                };
                let mut h = if deriv >= 2 {
                    Some(vec![0.0; n * d * d])
                } else {
                    None
                };
                // In Phase::Surrogate, inject a shrinking linear bias until oracle calls teach it.
                let bias = match self.phase {
                    Phase::Surrogate => 0.15 * 0.2_f64.powi(self.learned as i32),
                    _ => {
                        self.orbit_calls.set(self.orbit_calls.get() + n);
                        self.learned += 1;
                        0.0
                    }
                };
                if self.phase == Phase::Surrogate {
                    self.surr_calls.set(self.surr_calls.get() + n);
                }
                for i in 0..n {
                    let dx = xs[i * d] - self.x0;
                    e[i] = 0.5 * self.k * dx * dx + self.shift + bias * dx;
                    if let Some(ref mut gv) = g {
                        gv[i * d] = self.k * dx + bias;
                    }
                    if let Some(ref mut hv) = h {
                        hv[i * d * d] = self.k;
                    }
                }
                PesDeriv {
                    energy: e,
                    gradient: g,
                    hessian: h,
                }
            }

            fn set_phase(&mut self, phase: Phase) {
                self.phase = phase;
            }
        }

        let beta = 4.0;
        let eps = 0.5;
        let (exact_rate, exact_action, exact_tau, exact_hop) =
            spin_boson_exact(beta, eps, 1.0, 1.0, 1.0, 0.05, 1.0);
        let p0 = PhaseBiasHarmonic {
            x0: -1.0,
            shift: 0.0,
            k: 1.0,
            phase: Phase::Orbit,
            orbit_calls: Cell::new(0),
            surr_calls: Cell::new(0),
            learned: 0,
        };
        let p1 = PhaseBiasHarmonic {
            x0: 1.0,
            shift: -eps,
            k: 1.0,
            phase: Phase::Orbit,
            orbit_calls: Cell::new(0),
            surr_calls: Cell::new(0),
            learned: 0,
        };
        let mut pair = DiabaticPair::new(p0, p1, 0.05, 1.0, vec![1.0], beta).expect("pair");
        let seed = LobattoGoldenSeed {
            hop: vec![exact_hop + 0.25],
            tau: exact_tau + 0.20,
            reactant: vec![-1.0],
            reactant_energy_override: Some(0.0),
            turning_reactant: None,
            turning_product: None,
        };
        let opts = LobattoSurrogateOptions {
            base: LobattoGoldenOptions {
                elements_reactant: 2,
                elements_product: 2,
                degree: 8,
                newton_tolerance: 1e-8,
                reactant_hessian_override: Some(vec![1.0]),
                dtn_use_surrogate_phase: true,
                ..Default::default()
            },
            max_surrogate_passes: 16,
            surrogate_tolerance: 1e-11,
            surrogate_max_iterations: 30,
            max_pass_coord_step: 1.0,
            stall_ratio: 0.85,
            direct_fallback_iterations: 0,
        };
        let got =
            lobatto_golden_rule_surrogate_rate(&mut pair, &seed, &opts).expect("surrogate solve");
        let rel_rate = ((got.rate - exact_rate) / exact_rate).abs();
        let rel_action = (got.action - exact_action).abs() / exact_action.abs().max(1.0);
        assert!(
            rel_rate < 1e-9,
            "surrogate loop rel_rate={rel_rate:.3e} got={} exact={exact_rate}",
            got.rate
        );
        assert!(
            rel_action < 1e-11,
            "surrogate loop rel_action={rel_action:.3e}"
        );
        assert!(
            pair.reactant.surr_calls.get() > 0 && pair.reactant.orbit_calls.get() > 0,
            "expected both Phase::Surrogate and Phase::Orbit calls"
        );

        // Verify post-reanchor DtN re-evaluation preserves exact action & rate with zero orbit calls.
        let orbit_before = pair.reactant.orbit_calls.get();
        let reeval = lobatto_golden_rule_reeval_rate(&mut pair, &seed, &opts.base, &got)
            .expect("reeval rate");
        assert_eq!(
            pair.reactant.orbit_calls.get(),
            orbit_before,
            "reeval must not issue extra Phase::Orbit calls when dtn_use_surrogate_phase is true"
        );
        assert!(
            ((reeval.rate - exact_rate) / exact_rate).abs() < 1e-9,
            "reeval rel_rate mismatch: got={} exact={exact_rate}",
            reeval.rate
        );
        assert!((reeval.action - got.action).abs() < 1e-15);
    }
}
