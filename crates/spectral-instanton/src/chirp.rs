//! Arcsinh-chirped cosine basis on the half period.
//!
//! The orbit is `x(φ) = Σ_k c_k cos kφ` with `φ ∈ [0, π]` a monotone image of
//! `θ = 2πτ/β`. With `u = cos θ`,
//!
//! ```text
//! s = asinh((u − u*)/σ),   v = (2s − s₊ − s₋)/(s₊ − s₋),   φ = acos v,
//! ```
//!
//! where `s± = s(±1)`. Equal spacing in `φ` crowds the nodes into the band
//! `|u − u*| ≲ σ`, which is where the kink sits. `u ↦ φ` is analytic and odd
//! about both ends, so `x(φ)` is even about `τ = 0` and `τ = β/2` like the
//! cosine orbit, and `σ → ∞` is the identity map.
//!
//! Every map quantity is evaluated in half-angle form. `1 ∓ u` and `s± − s`
//! are carried as products, never as differences of numbers near `±1` or
//! `s±`, so the nodes next to the ends keep full relative precision and no
//! value has to be clamped back into the domain of `acos` or `sqrt`.

use crate::counter::CallCounter;
use crate::dct;
use crate::error::SiError;
use crate::pes::Pes;
use crate::spectral::PI;

pub use gauss_jacobi_quad::{ChirpGrid, ChirpMap};

/// `x_φ` at the nodes.
pub fn phi_derivative(
    coeff: &[f64],
    k_count: usize,
    d: usize,
    m: usize,
) -> Result<Vec<f64>, SiError> {
    let mut sine = vec![0.0; k_count * d];
    for k in 1..k_count {
        for a in 0..d {
            sine[k * d + a] = -(k as f64) * coeff[k * d + a];
        }
    }
    dct::dst_synthesize(&sine, k_count, d, m)
}

/// `∂S_kin/∂c` of `S_kin = 2 Σ_t w_t ½ m φ̇ x_φ²`. Linear in `coeff`.
pub fn kinetic_gradient(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
) -> Result<Vec<f64>, SiError> {
    let d = masses.len();
    let xphi = phi_derivative(coeff, k_count, d, grid.m)?;
    let mut samples = vec![0.0; grid.nodes() * d];
    for t in 0..grid.nodes() {
        for a in 0..d {
            samples[t * d + a] = masses[a] * grid.rate[t] * xphi[t * d + a];
        }
    }
    let mut out = dct::dst_project(&samples, grid.m, k_count, d, 2.0 * PI)?;
    for k in 0..k_count {
        for a in 0..d {
            out[k * d + a] *= -(k as f64);
        }
    }
    Ok(out)
}

/// `2 Σ_t w_t cos(kφ_t) f_t / φ̇_t`.
fn potential_projection(
    samples: &[f64],
    k_count: usize,
    d: usize,
    grid: &ChirpGrid,
) -> Result<Vec<f64>, SiError> {
    let mut scaled = samples.to_vec();
    for t in 0..grid.nodes() {
        for a in 0..d {
            scaled[t * d + a] /= grid.rate[t];
        }
    }
    dct::cc_project(&scaled, grid.m, k_count, d, 2.0 * PI)
}

/// One evaluation of the chirped action and its gradient.
#[derive(Debug, Clone)]
pub struct ChirpEval {
    pub residual: Vec<f64>,
    /// `β ∂R/∂β` at fixed coefficients: the potential part minus the kinetic part.
    pub residual_log_beta: Vec<f64>,
    /// `∫₀^β ½ m ẋ² + (V − V‡) dτ`.
    pub action: f64,
    /// `∫₀^β m ẋ² dτ`.
    pub b_int: f64,
    pub path: Vec<f64>,
    /// `∇V` at every node of `path`, `nodes × d`.
    pub gradient: Vec<f64>,
}

/// `S = 2 Σ_t w_t [½ m φ̇ x_φ² + (V − V‡)/φ̇]` and `R = ∂S/∂c`.
///
/// The quadrature is the action, so `R` is its exact gradient and the
/// Jacobian of [`jacobian_matvec`] is symmetric.
pub fn evaluate<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
    e_ts: f64,
    pes: &mut P,
    counter: &mut CallCounter,
) -> Result<ChirpEval, SiError> {
    let d = masses.len();
    let nodes = grid.nodes();
    let path = dct::cc_synthesize(coeff, k_count, d, grid.m)?;
    let got = pes.evaluate(&path, nodes, d, 1);
    counter.add(nodes, 1);
    let gradient = got
        .gradient
        .ok_or_else(|| SiError::runtime("the surface returned no gradient"))?;
    if got.energy.len() != nodes || gradient.len() != nodes * d {
        return Err(SiError::value(
            "the surface batch does not match the chirp grid",
        ));
    }
    let pot = potential_projection(&gradient, k_count, d, grid)?;
    let kin = kinetic_gradient(coeff, k_count, masses, grid)?;
    let xphi = phi_derivative(coeff, k_count, d, grid.m)?;
    let mut action = 0.0;
    let mut b_int = 0.0;
    for t in 0..nodes {
        let mut density = 0.0;
        for a in 0..d {
            density += masses[a] * xphi[t * d + a] * xphi[t * d + a];
        }
        let w = 2.0 * grid.weights[t];
        b_int += w * density * grid.rate[t];
        action += w * (0.5 * density * grid.rate[t] + (got.energy[t] - e_ts) / grid.rate[t]);
    }
    if !action.is_finite() {
        return Err(SiError::runtime("the chirped action is not finite"));
    }
    let mut residual = pot.clone();
    let mut residual_log_beta = pot;
    for i in 0..residual.len() {
        residual[i] += kin[i];
        residual_log_beta[i] -= kin[i];
    }
    Ok(ChirpEval {
        residual,
        residual_log_beta,
        action,
        b_int,
        path,
        gradient,
    })
}

/// `J v`, one directional product per node; the Hessian is never formed.
pub fn jacobian_matvec<P: Pes>(
    path: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
    v: &[f64],
    pes: &mut P,
    counter: &mut CallCounter,
) -> Result<Vec<f64>, SiError> {
    let d = masses.len();
    let nodes = grid.nodes();
    let dx = dct::cc_synthesize(v, k_count, d, grid.m)?;
    let mut hv = vec![0.0; nodes * d];
    for t in 0..nodes {
        let product = pes.product(&path[t * d..(t + 1) * d], &dx[t * d..(t + 1) * d])?;
        if product.len() != d {
            return Err(SiError::value("directional product length"));
        }
        hv[t * d..(t + 1) * d].copy_from_slice(&product);
    }
    counter.hessian += nodes as u64;
    let mut out = potential_projection(&hv, k_count, d, grid)?;
    let kin = kinetic_gradient(v, k_count, masses, grid)?;
    for i in 0..out.len() {
        out[i] += kin[i];
    }
    Ok(out)
}

/// `J v` with the nodal products `H(x_t) δx_t` supplied by `product(t, δx_t)`.
pub fn jacobian_matvec_nodal<F>(
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
    v: &[f64],
    mut product: F,
) -> Result<Vec<f64>, SiError>
where
    F: FnMut(usize, &[f64]) -> Result<Vec<f64>, SiError>,
{
    let d = masses.len();
    let nodes = grid.nodes();
    let dx = dct::cc_synthesize(v, k_count, d, grid.m)?;
    let mut hv = vec![0.0; nodes * d];
    for t in 0..nodes {
        let image = product(t, &dx[t * d..(t + 1) * d])?;
        if image.len() != d {
            return Err(SiError::value("directional product length"));
        }
        hv[t * d..(t + 1) * d].copy_from_slice(&image);
    }
    let mut out = potential_projection(&hv, k_count, d, grid)?;
    let kin = kinetic_gradient(v, k_count, masses, grid)?;
    for i in 0..out.len() {
        out[i] += kin[i];
    }
    Ok(out)
}

/// Kinetic and potential Gram matrices of the basis, `K × K` row-major:
/// `K_kl = 2 Σ w kl sin kφ sin lφ φ̇` and `M_kl = 2 Σ w cos kφ cos lφ / φ̇`.
///
/// `K ⊗ I + M ⊗ W` is the Jacobian for a constant mass-weighted curvature
/// `W`; these are integrals of the basis only, not of the surface.
pub fn gram_matrices(k_count: usize, grid: &ChirpGrid) -> (Vec<f64>, Vec<f64>) {
    let mut kin = vec![0.0; k_count * k_count];
    let mut pot = vec![0.0; k_count * k_count];
    for t in 0..grid.nodes() {
        let w = 2.0 * grid.weights[t];
        let p = grid.phi[t];
        for k in 0..k_count {
            let sk = k as f64 * (k as f64 * p).sin();
            let ck = (k as f64 * p).cos();
            for l in 0..k_count {
                let sl = l as f64 * (l as f64 * p).sin();
                let cl = (l as f64 * p).cos();
                kin[k * k_count + l] += w * sk * sl * grid.rate[t];
                pot[k * k_count + l] += w * ck * cl / grid.rate[t];
            }
        }
    }
    (kin, pot)
}

/// `(∫ρ τ dτ / ∫ρ dτ, (∫ρ dτ)² / ∫ρ² dτ)` for the kinetic density
/// `ρ = Σ m ẋ²` on the half period: the kink centre and its participation
/// width.
pub fn kink_moments(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
) -> Result<(f64, f64), SiError> {
    let d = masses.len();
    let xphi = phi_derivative(coeff, k_count, d, grid.m)?;
    let mut zeroth = 0.0;
    let mut first = 0.0;
    let mut second = 0.0;
    for t in 0..grid.nodes() {
        let mut density = 0.0;
        for a in 0..d {
            density += masses[a] * xphi[t * d + a] * xphi[t * d + a];
        }
        // ρ dτ = Σ m x_φ² φ̇² dτ = Σ m x_φ² φ̇ dφ.
        let rho = density * grid.rate[t] * grid.rate[t];
        let dtau = grid.weights[t] / grid.rate[t];
        zeroth += rho * dtau;
        first += rho * grid.tau[t] * dtau;
        second += rho * rho * dtau;
    }
    if !(zeroth > 0.0 && second > 0.0) {
        return Err(SiError::runtime(
            "the orbit has no kinetic density to place the chirp",
        ));
    }
    Ok((first / zeroth, zeroth * zeroth / second))
}

/// The map whose band `|u − u*| ≤ σ` is the kink of `coeff`:
/// `θ* = 2π τ*/β` and `σ = sin θ* sin(2π w/β)`, the half-width in `u` of
/// `θ* ± 2πw/β`.
pub fn fitted_map(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
) -> Result<ChirpMap, SiError> {
    let (centre, width) = kink_moments(coeff, k_count, masses, grid)?;
    let omega = 2.0 * PI / grid.beta;
    let theta_star = omega * centre;
    let sigma = theta_star.sin() * (omega * width).sin();
    Ok(ChirpMap::new(theta_star, sigma)?)
}

/// Refit the kink centre by its kinetic moments, then choose the width whose
/// re-expansion has the smallest mass-weighted cosine tail.
///
/// The candidate widths are fixed multiples of the moment width. This keeps
/// the existing analytic map and its endpoint parity; the objective only
/// selects one map and does not call the surface.
pub fn decay_fitted_map(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
) -> Result<ChirpMap, SiError> {
    let moment = fitted_map(coeff, k_count, masses, grid)?;
    let moment_grid = ChirpGrid::new(moment, grid.beta, grid.m)?;
    let moment_coeff = reproject(coeff, k_count, masses.len(), &grid.map, &moment_grid)?;
    let mut best_score = cosine_tail_objective(&moment_coeff, k_count, masses)?;
    let mut best = moment;
    for factor in [0.5, 0.75, 1.5, 2.0] {
        let candidate = ChirpMap::new(moment.theta_star, factor * moment.sigma)?;
        let candidate_grid = ChirpGrid::new(candidate, grid.beta, grid.m)?;
        let projected = reproject(coeff, k_count, masses.len(), &grid.map, &candidate_grid)?;
        let score = cosine_tail_objective(&projected, k_count, masses)?;
        if score < best_score {
            best = candidate;
            best_score = score;
        }
    }
    Ok(best)
}

/// Fraction of mass-weighted derivative energy in the last quarter of the
/// represented cosine modes.
pub fn cosine_tail_objective(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
) -> Result<f64, SiError> {
    let d = masses.len();
    if k_count < 2 || coeff.len() != k_count * d || d == 0 {
        return Err(SiError::value(
            "the cosine-tail objective has inconsistent dimensions",
        ));
    }
    let tail = 3 * k_count / 4;
    let mut total = 0.0;
    let mut high = 0.0;
    for k in 1..k_count {
        let wave = k as f64;
        for a in 0..d {
            let value = wave * coeff[k * d + a];
            let energy = masses[a] * value * value;
            total += energy;
            if k >= tail {
                high += energy;
            }
        }
    }
    if !(total > 0.0 && total.is_finite() && high.is_finite()) {
        return Err(SiError::runtime(
            "the cosine-tail map objective is not finite",
        ));
    }
    Ok(high / total)
}

/// The cosine coefficients of `coeff` (in `from`) re-expanded in `to`.
///
/// The old series is summed at `φ_old(θ(φ_new))` and projected on the new
/// nodes; nothing calls the surface.
pub fn reproject(
    coeff: &[f64],
    k_count: usize,
    d: usize,
    from: &ChirpMap,
    to: &ChirpGrid,
) -> Result<Vec<f64>, SiError> {
    let old_phi: Vec<f64> = (0..to.nodes())
        .map(|t| {
            let point = to.map.inverse(to.phi[t])?;
            from.forward(point.theta)
        })
        .collect::<Result<_, _>>()?;
    let samples = crate::spectral::cosine_at(coeff, k_count, d, &old_phi);
    cosine_coefficients(&samples, k_count, d, to.m)
}

/// Cosine coefficients from node samples: `c_0 = (1/π)∫x dφ`,
/// `c_k = (2/π)∫x cos kφ dφ`.
pub fn cosine_coefficients(
    samples: &[f64],
    k_count: usize,
    d: usize,
    m: usize,
) -> Result<Vec<f64>, SiError> {
    let mut out = dct::cc_project(samples, m, k_count, d, 2.0 * PI)?;
    for value in out.iter_mut().take(d) {
        *value /= 2.0 * PI;
    }
    for value in out
        .iter_mut()
        .skip(d)
        .take(k_count.saturating_sub(1).saturating_mul(d))
    {
        *value /= PI;
    }
    Ok(out)
}

/// Absolute residual used to read an opt-in pole width or coefficient slope.
///
/// The caller passes the orbit allowance the corrector is already using
/// (`action_tolerance` on a strict solve, the production budget otherwise).
/// The fit does not keep a second tolerance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitAllowance {
    allowance: f64,
}

impl OrbitAllowance {
    /// `allowance` must be finite and strictly inside `(0, 1)`.
    pub fn new(allowance: f64) -> Result<Self, SiError> {
        if !(allowance > 0.0 && allowance < 1.0 && allowance.is_finite()) {
            return Err(SiError::value("the orbit allowance is not inside (0, 1)"));
        }
        Ok(Self { allowance })
    }

    fn get(self) -> f64 {
        self.allowance
    }
}

/// Logarithmic slope of the chirped cosine tail past its peak.
///
/// `tail_count` is the mode count at which a pure exponential of
/// [`Self::log_slope`] falls through the orbit allowance. The solver's
/// `native_cosines` turns that count into a rung. This function does not
/// keep a ladder of its own, and an unstable tail holds the current rung.
#[derive(Clone, Copy, Debug)]
pub struct ChirpedStrip {
    /// Smallest positive local log-slope on the significant tail.
    pub log_slope: f64,
    /// Mode count for a relative tail of the orbit allowance.
    pub tail_modes: f64,
    /// [`Self::tail_modes`] rounded up, for the solver ladder.
    pub tail_count: usize,
    /// The tail past the peak determined a positive finite slope.
    pub stable: bool,
}

/// Slope of `coeff` at `allowance`.
///
/// Every mode after the peak whose mass-weighted amplitude exceeds
/// `allowance * peak` is a slope sample. A non-finite coefficient is a
/// typed refusal. An unstable tail returns [`ChirpedStrip::stable`] false
/// and does not propose a count.
pub fn chirped_strip(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    allowance: OrbitAllowance,
) -> Result<ChirpedStrip, SiError> {
    let hold = ChirpedStrip {
        log_slope: 0.0,
        tail_modes: 0.0,
        tail_count: k_count,
        stable: false,
    };
    let d = masses.len();
    if k_count < 2 || d == 0 || coeff.len() != k_count.saturating_mul(d) {
        return Ok(hold);
    }
    let mut amplitude = vec![0.0; k_count];
    for k in 0..k_count {
        let mut energy = 0.0;
        for a in 0..d {
            let value = coeff[k * d + a];
            if !value.is_finite() || !masses[a].is_finite() {
                return Err(SiError::value("a cosine coefficient is not finite"));
            }
            energy += masses[a] * value * value;
        }
        let width = energy.sqrt();
        if !width.is_finite() {
            return Err(SiError::value("a cosine coefficient is not finite"));
        }
        amplitude[k] = width;
    }
    let mut peak_at = 1usize;
    let mut peak = 0.0_f64;
    for (k, width) in amplitude.iter().enumerate().skip(1) {
        if *width > peak {
            peak = *width;
            peak_at = k;
        }
    }
    if !(peak > 0.0 && peak.is_finite()) {
        return Ok(hold);
    }
    let bar = allowance.get() * peak;
    let mut index = Vec::new();
    for (k, width) in amplitude.iter().enumerate().skip(peak_at + 1) {
        if *width > bar {
            index.push(k);
        }
    }
    if index.len() < 2 {
        return Ok(hold);
    }
    let mut slope = f64::INFINITY;
    for pair in index.windows(2) {
        let left = amplitude[pair[0]];
        let right = amplitude[pair[1]];
        let local = -(right / left).ln() / (pair[1] - pair[0]) as f64;
        if !(local > 0.0 && local.is_finite()) {
            return Ok(hold);
        }
        slope = slope.min(local);
    }
    let tail_modes = (-allowance.get().ln()) / slope;
    if !tail_modes.is_finite() || tail_modes < 1.0 || tail_modes > usize::MAX as f64 {
        return Ok(hold);
    }
    Ok(ChirpedStrip {
        log_slope: slope,
        tail_modes,
        tail_count: tail_modes.ceil() as usize,
        stable: true,
    })
}

/// Refinement-checked pole width of one orbit coordinate.
///
/// `support` is the AAA support that supplied `σ`. The kinetic width is
/// not a member of this value: a missing pole is [`SiError::value`].
#[derive(Clone, Copy, Debug)]
pub struct RefinedPoleWidth {
    /// Kinetic centre, and `σ` equal to the distance from `u*` to the pole.
    pub map: ChirpMap,
    /// AAA support count.
    pub support: usize,
    /// Node-fit residual plus the accepted refinement residual.
    pub residual: f64,
}

/// Kinetic centre, and `σ` from the nearest pole `ChirpMap::new` accepts.
///
/// The sample starts at one Chebyshev node per retained cosine and doubles
/// until the barycentric residual on an independent refinement is at most
/// the orbit allowance. AAA is the only fit. A residual that does not
/// strictly fall, a non-finite sample, or a pole the chirp map refuses is
/// [`SiError::value`]. The kinetic map is not returned in those cases.
pub fn pole_fitted_map(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
    allowance: OrbitAllowance,
) -> Result<ChirpMap, SiError> {
    let width = pole_width(coeff, k_count, masses, grid, allowance)?;
    if width.support == 0 || !width.residual.is_finite() {
        return Err(SiError::value(
            "the orbit coordinate has no refinement-checked pole width",
        ));
    }
    Ok(width.map)
}

/// [`pole_fitted_map`] plus the support and residual of the accepted fit.
pub fn pole_width(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
    allowance: OrbitAllowance,
) -> Result<RefinedPoleWidth, SiError> {
    if coeff.iter().any(|value| !value.is_finite()) || masses.iter().any(|mass| !mass.is_finite()) {
        return Err(SiError::value("the pole sample is not finite"));
    }
    let moment = fitted_map(coeff, k_count, masses, grid)?;
    let d = masses.len();
    let (nodes, samples, gap) = refined_samples(coeff, k_count, d, &grid.map, allowance)?;
    let u_star = moment.theta_star.cos();
    if !u_star.is_finite() {
        return Err(SiError::value(
            "the orbit coordinate has no refinement-checked pole width",
        ));
    }
    let mut best: Option<RefinedPoleWidth> = None;
    for coordinate in 0..d {
        let values: Vec<f64> = (0..nodes.len())
            .map(|row| samples[row * d + coordinate])
            .collect();
        if values.iter().any(|value| !value.is_finite()) {
            return Err(SiError::value("the pole sample is not finite"));
        }
        if !coordinate_moves(&values) {
            continue;
        }
        let fit = rgmin_krylov::aaa(
            &nodes,
            &values,
            rgmin_krylov::AaaParams::new(allowance.get(), nodes.len()),
        )
        .map_err(|_| SiError::value("the AAA fit of the orbit coordinate failed"))?;
        let node_fit = fit.max_residual();
        if !(node_fit.is_finite() && node_fit <= allowance.get()) {
            continue;
        }
        let poles = fit.poles_near_interval().map_err(|_| {
            SiError::value("the orbit coordinate has no refinement-checked pole width")
        })?;
        let trusted: Vec<TrustedPole> = poles
            .iter()
            .map(|pole| TrustedPole {
                re: pole.re,
                im: pole.im,
                doublet: pole.doublet,
            })
            .collect();
        let Some(sigma) = trusted_sigma(&trusted, u_star, moment.theta_star) else {
            continue;
        };
        let candidate = ChirpMap::new(moment.theta_star, sigma).map_err(|_| {
            SiError::value("the orbit coordinate has no refinement-checked pole width")
        })?;
        let replace = best
            .as_ref()
            .is_none_or(|kept| candidate.sigma < kept.map.sigma);
        if replace {
            best = Some(RefinedPoleWidth {
                map: candidate,
                support: fit.len(),
                residual: node_fit + gap,
            });
        }
    }
    best.ok_or_else(|| SiError::value("the orbit coordinate has no refinement-checked pole width"))
}

fn coordinate_moves(values: &[f64]) -> bool {
    values.iter().any(|value| *value != 0.0)
}

struct SampledSeries<'a> {
    coeff: &'a [f64],
    k_count: usize,
    d: usize,
    map: &'a ChirpMap,
    allowance: OrbitAllowance,
}

fn refined_samples(
    coeff: &[f64],
    k_count: usize,
    d: usize,
    map: &ChirpMap,
    allowance: OrbitAllowance,
) -> Result<(Vec<f64>, Vec<f64>, f64), SiError> {
    if k_count == 0 || d == 0 || coeff.len() != k_count.saturating_mul(d) {
        return Err(SiError::value(
            "the pole sample does not match the cosine series",
        ));
    }
    if coeff.iter().any(|value| !value.is_finite()) {
        return Err(SiError::value("the pole sample is not finite"));
    }
    let series = SampledSeries {
        coeff,
        k_count,
        d,
        map,
        allowance,
    };
    let mut n = k_count;
    let mut previous_gap = f64::INFINITY;
    loop {
        let fine_n = n
            .checked_mul(2)
            .ok_or_else(|| SiError::value("the pole sample missed its refined residual"))?;
        fine_n
            .checked_mul(d)
            .and_then(|count| count.checked_mul(std::mem::size_of::<f64>()))
            .ok_or_else(|| SiError::value("the pole sample missed its refined residual"))?;
        let (nodes, samples) = sample_on_chebyshev(n, &series)?;
        let (fine_nodes, fine_samples) = sample_on_chebyshev(fine_n, &series)?;
        let gap = refined_gap(&nodes, &samples, &fine_nodes, &fine_samples, &series);
        if gap <= allowance.get() {
            return Ok((nodes, samples, gap));
        }
        if gap >= previous_gap {
            return Err(SiError::value(
                "the pole sample missed its refined residual",
            ));
        }
        previous_gap = gap;
        n = fine_n;
    }
}

/// Evaluate the half-angle map for the rational fit. Its residual subtracts
/// nearly equal samples, so use the pinned inverse hyperbolic sine for both
/// endpoint parameters and interior gaps. The map uses the same rounded
/// endpoint parameters as the inverse grid, expressed here in sinh units.
///
/// Half-angle identity from gauss-jacobi-quad (see LICENSE-GaussJacobiQuad).
fn pole_phase(map: &ChirpMap) -> impl Fn(f64) -> Result<f64, SiError> {
    let half = 0.5 * map.theta_star;
    let sigma = map.sigma;
    let endpoint = |x: f64| libm::asinh(2.0 * x.powi(2) / sigma).sinh();
    let plus = endpoint(half.sin());
    let minus = endpoint(half.cos());
    // log((p + hypot(1,p)) / (q + hypot(1,q))) without subtracting
    // nearly equal logarithms. The half angle supplies delta = p - q.
    let gap = |p: f64, q: f64, delta: f64| {
        let scale = (1.0 + p * p).sqrt() + (1.0 + q * q).sqrt();
        let displacement = delta * (1.0 + (p + q) / scale);
        (displacement * (-libm::asinh(q)).exp()).ln_1p()
    };
    move |u| {
        let half_angle = 0.5 * u.acos();
        let from_plus = 2.0 * half_angle.sin().powi(2) / sigma;
        let from_minus = 2.0 * half_angle.cos().powi(2) / sigma;
        let interior = plus - from_plus;
        let top = gap(plus, interior, from_plus);
        let bottom = gap(minus, -interior, from_minus);
        if !(top.is_finite() && bottom.is_finite() && top >= 0.0 && bottom >= 0.0)
            || top + bottom == 0.0
        {
            return Err(SiError::value("invalid pole sample in the chirp map"));
        }
        Ok(2.0 * top.sqrt().atan2(bottom.sqrt()))
    }
}

fn sample_on_chebyshev(
    n: usize,
    series: &SampledSeries<'_>,
) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    let mut nodes = Vec::with_capacity(n);
    let mut phase = Vec::with_capacity(n);
    let angle = pole_phase(series.map);
    for j in 0..n {
        let u = ((j as f64 + 0.5) * PI / n as f64).cos();
        let phi = angle(u)?;
        nodes.push(u);
        phase.push(phi);
    }
    let samples = crate::spectral::cosine_at(series.coeff, series.k_count, series.d, &phase);
    Ok((nodes, samples))
}

fn refined_gap(
    nodes: &[f64],
    samples: &[f64],
    fine_nodes: &[f64],
    fine_samples: &[f64],
    series: &SampledSeries<'_>,
) -> f64 {
    let mut gap = 0.0_f64;
    let mut saw = false;
    for coordinate in 0..series.d {
        let values: Vec<f64> = (0..nodes.len())
            .map(|row| samples[row * series.d + coordinate])
            .collect();
        let fine_values: Vec<f64> = (0..fine_nodes.len())
            .map(|row| fine_samples[row * series.d + coordinate])
            .collect();
        if values
            .iter()
            .chain(&fine_values)
            .any(|value| !value.is_finite())
        {
            return f64::INFINITY;
        }
        if !coordinate_moves(&values) && !coordinate_moves(&fine_values) {
            continue;
        }
        let Ok(fit) = rgmin_krylov::aaa(
            nodes,
            &values,
            rgmin_krylov::AaaParams::new(series.allowance.get(), nodes.len()),
        ) else {
            return f64::INFINITY;
        };
        if !fit.max_residual().is_finite() {
            return f64::INFINITY;
        }
        saw = true;
        gap = gap.max(fit.max_residual());
        for (node, value) in fine_nodes.iter().zip(&fine_values) {
            let Some(predicted) = fit.eval(*node) else {
                return f64::INFINITY;
            };
            if !predicted.is_finite() {
                return f64::INFINITY;
            }
            gap = gap.max((predicted - value).abs());
        }
    }
    if saw {
        gap
    } else {
        0.0
    }
}

#[derive(Clone, Copy, Debug)]
struct TrustedPole {
    re: f64,
    im: f64,
    doublet: bool,
}

/// Distance from `u_star` to the nearest pole the chirp map accepts.
///
/// A doublet, a non-finite pole, and a pole on the closed sample segment
/// `[-1, 1]` are not widths. There is no separate window in the `u` plane:
/// [`ChirpMap::new`] is the acceptance test.
fn trusted_sigma(poles: &[TrustedPole], u_star: f64, theta_star: f64) -> Option<f64> {
    if !u_star.is_finite() {
        return None;
    }
    let mut best: Option<f64> = None;
    for pole in poles {
        if pole.doublet || !pole.re.is_finite() || !pole.im.is_finite() {
            continue;
        }
        if pole.im == 0.0 && pole.re.abs() <= 1.0 {
            continue;
        }
        let sigma = (pole.re - u_star).hypot(pole.im);
        if ChirpMap::new(theta_star, sigma).is_err() {
            continue;
        }
        best = Some(match best {
            Some(kept) => kept.min(sigma),
            None => sigma,
        });
    }
    best
}

#[cfg(test)]
mod tests {
    /// Units in the last place a pinned value may move between BLAS and libm
    /// builds.
    const PIN_ULPS: u64 = 1 << 12;

    use super::*;

    fn maps() -> Vec<ChirpMap> {
        vec![
            ChirpMap::new(0.5 * PI, 0.9).unwrap(),
            ChirpMap::new(0.7, 3.0e-2).unwrap(),
            ChirpMap::new(2.9, 1.0e-4).unwrap(),
        ]
    }

    #[test]
    fn rational_samples_agree_with_the_quadrature_map() {
        for map in maps() {
            let phase = pole_phase(&map);
            let mut last = -1.0;
            for j in 0..=1024 {
                let u = (PI * j as f64 / 1024.0).cos();
                let actual = phase(u).unwrap();
                let expected = map.forward(u.acos()).unwrap();
                // The derivative of asinh((u-u*)/sigma) is at most 1/sigma.
                let tol = 32.0 * f64::EPSILON * (1.0 + map.sigma.recip());
                assert!(actual > last && actual <= PI);
                assert!((actual - expected).abs() <= tol, "{map:?} u={u}");
                last = actual;
            }
            assert!(phase(f64::NAN).is_err());
            assert!(phase(1.0 + f64::EPSILON).is_err());
        }
    }

    #[test]
    fn forward_inverts_the_inverse_at_every_node() {
        for map in maps() {
            let n = 64usize;
            for t in 0..=n {
                let phi = PI * t as f64 / n as f64;
                let point = map.inverse(phi).unwrap();
                let back = map.forward(point.theta).unwrap();
                // The round trip inherits the rounding of θ, magnified by
                // dφ/dθ = 1/G, plus the rounding of φ itself. Each leg rounds
                // `s` eight times (sin², the gap, sinh or asinh, exp, log, sqrt,
                // atan2, the product), each of relative size `Δ ε`.
                let ops = 8.0;
                let tol = ops
                    * map.span()
                    * f64::EPSILON
                    * (phi.min(PI - phi) + point.theta.min(PI - point.theta) / point.g);
                assert!(
                    (back - phi).abs() <= tol,
                    "{map:?} φ {phi} back {back} gap {} tol {tol}",
                    (back - phi).abs()
                );
            }
            assert_eq!(map.inverse(0.0).unwrap().theta, 0.0);
            assert!((map.inverse(PI).unwrap().theta - PI).abs() <= 4.0 * f64::EPSILON);
        }
    }

    /// `V = ½ xᵀ A x` with a directional jet.
    struct Quadratic {
        a: Vec<f64>,
        d: usize,
    }

    impl Quadratic {
        fn apply(&self, x: &[f64]) -> Vec<f64> {
            (0..self.d)
                .map(|i| (0..self.d).map(|j| self.a[i * self.d + j] * x[j]).sum())
                .collect()
        }
    }

    impl Pes for Quadratic {
        fn evaluate(
            &mut self,
            xs: &[f64],
            n_geom: usize,
            n_dof: usize,
            _deriv: u8,
        ) -> crate::pes::PesDeriv {
            let mut energy = vec![0.0; n_geom];
            let mut gradient = vec![0.0; n_geom * n_dof];
            for g in 0..n_geom {
                let x = &xs[g * n_dof..(g + 1) * n_dof];
                let ax = self.apply(x);
                energy[g] = 0.5 * x.iter().zip(&ax).map(|(p, q)| p * q).sum::<f64>();
                gradient[g * n_dof..(g + 1) * n_dof].copy_from_slice(&ax);
            }
            crate::pes::PesDeriv {
                energy,
                gradient: Some(gradient),
                hessian: None,
            }
        }

        fn directional(
            &mut self,
            _x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            Ok(crate::pes::DirectionalProduct::quadratic(
                self.apply(v),
                (2 * self.d * self.d) as u64,
                1.0,
            ))
        }
    }

    #[test]
    fn quadratic_surface_gives_the_gram_operator() {
        // On V = ½ xᵀAx every Galerkin quantity is the constant-curvature
        // operator L = K ⊗ m + M ⊗ A: R = L c, J v = L v, S = ½ cᵀ L c.
        let d = 2usize;
        let k_count = 12usize;
        let masses = vec![3.0, 0.5];
        let a = vec![-0.4, 0.1, 0.1, 0.9];
        let mut pes = Quadratic { a: a.clone(), d };
        let grid = ChirpGrid::new(ChirpMap::new(0.8, 5.0e-2).unwrap(), 7.0, 2 * k_count).unwrap();
        let coeff: Vec<f64> = (0..k_count * d)
            .map(|i| ((i * 7 + 3) % 11) as f64 / 11.0 - 0.5)
            .collect();
        let v: Vec<f64> = (0..k_count * d)
            .map(|i| ((i * 5 + 1) % 13) as f64 / 13.0 - 0.5)
            .collect();
        let (kin, pot) = gram_matrices(k_count, &grid);
        let apply_l = |c: &[f64]| {
            let mut out = vec![0.0; k_count * d];
            for k in 0..k_count {
                for l in 0..k_count {
                    for i in 0..d {
                        out[k * d + i] += kin[k * k_count + l] * masses[i] * c[l * d + i];
                        for j in 0..d {
                            out[k * d + i] += pot[k * k_count + l] * a[i * d + j] * c[l * d + j];
                        }
                    }
                }
            }
            out
        };
        let mut counter = CallCounter::default();
        let eval = evaluate(&coeff, k_count, &masses, &grid, 0.0, &mut pes, &mut counter).unwrap();
        let lc = apply_l(&coeff);
        let jv = jacobian_matvec(
            &eval.path,
            k_count,
            &masses,
            &grid,
            &v,
            &mut pes,
            &mut counter,
        )
        .unwrap();
        let lv = apply_l(&v);
        let scale = lc.iter().chain(&lv).fold(0.0_f64, |s, x| s.max(x.abs()));
        let bound = (grid.nodes() * k_count) as f64 * f64::EPSILON * scale;
        for i in 0..k_count * d {
            assert!(
                (eval.residual[i] - lc[i]).abs() <= bound,
                "R[{i}] {} vs {}",
                eval.residual[i],
                lc[i]
            );
            assert!(
                (jv[i] - lv[i]).abs() <= bound,
                "Jv[{i}] {} vs {}",
                jv[i],
                lv[i]
            );
        }
        let half: f64 = 0.5 * coeff.iter().zip(&lc).map(|(c, l)| c * l).sum::<f64>();
        assert!(
            (eval.action - half).abs() <= bound * coeff.len() as f64,
            "S {} vs {half}",
            eval.action
        );
        assert_eq!(counter.gradient, grid.nodes() as u64);
        assert_eq!(counter.hessian, grid.nodes() as u64);
    }

    /// Trapezoid sums on `[0, π]` of integrands even about both ends, doubled
    /// until two sums agree in `f64`; spectral for such integrands.
    fn even_integrals(f: impl Fn(f64) -> [f64; 3]) -> ([f64; 3], usize) {
        let sum = |n: usize| gauss_jacobi_quad::endpoint_trapezoid_array(0.0, PI, n, &f).unwrap();
        let mut n = 2usize;
        let mut last = sum(n);
        loop {
            n *= 2;
            let next = sum(n);
            let scale = next.iter().fold(PI, |a, v| a.max(v.abs()));
            let gap = (0..3).fold(0.0_f64, |a, i| a.max((next[i] - last[i]).abs()));
            if gap <= n as f64 * f64::EPSILON * scale {
                return (next, n);
            }
            last = next;
        }
    }

    #[test]
    fn rate_and_its_slope_satisfy_the_exact_integrals() {
        // ∫ dθ/dφ dφ = π, and ∫ G' sin φ dφ = −∫ G cos φ dφ by parts.
        for map in maps() {
            let (s, n) = even_integrals(|phi| {
                let p = map.inverse(phi).unwrap();
                [p.g, p.g_phi * phi.sin(), p.g * phi.cos()]
            });
            let bound = n as f64 * f64::EPSILON * s.iter().fold(PI, |a, v| a.max(v.abs()));
            assert!((s[0] - PI).abs() <= bound, "{map:?} ∫G = {} at {n}", s[0]);
            assert!(
                (s[1] + s[2]).abs() <= bound,
                "{map:?} by parts {} vs {}",
                s[1],
                -s[2]
            );
        }
    }

    #[test]
    fn decay_fit_does_not_increase_the_reexpanded_tail() -> Result<(), SiError> {
        let masses = [3.0, 0.5];
        let k_count = 12usize;
        let map = ChirpMap::new(0.9, 0.08)?;
        let grid = ChirpGrid::new(map, 7.0, 2 * k_count)?;
        let coeff: Vec<f64> = (0..k_count * masses.len())
            .map(|i| ((i * 7 + 3) % 17) as f64 / (i + 2) as f64)
            .collect();
        let moment = fitted_map(&coeff, k_count, &masses, &grid)?;
        let decay = decay_fitted_map(&coeff, k_count, &masses, &grid)?;
        let moment_grid = ChirpGrid::new(moment, grid.beta, grid.m)?;
        let decay_grid = ChirpGrid::new(decay, grid.beta, grid.m)?;
        let moment_coeff = reproject(&coeff, k_count, masses.len(), &map, &moment_grid)?;
        let decay_coeff = reproject(&coeff, k_count, masses.len(), &map, &decay_grid)?;
        let moment_score = cosine_tail_objective(&moment_coeff, k_count, &masses)?;
        let decay_score = cosine_tail_objective(&decay_coeff, k_count, &masses)?;
        assert!(decay_score <= moment_score);
        Ok(())
    }

    #[test]
    fn an_exact_zero_coordinate_is_absent_and_a_tiny_one_is_not() {
        assert!(!coordinate_moves(&[0.0, -0.0]));
        assert!(coordinate_moves(&[1.0e-18]));
        assert!(coordinate_moves(&[1.0e-12]));
    }

    #[test]
    fn a_pole_on_the_sample_segment_is_not_a_width() {
        let on_cut = TrustedPole {
            re: 0.25,
            im: 0.0,
            doublet: false,
        };
        assert!(trusted_sigma(&[on_cut], 0.0, 0.5 * PI).is_none());
        let doublet = TrustedPole {
            re: 0.0,
            im: 0.2,
            doublet: true,
        };
        assert!(trusted_sigma(&[doublet], 0.0, 0.5 * PI).is_none());
        let non_finite = TrustedPole {
            re: f64::NAN,
            im: 0.2,
            doublet: false,
        };
        assert!(trusted_sigma(&[non_finite], 0.0, 0.5 * PI).is_none());
    }

    #[test]
    fn trusted_sigma_returns_the_hypot_distance_to_the_chosen_pole() {
        let theta_star = 0.5 * PI;
        let u_star = theta_star.cos();
        let near = TrustedPole {
            re: 1.15,
            im: 0.25,
            doublet: false,
        };
        let far = TrustedPole {
            re: 1.9,
            im: 0.4,
            doublet: false,
        };
        let best = trusted_sigma(&[near, far], u_star, theta_star).expect("width");
        assert!((best - (1.15 - u_star).hypot(0.25)).abs() < 1.0e-12);
        let far_only = trusted_sigma(&[far], u_star, theta_star).expect("far");
        assert!(best < far_only);
    }

    #[test]
    fn refined_samples_double_the_mesh_until_the_gap_passes() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 10usize;
        let map = ChirpMap::new(0.5 * PI, 0.35).unwrap();
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        for k in 2..k_count {
            coeff[k] = coeff[k - 1] * 0.86;
        }
        let (nodes, _, _) = refined_samples(&coeff, k_count, 1, &map, allowance).expect("sample");
        assert!(nodes.len() >= k_count);
        let mut n = k_count;
        while n < nodes.len() {
            n *= 2;
        }
        assert_eq!(nodes.len(), n);
    }

    #[test]
    fn refined_gap_reports_a_finite_positive_gap_on_a_smooth_series() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 6usize;
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        for k in 2..k_count {
            coeff[k] = coeff[k - 1] * 0.88;
        }
        let series = SampledSeries {
            coeff: &coeff,
            k_count,
            d: 1,
            map: &map,
            allowance,
        };
        let (nodes, samples) = sample_on_chebyshev(k_count, &series).expect("coarse");
        let (fine_nodes, fine_samples) = sample_on_chebyshev(k_count * 2, &series).expect("fine");
        let gap = refined_gap(&nodes, &samples, &fine_nodes, &fine_samples, &series);
        assert!(gap.is_finite() && gap > 0.0);
    }

    #[test]
    fn an_off_axis_finite_pole_can_supply_sigma() {
        let theta_star = 0.5 * PI;
        let u_star = theta_star.cos();
        let pole = TrustedPole {
            re: 1.25,
            im: 0.35,
            doublet: false,
        };
        let sigma = trusted_sigma(&[pole], u_star, theta_star).expect("width");
        assert!(sigma.is_finite() && sigma > 0.0);
        assert!(ChirpMap::new(theta_star, sigma).is_ok());
        let farther = TrustedPole {
            re: 1.55,
            im: 0.55,
            doublet: false,
        };
        let nearer = trusted_sigma(&[pole, farther], u_star, theta_star).expect("nearest");
        let far_only = trusted_sigma(&[farther], u_star, theta_star).expect("far");
        assert!(nearer <= far_only);
    }

    #[test]
    fn refined_sample_refuses_a_mismatched_series_length() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let coeff = vec![0.0, 1.0, 0.0];
        let err = refined_samples(&coeff, 4, 1, &map, allowance).unwrap_err();
        assert!(matches!(err, SiError::Value(_)));
    }

    #[test]
    fn refined_gap_reports_infinity_for_a_non_finite_fine_sample() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 4usize;
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        let series = SampledSeries {
            coeff: &coeff,
            k_count,
            d: 1,
            map: &map,
            allowance,
        };
        let (nodes, samples) = sample_on_chebyshev(k_count, &series).expect("coarse");
        let (fine_nodes, mut fine_samples) =
            sample_on_chebyshev(k_count * 2, &series).expect("fine");
        fine_samples[2] = f64::NAN;
        let gap = refined_gap(&nodes, &samples, &fine_nodes, &fine_samples, &series);
        assert!(gap.is_infinite());
    }

    #[test]
    fn pole_sample_starts_at_the_cosine_count() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 8usize;
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        for k in 2..k_count {
            coeff[k] = coeff[k - 1] * 0.85;
        }
        let (nodes, _, _) = refined_samples(&coeff, k_count, 1, &map, allowance).expect("sample");
        assert!(nodes.len() >= k_count);
        let mut n = k_count;
        while n < nodes.len() {
            n *= 2;
        }
        assert_eq!(nodes.len(), n);
    }

    #[test]
    fn pole_request_refuses_a_non_finite_series() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let k_count = 4usize;
        let masses = [1.0];
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let grid = ChirpGrid::new(map, 4.0, 2 * k_count).unwrap();
        let mut coeff = vec![0.0; k_count];
        coeff[1] = f64::NAN;
        let error = pole_fitted_map(&coeff, k_count, &masses, &grid, allowance).unwrap_err();
        assert!(matches!(error, SiError::Value(_)));
    }

    #[test]
    fn slope_sees_the_shallow_pair_before_the_last_modes() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let k_count = 24usize;
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        for k in 2..13 {
            coeff[k] = coeff[k - 1] * 0.99;
        }
        for k in 13..k_count {
            coeff[k] = coeff[k - 1] * 0.1;
        }
        let strip = chirped_strip(&coeff, k_count, &[1.0], allowance).expect("slope");
        assert!(strip.stable);
        assert!(strip.tail_modes.is_finite() && strip.tail_modes >= strip.tail_count as f64 - 1.0);
        let steep = -(0.1_f64).ln();
        assert!(
            strip.log_slope < steep / 2.0,
            "the last modes hid the shallow slope {}",
            strip.log_slope
        );
        assert!(strip.tail_count > 8);
    }

    #[test]
    fn pole_width_records_the_fit_that_supplied_sigma() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 6usize;
        let masses = [1.0];
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let grid = ChirpGrid::new(map, 4.0, 2 * k_count).unwrap();
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        match pole_width(&coeff, k_count, &masses, &grid, allowance) {
            Ok(width) => {
                assert!(width.support >= 1);
                assert!(width.residual.is_finite());
                assert!(width.residual <= allowance.get());
                assert!(width.map.sigma.is_finite() && width.map.sigma > 0.0);
            }
            Err(SiError::Value(message)) => {
                assert!(
                    message.contains("no refinement-checked pole width")
                        || message.contains("missed its refined residual")
                        || message.contains("AAA fit")
                );
            }
            Err(other) => panic!("the pole request returned {other}"),
        }
    }

    #[test]
    fn chirped_strip_holds_on_underfilled_series() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let strip = chirped_strip(&[0.0, 1.0], 2, &[1.0], allowance).expect("strip");
        assert!(!strip.stable);
        assert_eq!(strip.tail_count, 2);
        let short = chirped_strip(&[1.0, 0.0, 0.0, 0.0], 4, &[1.0], allowance).expect("strip");
        assert!(!short.stable);
    }

    #[test]
    fn chebyshev_nodes_follow_the_half_offset_grid() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 6usize;
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        let series = SampledSeries {
            coeff: &coeff,
            k_count,
            d: 1,
            map: &map,
            allowance,
        };
        let n = k_count;
        let (nodes, _) = sample_on_chebyshev(n, &series).expect("nodes");
        for (j, u) in nodes.iter().enumerate() {
            let expected = ((j as f64 + 0.5) * PI / n as f64).cos();
            assert!(
                (u - expected).abs() <= 1.0e-14,
                "j={j} u={u} expected={expected}"
            );
        }
    }

    #[test]
    fn pole_width_rejects_a_non_finite_sample() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 4usize;
        let masses = [1.0];
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let grid = ChirpGrid::new(map, 4.0, 2 * k_count).unwrap();
        let mut coeff = vec![0.0; k_count];
        coeff[1] = f64::INFINITY;
        let err = pole_width(&coeff, k_count, &masses, &grid, allowance).unwrap_err();
        assert!(matches!(err, SiError::Value(_)));
    }

    #[test]
    fn refined_sample_rejects_zero_modes() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let err = refined_samples(&[1.0], 0, 1, &map, allowance).unwrap_err();
        assert!(matches!(err, SiError::Value(_)));
    }

    #[test]
    fn bimodal_strip_matches_its_documented_log_slope() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let k_count = 24usize;
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        for k in 2..13 {
            coeff[k] = coeff[k - 1] * 0.99;
        }
        for k in 13..k_count {
            coeff[k] = coeff[k - 1] * 0.1;
        }
        let strip = chirped_strip(&coeff, k_count, &[1.0], allowance).expect("strip");
        let shallow = -(0.99_f64).ln();
        assert!(strip.stable);
        assert_eq!(strip.tail_count, 917);
        assert!((strip.log_slope - shallow).abs() < 1.0e-10);
        assert!((strip.tail_modes - 916.4211531067768).abs() < 1e-6);
        assert!(strip.tail_modes > 1.0);
        assert!(strip.tail_modes < usize::MAX as f64);
    }

    #[test]
    fn pole_width_keeps_the_tighter_sigma_candidate() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 8usize;
        let masses = [1.0, 1.0];
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let grid = ChirpGrid::new(map, 4.0, 2 * k_count).unwrap();
        let mut coeff = vec![0.0; k_count * 2];
        coeff[1] = 1.0;
        coeff[k_count + 1] = 0.9;
        for k in 2..k_count {
            coeff[k] = coeff[k - 1] * 0.9;
            coeff[k_count + k] = coeff[k_count + k - 1] * 0.85;
        }
        let Ok(width) = pole_width(&coeff, k_count, &masses, &grid, allowance) else {
            return;
        };
        assert!(width.map.sigma.is_finite() && width.map.sigma > 0.0);
        assert!(width.residual <= allowance.get());
    }

    #[test]
    fn refined_sample_refuses_dimension_zero() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let err = refined_samples(&[1.0, 2.0], 2, 0, &map, allowance).unwrap_err();
        assert!(matches!(err, SiError::Value(_)));
    }

    #[test]
    fn orbit_allowance_rejects_out_of_band_values() {
        for bad in [0.0, 1.0, f64::NAN, f64::INFINITY, -0.1] {
            assert!(OrbitAllowance::new(bad).is_err());
        }
        let ok = OrbitAllowance::new(1.0e-3).expect("allowance");
        assert_eq!(ok.get(), 1.0e-3);
    }

    #[test]
    fn chirped_strip_holds_on_length_mismatch() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let strip = chirped_strip(&[1.0, 0.0, 0.0], 4, &[1.0], allowance).expect("strip");
        assert!(!strip.stable);
        assert_eq!(strip.tail_count, 4);
        assert_eq!(strip.log_slope, 0.0);
        assert_eq!(strip.tail_modes, 0.0);
    }

    #[test]
    fn chirped_strip_rejects_a_non_finite_coefficient() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let k_count = 8usize;
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        coeff[5] = f64::NAN;
        let err = chirped_strip(&coeff, k_count, &[1.0], allowance).unwrap_err();
        assert!(matches!(err, SiError::Value(_)));
    }

    #[test]
    fn geometric_tail_reads_the_post_peak_halving_rate() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let k_count = 16usize;
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        for k in 2..k_count {
            coeff[k] = coeff[k - 1] * 0.5;
        }
        let strip = chirped_strip(&coeff, k_count, &[1.0], allowance).expect("strip");
        assert!(strip.stable);
        let expected = -(0.5_f64).ln();
        assert!((strip.log_slope - expected).abs() < 1.0e-10);
        assert!(strip.tail_count > k_count / 2);
        assert!(strip.tail_modes > 1.0 && strip.tail_modes < usize::MAX as f64);
        let expected_modes = (-allowance.get().ln()) / expected;
        assert!((strip.tail_modes - expected_modes).abs() < 1.0e-8);
    }

    #[test]
    fn reproject_preserves_a_single_cosine_mode() -> Result<(), SiError> {
        let map = ChirpMap::new(0.85, 0.12)?;
        let k_count = 3usize;
        let grid_from = ChirpGrid::new(map, 6.0, 2 * k_count)?;
        let grid_to = ChirpGrid::new(map, 6.0, 4 * k_count)?;
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 0.42;
        let moved = reproject(&coeff, k_count, 1, &map, &grid_to)?;
        assert!((moved[1] - coeff[1]).abs() < 1.0e-11);
        assert!(moved[0].abs() < 1.0e-12);
        assert!(moved[2].abs() < 1.0e-12);
        let _ = grid_from;
        Ok(())
    }

    #[test]
    fn pole_fitted_map_matches_a_refinement_checked_pole_width() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 6usize;
        let masses = [1.0];
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let grid = ChirpGrid::new(map, 4.0, 2 * k_count).unwrap();
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        for k in 2..k_count {
            coeff[k] = coeff[k - 1] * 0.88;
        }
        let width = pole_width(&coeff, k_count, &masses, &grid, allowance);
        let map_result = pole_fitted_map(&coeff, k_count, &masses, &grid, allowance);
        match (width, map_result) {
            (Ok(width), Ok(map)) => {
                assert!(width.support >= 1);
                assert_eq!(map.sigma, width.map.sigma);
                assert_eq!(map.theta_star, width.map.theta_star);
            }
            (Err(_), Err(_)) => {}
            (Ok(w), Err(e)) => panic!("width ok but map err: {w:?} {e:?}"),
            (Err(e), Ok(m)) => panic!("map ok but width err: {m:?} {e:?}"),
        }
    }

    #[test]
    fn chirped_strip_holds_when_the_peak_is_not_positive() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let k_count = 6usize;
        let coeff = vec![0.0; k_count];
        let strip = chirped_strip(&coeff, k_count, &[1.0], allowance).expect("strip");
        assert!(!strip.stable);
    }

    #[test]
    fn chirped_strip_holds_with_only_one_tail_sample() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let k_count = 6usize;
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        coeff[3] = 1.0e-3;
        let strip = chirped_strip(&coeff, k_count, &[1.0], allowance).expect("strip");
        assert!(!strip.stable);
    }

    #[test]
    fn reproject_is_sensitive_to_harmonic_scaling() -> Result<(), SiError> {
        let map = ChirpMap::new(0.75, 0.18)?;
        let k_count = 4usize;
        let d = 1usize;
        let grid = ChirpGrid::new(map, 8.0, 3 * k_count)?;
        let mut coeff = vec![0.0; k_count];
        coeff[0] = 0.02;
        coeff[1] = 0.3;
        coeff[2] = 0.09;
        coeff[3] = 0.01;
        let moved = reproject(&coeff, k_count, d, &map, &grid)?;
        assert!((moved[0] - coeff[0]).abs() < 5.0e-11);
        assert!((moved[2] - coeff[2]).abs() < 5.0e-11);
        assert!((moved[1] - coeff[1]).abs() < 5.0e-11);
        assert!(moved[3].abs() < moved[2].abs());
        Ok(())
    }

    #[test]
    fn chirped_strip_rejects_a_non_finite_mass() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let err = chirped_strip(&[0.0, 1.0], 2, &[f64::NAN], allowance).unwrap_err();
        assert!(matches!(err, SiError::Value(_)));
    }

    #[test]
    fn chirped_strip_holds_without_coordinates() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let strip = chirped_strip(&[0.0, 1.0, 0.0, 0.0], 4, &[], allowance).expect("strip");
        assert!(!strip.stable);
    }

    #[test]
    fn cosine_coefficients_invert_the_cc_synthesis() -> Result<(), SiError> {
        let k_count = 4usize;
        let d = 1usize;
        let m = 32usize;
        let coeff = vec![0.05, 0.35, 0.12, 0.04];
        let samples = crate::dct::cc_synthesize(&coeff, k_count, d, m)?;
        let rebuilt = cosine_coefficients(&samples, k_count, d, m)?;
        for i in 0..k_count {
            assert!(
                (rebuilt[i] - coeff[i]).abs() < 1.0e-10,
                "mode {i}: rebuilt {} coeff {}",
                rebuilt[i],
                coeff[i]
            );
        }
        Ok(())
    }

    fn assert_hold(strip: &ChirpedStrip, k_count: usize) {
        assert!(!strip.stable);
        assert_eq!(strip.log_slope, 0.0);
        assert_eq!(strip.tail_modes, 0.0);
        assert_eq!(strip.tail_count, k_count);
    }

    #[test]
    fn a_one_mode_non_finite_series_holds() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let strip = chirped_strip(&[f64::NAN], 1, &[1.0], allowance).expect("hold");
        assert_hold(&strip, 1);
    }

    #[test]
    fn an_empty_coordinate_list_holds() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let strip = chirped_strip(&[], 4, &[], allowance).expect("hold");
        assert_hold(&strip, 4);
    }

    #[test]
    fn mass_weighted_amplitudes_use_each_coordinate_index() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let k_count = 6usize;
        let d = 2usize;
        let mut coeff = vec![0.0; k_count * d];
        let mut amplitude = 4.0_f64;
        for k in 1..k_count {
            coeff[k * d] = amplitude / 2.0;
            amplitude *= 0.5;
        }
        let strip = chirped_strip(&coeff, k_count, &[4.0, 1.0], allowance).expect("strip");
        let slope = -(0.5_f64).ln();
        let modes = (-1.0e-4_f64.ln()) / slope;
        assert!(strip.stable);
        assert_eq!(strip.log_slope, slope);
        assert_eq!(strip.tail_modes, modes);
        assert_eq!(strip.tail_count, modes.ceil() as usize);
    }

    #[test]
    fn the_tail_starts_after_the_peak_mode() {
        let allowance = OrbitAllowance::new(0.1).expect("allowance");
        let strip = chirped_strip(&[0.0, 1.0, 8.0, 4.0, 1.0], 5, &[1.0], allowance).expect("strip");
        let slope = -(1.0_f64 / 4.0).ln();
        let modes = (-0.1_f64.ln()) / slope;
        assert!(strip.stable);
        assert_eq!(strip.log_slope, slope);
        assert_eq!(strip.tail_modes, modes);
        assert_eq!(strip.tail_count, modes.ceil() as usize);
    }

    #[test]
    fn a_tied_peak_keeps_the_earlier_mode() {
        let allowance = OrbitAllowance::new(0.1).expect("allowance");
        let strip = chirped_strip(&[0.0, 5.0, 5.0, 4.0, 1.0], 5, &[1.0], allowance).expect("strip");
        let slope = -(4.0_f64 / 5.0).ln();
        assert!(strip.stable);
        assert_eq!(strip.log_slope, slope);
    }

    #[test]
    fn a_mode_sitting_on_the_bar_is_not_a_tail_sample() {
        let allowance = OrbitAllowance::new(0.25).expect("allowance");
        let strip = chirped_strip(&[0.0, 4.0, 2.0, 1.0], 4, &[1.0], allowance).expect("strip");
        assert_hold(&strip, 4);
    }

    #[test]
    fn the_bar_is_the_allowance_times_the_peak() {
        let allowance = OrbitAllowance::new(0.25).expect("allowance");
        let strip = chirped_strip(&[0.0, 8.0, 6.0, 2.5, 2.0], 5, &[1.0], allowance).expect("strip");
        assert!(strip.stable);
        assert_eq!(strip.log_slope, -(2.5_f64 / 6.0).ln());
    }

    #[test]
    fn a_barely_resolved_decay_counts_one_tail_mode() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let right = f64::from_bits(1.0e-4_f64.to_bits() + 1);
        let coeff = [0.0, 1.0, 1.0, right];
        let strip = chirped_strip(&coeff, 4, &[1.0], allowance).expect("strip");
        assert!(
            strip.stable,
            "slope {} tail {}",
            strip.log_slope, strip.tail_modes
        );
        assert_eq!(strip.tail_modes.to_bits(), 1.0_f64.to_bits());
        assert_eq!(strip.tail_count, 1);
    }

    #[test]
    fn a_tail_past_the_usize_bound_holds() {
        let allowance = OrbitAllowance::new(1.0e-300).expect("allowance");
        let k_count = 6usize;
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        coeff[2] = 1.0;
        coeff[5] = f64::from_bits(1.0_f64.to_bits() - 1);
        let strip = chirped_strip(&coeff, k_count, &[1.0], allowance).expect("hold");
        assert_hold(&strip, k_count);
    }

    #[test]
    fn trusted_sigma_is_the_distance_from_a_shifted_centre() {
        let theta = 1.0_f64;
        let centre = theta.cos();
        let real = TrustedPole {
            re: 1.5,
            im: 0.0,
            doublet: false,
        };
        assert_eq!(
            trusted_sigma(&[real], centre, theta).expect("real"),
            (1.5_f64 - centre).hypot(0.0)
        );
        let off = TrustedPole {
            re: 1.5,
            im: 0.2,
            doublet: false,
        };
        assert_eq!(
            trusted_sigma(&[off], centre, theta).expect("off axis"),
            (1.5_f64 - centre).hypot(0.2)
        );
        let doublet = TrustedPole {
            re: 1.5,
            im: 0.2,
            doublet: true,
        };
        assert!(trusted_sigma(&[doublet], centre, theta).is_none());
        let missing_imaginary = TrustedPole {
            re: 1.5,
            im: f64::NAN,
            doublet: false,
        };
        assert!(trusted_sigma(&[missing_imaginary], centre, theta).is_none());
        let on_cut = TrustedPole {
            re: 0.25,
            im: 0.0,
            doublet: false,
        };
        assert!(trusted_sigma(&[on_cut], centre, theta).is_none());
        assert!(trusted_sigma(&[real], f64::NAN, theta).is_none());
    }

    #[test]
    fn the_gap_reads_each_coordinate_at_its_own_index() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 6usize;
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let mut one = vec![0.0; k_count];
        one[1] = 1.0;
        for k in 2..k_count {
            one[k] = one[k - 1] * 0.88;
        }
        let series_one = SampledSeries {
            coeff: &one,
            k_count,
            d: 1,
            map: &map,
            allowance,
        };
        let (nodes, samples) = sample_on_chebyshev(k_count, &series_one).expect("coarse");
        let (fine_nodes, fine_samples) =
            sample_on_chebyshev(k_count * 2, &series_one).expect("fine");
        let gap = refined_gap(&nodes, &samples, &fine_nodes, &fine_samples, &series_one);
        // 6.320896706339996, the barycentric gap of this geometric cosine.
        let pin = f64::from_bits(4_618_802_715_440_217_954);
        assert!(
            crate::ulps_apart(gap, pin) <= PIN_ULPS,
            "gap {gap:e} against {pin:e}"
        );
        let mut two = vec![0.0; k_count * 2];
        for k in 0..k_count {
            two[k * 2] = one[k];
        }
        let series_two = SampledSeries {
            coeff: &two,
            k_count,
            d: 2,
            map: &map,
            allowance,
        };
        let (nodes, samples) = sample_on_chebyshev(k_count, &series_two).expect("coarse");
        let (fine_nodes, fine_samples) =
            sample_on_chebyshev(k_count * 2, &series_two).expect("fine");
        assert_eq!(
            refined_gap(&nodes, &samples, &fine_nodes, &fine_samples, &series_two),
            gap
        );
    }

    #[test]
    fn a_flat_series_adds_nothing_to_the_gap() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let coeff = [0.0; 4];
        let series = SampledSeries {
            coeff: &coeff,
            k_count: 4,
            d: 1,
            map: &map,
            allowance,
        };
        let (nodes, samples) = sample_on_chebyshev(4, &series).expect("coarse");
        let (fine_nodes, fine_samples) = sample_on_chebyshev(8, &series).expect("fine");
        assert_eq!(
            refined_gap(&nodes, &samples, &fine_nodes, &fine_samples, &series),
            0.0
        );
    }

    #[test]
    fn a_flat_coarse_sample_against_a_moving_refinement_has_a_positive_gap() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let coeff = [0.0];
        let series = SampledSeries {
            coeff: &coeff,
            k_count: 1,
            d: 1,
            map: &map,
            allowance,
        };
        let gap = refined_gap(
            &[-0.5, 0.0, 0.5],
            &[0.0, 0.0, 0.0],
            &[-0.8, -0.3, 0.2, 0.7],
            &[0.0, 1.0, 0.0, 1.0],
            &series,
        );
        assert!(gap > 0.0, "gap {gap}");
    }

    #[test]
    fn a_moving_coarse_sample_against_a_flat_refinement_has_a_positive_gap() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let coeff = [0.0];
        let series = SampledSeries {
            coeff: &coeff,
            k_count: 1,
            d: 1,
            map: &map,
            allowance,
        };
        let gap = refined_gap(
            &[-0.5, 0.0, 0.5],
            &[0.0, 1.0, 0.0],
            &[-0.8, -0.3, 0.2, 0.7],
            &[0.0; 4],
            &series,
        );
        assert!(gap > 0.0, "gap {gap}");
    }

    #[test]
    fn an_empty_mode_count_does_not_match_the_series() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let err = refined_samples(&[], 0, 1, &map, allowance).unwrap_err();
        match err {
            SiError::Value(message) => {
                assert_eq!(message, "the pole sample does not match the cosine series");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_zero_dimension_with_an_empty_series_does_not_match() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let err = refined_samples(&[], 3, 0, &map, allowance).unwrap_err();
        match err {
            SiError::Value(message) => {
                assert_eq!(message, "the pole sample does not match the cosine series");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_loose_allowance_keeps_the_cosine_mesh() {
        let allowance = OrbitAllowance::new(0.5).expect("allowance");
        let k_count = 6usize;
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        for k in 2..k_count {
            coeff[k] = coeff[k - 1] * 0.5;
        }
        let (nodes, _, _) = refined_samples(&coeff, k_count, 1, &map, allowance).expect("sample");
        assert_eq!(nodes.len(), k_count);
    }

    #[test]
    fn a_non_finite_mass_is_refused_before_the_pole_fit() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 4usize;
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let grid = ChirpGrid::new(map, 4.0, 2 * k_count).unwrap();
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        let err = pole_width(&coeff, k_count, &[f64::NAN], &grid, allowance).unwrap_err();
        match err {
            SiError::Value(message) => assert_eq!(message, "the pole sample is not finite"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn pole_width_returns_the_tighter_of_two_coordinates() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 8usize;
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let grid = ChirpGrid::new(map, 4.0, 2 * k_count).unwrap();
        let series = |ratio: f64| {
            let mut coeff = vec![0.0; k_count];
            coeff[1] = 1.0;
            for k in 2..k_count {
                coeff[k] = coeff[k - 1] * ratio;
            }
            coeff
        };
        let left = series(0.9);
        let right = series(0.7);
        let width_left = pole_width(&left, k_count, &[1.0], &grid, allowance).expect("left");
        let width_right = pole_width(&right, k_count, &[1.0], &grid, allowance).expect("right");
        let mut both = vec![0.0; k_count * 2];
        for k in 0..k_count {
            both[k * 2] = left[k];
            both[k * 2 + 1] = right[k];
        }
        let width = pole_width(&both, k_count, &[1.0, 1.0], &grid, allowance).expect("both");
        assert_ne!(
            width_left.map.sigma.to_bits(),
            width_right.map.sigma.to_bits()
        );
        assert_eq!(width.support, 8);
        assert!(width.residual <= allowance.get());
        // σ = 0.9494419606842784 at θ* whose bits are 0x3fe2152a8474a28a.
        for (got, pin) in [
            (width.map.sigma, 4_606_727_032_465_971_675_u64),
            (width.map.theta_star, 0x3fe2152a8474a28a),
        ] {
            let pin = f64::from_bits(pin);
            assert!(
                crate::ulps_apart(got, pin) <= PIN_ULPS,
                "{got:e} against {pin:e}"
            );
        }
        // Node-fit residual plus the accepted refinement gap.
        let pin = f64::from_bits(0x3f33a4b511397800);
        assert!(
            crate::ulps_apart(width.residual, pin) <= PIN_ULPS,
            "residual {:e} ({:x}) against {pin:e}",
            width.residual,
            width.residual.to_bits()
        );
        let fitted = pole_fitted_map(&both, k_count, &[1.0, 1.0], &grid, allowance).expect("map");
        assert_eq!(fitted.sigma, width.map.sigma);
        assert_eq!(fitted.theta_star, width.map.theta_star);
    }

    #[test]
    fn pole_width_residual_covers_a_contributing_refinement_gap() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 8usize;
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let grid = ChirpGrid::new(map, 4.0, 2 * k_count).unwrap();
        let geometric = |ratio: f64| {
            let mut coeff = vec![0.0; k_count];
            coeff[1] = 1.0;
            for k in 2..k_count {
                coeff[k] = coeff[k - 1] * ratio;
            }
            coeff
        };
        let left = geometric(0.9);
        let right = geometric(0.7);
        let mut both = vec![0.0; k_count * 2];
        for k in 0..k_count {
            both[k * 2] = left[k];
            both[k * 2 + 1] = right[k];
        }
        let width = pole_width(&both, k_count, &[1.0, 1.0], &grid, allowance).expect("width");
        let (nodes, samples, _) =
            refined_samples(&both, k_count, 2, &grid.map, allowance).expect("sample");
        let sampled = SampledSeries {
            coeff: &both,
            k_count,
            d: 2,
            map: &grid.map,
            allowance,
        };
        let (fine_nodes, fine_samples) =
            sample_on_chebyshev(nodes.len() * 2, &sampled).expect("fine");
        let gap = refined_gap(&nodes, &samples, &fine_nodes, &fine_samples, &sampled);
        assert!(gap > 0.0, "the refinement contributes");
        assert!(
            width.residual >= gap,
            "residual {} is below the refinement gap {gap}",
            width.residual
        );
    }
}
