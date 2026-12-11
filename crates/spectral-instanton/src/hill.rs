//! Hill determinant of the instanton fluctuation operator.
//!
//! `w_samples` is `(nq, d, d)`, row-major, the mass-weighted Hessian on a
//! uniform periodic grid. The primed log-determinant, divided by the free
//! Matsubara product and completed by the sinh tail of the mean curvature,
//! is the same ratio `hill_log_ratio` returns in hill.py.

use rustfft::num_complex::Complex;

use crate::error::{PrefactorRefusal, SiError};
use crate::linalg::{self, EPS};

fn prefactor_invalid(detail: &'static str) -> SiError {
    SiError::prefactor(PrefactorRefusal::InvalidInput { detail })
}

fn prefactor_numerical(stage: &'static str) -> SiError {
    SiError::prefactor(PrefactorRefusal::NumericalFailure { stage })
}

/// Chosen ln κ accuracy shared by every system.
///
/// `1e-7` is the smallest power of ten above the relative half-widths of
/// the three bead references. It is an allocated target, not a sensitivity
/// bound on `d(ln κ)/dz`.
pub const LN_KAPPA_TARGET: f64 = 1e-7;
/// PI-set project certification bar for comparisons with independent ln κ referees.
pub const LN_KAPPA_CERTIFICATION_BAR: f64 = 1e-4;
const PI: f64 = std::f64::consts::PI;

/// Bits of a process-wide `ln κ` target that replaces [`LN_KAPPA_TARGET`],
/// or zero for none. Set with [`set_ln_kappa_target`].
static LN_KAPPA_TARGET_OVERRIDE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Replace [`LN_KAPPA_TARGET`] for [`logdet_tolerance`] and
/// [`action_tolerance`] in this process, or restore it with `None`.
///
/// A comparison at a matched rate error sets the target the other methods
/// reach. The certification bar and the constant stay unchanged.
pub fn set_ln_kappa_target(target: Option<f64>) -> Result<(), SiError> {
    let bits = match target {
        None => 0,
        Some(value) if value.is_finite() && value > 0.0 => value.to_bits(),
        Some(_) => {
            return Err(SiError::value(
                "the ln kappa target must be finite and positive",
            ))
        }
    };
    LN_KAPPA_TARGET_OVERRIDE.store(bits, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

/// The `ln κ` target in force: [`LN_KAPPA_TARGET`] unless overridden.
pub fn ln_kappa_target() -> f64 {
    match LN_KAPPA_TARGET_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => LN_KAPPA_TARGET,
        bits => f64::from_bits(bits),
    }
}

pub fn logdet_tolerance() -> f64 {
    ln_kappa_target()
}

/// Chosen orbit allowance: half of [`LN_KAPPA_TARGET`].
///
/// The split is an error-budget allocation. It is not derived from a
/// Lipschitz map of the path metric into ln κ.
pub fn action_tolerance() -> f64 {
    0.5 * ln_kappa_target()
}

#[derive(Debug, Clone)]
pub struct HillRatio {
    pub log_ratio: f64,
    pub raw: f64,
    pub modes: usize,
    pub n_negative_kept: usize,
    pub dropped_abs: Vec<f64>,
    pub mean_eigenvalues: Vec<f64>,
    pub logdet_inst: f64,
    pub tail: f64,
    pub coupling: f64,
    pub third_order: f64,
}

/// System-derived low-rank and low-frequency diagnostics for an opt-in Hill
/// determinant route.
#[derive(Debug, Clone)]
pub struct HillLowRankAudit {
    /// Selected positive-frequency cutoff `J`.
    pub modes: usize,
    /// Number `2J + 1` of real Fourier blocks in the Hill section.
    pub window_width: usize,
    /// Smallest `K_s` satisfying the spectral-cluster half-width bound.
    pub skeleton_modes: usize,
    /// Number `2K_s - 1` of real Fourier blocks in the skeleton.
    pub skeleton_width: usize,
    /// Whether the derived skeleton occupies the complete Hill window.
    pub skeleton_fills_window: bool,
    /// Maximum spectral norm of `W(tau) - mean(W)`.
    pub max_deviation: f64,
    /// Singular-value envelope of `W(tau) - mean(W)`, descending.
    pub max_singular_values: Vec<f64>,
    /// Eigenvalues of the mean mass-weighted Hessian.
    pub mean_eigenvalues: Vec<f64>,
}

fn fft_axis0(w: &[f64], nq: usize, d: usize) -> Result<Vec<Complex<f64>>, crate::error::SiError> {
    let mut hat = vec![Complex::new(0.0, 0.0); nq * d * d];
    let mut buf = vec![Complex::new(0.0, 0.0); nq];
    let scale = nq as f64;
    for a in 0..d {
        for b in 0..d {
            for t in 0..nq {
                buf[t] = Complex::new(w[(t * d + a) * d + b], 0.0);
            }
            crate::dct::forward_inplace(&mut buf)?;
            for t in 0..nq {
                hat[(t * d + a) * d + b] = buf[t] / scale;
            }
        }
    }
    Ok(hat)
}

fn mod_index(n: i32, nq: usize) -> usize {
    n.rem_euclid(nq as i32) as usize
}

fn blk<'a>(src: &'a [f64], n: usize, d: usize) -> &'a [f64] {
    let o = n * d * d;
    &src[o..o + d * d]
}

fn blk_c<'a>(src: &'a [Complex<f64>], n: usize, d: usize) -> &'a [Complex<f64>] {
    let o = n * d * d;
    &src[o..o + d * d]
}

fn rotate(w: &[Complex<f64>], rot: &[f64], d: usize) -> Vec<Complex<f64>> {
    let mut tmp = vec![Complex::new(0.0, 0.0); d * d];
    for k in 0..d {
        for b in 0..d {
            let mut s = Complex::new(0.0, 0.0);
            for j in 0..d {
                s += w[k * d + j] * rot[j * d + b];
            }
            tmp[k * d + b] = s;
        }
    }
    let mut out = vec![Complex::new(0.0, 0.0); d * d];
    for a in 0..d {
        for b in 0..d {
            let mut s = Complex::new(0.0, 0.0);
            for k in 0..d {
                s += Complex::new(rot[k * d + a], 0.0) * tmp[k * d + b];
            }
            out[a * d + b] = s;
        }
    }
    out
}

fn frobenius_sq_c(w: &[Complex<f64>]) -> f64 {
    w.iter().map(|z| z.norm_sqr()).sum()
}

fn matsubara_j_cut(beta: f64, power_sum: f64, eta: f64) -> usize {
    let pref = (beta / (2.0 * PI)).powi(4) * power_sum / 3.0;
    if pref <= eta {
        return 2;
    }
    let j = (pref / eta).powf(1.0 / 3.0).ceil() as usize;
    j.max(2)
}

fn sinh_tail(omega2: f64, beta: f64, modes: usize) -> f64 {
    let mut partial = 0.0;
    for k in 1..=modes {
        let nu = 2.0 * PI * k as f64 / beta;
        let nu2 = nu * nu;
        partial += (nu2 + omega2).abs().ln() - nu2.ln();
    }
    let full = if omega2 > 0.0 {
        let arg = 0.5 * beta * omega2.sqrt();
        let sinh = arg.sinh();
        if sinh.is_finite() {
            (sinh / arg).ln()
        } else {
            // sinh overflows past arg ~ 710 (a stiff mode at low temperature);
            // ln(sinh(x) / x) = ln(2 sinh x) - ln 2 - ln x stays finite.
            crate::spectral::log_two_sinh(arg)
                .map_or(f64::NAN, |value| value - std::f64::consts::LN_2 - arg.ln())
        }
    } else if omega2 < 0.0 {
        let arg = 0.5 * beta * (-omega2).sqrt();
        (arg.sin() / arg).abs().ln()
    } else {
        0.0
    };
    2.0 * (full - partial)
}

fn g_scalar(j: i32, omega: f64, nu: f64) -> f64 {
    let j2 = (j as f64) * (j as f64);
    let den = nu * j2 + omega;
    if den.abs() > EPS * (nu * j2 + omega.abs()) {
        1.0 / den
    } else {
        0.0
    }
}

fn resolved_j_cut(modes: usize, j_cut: Option<usize>) -> usize {
    j_cut.unwrap_or(2 * modes)
}

/// Weight `π coth(π √u)/√u`, continued to `-π cot(π √(-u))/√(-u)` for `u < 0`.
///
/// `cot` is singular when `√(-u)` is within `1e-10` of an integer. That
/// case, and a non-finite value, return `None`.
fn curvature_weight(u: f64) -> Option<f64> {
    if !(u.is_finite() && u != 0.0) {
        return None;
    }
    if u > 0.0 {
        let s = u.sqrt();
        let y = PI * s;
        // coth(y) = 1/y + y/3 + O(y³), so the weight is 1/u + π²/3 + O(u).
        if y < 1.0e-6 {
            return Some(1.0 / u + PI * PI / 3.0);
        }
        let coth = if y > 40.0 {
            let e = (-2.0 * y).exp();
            1.0 + 2.0 * e / (1.0 - e)
        } else {
            y.cosh() / y.sinh()
        };
        let weight = PI * coth / s;
        if weight.is_finite() {
            Some(weight)
        } else {
            None
        }
    } else {
        let s = (-u).sqrt();
        let y = PI * s;
        let sine = y.sin();
        if sine.abs() <= 1.0e-10 {
            return None;
        }
        let weight = -PI * y.cos() / sine / s;
        if weight.is_finite() {
            Some(weight)
        } else {
            None
        }
    }
}

fn weighted_piece(u: f64, v: f64, n2: f64) -> Option<f64> {
    let weight = curvature_weight(u)?;
    let re = n2 + v - u;
    let mod2 = re * re + 4.0 * n2 * u;
    if !(mod2.is_finite() && mod2 != 0.0) {
        return None;
    }
    let term = weight * re / mod2;
    if term.is_finite() {
        Some(term)
    } else {
        None
    }
}

/// `Σ_j 1/(j² + u)²`, the `n = 0` diagonal. A real pole returns `None`.
fn equal_square(u: f64) -> Option<f64> {
    if !(u.is_finite() && u != 0.0) {
        return None;
    }
    let sum = if u > 0.0 {
        let s = u.sqrt();
        let y = PI * s;
        if y < 1.0e-4 {
            1.0 / (u * u) + PI.powi(4) / 45.0
        } else {
            let (coth, csch2) = if y > 40.0 {
                let e = (-y).exp();
                let e2 = e * e;
                let coth = 1.0 + 2.0 * e2 / (1.0 - e2);
                let csch = 2.0 * e / (1.0 - e2);
                (coth, csch * csch)
            } else {
                let sinh = y.sinh();
                (y.cosh() / sinh, 1.0 / (sinh * sinh))
            };
            PI * coth / (2.0 * s.powi(3)) + PI * PI * csch2 / (2.0 * s * s)
        }
    } else {
        let t = (-u).sqrt();
        let y = PI * t;
        let sine = y.sin();
        if sine.abs() <= 1.0e-10 {
            return None;
        }
        let cot = y.cos() / sine;
        PI * cot / (2.0 * t.powi(3)) + PI * PI / (sine * sine * 2.0 * t * t)
    };
    if sum.is_finite() {
        Some(sum)
    } else {
        None
    }
}

/// Sum over `j ≠ 0` and `j ≠ n` of `1/(j² (j-n)²)`.
fn pair_both_zero(n: i32) -> f64 {
    if n == 0 {
        return PI.powi(4) / 45.0;
    }
    let n2 = (n as f64) * (n as f64);
    2.0 * PI * PI / (3.0 * n2) - 6.0 / (n2 * n2)
}

/// Sum over `j ≠ 0` of `1/(j² ((j-n)² + other))`.
fn pair_omitting_zero(n2: f64, other: f64) -> Option<f64> {
    let weight = curvature_weight(other)?;
    let nn = n2 + other;
    if !(nn.is_finite() && nn != 0.0) {
        return None;
    }
    let first = PI * PI / (3.0 * nn) - 1.0 / (nn * nn) - (2.0 * n2 - 2.0 * other) / (nn * nn * nn);
    let second = weight * (n2 - other) / (nn * nn);
    let sum = first + second;
    if sum.is_finite() {
        Some(sum)
    } else {
        None
    }
}

fn dimensionless_pair(n: i32, u: f64, v: f64) -> Option<f64> {
    let n2 = (n as f64) * (n as f64);
    if u == 0.0 && v == 0.0 {
        return Some(pair_both_zero(n));
    }
    if n == 0 && u == v {
        return equal_square(u);
    }
    if u == 0.0 {
        return pair_omitting_zero(n2, v);
    }
    if v == 0.0 {
        return pair_omitting_zero(n2, u);
    }
    let left = weighted_piece(u, v, n2)?;
    let right = weighted_piece(v, u, n2)?;
    let sum = left + right;
    if sum.is_finite() {
        Some(sum)
    } else {
        None
    }
}

/// `Σ_j g(j) g(j-n)` with `g(j) = 1/(ν j² + ω)`.
///
/// The sum is even in the integer lag. A zero curvature omits the index
/// `g_scalar` drops, and two zero curvatures omit both. A real pole returns
/// `None`.
fn matsubara_pair_sum(n: i32, omega_a: f64, omega_b: f64, nu: f64) -> Option<f64> {
    if !(nu.is_finite() && nu > 0.0 && omega_a.is_finite() && omega_b.is_finite()) {
        return None;
    }
    let dimless = dimensionless_pair(n, omega_a / nu, omega_b / nu)?;
    let sum = dimless / (nu * nu);
    if sum.is_finite() {
        Some(sum)
    } else {
        None
    }
}

fn green_is_dropped(j: i32, omega: f64, nu: f64) -> bool {
    let j2 = (j as f64) * (j as f64);
    let den = nu * j2 + omega;
    !matches!(
        den.abs().partial_cmp(&(EPS * (nu * j2 + omega.abs()))),
        Some(std::cmp::Ordering::Greater)
    )
}

/// Exterior pair matrix from the closed sum minus the Hill window.
///
/// `None` means a pole or a dropped denominator the closed sum does not
/// reproduce. The caller then uses the integral tail.
fn exterior_matrix_closed(n: i32, omega: &[f64], beta: f64, modes: usize) -> Option<Vec<f64>> {
    let d = omega.len();
    let nu = (2.0 * PI / beta).powi(2);
    let modes_i = modes as i32;
    let lo = (-modes_i).max(-modes_i + n);
    let hi = modes_i.min(modes_i + n);
    if lo <= hi {
        let mut j = lo;
        while j <= hi {
            for &curvature in omega {
                if green_is_dropped(j, curvature, nu) && !(curvature == 0.0 && j == 0) {
                    return None;
                }
                if green_is_dropped(j - n, curvature, nu) && !(curvature == 0.0 && j == n) {
                    return None;
                }
            }
            j += 1;
        }
    }
    let mut ext = vec![0.0; d * d];
    for a in 0..d {
        for b in 0..d {
            let full = matsubara_pair_sum(n, omega[a], omega[b], nu)?;
            let mut interior = 0.0;
            if lo <= hi {
                let mut j = lo;
                while j <= hi {
                    interior += g_scalar(j, omega[a], nu) * g_scalar(j - n, omega[b], nu);
                    j += 1;
                }
            }
            let value = full - interior;
            if !value.is_finite() {
                return None;
            }
            ext[a * d + b] = value;
        }
    }
    Some(ext)
}

/// Closed cotangent sum of `g(j) g(j-n)` outside the Hill window.
///
/// The integral through `J^{-7}` is the fallback when that sum has a real
/// pole. Its first omitted endpoint is `O(J^{-4})`, larger than the `J^{-5}`
/// and `J^{-7}` terms it keeps.
fn exterior_matrix(
    n: i32,
    omega: &[f64],
    beta: f64,
    modes: usize,
    j_cut: Option<usize>,
) -> Vec<f64> {
    if let Some(closed) = exterior_matrix_closed(n, omega, beta, modes) {
        return closed;
    }
    exterior_matrix_integral(n, omega, beta, modes, j_cut)
}

fn exterior_matrix_integral(
    n: i32,
    omega: &[f64],
    beta: f64,
    modes: usize,
    j_cut: Option<usize>,
) -> Vec<f64> {
    let d = omega.len();
    let j_cut = resolved_j_cut(modes, j_cut) as i32;
    let modes_i = modes as i32;
    let lo = (-modes_i).max(-modes_i + n);
    let hi = modes_i.min(modes_i + n);
    let mut js = Vec::new();
    let mut j = -j_cut;
    while j < lo {
        js.push(j);
        j += 1;
    }
    j = hi + 1;
    while j <= j_cut {
        js.push(j);
        j += 1;
    }
    let nu = (2.0 * PI / beta).powi(2);
    let mut ext = vec![0.0; d * d];
    for &jj in &js {
        for a in 0..d {
            let ga = g_scalar(jj, omega[a], nu);
            for b in 0..d {
                ext[a * d + b] += ga * g_scalar(jj - n, omega[b], nu);
            }
        }
    }
    let fac = (beta / (2.0 * PI)).powi(2);
    let n2 = (n as f64) * (n as f64);
    let jf = j_cut as f64;
    let scale = fac * fac;
    let mut a2 = vec![0.0; d];
    for a in 0..d {
        a2[a] = fac * omega[a];
    }
    for a in 0..d {
        for b in 0..d {
            let m7 = (2.0 * a2[a] * a2[a] + 2.0 * a2[b] * a2[b] + 2.0 * a2[a] * a2[b]
                - 6.0 * a2[a] * n2
                - 20.0 * a2[b] * n2
                + 10.0 * n2 * n2)
                / 7.0;
            ext[a * d + b] += scale
                * (2.0 / (3.0 * jf.powi(3))
                    + (6.0 * n2 - 2.0 * a2[a] - 2.0 * a2[b]) / (5.0 * jf.powi(5))
                    + m7 / jf.powi(7));
        }
    }
    ext
}

fn fourier_vertex_nmax(
    hat: &[Complex<f64>],
    nq: usize,
    d: usize,
    beta: f64,
    eta: f64,
) -> Result<usize, SiError> {
    let n_avail = nq / 2 - 1;
    if n_avail < 1 {
        return Err(SiError::coarse(
            "quadrature grid is too coarse for a Fourier tail",
        ));
    }
    let coeff = (beta / (2.0 * PI)).powi(4) / 3.0;
    let mut power = vec![0.0; n_avail];
    for n in 1..=n_avail {
        power[n - 1] = frobenius_sq_c(blk_c(hat, mod_index(n as i32, nq), d));
    }
    let mut tail: f64 = power.iter().sum();
    let mut nmax = 0usize;
    for n in 1..=n_avail {
        tail -= power[n - 1];
        nmax = n;
        if tail * coeff <= eta {
            break;
        }
    }
    Ok(nmax.max(1))
}

fn coupling_logdet_tail(
    hat: &[Complex<f64>],
    nq: usize,
    omega: &[f64],
    rot: &[f64],
    beta: f64,
    modes: usize,
    nmax: Option<usize>,
    j_cut: Option<usize>,
) -> Result<f64, SiError> {
    let d = omega.len();
    let nmax = match nmax {
        Some(n) => n,
        None => fourier_vertex_nmax(hat, nq, d, beta, logdet_tolerance())?,
    };
    let mut acc = 0.0;
    for n in 1..=nmax {
        for sign in [1i32, -1] {
            let nn = sign * n as i32;
            let un = rotate(blk_c(hat, mod_index(nn, nq), d), rot, d);
            let mut any = false;
            let mut mag2 = vec![0.0; d * d];
            for i in 0..d * d {
                mag2[i] = un[i].norm_sqr();
                if mag2[i] != 0.0 {
                    any = true;
                }
            }
            if !any {
                continue;
            }
            let ext = exterior_matrix(nn, omega, beta, modes, j_cut);
            for i in 0..d * d {
                acc += mag2[i] * ext[i];
            }
        }
    }
    Ok(-0.5 * acc)
}

fn slice_cos(d: usize, k: usize) -> usize {
    if k == 0 {
        0
    } else {
        d + (k - 1) * 2 * d
    }
}

fn orthonormalize_kernel(vectors: &mut [f64], rows: usize, rank: usize) -> Result<(), SiError> {
    for column in 0..rank {
        for _ in 0..2 {
            for previous in 0..column {
                let mut overlap = 0.0;
                for row in 0..rows {
                    overlap += vectors[row * rank + previous] * vectors[row * rank + column];
                }
                for row in 0..rows {
                    vectors[row * rank + column] -= overlap * vectors[row * rank + previous];
                }
            }
        }
        let mut norm2 = 0.0;
        for row in 0..rows {
            let value = vectors[row * rank + column];
            norm2 += value * value;
        }
        if !(norm2.is_finite() && norm2 > 0.0) {
            return Err(SiError::value("an analytic kernel vector vanished"));
        }
        let inverse = norm2.sqrt().recip();
        for row in 0..rows {
            vectors[row * rank + column] *= inverse;
        }
    }
    Ok(())
}

/// The border `n_remove` is the phase mode, or the phase mode plus the rigid
/// motions of a free molecule or a periodic cell. A coordinate count divisible
/// by three does not by itself select that border.
pub(crate) fn hill_border_motion(
    d: usize,
    n_remove: usize,
) -> Result<crate::spectral::ExternalMotion, SiError> {
    if n_remove == 1 {
        return Ok(crate::spectral::ExternalMotion::None);
    }
    let atoms = crate::spectral::cartesian_atoms(d).ok_or_else(|| {
        SiError::value(
            "the analytic Hill border supports the phase mode or the phase mode plus the rigid motions of a Cartesian frame",
        )
    })?;
    let frames = [
        crate::spectral::ExternalMotion::Molecule { linear: false },
        crate::spectral::ExternalMotion::Molecule { linear: true },
        crate::spectral::ExternalMotion::Periodic,
    ];
    for motion in frames {
        if crate::spectral::rigid_modes(motion, atoms).with_phase() == n_remove {
            return Ok(motion);
        }
    }
    Err(SiError::value(
        "the analytic Hill border supports the phase mode or the phase mode plus the rigid motions of a Cartesian frame",
    ))
}

fn analytic_kernel_vectors(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    beta: f64,
    modes: usize,
    n_remove: usize,
) -> Result<(Vec<f64>, usize), SiError> {
    let d = masses.len();
    if k_count < 2 || coeff.len() != k_count * d {
        return Err(SiError::value("analytic kernel dimensions"));
    }
    let motion = hill_border_motion(d, n_remove)?;
    let rank = n_remove;
    let nmat = d * (2 * modes + 1);
    let mut vectors = vec![0.0; nmat * rank];
    let retained = modes.min(k_count - 1);
    let root_two = 2.0_f64.sqrt();
    for k in 1..=retained {
        let sin = slice_cos(d, k) + d;
        let frequency = 2.0 * PI * k as f64 / beta;
        for coordinate in 0..d {
            vectors[(sin + coordinate) * rank] =
                -frequency * masses[coordinate].sqrt() * coeff[k * d + coordinate] / root_two;
        }
    }
    if rank == 1 {
        orthonormalize_kernel(&mut vectors, nmat, rank)?;
        return Ok((vectors, rank));
    }

    let atoms = d / 3;
    let total_mass: f64 = (0..atoms).map(|atom| masses[3 * atom]).sum();
    if !(total_mass.is_finite() && total_mass > 0.0) {
        return Err(SiError::value("rigid-mode mass"));
    }
    let modes = crate::spectral::rigid_modes(motion, atoms);
    let axes = crate::spectral::rotation_axes(&coeff[..d], masses, modes.rotations)?;
    for axis in 0..modes.translations {
        let column = 1 + axis;
        for atom in 0..atoms {
            let coordinate = 3 * atom + axis;
            vectors[coordinate * rank + column] = masses[coordinate].sqrt();
        }
    }
    for k in 0..=retained {
        let mut center = [0.0; 3];
        for atom in 0..atoms {
            let mass = masses[3 * atom];
            for coordinate in 0..3 {
                center[coordinate] += mass * coeff[k * d + 3 * atom + coordinate];
            }
        }
        for value in &mut center {
            *value /= total_mass;
        }
        let cosine = slice_cos(d, k);
        let scale = if k == 0 { 1.0 } else { root_two.recip() };
        for atom in 0..atoms {
            let base = k * d + 3 * atom;
            let position = [
                coeff[base] - center[0],
                coeff[base + 1] - center[1],
                coeff[base + 2] - center[2],
            ];
            for (axis, e) in axes.iter().enumerate() {
                let rotated = [
                    e[1] * position[2] - e[2] * position[1],
                    e[2] * position[0] - e[0] * position[2],
                    e[0] * position[1] - e[1] * position[0],
                ];
                let column = 1 + modes.translations + axis;
                for coordinate in 0..3 {
                    let row = cosine + 3 * atom + coordinate;
                    vectors[row * rank + column] =
                        scale * masses[3 * atom + coordinate].sqrt() * rotated[coordinate];
                }
            }
        }
    }
    orthonormalize_kernel(&mut vectors, nmat, rank)?;
    Ok((vectors, rank))
}

fn real_hill_matrix(
    re: &[f64],
    im: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    modes: usize,
    band: usize,
) -> Vec<f64> {
    let n = d * (2 * modes + 1);
    let mut a = vec![0.0; n * n];
    let add = |a: &mut [f64],
               r0: usize,
               c0: usize,
               src_n: usize,
               scale: f64,
               part_im: bool,
               trans: bool| {
        let src = if part_im { im } else { re };
        let base = src_n * d * d;
        for i in 0..d {
            for j in 0..d {
                let v = if trans {
                    src[base + j * d + i]
                } else {
                    src[base + i * d + j]
                };
                a[(r0 + i) * n + (c0 + j)] += scale * v;
            }
        }
    };
    for k in 0..=modes {
        let nu2 = (2.0 * PI * k as f64 / beta).powi(2);
        let sc = slice_cos(d, k);
        for i in 0..d {
            a[(sc + i) * n + (sc + i)] += nu2;
        }
        add(&mut a, sc, sc, 0, 1.0, false, false);
        if k == 0 {
            continue;
        }
        let ss = sc + d;
        for i in 0..d {
            a[(ss + i) * n + (ss + i)] += nu2;
        }
        add(&mut a, ss, ss, 0, 1.0, false, false);
        let n2 = (2 * k) as i32;
        if (n2.unsigned_abs() as usize) <= band {
            let ix = mod_index(n2, nq);
            add(&mut a, sc, sc, ix, 1.0, false, false);
            add(&mut a, ss, ss, ix, -1.0, false, false);
            add(&mut a, sc, ss, ix, -1.0, true, false);
            add(&mut a, ss, sc, ix, -1.0, true, false);
        }
        if k <= band {
            let ix = mod_index(k as i32, nq);
            let s2 = 2.0_f64.sqrt();
            add(&mut a, 0, sc, ix, s2, false, false);
            add(&mut a, sc, 0, ix, s2, false, false);
            add(&mut a, 0, ss, ix, -s2, true, false);
            add(&mut a, ss, 0, ix, -s2, true, false);
        }
    }
    let lag_max = band.min(modes.saturating_sub(1));
    for lag in 1..=lag_max {
        let r_neg = mod_index(-(lag as i32), nq);
        let i_pos = mod_index(lag as i32, nq);
        for j in 1..=(modes - lag) {
            let k = j + lag;
            let sum_idx = (j + k) as i32;
            let use_sum = (sum_idx.unsigned_abs() as usize) <= band;
            let sum_n = if use_sum { mod_index(sum_idx, nq) } else { 0 };
            let jc = slice_cos(d, j);
            let js = jc + d;
            let kc = slice_cos(d, k);
            let ks = kc + d;
            for r in 0..d {
                for c in 0..d {
                    let rn = re[r_neg * d * d + r * d + c];
                    let rs = if use_sum {
                        re[sum_n * d * d + r * d + c]
                    } else {
                        0.0
                    };
                    let rn_t = re[r_neg * d * d + c * d + r];
                    let rs_t = if use_sum {
                        re[sum_n * d * d + c * d + r]
                    } else {
                        0.0
                    };
                    a[(jc + r) * n + (kc + c)] += rn + rs;
                    a[(kc + r) * n + (jc + c)] += rn_t + rs_t;
                    let sv = rn - rs;
                    a[(js + r) * n + (ks + c)] += sv;
                    let rn_st = re[r_neg * d * d + c * d + r];
                    let rs_st = if use_sum {
                        re[sum_n * d * d + c * d + r]
                    } else {
                        0.0
                    };
                    a[(ks + r) * n + (js + c)] += rn_st - rs_st;
                    let ineg = im[r_neg * d * d + r * d + c];
                    let is = if use_sum {
                        im[sum_n * d * d + r * d + c]
                    } else {
                        0.0
                    };
                    let mj = ineg - is;
                    a[(jc + r) * n + (ks + c)] += mj;
                    let ineg_t = im[r_neg * d * d + c * d + r];
                    let is_t = if use_sum {
                        im[sum_n * d * d + c * d + r]
                    } else {
                        0.0
                    };
                    a[(ks + r) * n + (jc + c)] += ineg_t - is_t;
                    let ipos = im[i_pos * d * d + r * d + c];
                    let mk = ipos - is;
                    a[(kc + r) * n + (js + c)] += mk;
                    let ipos_t = im[i_pos * d * d + c * d + r];
                    a[(js + r) * n + (kc + c)] += ipos_t - is_t;
                }
            }
        }
    }
    for i in 0..n {
        for j in i + 1..n {
            let s = 0.5 * (a[i * n + j] + a[j * n + i]);
            a[i * n + j] = s;
            a[j * n + i] = s;
        }
    }
    a
}

/// Build the real Fourier Hill matrix up to positive frequency `modes` in the
/// eigenbasis of the mean Hessian `W_0`, returning `(matrix, mean_eigenvalues)`.
pub(crate) fn real_hill_matrix_in_mean_basis(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    modes: usize,
) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    if nq < 4 || d == 0 || !beta.is_finite() || beta <= 0.0 || w_samples.len() != nq * d * d {
        return Err(SiError::value(
            "invalid Hill sample dimensions or inverse temperature",
        ));
    }
    if w_samples.iter().any(|x| !x.is_finite()) {
        return Err(SiError::value("Hill samples must be finite"));
    }
    let hat = fft_axis0(w_samples, nq, d)?;
    let mut w0 = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            w0[i * d + j] = 0.5 * (hat[i * d + j].re + hat[j * d + i].re);
        }
    }
    let (mean_evals, rot) = linalg::eigh(&w0, d)?;
    let mut re = vec![0.0; nq * d * d];
    let mut im = vec![0.0; nq * d * d];
    for n in 0..nq {
        let rotated = rotate(blk_c(&hat, n, d), &rot, d);
        let base = n * d * d;
        for idx in 0..d * d {
            re[base + idx] = rotated[idx].re;
            im[base + idx] = rotated[idx].im;
        }
    }
    let band = nq / 2;
    let matrix = real_hill_matrix(&re, &im, nq, d, beta, modes, band);
    Ok((matrix, mean_evals))
}

fn vertex_shell(hat: &[Complex<f64>], nq: usize, d: usize) -> (Vec<f64>, usize, f64) {
    let n_avail = nq / 2 - 1;
    let mut norms = vec![0.0; n_avail];
    for n in 1..=n_avail {
        norms[n - 1] = frobenius_sq_c(blk_c(hat, n, d)).sqrt();
    }
    let total: f64 = norms.iter().sum();
    let mut nmax = 2usize;
    let mut relative = 1.0;
    if total > 0.0 {
        loop {
            let tail: f64 = if nmax < norms.len() {
                norms[nmax..].iter().sum()
            } else {
                0.0
            };
            relative = 3.0 * tail / total;
            if relative <= 1.0 || nmax * 2 >= n_avail {
                break;
            }
            nmax *= 2;
        }
    }
    (norms, nmax, relative)
}

fn third_order(
    hat: &[Complex<f64>],
    nq: usize,
    omega: &[f64],
    rot: &[f64],
    beta: f64,
    modes: usize,
    nmax: usize,
) -> f64 {
    let d = omega.len();
    let nmax_i = nmax as i32;
    let jmax = (modes + modes).max(2 * nmax + 2) as i32;
    let span = (2 * nmax) as i32;
    let mut ut: Vec<Vec<Complex<f64>>> =
        vec![vec![Complex::new(0.0, 0.0); d * d]; (4 * nmax + 1) as usize];
    for n in -span..=span {
        if n == 0 {
            continue;
        }
        let block = rotate(blk_c(hat, mod_index(n, nq), d), rot, d);
        ut[(n + span) as usize] = block;
    }
    let ut_at = |n: i32| &ut[(n + span) as usize];
    let njs = (2 * jmax + 1) as usize;
    let nu = (2.0 * PI / beta).powi(2);
    let mut green = vec![0.0; njs * d];
    for ij in 0..njs {
        let j = ij as i32 - jmax;
        let j2 = (j as f64) * (j as f64);
        for a in 0..d {
            let den = nu * j2 + omega[a];
            if den.abs() > EPS * (nu * j2 + omega[a].abs()) {
                green[ij * d + a] = 1.0 / den;
            }
        }
    }
    let g_row = |j: i32| -> Option<&[f64]> {
        let idx = j + jmax;
        if idx < 0 || idx > 2 * jmax {
            None
        } else {
            Some(&green[idx as usize * d..][..d])
        }
    };
    let mut ns = Vec::new();
    for n in -nmax_i..=nmax_i {
        if n != 0 {
            ns.push(n);
        }
    }
    let modes_i = modes as i32;
    let mut acc = 0.0;
    // Per (n, m, j) the diagram is Σ_ab g_j[a] g_{j-n}[b] U_n[a,b] V[b,a] with
    // V[b,a] = Σ_c U_m[b,c] g_{j-n-m}[c] U_p[c,a]: one product of d × d
    // blocks and one contraction, in place of a triple sum of three-factor terms.
    let mut scaled = vec![Complex::new(0.0, 0.0); d * d];
    let mut inner = vec![Complex::new(0.0, 0.0); d * d];
    for &n in &ns {
        let un = ut_at(n);
        for &m in &ns {
            let p = -(n + m);
            if p == 0 || p < -span || p > span {
                continue;
            }
            let um = ut_at(m);
            let up = ut_at(p);
            for ij in 0..njs {
                let j = ij as i32 - jmax;
                let jn = j - n;
                let jp = jn - m;
                if j.abs().max(jn.abs()).max(jp.abs()) <= modes_i {
                    continue;
                }
                let (Some(g0), Some(gn), Some(gp)) = (g_row(j), g_row(jn), g_row(jp)) else {
                    continue;
                };
                for c in 0..d {
                    let weight = gp[c];
                    let source = &up[c * d..][..d];
                    for (out, value) in scaled[c * d..][..d].iter_mut().zip(source) {
                        *out = value * weight;
                    }
                }
                for b in 0..d {
                    let row = &mut inner[b * d..][..d];
                    row.fill(Complex::new(0.0, 0.0));
                    for c in 0..d {
                        let left = um[b * d + c];
                        let right = &scaled[c * d..][..d];
                        for (out, value) in row.iter_mut().zip(right) {
                            *out += left * value;
                        }
                    }
                }
                let mut term = 0.0;
                for a in 0..d {
                    let mut partial = 0.0;
                    for b in 0..d {
                        partial += gn[b] * (un[a * d + b] * inner[b * d + a]).re;
                    }
                    term += g0[a] * partial;
                }
                acc += term;
            }
        }
    }
    acc / 3.0
}

fn diagram_matsubara_bound(
    hat: &[Complex<f64>],
    nq: usize,
    omega: &[f64],
    rot: &[f64],
    beta: f64,
    modes: usize,
    nmax: usize,
) -> f64 {
    let d = omega.len();
    let nmax_i = nmax as i32;
    let off = 2 * nmax_i;
    let mut u = vec![Complex::new(0.0, 0.0); (4 * nmax + 1) * d * d];
    for n in 1..=(2 * nmax_i) {
        let block = rotate(blk_c(hat, mod_index(n, nq), d), rot, d);
        for a in 0..d {
            for b in 0..d {
                let z = block[a * d + b];
                u[(((off + n) as usize) * d + a) * d + b] = z;
                u[(((off - n) as usize) * d + a) * d + b] = z.conj();
            }
        }
    }
    let u_at =
        |n: i32, a: usize, b: usize| -> Complex<f64> { u[(((off + n) as usize) * d + a) * d + b] };
    let mut ns = Vec::new();
    for n in -nmax_i..=nmax_i {
        if n != 0 {
            ns.push(n);
        }
    }
    let nu = (2.0 * PI / beta).powi(2);
    let mut acc = 0.0;
    let j_lo = 2 * modes as i32 + 1;
    let j_hi = 4 * modes as i32;
    for jabs in j_lo..=j_hi {
        for sign in [1i32, -1] {
            let j = sign * jabs;
            let j2 = (j as f64) * (j as f64);
            for &n in &ns {
                let jn = j - n;
                let jn2 = (jn as f64) * (jn as f64);
                for &m in &ns {
                    let p = -(n + m);
                    if p == 0 || p > 2 * nmax_i || p < -2 * nmax_i {
                        continue;
                    }
                    let jp = jn - m;
                    let jp2 = (jp as f64) * (jp as f64);
                    let mut s_a = 0.0;
                    let mut s_b = 0.0;
                    for b in 0..d {
                        let denb = nu * jn2 + omega[b];
                        let gb = if denb.abs() <= EPS * (nu * jn2 + omega[b].abs()) {
                            0.0
                        } else {
                            1.0 / denb
                        };
                        let gb2 = gb * gb;
                        for a in 0..d {
                            let den0 = nu * j2 + omega[a];
                            let g0 = if den0.abs() <= EPS * (nu * j2 + omega[a].abs()) {
                                0.0
                            } else {
                                1.0 / den0
                            };
                            let un = u_at(n, a, b);
                            s_a += (g0 * g0) * un.norm_sqr() * gb2;
                            let um = u_at(m, b, a);
                            s_b += um.norm_sqr();
                        }
                    }
                    let mut s_c = 0.0;
                    for c in 0..d {
                        let denc = nu * jp2 + omega[c];
                        let gc = if denc.abs() <= EPS * (nu * jp2 + omega[c].abs()) {
                            0.0
                        } else {
                            1.0 / denc
                        };
                        let gc2 = gc * gc;
                        for a in 0..d {
                            let up = u_at(p, a, c);
                            s_c += gc2 * up.norm_sqr();
                        }
                    }
                    acc += s_a.sqrt() * s_b.sqrt() * s_c.sqrt();
                }
            }
        }
    }
    acc
}

struct Cutoff {
    modes: usize,
    bound: f64,
    third_order: f64,
    vertex_nmax: usize,
    #[allow(dead_code)]
    vertex_relative: f64,
    test_met: bool,
    vertex_remainder: f64,
    matsubara_remainder: f64,
}

fn select_modes(
    hat: &[Complex<f64>],
    nq: usize,
    omega: &[f64],
    rot: &[f64],
    beta: f64,
    tol: f64,
) -> Result<Cutoff, SiError> {
    let d = omega.len();
    let n_avail = nq / 2 - 1;
    // Mode k couples to itself through the Fourier weight at 2k. That bin is
    // past the Nyquist index nq/2 once 4k >= nq, and the periodic DFT then
    // returns the conjugate of harmonic nq-2k instead of harmonic 2k.
    let mode_limit = nq / 4;
    if n_avail <= 2 || mode_limit <= 2 {
        return Err(SiError::coarse(
            "quadrature grid is too coarse for a Hill cutoff",
        ));
    }
    let mut power = vec![0.0; n_avail];
    for n in 1..=n_avail {
        power[n - 1] = frobenius_sq_c(blk_c(hat, n, d));
    }
    let scale = (beta / (2.0 * PI)).powi(4);
    let (norms, v_nmax, relative) = vertex_shell(hat, nq, d);
    let mut tried: Vec<Cutoff> = Vec::new();
    let mut seen = vec![false; n_avail + 1];
    let mut passed: Option<usize> = None;

    let eval_basic = |m: usize| -> Cutoff {
        let omitted = if m < power.len() {
            power[m..].iter().sum()
        } else {
            0.0
        };
        let bound = 0.5 * omitted * scale * (2.0 / (3.0 * (m as f64).powi(3)));
        let third = third_order(hat, nq, omega, rot, beta, m, v_nmax);
        let third_band = third.abs() * (1.0 + relative);
        Cutoff {
            modes: m,
            bound,
            third_order: third,
            vertex_nmax: v_nmax,
            vertex_relative: relative,
            test_met: bound < tol && third_band < tol,
            vertex_remainder: 0.0,
            matsubara_remainder: 0.0,
        }
    };

    let consider =
        |m: usize, tried: &mut Vec<Cutoff>, seen: &mut [bool], passed: &mut Option<usize>| {
            if m < 2 || m >= mode_limit || seen[m] {
                return false;
            }
            let mut row = eval_basic(m);
            seen[m] = true;
            if row.test_met {
                let n_lo = row.vertex_nmax;
                let n_hi = (n_avail - 1).min(n_lo * 2);
                let long = third_order(hat, nq, omega, rot, beta, m, n_hi);
                let delta = (long - row.third_order).abs();
                let nxt = n_hi * 2;
                let shell_rem = if delta == 0.0 || nxt > norms.len() {
                    0.0
                } else if norms[n_hi - 1] > 0.0 && norms[nxt - 1] < norms[n_hi - 1] {
                    let r = norms[nxt - 1] / norms[n_hi - 1];
                    delta * r / (1.0 - r)
                } else {
                    delta
                };
                let tail_rem = diagram_matsubara_bound(hat, nq, omega, rot, beta, m, n_hi);
                row.third_order = long;
                row.vertex_remainder = shell_rem;
                row.matsubara_remainder = tail_rem;
                row.test_met = row.bound < tol && long.abs() + shell_rem + tail_rem < tol;
                tried.push(row);
                if tried.last().unwrap().test_met {
                    *passed = Some(tried.len() - 1);
                }
            } else {
                tried.push(row);
            }
            true
        };

    consider(2, &mut tried, &mut seen, &mut passed);
    while passed.is_none() {
        let mut pred: Option<usize> = None;
        if tried.len() >= 2 {
            let aim = if relative > -1.0 {
                tol / (1.0 + relative)
            } else {
                tol
            };
            pred = geometric_mode(
                tried[tried.len() - 2].modes,
                tried[tried.len() - 2].third_order,
                tried[tried.len() - 1].modes,
                tried[tried.len() - 1].third_order,
                aim,
                mode_limit,
            );
        }
        if let Some(p) = pred {
            if !seen[p] {
                consider(p, &mut tried, &mut seen, &mut passed);
                continue;
            }
        }
        let last_m = tried.last().map(|r| r.modes).unwrap_or(2);
        let mut step = 2usize;
        while step * 2 <= last_m {
            step *= 2;
        }
        let mut nxt = step * 2;
        while nxt < mode_limit && seen[nxt] {
            nxt *= 2;
        }
        if nxt >= mode_limit {
            break;
        }
        if !consider(nxt, &mut tried, &mut seen, &mut passed) {
            break;
        }
    }
    match passed {
        Some(i) => Ok(tried.swap_remove(i)),
        None => Err(SiError::coarse(
            "no Hill cutoff below the sample Nyquist index meets the tolerance",
        )),
    }
}

fn geometric_mode(
    m0: usize,
    third0: f64,
    m1: usize,
    third1: f64,
    tol: f64,
    nmax: usize,
) -> Option<usize> {
    let a0 = third0.abs();
    let a1 = third1.abs();
    if m1 <= m0 || !(a0 > a1 && a1 > tol) {
        return None;
    }
    let ratio = a1 / a0;
    if !(ratio > 0.0 && ratio < 1.0) {
        return None;
    }
    let steps = (tol / a1).ln() / ratio.ln();
    if steps <= 0.0 {
        return None;
    }
    let guess = (m1 as f64 + (m1 - m0) as f64 * steps).ceil() as usize;
    if guess <= m1 || guess >= nmax {
        return None;
    }
    Some(guess)
}

pub fn hill_log_ratio(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    n_remove: usize,
    modes: Option<usize>,
    coupling_tail: bool,
) -> Result<HillRatio, SiError> {
    hill_log_ratio_with_index::<1>(w_samples, nq, d, beta, n_remove, modes, coupling_tail)
}

pub(crate) fn hill_log_ratio_with_index<const EXPECTED_INDEX: usize>(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    n_remove: usize,
    modes: Option<usize>,
    coupling_tail: bool,
) -> Result<HillRatio, SiError> {
    hill_log_ratio_tol_impl::<EXPECTED_INDEX>(
        w_samples,
        nq,
        d,
        beta,
        n_remove,
        modes,
        coupling_tail,
        logdet_tolerance(),
        None,
    )
}

/// Hill determinant with the time-translation mode removed by its analytic
/// mass-weighted Fourier coefficients.
pub fn hill_log_ratio_bordered(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    n_remove: usize,
    modes: Option<usize>,
    coupling_tail: bool,
) -> Result<HillRatio, SiError> {
    hill_log_ratio_tol_impl::<1>(
        w_samples,
        nq,
        d,
        beta,
        n_remove,
        modes,
        coupling_tail,
        logdet_tolerance(),
        Some((coeff, k_count, masses)),
    )
}

/// `hill_log_ratio` with the log-determinant tolerance `eta` that selects
/// the Matsubara modes and the tail cut. On a surface whose Hessians carry
/// noise, `eta` at that noise keeps the grid from doubling without end.
pub fn hill_log_ratio_tol(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    n_remove: usize,
    modes: Option<usize>,
    coupling_tail: bool,
    eta: f64,
) -> Result<HillRatio, SiError> {
    hill_log_ratio_tol_impl::<1>(
        w_samples,
        nq,
        d,
        beta,
        n_remove,
        modes,
        coupling_tail,
        eta,
        None,
    )
}

fn hill_log_ratio_tol_impl<const EXPECTED_INDEX: usize>(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    n_remove: usize,
    modes: Option<usize>,
    coupling_tail: bool,
    eta: f64,
    phase: Option<(&[f64], usize, &[f64])>,
) -> Result<HillRatio, SiError> {
    let hat = fft_axis0(w_samples, nq, d)?;
    let mut re = vec![0.0; nq * d * d];
    let mut im = vec![0.0; nq * d * d];
    for i in 0..hat.len() {
        re[i] = hat[i].re;
        im[i] = hat[i].im;
    }
    let mean = sym_real(blk(&re, 0, d), d);
    let (omega, rot) = linalg::eigh(&mean, d)?;
    let selection = if modes.is_none() {
        Some(select_modes(&hat, nq, &omega, &rot, beta, eta)?)
    } else {
        None
    };
    let modes = modes.unwrap_or_else(|| selection.as_ref().unwrap().modes);
    if modes < 2 || 4 * modes >= nq {
        return Err(SiError::coarse(
            "quadrature grid is too coarse for a Hill section",
        ));
    }
    let band = 2 * modes;
    let real = real_hill_matrix(&re, &im, nq, d, beta, modes, band);
    let nmat = d * (2 * modes + 1);
    let (mut logdet_inst, n_neg, dropped) = if let Some((coeff, k_count, masses)) = phase {
        if d != masses.len() {
            return Err(SiError::value("analytic phase mode dimensions"));
        }
        let (vectors, rank) =
            analytic_kernel_vectors(coeff, k_count, masses, beta, modes, n_remove)?;
        let (logabs, negative) = linalg::bordered_primed_logabs(&real, nmat, &vectors, rank)?;
        (logabs, negative, Vec::new())
    } else {
        linalg::primed_logabs(&real, nmat, n_remove)?
    };
    let mut free = 0.0;
    for k in 1..=modes {
        let nu2 = (2.0 * PI * k as f64 / beta).powi(2);
        free += 2.0 * nu2.ln();
    }
    free *= d as f64;
    let mut tail = 0.0;
    for &om in &omega {
        tail += sinh_tail(om, beta, modes);
    }
    let mut coupling = 0.0;
    let mut third = 0.0;
    if coupling_tail {
        let mut power_sum = 0.0;
        let nmax_pow = nq / 2 - 1;
        for n in 1..=nmax_pow {
            power_sum += frobenius_sq_c(blk_c(&hat, n, d));
        }
        let j_cut = matsubara_j_cut(beta, power_sum, eta);
        coupling = coupling_logdet_tail(&hat, nq, &omega, &rot, beta, modes, None, Some(j_cut))?;
        if let Some(sel) = &selection {
            third = sel.third_order;
        } else {
            let (_, v_nmax, _) = vertex_shell(&hat, nq, d);
            third = third_order(&hat, nq, &omega, &rot, beta, modes, v_nmax);
        }
        coupling += third;
    }
    logdet_inst += coupling;
    let log_ratio = logdet_inst - free + tail;
    let raw = -0.5 * log_ratio - (d as f64 - n_remove as f64) * beta.ln();
    if n_neg != EXPECTED_INDEX {
        return Err(SiError::index(EXPECTED_INDEX, n_neg));
    }
    Ok(HillRatio {
        log_ratio,
        raw,
        modes,
        n_negative_kept: n_neg,
        dropped_abs: dropped,
        mean_eigenvalues: omega,
        logdet_inst,
        tail,
        coupling,
        third_order: third,
    })
}

#[derive(Debug, Clone)]
pub struct HillAudit {
    pub modes: usize,
    pub matrix_dim: usize,
    pub matrix_bytes: u64,
    pub bordered_peak_bytes: u64,
    pub max_abs_w: f64,
    pub diag_max: f64,
    pub third_order: f64,
    pub smallest_abs_eigenvalues: Option<Vec<f64>>,
    pub negative_eigenvalues: Option<usize>,
    pub most_negative_eigenvalue: Option<f64>,
}

/// Measure the spatial rank of `W(tau) - mean(W)` and derive a
/// low-frequency skeleton from the spectral-cluster bound.
///
/// This diagnostic is opt-in and does not alter [`hill_log_ratio`]. The
/// singular-value envelope lets callers evaluate numerical rank at their
/// own absolute or relative tolerance without another PES evaluation.
pub fn hill_low_rank_audit(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    explicit_modes: Option<usize>,
) -> Result<HillLowRankAudit, SiError> {
    if nq == 0 || d == 0 || w_samples.len() != nq * d * d {
        return Err(SiError::value("Hill low-rank audit sample dimensions"));
    }
    if !(beta > 0.0 && beta.is_finite()) {
        return Err(SiError::value("Hill low-rank audit beta"));
    }
    if w_samples.iter().any(|value| !value.is_finite()) {
        return Err(SiError::runtime(
            "Hill low-rank audit sample was not finite",
        ));
    }
    let hat = fft_axis0(w_samples, nq, d)?;
    let mean_real: Vec<f64> = hat[..d * d].iter().map(|value| value.re).collect();
    let mean = sym_real(&mean_real, d);
    let (mean_eigenvalues, rot) = linalg::eigh(&mean, d)?;
    let modes = match explicit_modes {
        Some(modes) => modes,
        None => select_modes(&hat, nq, &mean_eigenvalues, &rot, beta, logdet_tolerance())?.modes,
    };
    if modes < 2 || 4 * modes >= nq {
        return Err(SiError::coarse(
            "quadrature grid is too coarse for a Hill section",
        ));
    }

    let mut max_singular_values = vec![0.0_f64; d];
    for node in 0..nq {
        let mut deviation = vec![0.0; d * d];
        for row in 0..d {
            for column in 0..d {
                let forward = w_samples[(node * d + row) * d + column];
                let reverse = w_samples[(node * d + column) * d + row];
                deviation[row * d + column] = 0.5 * (forward + reverse) - mean[row * d + column];
            }
        }
        let singular = linalg::svd_values(&deviation, d, d)?;
        for (largest, value) in max_singular_values.iter_mut().zip(singular) {
            *largest = largest.max(value);
        }
    }
    max_singular_values.sort_by(|left, right| right.total_cmp(left));
    let max_deviation = max_singular_values.first().copied().unwrap_or(0.0);
    let sigma_min = mean_eigenvalues
        .iter()
        .fold(f64::INFINITY, |smallest, value| smallest.min(value.abs()));
    let min_eigenvalue = mean_eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let negative_reflection = if min_eigenvalue < 0.0 {
        -2.0 * min_eigenvalue
    } else {
        0.0
    };
    let numerator = max_deviation + negative_reflection;
    if !numerator.is_finite() {
        return Err(SiError::runtime(
            "Hill low-rank spectral bound was not finite",
        ));
    }
    let frequency = 2.0 * PI / beta;
    let mut skeleton_modes = 1usize;
    while skeleton_modes <= modes
        && numerator / ((skeleton_modes as f64 * frequency).powi(2) + sigma_min) > 0.5
    {
        skeleton_modes += 1;
    }
    let window_width = 2 * modes + 1;
    let skeleton_fills_window = skeleton_modes > modes;
    let skeleton_width = if skeleton_fills_window {
        window_width
    } else {
        2 * skeleton_modes - 1
    };
    Ok(HillLowRankAudit {
        modes,
        window_width,
        skeleton_modes,
        skeleton_width,
        skeleton_fills_window,
        max_deviation,
        max_singular_values,
        mean_eigenvalues,
    })
}

/// Inspect the Hill cutoff, matrix footprint, and (optionally) the dense
/// spectrum without forcing a full `bordered_primed_logabs` allocation when
/// `compute_spectrum` is false.
pub fn hill_matrix_audit(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    n_remove: usize,
    explicit_modes: Option<usize>,
    compute_spectrum: bool,
) -> Result<HillAudit, SiError> {
    if nq == 0 || d == 0 || w_samples.len() != nq * d * d {
        return Err(SiError::value("Hill audit sample dimensions"));
    }
    let mut max_abs_w = 0.0_f64;
    for &entry in w_samples {
        max_abs_w = max_abs_w.max(entry.abs());
    }
    let hat = fft_axis0(w_samples, nq, d)?;
    let mut re = vec![0.0; nq * d * d];
    let mut im = vec![0.0; nq * d * d];
    for i in 0..hat.len() {
        re[i] = hat[i].re;
        im[i] = hat[i].im;
    }
    let mean = sym_real(blk(&re, 0, d), d);
    let (omega, rot) = linalg::eigh(&mean, d)?;
    let (modes, third) = match explicit_modes {
        Some(m) => {
            let (_, v_nmax, _) = vertex_shell(&hat, nq, d);
            let t = third_order(&hat, nq, &omega, &rot, beta, m, v_nmax);
            (m, t)
        }
        None => {
            let sel = select_modes(&hat, nq, &omega, &rot, beta, logdet_tolerance())?;
            (sel.modes, sel.third_order)
        }
    };
    if modes < 2 || 4 * modes >= nq {
        return Err(SiError::coarse(
            "quadrature grid is too coarse for a Hill section",
        ));
    }
    let matrix_dim = d
        .checked_mul(2 * modes + 1)
        .ok_or_else(|| SiError::runtime("Hill matrix dimension overflowed"))?;
    let elem = std::mem::size_of::<f64>() as u64;
    let mat_entries = (matrix_dim as u64)
        .checked_mul(matrix_dim as u64)
        .ok_or_else(|| SiError::runtime("Hill matrix byte count overflowed"))?;
    let matrix_bytes = mat_entries
        .checked_mul(elem)
        .ok_or_else(|| SiError::runtime("Hill matrix byte count overflowed"))?;
    let bordered_dim = (matrix_dim as u64)
        .checked_add(n_remove as u64)
        .ok_or_else(|| SiError::runtime("bordered matrix dimension overflowed"))?;
    let bordered_bytes = bordered_dim
        .checked_mul(bordered_dim)
        .and_then(|entries| entries.checked_mul(elem))
        .ok_or_else(|| SiError::runtime("bordered matrix byte count overflowed"))?;
    // `real_hill_matrix` + `bordered` + LAPACK column-major `acol` inside `ldl_logabs_inertia`.
    let bordered_peak_bytes = matrix_bytes
        .checked_add(bordered_bytes)
        .and_then(|total| total.checked_add(bordered_bytes))
        .ok_or_else(|| SiError::runtime("peak Hill byte count overflowed"))?;
    let diag_max = (2.0 * PI * modes as f64 / beta).powi(2);

    let (smallest_abs_eigenvalues, negative_eigenvalues, most_negative_eigenvalue) =
        if compute_spectrum {
            let real = real_hill_matrix(&re, &im, nq, d, beta, modes, 2 * modes);
            let evals = linalg::eigvalsh(&real, matrix_dim)?;
            let neg_count = evals.iter().filter(|&&v| v < 0.0).count();
            let mut min_neg: Option<f64> = None;
            for &v in &evals {
                if v < 0.0 {
                    min_neg = Some(match min_neg {
                        Some(cur) => cur.min(v),
                        None => v,
                    });
                }
            }
            let mut sorted = evals;
            sorted.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
            sorted.truncate(5);
            (Some(sorted), Some(neg_count), min_neg)
        } else {
            (None, None, None)
        };

    Ok(HillAudit {
        modes,
        matrix_dim,
        matrix_bytes,
        bordered_peak_bytes,
        max_abs_w,
        diag_max,
        third_order: third,
        smallest_abs_eigenvalues,
        negative_eigenvalues,
        most_negative_eigenvalue,
    })
}

fn sym_real(a: &[f64], n: usize) -> Vec<f64> {
    let mut s = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            s[i * n + j] = 0.5 * (a[i * n + j] + a[j * n + i]);
        }
    }
    s
}

/// Overflow-free `2 * [ln(sinh(a)/a) - sum_{k=1}^M ln|(nu_k^2 + omega2)/nu_k^2|]`.
///
/// Unlike `sinh_tail`, this uses `log_two_sinh` so arbitrarily large
/// `a = beta * sqrt(omega2) / 2` (deep-T / stiff modes) never overflows `f64`.
pub(crate) fn sinh_tail_stable(omega2: f64, beta: f64, modes: usize) -> Result<f64, SiError> {
    if !(omega2.is_finite() && beta.is_finite() && beta > 0.0) {
        return Err(prefactor_invalid("non-finite argument in sinh_tail_stable"));
    }
    if modes == 0 {
        return Err(prefactor_invalid(
            "modes must be positive in sinh_tail_stable",
        ));
    }
    if omega2 == 0.0 {
        return Ok(0.0);
    }
    let a2 = (beta / (2.0 * PI)).powi(2) * omega2;
    let mp1 = (modes + 1) as f64;
    // When `|omega2| < 0.25 * nu_{M+1}^2`, evaluate `2 * sum_{k=M+1}^inf ln(1 + a2 / k^2)`
    // directly with Euler--Maclaurin closure: completely free of `sinh` overflow and
    // of `sin(a)/a` poles for negative curvature at deep T.
    if a2.abs() < 0.25 * mp1 * mp1 {
        let asymptotic_extension = f64::EPSILON.powf(-1.0 / 6.0).ceil() as usize;
        let k_cut = modes
            .checked_mul(8)
            .and_then(|scaled| scaled.checked_add(asymptotic_extension))
            .ok_or_else(|| prefactor_numerical("Matsubara cutoff overflowed"))?;
        let mut sum = 0.0;
        for k in (modes + 1)..=k_cut {
            let kf = k as f64;
            sum += (a2 / (kf * kf)).ln_1p();
        }
        let u = k_cut as f64 + 0.5;
        let inv_u = 1.0 / u;
        let inv_u2 = inv_u * inv_u;
        let inv_u3 = inv_u2 * inv_u;
        let inv_u5 = inv_u3 * inv_u2;
        let s2 = inv_u - inv_u3 / 12.0 + 7.0 * inv_u5 / 240.0;
        let s4 = inv_u3 / 3.0 - inv_u5 / 6.0;
        let s6 = inv_u5 / 5.0;
        let asym = a2 * s2 - 0.5 * a2 * a2 * s4 + (a2 * a2 * a2 / 3.0) * s6;
        let tail = 2.0 * (sum + asym);
        if !tail.is_finite() {
            return Err(prefactor_numerical("sinh_tail_stable was not finite"));
        }
        return Ok(tail);
    }
    let mut partial = 0.0;
    for k in 1..=modes {
        let nu = 2.0 * PI * k as f64 / beta;
        let nu2 = nu * nu;
        let ratio = omega2 / nu2;
        if omega2 > 0.0 {
            partial += ratio.ln_1p();
        } else {
            let shifted = (nu2 + omega2).abs();
            if !shifted.is_finite() || shifted <= 0.0 {
                return Err(prefactor_numerical(
                    "negative curvature hit a Matsubara resonance in sinh_tail_stable",
                ));
            }
            partial += shifted.ln() - nu2.ln();
        }
    }
    let full = if omega2 > 0.0 {
        let arg = 0.5 * beta * omega2.sqrt();
        if arg < 1.0e-4 {
            let a2 = arg * arg;
            a2 * (1.0 / 6.0 + a2 * (-1.0 / 180.0 + a2 / 2835.0))
        } else {
            crate::spectral::log_two_sinh(arg)? - (2.0 * arg).ln()
        }
    } else {
        let arg = 0.5 * beta * (-omega2).sqrt();
        let ratio = if arg < 1.0e-4 {
            let a2 = arg * arg;
            1.0 - a2 / 6.0 + a2 * a2 / 120.0
        } else {
            arg.sin() / arg
        };
        let mag = ratio.abs();
        if !mag.is_finite() || mag <= 0.0 {
            return Err(prefactor_numerical(
                "negative curvature hit a sin(a)/a zero in sinh_tail_stable",
            ));
        }
        mag.ln()
    };
    let tail = 2.0 * (full - partial);
    if !tail.is_finite() {
        return Err(prefactor_numerical("sinh_tail_stable was not finite"));
    }
    Ok(tail)
}

/// Closed-form exterior Green's trace `2 * sum_{k=M+1}^inf 1 / (nu_k^2 + omega2)`
/// for non-negative `omega2 >= 0` (exact free-particle limit at `omega2 = 0`).
pub(crate) fn positive_exterior_green_sum(
    omega2: f64,
    beta: f64,
    modes: usize,
) -> Result<f64, SiError> {
    if !(omega2.is_finite() && omega2 >= 0.0 && beta.is_finite() && beta > 0.0) {
        return Err(prefactor_invalid(
            "positive_exterior_green_sum requires non-negative finite curvature and positive beta",
        ));
    }
    let omega = omega2.sqrt();
    let a = beta * omega / (2.0 * PI);
    let fac = (beta / (2.0 * PI)).powi(2);
    if omega2 == 0.0 || a < 0.25 * modes as f64 {
        let asymptotic_extension = f64::EPSILON.powf(-1.0 / 6.0).ceil() as usize;
        let k_cut = modes
            .checked_mul(8)
            .and_then(|scaled| scaled.checked_add(asymptotic_extension))
            .ok_or_else(|| prefactor_numerical("Matsubara cutoff overflowed"))?;
        let a2 = a * a;
        let mut sum = 0.0;
        for k in (modes + 1)..=k_cut {
            let kf = k as f64;
            sum += 1.0 / (kf * kf + a2);
        }
        let u = k_cut as f64 + 0.5;
        let u2 = u * u;
        let asym = 1.0 / u - a2 / (3.0 * u * u2) + (a2 * a2) / (5.0 * u * u2 * u2);
        let value = 2.0 * fac * (sum + asym);
        if !value.is_finite() {
            return Err(prefactor_numerical("exterior Green sum was not finite"));
        }
        return Ok(value);
    }
    let arg = 0.5 * beta * omega;
    let coth = if arg > 20.0 {
        1.0 + 2.0 * (-2.0 * arg).exp()
    } else {
        arg.cosh() / arg.sinh()
    };
    let full = 0.5 * beta * coth / omega - 1.0 / omega2;
    let mut partial = 0.0;
    for k in 1..=modes {
        let nu = 2.0 * PI * k as f64 / beta;
        partial += 2.0 / (nu * nu + omega2);
    }
    let value = full - partial;
    if !value.is_finite() {
        return Err(prefactor_numerical("exterior Green sum was not finite"));
    }
    Ok(value)
}

/// Output of the harmonic-limit or local-harmonic asymptotic tail Hill ratio.
#[derive(Debug, Clone)]
pub struct HarmonicTailHillRatio {
    pub log_ratio: f64,
    pub raw: f64,
    pub core_raw: f64,
    pub modes: usize,
    pub n_negative_kept: usize,
    pub reference_eigenvalues: Vec<f64>,
    pub logdet_inst: f64,
    pub free: f64,
    /// Exact harmonic-limit diagonal Matsubara tail (`sinh_tail` on `W_ref`), in log_ratio units.
    pub harmonic_tail: f64,
    /// First-order exterior trace correction for `mean(W) - W_ref`, in log_ratio units.
    pub first_order_tail: f64,
    /// Second-order exterior coupling tail in `W - W_ref`, in log_ratio units.
    pub coupling_tail: f64,
    /// Total shift in `raw` (`ln kappa`) contributed by the tail: `-0.5 * (harmonic + first + coupling)`.
    pub total_tail_shift: f64,
    /// Perturbative (non-exact-harmonic) shift in `raw`: `-0.5 * (first + coupling)`.
    pub perturbative_tail_shift: f64,
    /// Estimated magnitude of the leading omitted tail term in `raw`.
    pub tail_remainder_estimate: f64,
}

fn exterior_zero_mode_matrix(
    omega: &[f64],
    beta: f64,
    modes: usize,
    j_cut: usize,
) -> Result<Vec<f64>, SiError> {
    let d = omega.len();
    let nu = (2.0 * PI / beta).powi(2);
    let mut ext = vec![0.0; d * d];
    if j_cut <= modes {
        return Err(prefactor_numerical(
            "exterior zero-mode cutoff did not exceed retained modes",
        ));
    }
    let limit = j_cut;
    for k in (modes + 1)..=limit {
        let k2 = (k as f64) * (k as f64);
        for a in 0..d {
            let ga = 1.0 / (nu * k2 + omega[a]);
            for b in 0..d {
                ext[a * d + b] += 2.0 * ga / (nu * k2 + omega[b]);
            }
        }
    }
    let fac = (beta / (2.0 * PI)).powi(2);
    let scale = fac * fac;
    let jf = limit as f64;
    for a in 0..d {
        let a2 = fac * omega[a];
        for b in 0..d {
            let b2 = fac * omega[b];
            let rem = scale * (2.0 / (3.0 * jf.powi(3)) - 2.0 * (a2 + b2) / (5.0 * jf.powi(5)));
            ext[a * d + b] += rem;
        }
    }
    Ok(ext)
}

/// Core bordered-or-unbordered Hill section from precomputed Fourier blocks `hat`.
///
/// `hat` has length `nq * d * d` (periodic DFT convention: index `n` holds
/// `1/beta * integral_0^beta W(tau) exp(-2 pi i n tau / beta) dtau`).
pub(crate) fn hill_core_from_fourier(
    hat: &[Complex<f64>],
    nq: usize,
    d: usize,
    beta: f64,
    n_remove: usize,
    modes: usize,
    phase: Option<(&[f64], usize, &[f64])>,
) -> Result<(f64, f64, usize), SiError> {
    if nq == 0 || d == 0 || hat.len() != nq * d * d {
        return Err(prefactor_invalid("Hill Fourier block dimensions"));
    }
    if modes < 2 || 4 * modes >= nq {
        return Err(SiError::coarse(
            "quadrature grid is too coarse for a Hill section",
        ));
    }
    let mut re = vec![0.0; nq * d * d];
    let mut im = vec![0.0; nq * d * d];
    for i in 0..hat.len() {
        re[i] = hat[i].re;
        im[i] = hat[i].im;
    }
    let band = 2 * modes;
    let real = real_hill_matrix(&re, &im, nq, d, beta, modes, band);
    let nmat = d * (2 * modes + 1);
    let (logdet_inst, n_neg) = if let Some((coeff, k_count, masses)) = phase {
        if d != masses.len() {
            return Err(prefactor_invalid("analytic phase mode dimensions"));
        }
        let (vectors, rank) =
            analytic_kernel_vectors(coeff, k_count, masses, beta, modes, n_remove)?;
        linalg::bordered_primed_logabs(&real, nmat, &vectors, rank)?
    } else {
        let (logabs, negative, _) = linalg::primed_logabs(&real, nmat, n_remove)?;
        (logabs, negative)
    };
    let mut free = 0.0;
    for k in 1..=modes {
        let nu2 = (2.0 * PI * k as f64 / beta).powi(2);
        free += 2.0 * nu2.ln();
    }
    free *= d as f64;
    Ok((logdet_inst, free, n_neg))
}

/// Orbit context for bordered Hill determinant evaluations.
#[derive(Debug, Clone, Copy)]
pub struct HillOrbit<'a> {
    pub coeff: &'a [f64],
    pub k_count: usize,
    pub masses: &'a [f64],
    pub beta: f64,
    pub n_remove: usize,
}

/// Evaluate the Hill determinant using the turning-point harmonic limit
/// `W_ref = 0.5 * (W(0) + W(beta/2))` as the asymptotic reference operator.
///
/// At deep `T`, the orbit dwells exponentially near its turning points where
/// `W_ref` is positive definite, eliminating negative-mean-curvature Matsubara
/// resonances and keeping `Delta W(tau) = W(tau) - W_ref` localized on the kink.
/// A negative turning-point eigenvalue is [`PrefactorRefusal::NegativeTurningCurvature`].
/// An exact zero stays the free-particle reference.
pub fn hill_log_ratio_harmonic_tail(
    w_samples: &[f64],
    nq: usize,
    orbit: &HillOrbit<'_>,
    modes: usize,
) -> Result<HarmonicTailHillRatio, SiError> {
    let d = orbit.masses.len();
    if nq < 4 || !nq.is_multiple_of(2) || d == 0 || w_samples.len() != nq * d * d {
        return Err(prefactor_invalid(
            "harmonic-tail Hill requires even nq >= 4 and matching sample buffer",
        ));
    }
    let hat = fft_axis0(w_samples, nq, d)?;
    let w0 = blk(w_samples, 0, d);
    let whalf = blk(w_samples, nq / 2, d);
    let mut w_ref = vec![0.0; d * d];
    for i in 0..d * d {
        w_ref[i] = 0.5 * (w0[i] + whalf[i]);
    }
    let w_ref = sym_real(&w_ref, d);
    hill_harmonic_tail_from_fourier(&hat, &w_ref, nq, orbit, modes, logdet_tolerance())
}

pub(crate) fn hill_harmonic_tail_from_fourier(
    hat: &[Complex<f64>],
    w_ref: &[f64],
    nq: usize,
    orbit: &HillOrbit<'_>,
    modes: usize,
    eta: f64,
) -> Result<HarmonicTailHillRatio, SiError> {
    let d = orbit.masses.len();
    let beta = orbit.beta;
    let n_remove = orbit.n_remove;
    let phase = if n_remove > 0 {
        Some((orbit.coeff, orbit.k_count, orbit.masses))
    } else {
        None
    };
    let (logdet_inst, free, n_neg) =
        hill_core_from_fourier(hat, nq, d, beta, n_remove, modes, phase)?;
    let (raw_omega, rot) = linalg::eigh(w_ref, d)?;
    let mut ref_omega = vec![0.0; d];
    for a in 0..d {
        if !(raw_omega[a].is_finite()) {
            return Err(SiError::NonFiniteCurvature);
        }
        // A negative reference is not the free-particle tail. Storing it as
        // zero hides a Matsubara kernel that `sinh_tail_stable` would refuse.
        if raw_omega[a] < 0.0 {
            return Err(SiError::prefactor(
                PrefactorRefusal::NegativeTurningCurvature {
                    eigenvalue: raw_omega[a],
                },
            ));
        }
        ref_omega[a] = raw_omega[a];
    }
    let mut w_ref_used = vec![0.0; d * d];
    for a in 0..d {
        for b in 0..d {
            let mut sum = 0.0;
            for k in 0..d {
                sum += rot[a * d + k] * ref_omega[k] * rot[b * d + k];
            }
            w_ref_used[a * d + b] = sum;
        }
    }
    let mut w_mean = vec![0.0; d * d];
    for i in 0..d * d {
        w_mean[i] = hat[i].re;
    }
    let w_mean = sym_real(&w_mean, d);
    let mut delta_mean_c = vec![Complex::new(0.0, 0.0); d * d];
    for i in 0..d * d {
        delta_mean_c[i] = Complex::new(w_mean[i] - w_ref_used[i], 0.0);
    }
    let delta_mean_rot = rotate(&delta_mean_c, &rot, d);

    let mut harmonic_tail = 0.0;
    let mut first_order_tail = 0.0;
    for a in 0..d {
        harmonic_tail += sinh_tail_stable(ref_omega[a], beta, modes)?;
        let g_ext = positive_exterior_green_sum(ref_omega[a], beta, modes)?;
        first_order_tail += delta_mean_rot[a * d + a].re * g_ext;
    }

    let mut power_sum = frobenius_sq_c(&delta_mean_c);
    let nmax_pow = nq / 2 - 1;
    for n in 1..=nmax_pow {
        power_sum += frobenius_sq_c(blk_c(hat, n, d));
    }
    let j_cut = matsubara_j_cut(beta, power_sum, eta);
    let ext0 = exterior_zero_mode_matrix(&ref_omega, beta, modes, j_cut)?;
    let mut acc0 = 0.0;
    for i in 0..d * d {
        acc0 += delta_mean_rot[i].norm_sqr() * ext0[i];
    }
    let coupling_nonzero =
        coupling_logdet_tail(hat, nq, &ref_omega, &rot, beta, modes, None, Some(j_cut))?;
    let coupling_tail = -0.5 * acc0 + coupling_nonzero;

    let (_, v_nmax, _) = vertex_shell(hat, nq, d);
    let third = third_order(hat, nq, &ref_omega, &rot, beta, modes, v_nmax);
    let log_ratio = logdet_inst - free + harmonic_tail + first_order_tail + coupling_tail;
    let beta_term = (d as f64 - n_remove as f64) * beta.ln();
    let core_raw = -0.5 * (logdet_inst - free) - beta_term;
    let raw = -0.5 * log_ratio - beta_term;
    let total_tail_shift = -0.5 * (harmonic_tail + first_order_tail + coupling_tail);
    let perturbative_tail_shift = -0.5 * (first_order_tail + coupling_tail);
    let tail_remainder_estimate = 0.5 * third.abs();
    if !(raw.is_finite() && core_raw.is_finite() && tail_remainder_estimate.is_finite()) {
        return Err(prefactor_numerical(
            "harmonic-tail Hill ratio was not finite",
        ));
    }
    Ok(HarmonicTailHillRatio {
        log_ratio,
        raw,
        core_raw,
        modes,
        n_negative_kept: n_neg,
        reference_eigenvalues: ref_omega,
        logdet_inst,
        free,
        harmonic_tail,
        first_order_tail,
        coupling_tail,
        total_tail_shift,
        perturbative_tail_shift,
        tail_remainder_estimate,
    })
}

/// Evaluate the Hill determinant using the local-harmonic (Seeley-DeWitt / WKB)
/// asymptotic Matsubara tail averaged along the orbit:
/// `T_local(M) = (1/beta) integral_0^beta sum_a sinh_tail(omega_a^2(tau), beta, M) dtau`,
/// plus the exact cross-boundary exterior coupling correction.
pub fn hill_log_ratio_local_harmonic(
    w_samples: &[f64],
    nq: usize,
    orbit: &HillOrbit<'_>,
    modes: usize,
) -> Result<HarmonicTailHillRatio, SiError> {
    let d = orbit.masses.len();
    let beta = orbit.beta;
    let n_remove = orbit.n_remove;
    if nq < 4 || d == 0 || w_samples.len() != nq * d * d {
        return Err(prefactor_invalid(
            "local-harmonic Hill requires nq >= 4 and matching sample buffer",
        ));
    }
    let hat = fft_axis0(w_samples, nq, d)?;
    let (logdet_inst, free, n_neg) = hill_core_from_fourier(
        &hat,
        nq,
        d,
        beta,
        n_remove,
        modes,
        if n_remove > 0 {
            Some((orbit.coeff, orbit.k_count, orbit.masses))
        } else {
            None
        },
    )?;

    let mut local_tail = 0.0;
    for t in 0..nq {
        let block = sym_real(blk(w_samples, t, d), d);
        let (evals, _) = linalg::eigh(&block, d)?;
        for &om in &evals {
            local_tail += sinh_tail_stable(om, beta, modes)?;
        }
    }
    local_tail /= nq as f64;

    // Cross-boundary second-order correction: exact exterior sum minus the
    // diagonal-frequency `1/nu_k^4` piece already resummed inside `local_tail`.
    let mut w_mean = vec![0.0; d * d];
    for i in 0..d * d {
        w_mean[i] = hat[i].re;
    }
    let w_mean = sym_real(&w_mean, d);
    let (mean_omega, mean_rot) = linalg::eigh(&w_mean, d)?;
    let mut power_sum = 0.0;
    let nmax_pow = nq / 2 - 1;
    for n in 1..=nmax_pow {
        power_sum += frobenius_sq_c(blk_c(&hat, n, d));
    }
    let j_cut = matsubara_j_cut(beta, power_sum, logdet_tolerance());
    let full_coupling = coupling_logdet_tail(
        &hat,
        nq,
        &mean_omega,
        &mean_rot,
        beta,
        modes,
        None,
        Some(j_cut),
    )?;
    // Subtract `-0.5 * sum_{n!=0} ||W_hat_n||_F^2 * 2 sum_{k>M} 1/nu_k^4` already inside `local_tail`.
    if j_cut <= modes {
        return Err(prefactor_numerical(
            "local-harmonic exterior cutoff did not exceed retained modes",
        ));
    }
    let mut sum_nu4 = 0.0;
    let limit = j_cut;
    let fac = (beta / (2.0 * PI)).powi(4);
    for k in (modes + 1)..=limit {
        let kf = k as f64;
        sum_nu4 += 2.0 * fac / (kf * kf * kf * kf);
    }
    let jf = limit as f64;
    sum_nu4 += 2.0 * fac / (3.0 * jf * jf * jf);
    // `power_sum` sums `n = 1..=nmax_pow`; both `+n` and `-n` appear in Parseval's identity.
    let local_o4 = -0.5 * (2.0 * power_sum) * sum_nu4;
    let residual_coupling = full_coupling - local_o4;

    // Leading omitted commutator scale: `O(mean(Tr(W'^2)) * sum_{k>M} 1/nu_k^6)`.
    let mut deriv_power = 0.0;
    let omega1_sq = (2.0 * PI / beta).powi(2);
    for n in 1..=nmax_pow {
        let nf = n as f64;
        deriv_power += 2.0 * omega1_sq * nf * nf * frobenius_sq_c(blk_c(&hat, n, d));
    }
    let nu_m = 2.0 * PI * (modes as f64 + 0.5) / beta;
    let sum_nu6 = 2.0 / (5.0 * nu_m.powi(5) * (2.0 * PI / beta));
    let tail_remainder_estimate = 0.5 * (0.25 * deriv_power * sum_nu6).abs();

    let log_ratio = logdet_inst - free + local_tail + residual_coupling;
    let beta_term = (d as f64 - n_remove as f64) * beta.ln();
    let core_raw = -0.5 * (logdet_inst - free) - beta_term;
    let raw = -0.5 * log_ratio - beta_term;
    let total_tail_shift = -0.5 * (local_tail + residual_coupling);
    let perturbative_tail_shift = -0.5 * residual_coupling;
    if !(raw.is_finite() && core_raw.is_finite() && tail_remainder_estimate.is_finite()) {
        return Err(prefactor_numerical(
            "local-harmonic Hill ratio was not finite",
        ));
    }
    Ok(HarmonicTailHillRatio {
        log_ratio,
        raw,
        core_raw,
        modes,
        n_negative_kept: n_neg,
        reference_eigenvalues: mean_omega,
        logdet_inst,
        free,
        harmonic_tail: local_tail,
        first_order_tail: 0.0,
        coupling_tail: residual_coupling,
        total_tail_shift,
        perturbative_tail_shift,
        tail_remainder_estimate,
    })
}

#[cfg(test)]
mod sinh_tail_tests {
    use super::sinh_tail;
    use std::f64::consts::PI;

    #[test]
    fn a_stiff_mode_at_low_temperature_keeps_a_finite_tail() {
        // beta * omega / 2 = 1000: sinh overflows, ln(sinh(x) / x) does not.
        let (omega2, beta, modes) = (1.0, 2000.0, 8);
        let tail = sinh_tail(omega2, beta, modes);
        assert!(tail.is_finite(), "{tail}");
        let mut partial = 0.0;
        for k in 1..=modes {
            let nu2 = (2.0 * PI * k as f64 / beta).powi(2);
            partial += (nu2 + omega2).ln() - nu2.ln();
        }
        let x: f64 = 1000.0;
        let closed = 2.0 * (x - std::f64::consts::LN_2 - x.ln() - partial);
        assert!(
            (tail - closed).abs() <= 1.0e-12 * closed.abs(),
            "{tail} {closed}"
        );
    }

    /// Remainder of the Matsubara product over |k| > modes, each sign counted,
    /// summed by brute force to a large cutoff. The closed form must match it
    /// to the truncation error of the brute-force sum.
    fn brute_remainder(omega2: f64, beta: f64, modes: usize, cutoff: usize) -> f64 {
        let mut s = 0.0;
        for k in (modes + 1)..cutoff {
            let nu2 = (2.0 * PI * k as f64 / beta).powi(2);
            s += ((nu2 + omega2).abs()).ln() - nu2.ln();
        }
        2.0 * s
    }

    #[test]
    fn tail_matches_brute_force_remainder_for_both_curvature_signs() {
        let beta = 10.0;
        let cutoff = 400_000;
        for &omega2 in &[4.0, 0.25, -0.25] {
            for &modes in &[1usize, 4, 16, 64] {
                let tail = sinh_tail(omega2, beta, modes);
                let brute = brute_remainder(omega2, beta, modes, cutoff);
                // Brute-force truncation error: 2 * omega2 * beta^2 / (2 pi^2 cutoff),
                // plus summation roundoff over `cutoff` terms.
                let trunc = (omega2.abs() * beta * beta / (PI * PI * cutoff as f64)) * 2.0;
                let roundoff = (cutoff as f64) * f64::EPSILON * (1.0 + brute.abs());
                assert!(
                    (tail - brute).abs() < trunc + roundoff,
                    "omega2 {omega2} modes {modes}: tail {tail} brute {brute} trunc {trunc}"
                );
            }
        }
    }

    #[test]
    fn cached_fft_matches_a_direct_sum_and_a_second_call() {
        let nq = 32usize;
        let d = 6usize;
        let mut w = vec![0.0; nq * d * d];
        for t in 0..nq {
            let s = (2.0 * PI * t as f64 / nq as f64).sin();
            for a in 0..d {
                w[(t * d + a) * d + a] = s + 0.1 * a as f64;
            }
        }
        let hat = super::fft_axis0(&w, nq, d).expect("fft");
        let again = super::fft_axis0(&w, nq, d).expect("fft");
        for (a, b) in hat.iter().zip(&again) {
            assert_eq!(a.re, b.re);
            assert_eq!(a.im, b.im);
        }
        let max_x = w.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        let tol = (nq as f64) * (nq as f64) * f64::EPSILON * max_x;
        for k in 0..nq {
            for a in 0..d {
                let mut re = 0.0;
                let mut im = 0.0;
                for t in 0..nq {
                    let ang = -2.0 * PI * (k * t) as f64 / nq as f64;
                    let x = w[(t * d + a) * d + a];
                    re += x * ang.cos();
                    im += x * ang.sin();
                }
                let got = hat[(k * d + a) * d + a];
                assert!((got.re - re / nq as f64).abs() < tol);
                assert!((got.im - im / nq as f64).abs() < tol);
            }
        }
    }

    #[test]
    fn tail_decays_as_curvature_over_modes() {
        let beta = 10.0;
        let omega2 = 0.25;
        for &modes in &[64usize, 256] {
            // Both signs of k: 2 * sum_{k > modes} omega2 beta^2 / (2 pi k)^2.
            let tail = sinh_tail(omega2, beta, modes);
            let asym = omega2 * beta * beta / (2.0 * PI * PI * modes as f64);
            assert!(
                (tail / asym - 1.0).abs() < 2.0 / modes as f64,
                "modes {modes}: {tail} vs {asym}"
            );
        }
    }

    #[test]
    fn sinh_tail_stable_handles_deep_t_overflow_and_negative_poles() {
        // Agreement with sinh_tail in the moderate regime.
        let beta = 10.0;
        for &omega2 in &[4.0, 0.25, -0.25] {
            for &modes in &[4usize, 16, 64] {
                let old = sinh_tail(omega2, beta, modes);
                let stable = super::sinh_tail_stable(omega2, beta, modes).expect("stable");
                assert!(
                    (old - stable).abs() < 1.0e-12 * (1.0 + old.abs()),
                    "omega2={omega2} modes={modes}: old={old} stable={stable}"
                );
            }
        }
        // Deep-T proton 5 K scale: 0.5 * beta * omega = 931.5 > 709.78 overflows `f64::sinh`.
        let beta_5k = 63_155.0;
        let omega_5k = 0.0295;
        let omega2_5k = omega_5k * omega_5k;
        let stable_5k = super::sinh_tail_stable(omega2_5k, beta_5k, 512).expect("5 K stable");
        // `sinh_tail` used to overflow here; it now takes the log-domain form
        // once `sinh` overflows and agrees with the stable tail.
        let legacy_5k = sinh_tail(omega2_5k, beta_5k, 512);
        assert!(legacy_5k.is_finite(), "sinh_tail overflows at 5 K scale");
        assert!(
            (legacy_5k - stable_5k).abs() <= 1.0e-10 * (1.0 + stable_5k.abs()),
            "5 K sinh_tail {legacy_5k} vs stable {stable_5k}"
        );
        let expected_asym = omega2_5k * beta_5k * beta_5k / (2.0 * PI * PI * 512.0);
        assert!(stable_5k.is_finite());
        assert!(
            (stable_5k / expected_asym - 1.0).abs() < 0.2,
            "5 K stable tail {stable_5k} vs leading asymptotic {expected_asym}"
        );
        // Negative curvature sitting right on top of a `sin(a) = 0` pole (`arg = 10 * pi`).
        let beta_pole = 20.0 * PI;
        let omega2_pole = -1.0;
        let cutoff = 500_000usize;
        let stable_pole =
            super::sinh_tail_stable(omega2_pole, beta_pole, 64).expect("pole-free negative");
        let brute_pole = brute_remainder(omega2_pole, beta_pole, 64, cutoff);
        let trunc = 2.0 * omega2_pole.abs() * (beta_pole / (2.0 * PI)).powi(2) / cutoff as f64;
        let roundoff = (cutoff as f64) * f64::EPSILON * (1.0 + brute_pole.abs());
        assert!(
            (stable_pole - brute_pole).abs() < trunc + roundoff,
            "negative pole stable={stable_pole} brute={brute_pole} trunc={trunc}"
        );
    }
}

#[cfg(test)]
mod double_frequency_nyquist {
    #[test]
    fn a_double_frequency_on_the_nyquist_bin_is_refused() {
        let beta = 20.0;
        let omega2 = 0.25;
        let modes = 8usize;
        // 2 * modes sits below nq, so the old guard accepted this section.
        // 4 * modes does not, and the weight at 2k would be read from the aliased bin.
        let nq = 24usize;
        assert!(2 * modes < nq && 4 * modes >= nq);
        let w = vec![omega2; nq];
        // A section that asks for this mode count must not keep it: 4k is on
        // or past Nyquist. Callers may refuse, or they may shrink the section.
        match super::hill_log_ratio_with_index::<0>(&w, nq, 1, beta, 0, Some(modes), false) {
            Err(_) => {}
            Ok(got) => assert!(
                4 * got.modes < nq,
                "section {} still reaches the aliased bin",
                got.modes
            ),
        }
        let mut nq_ok = 16usize;
        while 4 * modes >= nq_ok {
            nq_ok = nq_ok.saturating_mul(2);
        }
        let resolved = vec![omega2; nq_ok];
        let got =
            super::hill_log_ratio_with_index::<0>(&resolved, nq_ok, 1, beta, 0, Some(modes), false)
                .unwrap();
        let arg = 0.5 * beta * omega2.sqrt();
        let analytic = omega2.ln() + 2.0 * (arg.sinh() / arg).ln();
        let nu_max = 2.0 * std::f64::consts::PI * modes as f64 / beta;
        let tol = (4.0 * modes as f64) * f64::EPSILON * (nu_max * nu_max + omega2) / omega2;
        assert!(
            (got.log_ratio - analytic).abs() < tol,
            "log {} analytic {analytic} tol {tol}",
            got.log_ratio
        );
    }

    #[test]
    fn audit_reports_matching_modes_and_footprint() {
        let beta = 20.0;
        let omega2 = 0.25;
        let nq = 64usize;
        let d = 2usize;
        let mut w = vec![0.0; nq * d * d];
        for t in 0..nq {
            w[(t * d) * d] = omega2;
            w[(t * d + 1) * d + 1] = 2.0 * omega2;
        }
        let audit = super::hill_matrix_audit(&w, nq, d, beta, 1, Some(8), true).unwrap();
        assert_eq!(audit.modes, 8);
        assert_eq!(audit.matrix_dim, 34);
        assert_eq!(audit.matrix_bytes, 34 * 34 * 8);
        assert_eq!(audit.bordered_peak_bytes, 34 * 34 * 8 + 2 * 35 * 35 * 8);
        let smallest = audit.smallest_abs_eigenvalues.unwrap();
        let tol = (audit.matrix_dim as f64) * f64::EPSILON * (audit.diag_max + audit.max_abs_w);
        assert!((smallest[0] - omega2).abs() < tol);
        assert_eq!(audit.negative_eigenvalues, Some(0));

        let low_rank = super::hill_low_rank_audit(&w, nq, d, beta, Some(8)).unwrap();
        assert_eq!(low_rank.modes, 8);
        assert_eq!(low_rank.window_width, 17);
        assert_eq!(low_rank.skeleton_modes, 1);
        assert_eq!(low_rank.skeleton_width, 1);
        assert!(!low_rank.skeleton_fills_window);
        assert!(low_rank.max_deviation <= 8.0 * f64::EPSILON);
        assert_eq!(low_rank.max_singular_values.len(), d);
    }
}

#[cfg(test)]
mod exterior_pair {
    use super::*;

    fn direct_exterior(n: i32, omega: &[f64], beta: f64, modes: usize, j_max: i32) -> Vec<f64> {
        let d = omega.len();
        let nu = (2.0 * PI / beta).powi(2);
        let modes_i = modes as i32;
        let lo = (-modes_i).max(-modes_i + n);
        let hi = modes_i.min(modes_i + n);
        let mut ext = vec![0.0; d * d];
        let mut j = -j_max;
        while j <= j_max {
            if j < lo || j > hi {
                for a in 0..d {
                    let ga = g_scalar(j, omega[a], nu);
                    for b in 0..d {
                        ext[a * d + b] += ga * g_scalar(j - n, omega[b], nu);
                    }
                }
            }
            j += 1;
        }
        ext
    }

    fn assert_closed(n: i32, omega: &[f64], beta: f64, modes: usize, j_max: i32) {
        let closed = exterior_matrix_closed(n, omega, beta, modes).expect("closed pair sum");
        let direct = direct_exterior(n, omega, beta, modes, j_max);
        let nu = (2.0 * PI / beta).powi(2);
        let scale = 1.0 / (nu * nu);
        // The omitted |j| > j_max tail of 1/j^4 is at most 2/(3 j_max^3), times the
        // physical scale, and a curvature shift of size |ω|/ν adds a relative O((|u|+n²)/j_max²).
        let mut u_max = 0.0_f64;
        for &value in omega {
            u_max = u_max.max(value.abs() / nu);
        }
        let n2 = (n as f64) * (n as f64);
        let jf = j_max as f64;
        let tail = scale * (2.0 / (3.0 * jf.powi(3))) * (1.0 + 4.0 * (u_max + n2) / jf.powi(2));
        for (got, reference) in closed.iter().zip(&direct) {
            let gap = (got - reference).abs();
            assert!(
                gap <= tail + 32.0 * f64::EPSILON * (got.abs() + reference.abs() + scale),
                "n {n} beta {beta} gap {gap} tail {tail} got {got} direct {reference}"
            );
        }
    }

    #[test]
    fn closed_exterior_matches_a_long_direct_sum() {
        assert_closed(1, &[0.25], 20.0, 8, 8_000);
        assert_closed(-3, &[0.25, 1.5], 20.0, 12, 8_000);
        assert_closed(2, &[-0.2, 0.4], 20.0, 8, 8_000);
        assert_closed(1, &[0.0, 0.5], 30.0, 6, 8_000);
        assert_closed(4, &[0.8, 0.0], 30.0, 6, 8_000);
        assert_closed(1, &[0.0], 20.0, 8, 8_000);
        assert_closed(0, &[0.0, 0.3], 20.0, 8, 8_000);
        assert_closed(1, &[0.05, 0.2], 200.0, 16, 20_000);
        assert_closed(2, &[-0.05, 0.2], 400.0, 10, 20_000);
    }

    #[test]
    fn a_matsubara_pole_keeps_the_integral_tail() {
        let beta = 20.0;
        let nu = (2.0 * PI / beta).powi(2);
        let omega = [-nu * 9.0];
        let modes = 4usize;
        let n = 1i32;
        assert!(exterior_matrix_closed(n, &omega, beta, modes).is_none());
        let kept = exterior_matrix(n, &omega, beta, modes, Some(64));
        let integral = exterior_matrix_integral(n, &omega, beta, modes, Some(64));
        assert_eq!(kept, integral);
    }

    #[test]
    fn a_matsubara_pole_outside_the_hill_window_keeps_the_integral_tail() {
        let beta = 20.0;
        let nu = (2.0 * PI / beta).powi(2);
        let seed = [0.0];
        let modes = seed.len();
        let n = modes as i32;
        let pole = n + modes as i32;
        let omega = [-nu * (pole as f64).powi(2)];
        let j_cut = pole.unsigned_abs() as usize + modes;
        assert!(pole.unsigned_abs() as usize > modes);
        assert!(exterior_matrix_closed(n, &omega, beta, modes).is_none());
        let kept = exterior_matrix(n, &omega, beta, modes, Some(j_cut));
        let integral = exterior_matrix_integral(n, &omega, beta, modes, Some(j_cut));
        assert_eq!(kept, integral);
    }

    #[test]
    fn integral_tail_bias_exceeds_its_j_to_the_minus_seven_term() {
        let beta = 20.0;
        let omega = [0.25, 1.5];
        let modes = 4usize;
        let n = 2i32;
        let j_cut = 32usize;
        let closed = exterior_matrix_closed(n, &omega, beta, modes).expect("closed");
        let integral = exterior_matrix_integral(n, &omega, beta, modes, Some(j_cut));
        let mut worst = 0.0_f64;
        for (left, right) in closed.iter().zip(&integral) {
            worst = worst.max((left - right).abs());
        }
        let nu = (2.0 * PI / beta).powi(2);
        let scale = 1.0 / (nu * nu);
        let endpoint = scale / (j_cut as f64).powi(4);
        let seventh = scale / (j_cut as f64).powi(7);
        eprintln!("integral bias {worst:.6e} endpoint scale {endpoint:.6e} seventh {seventh:.6e}");
        // The measured endpoint gap sits just under one J^{-4} and far above J^{-7}.
        assert!(worst > 0.2 * endpoint, "bias {worst} endpoint {endpoint}");
        assert!(worst > 1.0e3 * seventh, "bias {worst} seventh {seventh}");
    }
}

#[cfg(test)]
mod linear_frame_tests {
    use super::analytic_kernel_vectors;

    fn geometry(atoms: usize, bond: [f64; 3]) -> (Vec<f64>, Vec<f64>) {
        let d = atoms * 3;
        let shift = [2.5, -1.7, 0.9];
        let mut coeff = vec![0.0; 2 * d];
        for c in 0..3 {
            coeff[c] = shift[c];
            coeff[3 + c] = shift[c] + bond[c];
            if atoms == 3 {
                coeff[6 + c] = shift[c] + 2.0 * bond[c];
            }
            coeff[d + 3 + c] = 0.01 * bond[c];
        }
        let masses = if atoms == 2 {
            vec![2.0, 2.0, 2.0, 5.0, 5.0, 5.0]
        } else {
            vec![2.0, 2.0, 2.0, 5.0, 5.0, 5.0, 3.0, 3.0, 3.0]
        };
        (coeff, masses)
    }

    #[test]
    fn a_linear_kernel_keeps_two_rotations_off_the_laboratory_axes() {
        let bonds = [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.3, -0.7, 0.4]];
        for atoms in [2usize, 3] {
            let d = atoms * 3;
            let nmat = d * 5;
            for bond in bonds {
                let (coeff, masses) = geometry(atoms, bond);
                let n_remove = 1 + 5;
                let (vectors, rank) =
                    analytic_kernel_vectors(&coeff, 2, &masses, 1.0, 2, n_remove).expect("kernel");
                assert_eq!(rank, n_remove, "atoms {atoms} bond {bond:?}");
                let msum: f64 = (0..atoms).map(|a| masses[3 * a]).sum();
                let root_two = 2.0_f64.sqrt();
                let omega = [0.6, -1.1, 0.8];
                let mut rot_vec = vec![0.0; nmat];
                for k in 0..=1 {
                    let mut center = [0.0; 3];
                    for a in 0..atoms {
                        for c in 0..3 {
                            center[c] += masses[3 * a] * coeff[k * d + 3 * a + c] / msum;
                        }
                    }
                    let scale = if k == 0 { 1.0 } else { root_two.recip() };
                    let cos_offset = if k == 0 { 0 } else { d * (2 * k - 1) };
                    for a in 0..atoms {
                        let pos = [
                            coeff[k * d + 3 * a] - center[0],
                            coeff[k * d + 3 * a + 1] - center[1],
                            coeff[k * d + 3 * a + 2] - center[2],
                        ];
                        let cx = [
                            omega[1] * pos[2] - omega[2] * pos[1],
                            omega[2] * pos[0] - omega[0] * pos[2],
                            omega[0] * pos[1] - omega[1] * pos[0],
                        ];
                        for c in 0..3 {
                            rot_vec[cos_offset + 3 * a + c] =
                                scale * masses[3 * a + c].sqrt() * cx[c];
                        }
                    }
                }
                let mut proj = vec![0.0; nmat];
                for col in 0..rank {
                    let mut dot = 0.0;
                    for row in 0..nmat {
                        dot += vectors[row * rank + col] * rot_vec[row];
                    }
                    for row in 0..nmat {
                        proj[row] += dot * vectors[row * rank + col];
                    }
                }
                let err: f64 = rot_vec
                    .iter()
                    .zip(&proj)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    .sqrt();
                assert!(
                    err < 1e-13,
                    "atoms {atoms} bond {bond:?}: rigid rotation not in kernel span (err={err})"
                );
            }
        }
    }
}

#[cfg(test)]
mod index_gate_tests {
    use crate::error::SiError;

    #[test]
    fn public_unbordered_hill_paths_refuse_zero_index() {
        let beta = 4.0;
        let nq = 64;
        let samples = vec![0.25; nq];
        for result in [
            super::hill_log_ratio(&samples, nq, 1, beta, 0, Some(8), false),
            super::hill_log_ratio_tol(
                &samples,
                nq,
                1,
                beta,
                0,
                Some(8),
                false,
                super::logdet_tolerance(),
            ),
        ] {
            match result {
                Err(SiError::Index {
                    expected: 1,
                    found: 0,
                    ..
                }) => {}
                Err(error) => panic!("zero-index Hill path returned {error}"),
                Ok(_) => panic!("zero-index Hill path was accepted"),
            }
        }
    }

    #[test]
    fn public_hill_paths_refuse_an_index_above_one() {
        let beta = 4.0;
        let nq = 64;
        let d = 3;
        let mut samples = vec![0.0; nq * d * d];
        for geometry in 0..nq {
            for axis in 0..d {
                samples[(geometry * d + axis) * d + axis] = -1.0;
            }
        }
        for result in [
            super::hill_log_ratio(&samples, nq, d, beta, 0, Some(8), false),
            super::hill_log_ratio_tol(
                &samples,
                nq,
                d,
                beta,
                0,
                Some(8),
                false,
                super::logdet_tolerance(),
            ),
        ] {
            match result {
                Err(SiError::Index {
                    expected: 1,
                    found: 3,
                    ..
                }) => {}
                Err(error) => panic!("index-three Hill path returned {error}"),
                Ok(_) => panic!("index-three Hill path was accepted"),
            }
        }
    }
}
