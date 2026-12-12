//! A posteriori truncation bounds for a cosine orbit.
//!
//! The orbit is `x(θ) = Σ c_k cos(k θ)`. An analyticity strip
//! `|Im θ| < η` is a Bernstein ellipse of parameter `e^η` for the
//! Chebyshev series in `cos θ`, and it forces `|c_k|` to decay at least
//! geometrically. The half-width `η` is read from the computed
//! coefficients: successive significant modes give a local rate, the
//! algebraic drift `2/k` is subtracted, and the smallest corrected rate
//! is the one the tail is allowed to use. The resulting majorant is an
//! upper envelope of the resolved tail. Extending it past the last
//! computed mode is the blind step. It does not look at a second
//! resolution and it does not call the potential.
//!
//! The majorant is propagated to the kinetic energy, to the action
//! through a curvature bound, and to the log-determinant through a
//! spectral-gap bound. `converge_cosines` uses that `ln κ` bound as a
//! stopping rule when the blind stop is switched on.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const P_MAX: f64 = 2.0;
const NOISE: f64 = 32.0;
const ETA_FLOOR: f64 = 1.0e-4;

/// Curvature data the tail needs and the coefficients do not carry.
///
/// `hess` bounds `|V''|`. `hess_lip` bounds the Lipschitz constant of
/// `V''` in the max-norm of the displacement. `gap` is a lower bound on
/// the absolute value of every eigenvalue of `-d²/dτ² + V''/m` that the
/// primed determinant keeps.
#[derive(Clone, Copy, Debug)]
pub struct ShapeBounds {
    pub hess: f64,
    pub hess_lip: f64,
    pub gap: f64,
}

/// Certified-style majorant of the cosine tail.
#[derive(Clone, Copy, Debug)]
pub struct TailBound {
    /// Smallest corrected strip half-width used by a coordinate.
    pub eta: f64,
    /// Geometric ratio `exp(-eta)`.
    pub ratio: f64,
    /// The ratios agreed and every bound below is finite.
    pub stable: bool,
    /// Majorant of `Σ_{k≥K} |c_k|`, summed over coordinates. An upper
    /// bound on the max-norm of the omitted path when one coordinate moves.
    pub coeff_l1: f64,
    /// Majorant of the kinetic energy in the omitted cosines.
    pub kinetic: f64,
    /// Majorant of the absolute action error.
    pub action: f64,
    /// Majorant of the absolute log-determinant error.
    pub logdet: f64,
    /// `action + logdet / 2`, the move in `ln κ`.
    pub ln_kappa: f64,
}

#[derive(Clone, Copy)]
struct Envelope {
    /// `|c_k| ≤ amp * q^(k - k0)` for `k ≥ k0`.
    amp: f64,
    q: f64,
    k0: usize,
    eta: f64,
    stable: bool,
    /// No significant coefficient. The coordinate is absent.
    empty: bool,
}

fn sum_shift_squares(k_start: usize, rho: f64) -> f64 {
    // Σ_{j=0}^∞ (k_start + j)² ρ^j.
    if rho == 0.0 {
        return (k_start as f64) * (k_start as f64);
    }
    let k = k_start as f64;
    let one = 1.0 - rho;
    k * k / one + 2.0 * k * rho / (one * one) + rho * (1.0 + rho) / (one * one * one)
}

fn envelope(mag: &[f64]) -> Envelope {
    let none = Envelope {
        amp: 0.0,
        q: 0.0,
        k0: 0,
        eta: f64::INFINITY,
        stable: true,
        empty: true,
    };
    let mut peak = 0.0_f64;
    for &m in mag {
        peak = peak.max(m);
    }
    if peak == 0.0 || mag.len() < 2 {
        return none;
    }
    let floor = NOISE * f64::EPSILON * peak;
    let mut idx = Vec::new();
    // The first few modes set the scale. The rate is read from the tail,
    // where an algebraic factor k^{-p} no longer dominates the ratio.
    for (k, &m) in mag.iter().enumerate().skip(4) {
        if m > floor {
            idx.push(k);
        }
    }
    if idx.len() < 5 {
        return Envelope {
            amp: 0.0,
            q: 1.0,
            k0: 0,
            eta: 0.0,
            stable: false,
            empty: false,
        };
    }
    let start = idx.len() - idx.len().min(8);
    let window = &idx[start..];
    let mut etas = Vec::with_capacity(window.len());
    for pair in window.windows(2) {
        let k0 = pair[0];
        let k1 = pair[1];
        let step = (k1 - k0) as f64;
        let raw = (mag[k0] / mag[k1]).ln() / step;
        etas.push(raw - P_MAX / k0 as f64);
    }
    let eta_min = etas.iter().copied().fold(f64::INFINITY, f64::min);
    let eta_max = etas.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mean = etas.iter().sum::<f64>() / etas.len() as f64;
    let spread = eta_max - eta_min;
    let stable = eta_min > ETA_FLOOR && spread <= 0.5 * mean.abs() + 0.08;
    if eta_min <= 0.0 {
        return Envelope {
            amp: 0.0,
            q: 1.0,
            k0: window[0],
            eta: 0.0,
            stable: false,
            empty: false,
        };
    }
    let q = (-eta_min).exp();
    let k0 = window[0];
    let mut amp = 0.0_f64;
    for &k in window {
        let scaled = mag[k] / q.powi((k - k0) as i32);
        amp = amp.max(scaled);
    }
    Envelope {
        amp,
        q,
        k0,
        eta: eta_min,
        stable,
        empty: false,
    }
}

fn geom_l1(env: Envelope, k_from: usize) -> f64 {
    if env.empty || env.amp == 0.0 {
        return 0.0;
    }
    if env.q >= 1.0 {
        return f64::INFINITY;
    }
    let step = k_from.saturating_sub(env.k0);
    env.amp * env.q.powi(step as i32) / (1.0 - env.q)
}

fn geom_k2(env: Envelope, k_from: usize) -> f64 {
    // Σ_{k≥k_from} k² (amp * q^(k-k0))².
    if env.empty || env.amp == 0.0 {
        return 0.0;
    }
    if env.q >= 1.0 {
        return f64::INFINITY;
    }
    let rho = env.q * env.q;
    let shift = k_from.saturating_sub(env.k0);
    env.amp * env.amp * rho.powi(shift as i32) * sum_shift_squares(k_from, rho)
}

fn geom_l2_coeff(env: Envelope, k_from: usize) -> f64 {
    // Σ_{k≥k_from} (amp * q^(k-k0))².
    if env.empty || env.amp == 0.0 {
        return 0.0;
    }
    if env.q >= 1.0 {
        return f64::INFINITY;
    }
    let rho = env.q * env.q;
    let shift = k_from.saturating_sub(env.k0);
    env.amp * env.amp * rho.powi(shift as i32) / (1.0 - rho)
}

/// Tail of `coeff` laid out as `c[k * n_dof + a]`, `k = 0..k_count`.
pub fn tail_bound(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    shape: ShapeBounds,
) -> TailBound {
    let d = masses.len();
    let mut eta = f64::INFINITY;
    let mut stable = true;
    let mut coeff_l1: f64 = 0.0;
    let mut coeff_linf: f64 = 0.0;
    let mut kinetic: f64 = 0.0;
    let mut l2_time: f64 = 0.0;
    let pi = std::f64::consts::PI;
    if k_count < 2 || coeff.len() < k_count * d || beta <= 0.0 {
        return infinite_bound();
    }
    for a in 0..d {
        let mut mag = vec![0.0; k_count];
        for k in 0..k_count {
            mag[k] = coeff[k * d + a].abs();
        }
        let env = envelope(&mag);
        if env.empty {
            continue;
        }
        if !env.stable {
            stable = false;
        }
        eta = eta.min(env.eta);
        let l1 = geom_l1(env, k_count);
        coeff_l1 += l1;
        coeff_linf = coeff_linf.max(l1);
        let k2 = geom_k2(env, k_count);
        kinetic += masses[a] * (pi * pi / beta) * k2;
        l2_time += (beta / 2.0) * geom_l2_coeff(env, k_count);
    }
    if !eta.is_finite() {
        eta = 0.0;
        stable = false;
    }
    let action = kinetic + 0.5 * shape.hess.abs() * l2_time;
    let m_min = masses.iter().copied().fold(f64::INFINITY, f64::min);
    let logdet = logdet_bound(beta, m_min, shape, coeff_linf);
    let finite = stable
        && action.is_finite()
        && logdet.is_finite()
        && kinetic.is_finite()
        && coeff_l1.is_finite();
    TailBound {
        eta,
        ratio: (-eta).exp(),
        stable: finite,
        coeff_l1,
        kinetic,
        action,
        logdet,
        ln_kappa: action + 0.5 * logdet,
    }
}

fn logdet_bound(beta: f64, m_min: f64, shape: ShapeBounds, tau_inf: f64) -> f64 {
    if !(m_min > 0.0) || !(shape.gap > 0.0) || !(shape.hess_lip >= 0.0) {
        return f64::INFINITY;
    }
    let dw = shape.hess_lip / m_min * tau_inf;
    if dw >= shape.gap {
        return f64::INFINITY;
    }
    let nu_scale = beta / (2.0 * std::f64::consts::PI);
    let j0 = (nu_scale * (2.0 * shape.hess.abs() / m_min).sqrt())
        .ceil()
        .max(1.0);
    let j0_usize = j0 as usize;
    // Modes j ≥ J0 sit at least half a free Matsubara frequency above zero
    // once |W| ≤ hess/m. The low modes are charged at the supplied gap.
    let low = (2.0 * j0) / shape.gap;
    let inv_sq = if j0_usize <= 1 {
        std::f64::consts::PI * std::f64::consts::PI / 6.0
    } else {
        1.0 / (j0 - 1.0)
    };
    let high = 4.0 * nu_scale * nu_scale * inv_sq;
    let nuclear = (low + high) * dw;
    nuclear / (1.0 - dw / shape.gap)
}

fn infinite_bound() -> TailBound {
    TailBound {
        eta: 0.0,
        ratio: 1.0,
        stable: false,
        coeff_l1: f64::INFINITY,
        kinetic: f64::INFINITY,
        action: f64::INFINITY,
        logdet: f64::INFINITY,
        ln_kappa: f64::INFINITY,
    }
}

/// The blind rule stops when this is true: the majorant is stable and
/// the implied move in `ln κ` is at most `tol`.
pub fn truncation_allows_stop(bound: &TailBound, tol: f64) -> bool {
    bound.stable && bound.ln_kappa <= tol
}

/// Smallest dyadic prefix of `coeff` whose tail majorant allows the stop.
///
/// `coeff` is row-major `c[k * n_dof + a]`. Returns `None` when no prefix
/// certifies. The test is [`truncation_allows_stop`].
pub fn first_certified_count(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    shape: ShapeBounds,
    tol: f64,
) -> Option<usize> {
    let mut k = 8usize;
    while k <= k_count {
        let bound = tail_bound(coeff, k, beta, masses, shape);
        if truncation_allows_stop(&bound, tol) {
            return Some(k);
        }
        k = k.saturating_mul(2);
    }
    None
}

static BLIND: AtomicBool = AtomicBool::new(false);
static SHAPE_ON: AtomicBool = AtomicBool::new(false);
static HESS_BITS: AtomicU64 = AtomicU64::new(0);
static LIP_BITS: AtomicU64 = AtomicU64::new(0);
static GAP_BITS: AtomicU64 = AtomicU64::new(0);

/// Switch the cosine-count stop. Off by default, so a solve that does
/// not ask for the bound keeps the successive-action test.
pub fn set_blind_cosine_stop(on: bool) {
    BLIND.store(on, Ordering::Relaxed);
}

pub fn blind_cosine_stop() -> bool {
    BLIND.load(Ordering::Relaxed)
}

/// Curvature bounds used by the blind stop. `None` clears them.
pub fn set_orbit_shape(shape: Option<ShapeBounds>) {
    match shape {
        Some(shape) => {
            HESS_BITS.store(shape.hess.to_bits(), Ordering::Relaxed);
            LIP_BITS.store(shape.hess_lip.to_bits(), Ordering::Relaxed);
            GAP_BITS.store(shape.gap.to_bits(), Ordering::Relaxed);
            SHAPE_ON.store(true, Ordering::Relaxed);
        }
        None => SHAPE_ON.store(false, Ordering::Relaxed),
    }
}

pub fn orbit_shape() -> Option<ShapeBounds> {
    if !SHAPE_ON.load(Ordering::Relaxed) {
        return None;
    }
    Some(ShapeBounds {
        hess: f64::from_bits(HESS_BITS.load(Ordering::Relaxed)),
        hess_lip: f64::from_bits(LIP_BITS.load(Ordering::Relaxed)),
        gap: f64::from_bits(GAP_BITS.load(Ordering::Relaxed)),
    })
}

/// Eckart barrier `V = sech²(x)`. `|V''| ≤ 2` and `|V'''| ≤ 16`.
/// `gap` is a lower bound on the kept eigenvalues of the mass-weighted
/// fluctuation operator.
pub fn eckart_shape(gap: f64) -> ShapeBounds {
    ShapeBounds {
        hess: 2.0,
        hess_lip: 16.0,
        gap,
    }
}

/// Quartic double well on `|x| ≤ x0`. `gap` is a lower bound on the
/// kept fluctuation eigenvalues, in the mass-weighted operator.
pub fn double_well_shape(v0: f64, gap: f64) -> ShapeBounds {
    let x0 = 5.0 * v0.sqrt();
    let hess = 8.0 * v0 / (x0 * x0);
    let lip = 24.0 * v0 / (x0 * x0 * x0);
    ShapeBounds {
        hess,
        hess_lip: lip,
        gap,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eckart_coefficients(k_count: usize) -> Vec<f64> {
        let rho = 3.0_f64.sqrt();
        let m = 4096usize;
        let mut c = vec![0.0; k_count];
        for j in 0..m {
            let theta = std::f64::consts::PI * (j as f64 + 0.5) / m as f64;
            let x = (rho * theta.cos()).asinh();
            for k in 0..k_count {
                let w = if k == 0 {
                    1.0 / m as f64
                } else {
                    2.0 / m as f64
                };
                c[k] += w * x * (k as f64 * theta).cos();
            }
        }
        c
    }

    #[test]
    fn shifted_square_sum_matches_a_direct_sum() {
        for (k0, rho) in [(2usize, 0.5_f64), (8, 0.9), (5, 0.2)] {
            let mut direct = 0.0;
            let mut p = rho.powi(k0 as i32);
            for k in k0..400 {
                direct += (k * k) as f64 * p;
                p *= rho;
            }
            let closed = rho.powi(k0 as i32) * sum_shift_squares(k0, rho);
            let rel = (direct - closed).abs() / closed;
            assert!(rel < 1e-12, "k0 {k0} rho {rho} rel {rel}");
        }
    }

    #[test]
    fn geometric_majorant_covers_the_eckart_tail() {
        let c = eckart_coefficients(80);
        let shape = ShapeBounds {
            hess: 2.0,
            hess_lip: 16.0,
            gap: 1.0e-3,
        };
        let beta = 24.0;
        let mass = [7.29512522224832];
        for k in [16usize, 24, 32, 40] {
            let bound = tail_bound(&c[..k], k, beta, &mass, shape);
            let mut true_l1 = 0.0;
            for ck in c.iter().skip(k) {
                true_l1 += ck.abs();
            }
            assert!(
                bound.coeff_l1 + 1e-18 >= true_l1,
                "K {k} majorant {} < true tail {} eta {} stable {}",
                bound.coeff_l1,
                true_l1,
                bound.eta,
                bound.stable
            );
            let mut true_kin = 0.0;
            let pi = std::f64::consts::PI;
            for (k_mode, ck) in c.iter().enumerate().skip(k) {
                true_kin += mass[0] * (pi * pi / beta) * (k_mode * k_mode) as f64 * ck * ck;
            }
            assert!(
                bound.kinetic + 1e-18 >= true_kin,
                "K {k} kinetic {} < {}",
                bound.kinetic,
                true_kin
            );
        }
        let coarse = tail_bound(&c[..24], 24, beta, &mass, shape);
        let fine = tail_bound(&c[..48], 48, beta, &mass, shape);
        assert!(
            fine.stable,
            "fine eta {} ln_kappa {}",
            fine.eta, fine.ln_kappa
        );
        assert!(fine.ln_kappa < coarse.ln_kappa);
        assert!(truncation_allows_stop(&fine, 1.0e-6));
    }

    #[test]
    fn a_pure_exponential_is_stable_and_blind() {
        let k = 32usize;
        let eta = 0.4;
        let mut c = vec![0.0; k];
        c[0] = 1.0;
        for mode in 1..k {
            c[mode] = (-eta * mode as f64).exp();
        }
        let shape = ShapeBounds {
            hess: 1.0,
            hess_lip: 1.0,
            gap: 0.1,
        };
        let bound = tail_bound(&c, k, 10.0, &[1.0], shape);
        assert!(bound.stable, "eta {} ratio {}", bound.eta, bound.ratio);
        assert!(bound.eta > 0.2 && bound.eta < eta);
        let mut true_l1 = 0.0;
        for mode in k..400 {
            true_l1 += (-eta * mode as f64).exp();
        }
        assert!(bound.coeff_l1 >= true_l1);
    }

    #[test]
    fn blind_stop_is_off_until_asked() {
        set_blind_cosine_stop(false);
        set_orbit_shape(None);
        assert!(!blind_cosine_stop());
        assert!(orbit_shape().is_none());
    }
}
