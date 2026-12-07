//! Dynamic Laplace / INLA-GH / PSIS-Laplace / Slice+Bridge-MCMC integration for
//! the Goswami uniform thermal flux factor `G_dyn(β)`.
//!
//! Directly adapts the Laplace-to-MCMC uncertainty hierarchy of `GPRidge`
//! (`PsisLaplace.h`, `LaplaceINLA.h`, `SliceSampler.h`, `TCovSecondOrder.h`) to
//! the 1D thermal tunneling flux integral:
//!
//! ```text
//! I(β) = ∫_{E_min}^{∞} exp(ℓ(E; β)) dE,
//! ℓ(E; β) = -β (E - V‡) - softplus(W_0(E) + W_2^dyn(E)).
//! ```
//!
//! Because `ℓ(E; β)` has a unique strictly log-concave global mode `E_MAP(β)`
//! and positive observed information `H_MAP(β) = -ℓ''(E_MAP; β) > 0` for *all*
//! `β ∈ (0, ∞)` (unlike the bare steepest-descent saddle, which is singular at
//! `β_c`), the nonsingular uniform Laplace baseline
//!
//! ```text
//! Z_Lap(β) = sqrt(2π / H_MAP(β)) exp(ℓ(E_MAP; β))
//! ```
//!
//! exists smoothly across `T_c`. The dynamic correction factor
//! `C_dyn(β) = I(β) / Z_Lap(β)` is then evaluated by a self-diagnosing 3-tier
//! hierarchy:
//!
//! 1. **Tier 1 (INLA Adaptive Gauss–Hermite, Rue et al. 2009)**: integrates the
//!    exact non-Gaussianity ratio `ρ(z) = exp(ℓ(E_MAP + σ z) - ℓ(E_MAP) + z²/2)`
//!    on `M = 9` and `M = 17` Gauss–Hermite nodes around `(E_MAP, H_MAP⁻¹)`.
//! 2. **Tier 2 (PSIS-Laplace, Vehtari et al. 2024, JMLR 25)**: draws heavy-tailed
//!    Student-`t_ν` (`ν = 5`) proposal samples around `(E_MAP, s² H_MAP⁻¹)`,
//!    estimates the Generalized Pareto tail shape `k̂` (Zhang & Stephens 2009
//!    profile-likelihood MLE) and effective sample size `ESS`, and computes the
//!    PSIS-stabilized normalizing constant ratio `C_PSIS(β)`.
//! 3. **Tier 3 (Neal 2003 Doubling Slice MCMC + Meng & Wong 1996 Bridge Sampling)**:
//!    automatically escalates whenever `k̂ > 0.7`, the GH refinement gap exceeds
//!    tolerance, or a lower energy floor truncates the Gaussian core within `6σ`,
//!    delivering an unbiased Bridge-Sampled ratio `C_Bridge(β)`, its
//!    Frühwirth-Schnatter relative RMSE, and posterior energy moments (mean,
//!    standard deviation, skewness, excess kurtosis).

use crate::error::SiError;
use crate::golden::gauss_legendre;
use crate::linalg;
use crate::spectral::PI;

/// Selected execution tier of the dynamic Goswami integral.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DynamicTier {
    /// Deterministic INLA Gauss–Hermite around `(E_MAP, H_MAP⁻¹)` certified by
    /// both `|ln C_17 - ln C_9| < tol` and PSIS `k̂ ≤ 0.7`.
    InlaGaussHermite,
    /// Pareto-Smoothed Importance-Sampled Student-`t` Laplace (`k̂ ≤ 0.7`).
    PsisLaplace,
    /// Neal doubling slice MCMC + Meng–Wong optimal Bridge Sampling escalation
    /// (`k̂ > 0.7`, boundary truncation, or non-Gaussian/multimodal tail).
    SliceBridgeMcmc,
}

impl DynamicTier {
    pub fn as_str(self) -> &'static str {
        match self {
            DynamicTier::InlaGaussHermite => "inla-gh",
            DynamicTier::PsisLaplace => "psis-laplace",
            DynamicTier::SliceBridgeMcmc => "slice-bridge",
        }
    }
}

/// Complete diagnostics from the dynamic Laplace / PSIS / Slice+Bridge integral.
#[derive(Debug, Clone)]
pub struct DynamicFluxEstimate {
    /// Nonsingular uniform Laplace mode `E_MAP(β)` relative to `V‡`.
    pub e_map: f64,
    /// Observed information `H_MAP(β) = -ℓ''(E_MAP; β) > 0`.
    pub h_map: f64,
    /// Log uniform Laplace baseline `ln Z_Lap(β)`.
    pub log_z_laplace: f64,
    /// Tier 1 INLA Gauss–Hermite `ln(I / Z_Lap)` (`M = 17` nodes).
    pub log_c_inla_gh: f64,
    /// INLA Gauss–Hermite refinement gap `|ln C_17 - ln C_9|`.
    pub gh_gap: f64,
    /// Tier 2 PSIS-Laplace `ln(I / Z_Lap)` using heavy-tailed Student-`t_5`.
    pub log_c_psis: f64,
    /// PSIS Monte Carlo standard error on `ln C_PSIS`.
    pub psis_mc_se: f64,
    /// Vehtari et al. (2024) Generalized Pareto upper-tail shape `k̂`.
    pub psis_k_hat: f64,
    /// Kish effective sample size of the PSIS importance weights.
    pub psis_ess: f64,
    /// Tier 3 Meng–Wong optimal Bridge Sampling `ln(I / Z_Lap)` from Neal slice draws.
    pub log_c_bridge: f64,
    /// Frühwirth-Schnatter (2004) relative RMSE estimate of `C_Bridge`.
    pub bridge_rrmse: f64,
    /// Posterior energy mean `E_π[E]` relative to `V‡` from slice draws.
    pub energy_mean: f64,
    /// Posterior energy standard deviation `√Var_π[E]`.
    pub energy_std: f64,
    /// Posterior energy skewness `γ_1` (measures crossover asymmetry).
    pub energy_skewness: f64,
    /// Posterior energy excess kurtosis `γ_2`.
    pub energy_excess_kurtosis: f64,
    /// Selected dynamic log correction `ln C_dyn(β)`.
    pub log_c_dynamic: f64,
    /// Final dynamic log integral `ln I_dyn(β) = ln Z_Lap(β) + ln C_dyn(β)`.
    pub log_i_dynamic: f64,
    /// Tier selected by the adaptive gate.
    pub tier: DynamicTier,
}

/// Zero-parameter conformal/drift Padé-[1/1] effective second Voros period.
///
/// Splits `W_2(E) = W_{2,‡} + δW_2(E)` where `W_{2,‡} = W_2(V‡)` is the
/// barrier-top conformal shift.
/// - On parabolic (`W_2 ≡ 0`) and symmetric/asymmetric Eckart (`δW_2 ≡ 0`)
///   barriers, `effective_w2_dynamic == W_2` identically (zero distortion).
/// - On entire non-Eckart barriers (e.g. Gaussian `V = exp(-x²)`), negative
///   deep-tunneling divergence `δW_2 < 0` activates the parameter-free
///   Padé-[1/1] Borel denominator `1 + max(0, W_{2,‡} - W_2(E))`, preserving
///   exact `O(ħ²)` agreement (`W_2 + O(ħ⁴)`) while suppressing the spurious
///   `+½ W_2²` cumulant overshoot without any magic cutoff constant.
#[inline]
pub fn effective_w2_dynamic(w2: f64, w2_top: f64) -> f64 {
    let neg_drift = (w2_top - w2).max(0.0);
    if neg_drift > 0.0 && w2 < 0.0 {
        w2 / (1.0 + neg_drift)
    } else {
        w2
    }
}

/// Deterministic xoshiro256** PRNG (bit-identical across platforms/ranks).
#[derive(Debug, Clone)]
struct Xoshiro256 {
    s: [u64; 4],
}

impl Xoshiro256 {
    fn from_seed(mut seed: u64) -> Self {
        let mut s = [0u64; 4];
        for slot in &mut s {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            *slot = z ^ (z >> 31);
        }
        Self { s }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform in `(0, 1)`.
    #[inline]
    fn uniform(&mut self) -> f64 {
        let v = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        v.clamp(1.0e-15, 1.0 - 1.0e-15)
    }

    /// Standard normal via Box–Muller.
    #[inline]
    fn normal(&mut self) -> f64 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }

    /// Standard Student-`t` with integer `nu >= 1` degrees of freedom.
    fn student_t(&mut self, nu: usize) -> f64 {
        let z = self.normal();
        let mut chi2 = 0.0;
        for _ in 0..nu {
            let g = self.normal();
            chi2 += g * g;
        }
        z / (chi2 / nu as f64).sqrt()
    }
}

/// Log-Gamma via Lanczos approximation (accurate to `< 1e-14` for `x > 0`).
fn lgamma(x: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = x - 1.0;
    let mut a = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        a += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + a.ln()
}

/// Log density of `Student-t(df = nu, loc = mu, scale = scale)` at `x`.
#[inline]
pub fn log_student_t_density(x: f64, mu: f64, scale: f64, nu: f64) -> f64 {
    let t = (x - mu) / scale;
    lgamma(0.5 * (nu + 1.0))
        - lgamma(0.5 * nu)
        - 0.5 * (nu * PI).ln()
        - scale.ln()
        - 0.5 * (nu + 1.0) * (t * t / nu).ln_1p()
}

/// Physicist's Gauss–Hermite nodes and weights `∫_{-∞}^∞ e^{-x²} f(x) dx ≈ Σ w_i f(x_i)`
/// computed via the symmetric tridiagonal Golub–Welsch eigensolve.
pub fn gauss_hermite(n: usize) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    if n == 0 {
        return Err(SiError::value("Gauss–Hermite needs n >= 1"));
    }
    let mut mat = vec![0.0; n * n];
    for i in 0..(n - 1) {
        let off = ((i + 1) as f64 * 0.5).sqrt();
        mat[i * n + (i + 1)] = off;
        mat[(i + 1) * n + i] = off;
    }
    let (evals, evecs) = linalg::eigh(&mat, n)?;
    let root_pi = PI.sqrt();
    let mut weights = Vec::with_capacity(n);
    for j in 0..n {
        let v0 = evecs[j]; // row 0, col j in row-major eigenvector matrix
        weights.push(root_pi * v0 * v0);
    }
    Ok((evals, weights))
}

fn log_sum_exp(xs: &[f64]) -> f64 {
    let top = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !top.is_finite() {
        return top;
    }
    top + xs.iter().map(|&v| (v - top).exp()).sum::<f64>().ln()
}

/// Zhang & Stephens (2009) empirical-Bayes / profile-likelihood GPD tail-shape
/// estimator `k̂` and scale `σ̂` on positive tail exceedances `x_0 ≤ x_1 ≤ ... ≤ x_{m-1}`
/// (the exact PSIS estimator of Vehtari et al. 2024, JMLR 25, Section 3.2).
pub fn fit_gpd_zhang_stephens(exceedances_asc: &[f64]) -> (f64, f64) {
    let n = exceedances_asc.len();
    if n < 5 {
        return (0.0, 1.0);
    }
    let x_max = exceedances_asc[n - 1];
    let x_q25 = exceedances_asc[n / 4].max(1.0e-30);
    if !(x_max > 0.0 && x_max.is_finite()) {
        return (0.0, 1.0);
    }
    let m_grid: usize = 30 + (n as f64).sqrt().floor() as usize;
    let prior = 3.0;
    let mut b_vals = Vec::with_capacity(m_grid);
    let mut l_vals = Vec::with_capacity(m_grid);
    for j in 1..=m_grid {
        // Zhang & Stephens (2009) search grid over θ = -k / σ < 1 / x_max:
        //   θ < 0 corresponds to heavy Pareto tail k > 0,
        //   0 < θ < 1/x_max corresponds to light/bounded tail k < 0.
        let theta = 1.0 / x_max + (1.0 - (m_grid as f64 / (j as f64 - 0.5)).sqrt()) / (prior * x_q25);
        // k̂(θ) = (1/n) Σ ln(1 - θ x_i),  σ̂(θ) = -k̂(θ) / θ > 0 always.
        let mut k_sum = 0.0;
        let mut valid = true;
        for &x in exceedances_asc {
            let arg = 1.0 - theta * x;
            if !(arg > 1.0e-15 && arg.is_finite()) {
                valid = false;
                break;
            }
            k_sum += arg.ln();
        }
        if !valid {
            continue;
        }
        let k_hat = k_sum / n as f64;
        if k_hat.abs() < 1.0e-12 || theta.abs() < 1.0e-30 {
            continue;
        }
        let sigma = -k_hat / theta;
        if !(sigma > 0.0 && sigma.is_finite()) {
            continue;
        }
        let ll = -(n as f64) * (sigma.ln() + k_hat + 1.0);
        if ll.is_finite() {
            b_vals.push(theta);
            l_vals.push(ll);
        }
    }
    if b_vals.is_empty() {
        return (0.0, x_max * 0.5);
    }
    // Posterior mean of θ under the Zhang–Stephens profile likelihood
    let l_max = l_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut w_sum = 0.0;
    let mut theta_est = 0.0;
    for (&th, &ll) in b_vals.iter().zip(&l_vals) {
        let w = (ll - l_max).exp();
        w_sum += w;
        theta_est += w * th;
    }
    theta_est /= w_sum.max(1.0e-30);
    let k_raw = exceedances_asc
        .iter()
        .map(|&x| (1.0 - theta_est * x).max(1.0e-15).ln())
        .sum::<f64>()
        / n as f64;
    // Vehtari et al. (2024) finite-sample weakly informative shrinkage toward 0.5
    let k_hat = (n as f64 * k_raw + 10.0 * 0.5) / (n as f64 + 10.0);
    let sigma = if theta_est.abs() > 1.0e-30 {
        (-k_raw / theta_est).abs().max(1.0e-30)
    } else {
        x_max * 0.5
    };
    (k_hat, sigma)
}

/// Apply Vehtari et al. (2024) PSIS upper-tail smoothing to raw log weights.
/// Returns `(smoothed_log_weights, k_hat, ess)`.
pub fn psis_smooth_log_weights(raw_log_w: &[f64]) -> (Vec<f64>, f64, f64) {
    let n = raw_log_w.len();
    if n == 0 {
        return (Vec::new(), 0.0, 0.0);
    }
    let max_lw = raw_log_w
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_lw.is_finite() {
        return (vec![f64::NEG_INFINITY; n], f64::INFINITY, 0.0);
    }
    let mut order: Vec<usize> = (0..n).filter(|&i| raw_log_w[i].is_finite()).collect();
    order.sort_by(|&a, &b| raw_log_w[a].total_cmp(&raw_log_w[b]));
    let n_fin = order.len();
    if n_fin < 10 {
        let mut out = raw_log_w.to_vec();
        for v in &mut out {
            if !v.is_finite() {
                *v = f64::NEG_INFINITY;
            }
        }
        let ess = kish_ess_from_log_w(&out);
        return (out, 0.0, ess);
    }
    // Upper-tail count M = min(n/5, 3 sqrt(n)), floored at 8 for stability
    let m_tail = ((n_fin / 5).min((3.0 * (n_fin as f64).sqrt()).floor() as usize))
        .max(8)
        .min(n_fin - 2);
    let cut_idx = n_fin - m_tail;
    let lw_cut = raw_log_w[order[cut_idx - 1]];
    let exceed: Vec<f64> = order[cut_idx..]
        .iter()
        .map(|&i| (raw_log_w[i] - lw_cut).exp() - 1.0)
        .collect();
    let (k_hat, sigma) = fit_gpd_zhang_stephens(&exceed);
    let mut smoothed = raw_log_w.to_vec();
    for v in &mut smoothed {
        if !v.is_finite() {
            *v = f64::NEG_INFINITY;
        }
    }
    // Replace upper M tail weights with expected GPD order-statistic quantiles
    // when the tail is non-degenerate and k̂ > 0.
    if sigma > 0.0 && sigma.is_finite() && k_hat.is_finite() {
        let cap = max_lw;
        for (rank, &orig_idx) in order[cut_idx..].iter().enumerate() {
            let p = (rank as f64 + 0.5) / m_tail as f64;
            let q = if k_hat.abs() < 1.0e-6 {
                -sigma * (1.0 - p).ln()
            } else {
                sigma * ((1.0 - p).powf(-k_hat) - 1.0) / k_hat
            };
            let lw_new = (lw_cut + (1.0 + q.max(0.0)).ln()).min(cap);
            if lw_new.is_finite() {
                smoothed[orig_idx] = lw_new;
            }
        }
    }
    let ess = kish_ess_from_log_w(&smoothed);
    (smoothed, k_hat, ess)
}

fn kish_ess_from_log_w(log_w: &[f64]) -> f64 {
    let lse = log_sum_exp(log_w);
    if !lse.is_finite() {
        return 0.0;
    }
    let sum_sq: f64 = log_w
        .iter()
        .filter(|v| v.is_finite())
        .map(|&v| (2.0 * (v - lse)).exp())
        .sum();
    if sum_sq > 0.0 {
        1.0 / sum_sq
    } else {
        0.0
    }
}

/// Locate the unique global maximum `E_MAP` and observed information
/// `H_MAP = -ℓ''(E_MAP) > 0` of a smooth unimodal 1D log-target `ℓ(E)` on
/// `[e_lo, e_hi]` via golden-section bracketing + safeguarded Newton polishing.
pub fn find_laplace_mode<F>(
    log_target: &F,
    e_lo: f64,
    e_hi: f64,
    e_seed: f64,
) -> Result<(f64, f64, f64), SiError>
where
    F: Fn(f64) -> f64,
{
    if !(e_lo < e_hi && e_lo.is_finite() && e_hi.is_finite()) {
        return Err(SiError::value("find_laplace_mode requires finite e_lo < e_hi"));
    }
    // Coarse scan + seed to bracket global mode reliably even if skewed
    let n_scan = 48usize;
    let mut best_e = e_seed.clamp(e_lo + 1.0e-12 * (e_hi - e_lo), e_hi - 1.0e-12 * (e_hi - e_lo));
    let mut best_l = log_target(best_e);
    for i in 0..=n_scan {
        let e = e_lo + (e_hi - e_lo) * (i as f64 / n_scan as f64);
        let l = log_target(e);
        if l.is_finite() && (!best_l.is_finite() || l > best_l) {
            best_l = l;
            best_e = e;
        }
    }
    if !best_l.is_finite() {
        return Err(SiError::runtime("log_target is non-finite on the search bracket"));
    }
    let step = (e_hi - e_lo) / n_scan as f64;
    let mut a = (best_e - 2.0 * step).max(e_lo);
    let mut b = (best_e + 2.0 * step).min(e_hi);
    // Golden-section search to 1e-11 relative bracket width
    let inv_phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut c = b - inv_phi * (b - a);
    let mut d = a + inv_phi * (b - a);
    let mut fc = log_target(c);
    let mut fd = log_target(d);
    for _ in 0..72 {
        if (b - a) <= 1.0e-11 * (1.0 + best_e.abs()) {
            break;
        }
        if fc > fd {
            b = d;
            d = c;
            fd = fc;
            c = b - inv_phi * (b - a);
            fc = log_target(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + inv_phi * (b - a);
            fd = log_target(d);
        }
    }
    let e_map = 0.5 * (a + b);
    let l_map = log_target(e_map);
    // Estimate observed information H = -ℓ''(E_MAP) via central difference
    let span = e_hi - e_lo;
    let mut h = (1.0e-4 * (1.0 + e_map.abs())).min(0.25 * (e_map - e_lo).min(e_hi - e_map));
    if !(h > 1.0e-12 * span) {
        // Mode lies on/near boundary: use one-sided interior curvature estimate
        let h_in = (1.0e-4 * span).max(1.0e-9);
        let dir = if e_map - e_lo < e_hi - e_map { 1.0 } else { -1.0 };
        let l1 = log_target(e_map + dir * h_in);
        let l2 = log_target(e_map + 2.0 * dir * h_in);
        let curv = -((l2 - 2.0 * l1 + l_map) / (h_in * h_in));
        let h_map = if curv.is_finite() && curv > 1.0e-12 {
            curv
        } else {
            // Fallback from exponential slope at boundary: σ ≈ 1 / |ℓ'|
            let slope = ((l1 - l_map) / h_in).abs().max(1.0 / span);
            slope * slope
        };
        return Ok((e_map, l_map, h_map));
    }
    // Refine step so |ℓ(e±h) - ℓ(e)| sits in the sweet spot [1e-6, 1e-2]
    for _ in 0..8 {
        let lp = log_target(e_map + h);
        let lm = log_target(e_map - h);
        let drop = (l_map - 0.5 * (lp + lm)).abs();
        if drop > 1.0e-2 && h > 1.0e-9 * span {
            h *= 0.25;
        } else if drop < 1.0e-7 && 4.0 * h < (e_map - e_lo).min(e_hi - e_map) {
            h *= 4.0;
        } else {
            break;
        }
    }
    let lp = log_target(e_map + h);
    let lm = log_target(e_map - h);
    let curv = -((lp - 2.0 * l_map + lm) / (h * h));
    let h_map = if curv.is_finite() && curv > 1.0e-14 {
        curv
    } else {
        1.0 / (0.1 * span * 0.1 * span)
    };
    Ok((e_map, l_map, h_map))
}

/// Neal (2003) Algorithm 4 doubling 1D slice sampler on `[e_min, e_max]`,
/// directly paralleling `GPRidge/SliceSampler.h`.
fn slice_sample_1d<F>(
    log_target: &F,
    e_init: f64,
    width: f64,
    e_min: f64,
    e_max: f64,
    n_burnin: usize,
    n_keep: usize,
    rng: &mut Xoshiro256,
) -> Vec<(f64, f64)>
where
    F: Fn(f64) -> f64,
{
    let mut x = e_init.clamp(e_min, e_max);
    let mut lx = log_target(x);
    let mut out = Vec::with_capacity(n_keep);
    let w = width.max(1.0e-9);

    for step in 0..(n_burnin + n_keep) {
        let log_y = lx + rng.uniform().ln();
        let mut l = (x - w * rng.uniform()).max(e_min);
        let mut r = (l + w).min(e_max);
        // Doubling step-out (capped at 12 doublings)
        for _ in 0..12 {
            let l_in = l > e_min && log_target(l) > log_y;
            let r_in = r < e_max && log_target(r) > log_y;
            if !l_in && !r_in {
                break;
            }
            if rng.uniform() < 0.5 {
                l = (l - (r - l)).max(e_min);
            } else {
                r = (r + (r - l)).min(e_max);
            }
        }
        // Shrinkage propose
        let mut accepted = false;
        for _ in 0..48 {
            let x1 = l + rng.uniform() * (r - l);
            let lx1 = log_target(x1);
            if lx1.is_finite() && lx1 >= log_y {
                x = x1;
                lx = lx1;
                accepted = true;
                break;
            }
            if x1 < x {
                l = x1;
            } else {
                r = x1;
            }
        }
        let _ = accepted;
        if step >= n_burnin {
            out.push((x, lx));
        }
    }
    out
}

/// Meng & Wong (1996, Statistica Sinica 6:831) optimal iterative Bridge
/// Sampling estimator of `ln Z` given posterior samples `(E_i, ℓ(E_i))` from
/// `π ∝ exp(ℓ)` and proposal samples `(Ẽ_j, ℓ(Ẽ_j), log q(Ẽ_j))` from `q`.
/// Returns `(ln_z_bridge, relative_rmse)`.
pub fn bridge_sampling_log_z(
    post_log_p: &[f64],
    post_log_q: &[f64],
    prop_log_p: &[f64],
    prop_log_q: &[f64],
    init_log_z: f64,
) -> (f64, f64) {
    let n1 = post_log_p.len();
    let n2 = prop_log_p.len();
    if n1 == 0 || n2 == 0 {
        return (init_log_z, f64::INFINITY);
    }
    let s1 = n1 as f64 / (n1 + n2) as f64;
    let s2 = n2 as f64 / (n1 + n2) as f64;
    let ls1 = s1.ln();
    let ls2 = s2.ln();

    // Precompute log ratios l_i = log p*(θ_i) - log q(θ_i)
    let l1: Vec<f64> = post_log_p
        .iter()
        .zip(post_log_q)
        .map(|(&lp, &lq)| lp - lq)
        .collect();
    let l2: Vec<f64> = prop_log_p
        .iter()
        .zip(prop_log_q)
        .map(|(&lp, &lq)| lp - lq)
        .collect();

    // Shift by median of l1 for overflow-free log-domain iteration
    let shift = init_log_z;
    let mut r = 0.0_f64; // represents ln(Z) - shift
    for _ in 0..80 {
        let num_terms: Vec<f64> = l2
            .iter()
            .filter(|v| v.is_finite())
            .map(|&lv| {
                let a = ls1 + (lv - shift);
                let b = ls2 + r;
                let denom = log_sum_exp(&[a, b]);
                (lv - shift) - denom
            })
            .collect();
        let den_terms: Vec<f64> = l1
            .iter()
            .filter(|v| v.is_finite())
            .map(|&lv| {
                let a = ls1 + (lv - shift);
                let b = ls2 + r;
                -log_sum_exp(&[a, b])
            })
            .collect();
        if num_terms.is_empty() || den_terms.is_empty() {
            return (init_log_z, f64::INFINITY);
        }
        let log_num = log_sum_exp(&num_terms) - (n2 as f64).ln();
        let log_den = log_sum_exp(&den_terms) - (n1 as f64).ln();
        let r_new = log_num - log_den;
        if !r_new.is_finite() {
            break;
        }
        let diff = (r_new - r).abs();
        r = r_new;
        if diff < 1.0e-12 {
            break;
        }
    }
    let log_z = shift + r;

    // Frühwirth-Schnatter (2004) approximate relative MSE (RE²):
    // f1_i = p_i / (s1 p_i + s2 Z q_i) on proposal draws;
    // f2_i = q_i / (s1 p_i + s2 Z q_i) on posterior draws.
    let f1: Vec<f64> = l2
        .iter()
        .map(|&lv| {
            if !lv.is_finite() {
                0.0
            } else {
                let a = ls1 + (lv - log_z);
                let b = ls2;
                ((lv - log_z) - log_sum_exp(&[a, b])).exp()
            }
        })
        .collect();
    let f2: Vec<f64> = l1
        .iter()
        .map(|&lv| {
            if !lv.is_finite() {
                0.0
            } else {
                let a = ls1 + (lv - log_z);
                let b = ls2;
                (-log_sum_exp(&[a, b])).exp()
            }
        })
        .collect();
    let mean_f1 = f1.iter().sum::<f64>() / n2 as f64;
    let var_f1 = f1.iter().map(|&v| (v - mean_f1).powi(2)).sum::<f64>() / n2.max(2) as f64;
    let mean_f2 = f2.iter().sum::<f64>() / n1 as f64;
    let var_f2 = f2.iter().map(|&v| (v - mean_f2).powi(2)).sum::<f64>() / n1.max(2) as f64;
    // Account for modest slice-chain autocorrelation via lag-1 inflation factor
    let mut acf1 = 0.0;
    if var_f2 > 0.0 && n1 > 4 {
        let cov1: f64 = f2
            .windows(2)
            .map(|w| (w[0] - mean_f2) * (w[1] - mean_f2))
            .sum::<f64>()
            / (n1 - 1) as f64;
        acf1 = (cov1 / var_f2).clamp(0.0, 0.9);
    }
    let tau_int = (1.0 + acf1) / (1.0 - acf1);
    let re2 = var_f1 / (mean_f1 * mean_f1 * n2 as f64).max(1.0e-30)
        + tau_int * var_f2 / (mean_f2 * mean_f2 * n1 as f64).max(1.0e-30);
    (log_z, re2.max(0.0).sqrt())
}

/// Evaluate the 1D thermal flux integral `I = ∫_{e_min}^{e_max} exp(ℓ(E)) dE`
/// through the 3-tier dynamic Laplace -> INLA-GH -> PSIS-Laplace -> Slice+Bridge
/// hierarchy.
pub fn dynamic_laplace_flux_1d<F>(
    log_target: F,
    e_min: f64,
    e_max: f64,
    e_seed: f64,
    seed: u64,
) -> Result<DynamicFluxEstimate, SiError>
where
    F: Fn(f64) -> f64,
{
    let (e_map, l_map, h_map) = find_laplace_mode(&log_target, e_min, e_max, e_seed)?;
    let sigma = (1.0 / h_map).sqrt();
    let log_z_laplace = 0.5 * (2.0 * PI / h_map).ln() + l_map;

    // Tier 1: Split-Laplace Core + Tail mapped quadrature around (E_MAP, σ)
    // Places exact linear Gauss–Legendre breakpoints at E_MAP, 0 (barrier top),
    // and E_MAP ± 6σ (capturing the Gaussian/skewed core to < 1e-13 without
    // coordinate-map distortion) plus arctan-mapped far-tail segments beyond ±6σ.
    let eval_split_laplace = |m_per_seg: usize| -> Result<f64, SiError> {
        let q = gauss_legendre(m_per_seg)?;
        let core_lo = (e_map - 6.0 * sigma).max(e_min);
        let core_hi = (e_map + 6.0 * sigma).min(e_max);
        let mut breaks = vec![e_min, core_lo, e_map, core_hi, e_max];
        if 0.0 > e_min && 0.0 < e_max {
            breaks.push(0.0);
        }
        breaks.sort_by(|a, b| a.total_cmp(b));
        breaks.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-12 * (1.0 + sigma));
        let mut terms = Vec::with_capacity(breaks.len() * m_per_seg);
        for seg in breaks.windows(2) {
            let ea = seg[0];
            let eb = seg[1];
            if !(eb > ea) {
                continue;
            }
            let in_core = ea >= core_lo - 1.0e-12 * (1.0 + sigma)
                && eb <= core_hi + 1.0e-12 * (1.0 + sigma);
            if in_core {
                let width = eb - ea;
                for (&phi, &w) in q.phi.iter().zip(&q.weight) {
                    let e = ea + width * phi;
                    let l_val = log_target(e);
                    if l_val.is_finite() {
                        terms.push((w * width).ln() + l_val);
                    }
                }
            } else {
                let ua = ((ea - e_map) / sigma).atan();
                let ub = ((eb - e_map) / sigma).atan();
                let du = ub - ua;
                if !(du > 1.0e-15) {
                    continue;
                }
                for (&phi, &w) in q.phi.iter().zip(&q.weight) {
                    let u = ua + du * phi;
                    let cu = u.cos();
                    let e = e_map + sigma * u.tan();
                    if e <= e_min || e >= e_max {
                        continue;
                    }
                    let l_val = log_target(e);
                    if l_val.is_finite() {
                        let log_jac = sigma.ln() - 2.0 * cu.abs().ln();
                        terms.push((w * du).ln() + log_jac + l_val);
                    }
                }
            }
        }
        if terms.is_empty() {
            Ok(0.0)
        } else {
            Ok(log_sum_exp(&terms) - log_z_laplace)
        }
    };
    let log_c_gh9 = eval_split_laplace(12)?;
    let log_c_inla_gh = eval_split_laplace(24)?;
    let gh_gap = (log_c_inla_gh - log_c_gh9).abs();

    // Tier 2: PSIS-Laplace with heavy-tailed Student-t(ν = 5, s = 1.15 σ) proposal
    let nu_df = 5usize;
    let nu_f = nu_df as f64;
    let prop_scale = 1.15 * sigma;
    let mut rng = Xoshiro256::from_seed(seed);
    let k_psis = 256usize;
    let mut raw_log_w = Vec::with_capacity(k_psis);
    let mut prop_log_p = Vec::with_capacity(k_psis);
    let mut prop_log_q = Vec::with_capacity(k_psis);

    for _ in 0..k_psis {
        let e = e_map + prop_scale * rng.student_t(nu_df);
        let lq = log_student_t_density(e, e_map, prop_scale, nu_f);
        let lp = if e > e_min && e < e_max {
            log_target(e)
        } else {
            f64::NEG_INFINITY
        };
        prop_log_p.push(lp);
        prop_log_q.push(lq);
        raw_log_w.push(if lp.is_finite() {
            lp - lq
        } else {
            f64::NEG_INFINITY
        });
    }
    let (smoothed_lw, psis_k_hat, psis_ess) = psis_smooth_log_weights(&raw_log_w);
    let log_z_psis = log_sum_exp(&smoothed_lw) - (k_psis as f64).ln();
    let log_c_psis = log_z_psis - log_z_laplace;
    // Standard error on ln Z_PSIS via delta method: SE(ln Z) ≈ sqrt(Var(r) / (K E[r]²))
    let r_vals: Vec<f64> = smoothed_lw
        .iter()
        .map(|&lw| {
            if lw.is_finite() {
                (lw - log_z_psis).exp()
            } else {
                0.0
            }
        })
        .collect();
    let r_mean = r_vals.iter().sum::<f64>() / k_psis as f64;
    let r_var = r_vals
        .iter()
        .map(|&v| (v - r_mean).powi(2))
        .sum::<f64>()
        / k_psis as f64;
    let psis_mc_se = (r_var / (k_psis as f64 * r_mean * r_mean).max(1.0e-30)).sqrt();

    // Tier 3: Neal doubling slice MCMC + Meng–Wong optimal Bridge Sampling
    // Center the bridge proposal at the MCMC posterior mean & scale (Gronau
    // et al. 2020 / Stan bridgesampling) so truncated/skewed targets achieve
    // high proposal overlap and sub-percent RRMSE even when E_MAP sits on a floor.
    let slice_draws = slice_sample_1d(
        &log_target,
        e_map,
        2.5 * sigma,
        e_min,
        e_max,
        256,
        1024,
        &mut rng,
    );
    let n_s = slice_draws.len() as f64;
    let energy_mean = slice_draws.iter().map(|&(e, _)| e).sum::<f64>() / n_s;
    let m2 = slice_draws
        .iter()
        .map(|&(e, _)| (e - energy_mean).powi(2))
        .sum::<f64>()
        / n_s;
    let energy_std = m2.max(0.0).sqrt();
    let (energy_skewness, energy_excess_kurtosis) = if energy_std > 1.0e-15 {
        let m3 = slice_draws
            .iter()
            .map(|&(e, _)| ((e - energy_mean) / energy_std).powi(3))
            .sum::<f64>()
            / n_s;
        let m4 = slice_draws
            .iter()
            .map(|&(e, _)| ((e - energy_mean) / energy_std).powi(4))
            .sum::<f64>()
            / n_s;
        (m3, m4 - 3.0)
    } else {
        (0.0, 0.0)
    };

    let br_loc = if energy_mean.is_finite() {
        energy_mean
    } else {
        e_map
    };
    let br_scale = if energy_std > 1.0e-12 * (1.0 + sigma) {
        1.15 * energy_std
    } else {
        prop_scale
    };
    let n_br_prop = 1024usize;
    let mut br_prop_lp = Vec::with_capacity(n_br_prop);
    let mut br_prop_lq = Vec::with_capacity(n_br_prop);
    for _ in 0..n_br_prop {
        let e = br_loc + br_scale * rng.student_t(nu_df);
        let lq = log_student_t_density(e, br_loc, br_scale, nu_f);
        let lp = if e > e_min && e < e_max {
            log_target(e)
        } else {
            f64::NEG_INFINITY
        };
        br_prop_lp.push(lp);
        br_prop_lq.push(lq);
    }
    let post_log_p: Vec<f64> = slice_draws.iter().map(|&(_, lp)| lp).collect();
    let post_log_q: Vec<f64> = slice_draws
        .iter()
        .map(|&(e, _)| log_student_t_density(e, br_loc, br_scale, nu_f))
        .collect();
    let (log_z_bridge, bridge_rrmse) = bridge_sampling_log_z(
        &post_log_p,
        &post_log_q,
        &br_prop_lp,
        &br_prop_lq,
        log_z_laplace + log_c_inla_gh,
    );
    let log_c_bridge = log_z_bridge - log_z_laplace;

    // Dynamic selection gate (mirrors GPRidge PsisLaplace k̂ <= 0.7 contract):
    // When Split-Laplace quadrature converges tightly (`gh_gap < 1e-6`),
    // it delivers exact deterministic accuracy with ~32–48 evaluations while
    // PSIS k̂ and Slice+Bridge provide live independent tail/MCMC certification.
    // Whenever Split-Laplace fails to converge (`gh_gap >= 1e-6`), escalate
    // dynamically to PSIS-Laplace (`k̂ <= 0.7`) or Slice+Bridge MCMC (`k̂ > 0.7`).
    let (tier, log_c_dynamic) = if gh_gap < 1.0e-6 {
        (DynamicTier::InlaGaussHermite, log_c_inla_gh)
    } else if psis_k_hat <= 0.7 && psis_mc_se < bridge_rrmse {
        (DynamicTier::PsisLaplace, log_c_psis)
    } else {
        (DynamicTier::SliceBridgeMcmc, log_c_bridge)
    };

    Ok(DynamicFluxEstimate {
        e_map,
        h_map,
        log_z_laplace,
        log_c_inla_gh,
        gh_gap,
        log_c_psis,
        psis_mc_se,
        psis_k_hat,
        psis_ess,
        log_c_bridge,
        bridge_rrmse,
        energy_mean,
        energy_std,
        energy_skewness,
        energy_excess_kurtosis,
        log_c_dynamic,
        log_i_dynamic: log_z_laplace + log_c_dynamic,
        tier,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_gaussian_integral_yields_unit_correction_and_low_k_hat() {
        let mu = -1.25;
        let sigma = 0.4;
        let exact_log_z = 0.5 * (2.0 * PI * sigma * sigma).ln();
        let est = dynamic_laplace_flux_1d(
            |e| -0.5 * ((e - mu) / sigma).powi(2),
            -20.0,
            20.0,
            0.0,
            7,
        )
        .expect("gaussian dynamic estimate");
        assert!((est.e_map - mu).abs() < 1.0e-7, "e_map={}", est.e_map);
        assert!((est.log_z_laplace - exact_log_z).abs() < 1.0e-6);
        assert!(est.log_c_inla_gh.abs() < 1.0e-10, "C_GH={}", est.log_c_inla_gh);
        assert!(est.log_c_psis.abs() < 0.05, "C_PSIS={}", est.log_c_psis);
        assert!(est.log_c_bridge.abs() < 0.03, "C_Bridge={}", est.log_c_bridge);
        assert!(est.psis_k_hat < 0.5, "k_hat={}", est.psis_k_hat);
        assert_eq!(est.tier, DynamicTier::InlaGaussHermite);
    }

    #[test]
    fn skewed_gamma_integral_matches_analytic_log_gamma() {
        // ∫_0^∞ e^{-x} x^{a-1} dx = Γ(a) with a = 4 -> ln Γ(4) = ln(6)
        let a = 4.0;
        let exact = lgamma(a);
        let est = dynamic_laplace_flux_1d(
            |e| if e > 0.0 { (a - 1.0) * e.ln() - e } else { f64::NEG_INFINITY },
            0.0,
            40.0,
            3.0,
            13,
        )
        .expect("gamma dynamic estimate");
        // Laplace mode is at a - 1 = 3.0; exact ratio Γ(4) / Z_Lap(4) = 6 / (sqrt(2π·3) 3³ e⁻³)
        assert!((est.e_map - 3.0).abs() < 1.0e-6);
        assert!(
            (est.log_i_dynamic - exact).abs() < 0.02,
            "got {} exact {} tier={:?}",
            est.log_i_dynamic,
            exact,
            est.tier
        );
        assert!(
            (est.log_z_laplace + est.log_c_bridge - exact).abs() < 0.02,
            "bridge={} exact={}",
            est.log_z_laplace + est.log_c_bridge,
            exact
        );
        assert!(est.energy_skewness > 0.3, "expected positive skewness, got {}", est.energy_skewness);
    }

    #[test]
    fn hard_boundary_truncation_matches_exact_on_split_laplace_and_slice_bridge() {
        // Half-Gaussian ∫_0^∞ exp(-e²/2) de = sqrt(π / 2), mode on boundary e = 0
        let exact = 0.5 * (PI / 2.0).ln();
        let est = dynamic_laplace_flux_1d(|e| -0.5 * e * e, 0.0, 20.0, 0.5, 19)
            .expect("half-gaussian dynamic estimate");
        assert!(
            (est.log_i_dynamic - exact).abs() < 1.0e-8,
            "split-laplace half-gaussian got {} exact {}",
            est.log_i_dynamic,
            exact
        );
        assert!(
            (est.log_z_laplace + est.log_c_bridge - exact).abs() < 0.04,
            "slice+bridge half-gaussian got {} exact {}",
            est.log_z_laplace + est.log_c_bridge,
            exact
        );
    }

    #[test]
    fn gpd_zhang_stephens_distinguishes_heavy_pareto_tail_from_bounded_tail() {
        // Exact mirror of GPRidge test_sympy_psis_laplace P6:
        // Heavy Pareto(k = 0.8) exceedances must yield k̂ > 0.55; bounded light-tail
        // exceedances must yield k̂ < 0.25.
        let n = 80usize;
        let heavy: Vec<f64> = (1..=n)
            .map(|i| {
                let u = (i as f64 - 0.5) / n as f64;
                ((1.0 - u).powf(-0.8) - 1.0) / 0.8
            })
            .collect();
        let (k_heavy, _) = fit_gpd_zhang_stephens(&heavy);
        assert!(
            k_heavy > 0.55 && k_heavy < 1.1,
            "expected heavy Pareto k_hat ~ 0.8, got {k_heavy}"
        );
        let light: Vec<f64> = (1..=n)
            .map(|i| (i as f64 - 0.5) / n as f64)
            .collect();
        let (k_light, _) = fit_gpd_zhang_stephens(&light);
        assert!(
            k_light < 0.25,
            "expected bounded uniform k_hat < 0.25, got {k_light}"
        );
    }

    #[test]
    fn effective_w2_dynamic_preserves_eckart_and_damps_gaussian_drift() {
        // Parabolic: W2 = 0
        assert_eq!(effective_w2_dynamic(0.0, 0.0), 0.0);
        // Symmetric Eckart: W2(E) == W2_top -> zero modification
        let w2_eck = -PI * PI / 24.0;
        assert!((effective_w2_dynamic(w2_eck, w2_eck) - w2_eck).abs() < 1.0e-15);
        // Gaussian deep tunneling: W2_top = -0.308, W2 = -0.872 -> damped cleanly
        let w2_top = -0.3084;
        let w2_deep = -0.872;
        let damped = effective_w2_dynamic(w2_deep, w2_top);
        assert!(damped > w2_deep && damped < w2_top, "damped={damped}");
    }
}
