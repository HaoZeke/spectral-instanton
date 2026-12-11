//! Validated radii-polynomial orbit certification and dual-weighted residual
//! (DWR) output-specific action and log-prefactor corrections.
//!
//! Given an approximate stationary orbit with residual `r = ∇S(x)`, projected
//! Hessian `H = ∇²S(x)`, and preconditioner `B ≈ H⁻¹`, the radii-polynomial
//! contraction theorem (van den Berg & Queirolo, 2021) certifies a unique
//! stationary point `x_*` inside the ball `‖x_* − x‖ ≤ ρ` whenever
//!
//! ```text
//! Y + Z ρ + ½ L ρ² ≤ ρ   and   Z + L ρ < 1,
//! ```
//!
//! where `Y ≥ ‖B r‖`, `Z ≥ ‖I − B H‖`, and `L` bounds the Lipschitz constant
//! of `B ∇²S` on the ball.
//!
//! Using the same Newton step `d = −H⁻¹ r`, output-specific DWR corrections
//! (Becker & Rannacher, 2001) improve the action and log-prefactor from the
//! unperturbed values `(S, A)` to
//!
//! ```text
//! S_corr = S − ½ rᵀ H⁻¹ r,      A_corr = A + ∇Aᵀ d,
//! ```
//!
//! with rigorous error enclosures (`Δ = ‖H⁻¹‖ M ρ² / 2`):
//!
//! ```text
//! |S_* − S_corr| ≤ M ρ³ / 6 + ‖H‖ Δ² / 2,
//! |A_* − A_corr| ≤ ‖∇A‖ Δ + L_A ρ² / 2,
//! ```
//!
//! where `M` is the Hessian Lipschitz constant and `L_A` bounds `‖∇²A‖`.
//!
//! References:
//! - J. B. van den Berg and E. Queirolo, J. Comput. Dyn. 8, 59 (2021),
//!   doi:10.3934/jcd.2021004.
//! - R. Becker and R. Rannacher, Acta Numerica 10, 1 (2001),
//!   doi:10.1017/S0962492901000010.

use crate::error::SiError;
use crate::linalg;

/// Certified existence and uniqueness ball from the quadratic radii polynomial
/// `p(ρ) = ½ L ρ² − (1 − Z) ρ + Y ≤ 0`, `Z + L ρ < 1`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadiiCert {
    /// Residual defect bound `Y ≥ ‖B r‖`.
    pub y_bound: f64,
    /// Preconditioner defect bound `Z ≥ ‖I − B H‖`.
    pub z_bound: f64,
    /// Preconditioned Hessian Lipschitz constant `L`.
    pub lip_l: f64,
    /// Smallest certified existence radius `ρ_min` (`‖x_* − x‖ ≤ ρ_min`).
    pub rho_min: f64,
    /// Largest certified uniqueness radius `ρ_max` (`x_*` is unique in `B(x, ρ_max)`).
    pub rho_max: f64,
    /// Contraction factor `Z + L ρ_min < 1` at the existence radius.
    pub contraction: f64,
}

/// Solve the quadratic radii-polynomial certificate
/// `Y + Z ρ + ½ L ρ² ≤ ρ` with `Z + L ρ < 1`.
///
/// Refuses when `Z ≥ 1` or the discriminant `(1 − Z)² − 2 L Y` is non-positive
/// (so no strict contraction ball exists).
pub fn certify_radii_polynomial(
    y_bound: f64,
    z_bound: f64,
    lip_l: f64,
) -> Result<RadiiCert, SiError> {
    if !(y_bound.is_finite()
        && z_bound.is_finite()
        && lip_l.is_finite()
        && y_bound >= 0.0
        && z_bound >= 0.0
        && lip_l >= 0.0)
    {
        return Err(SiError::value(
            "radii polynomial requires finite non-negative (Y, Z, L)",
        ));
    }
    if z_bound >= 1.0 {
        return Err(SiError::runtime(
            "radii polynomial failed: Z >= 1 precludes contraction",
        ));
    }
    let margin = 1.0 - z_bound;
    if lip_l == 0.0 {
        let rho_min = y_bound / margin;
        return Ok(RadiiCert {
            y_bound,
            z_bound,
            lip_l,
            rho_min,
            rho_max: f64::INFINITY,
            contraction: z_bound,
        });
    }
    let disc = margin * margin - 2.0 * lip_l * y_bound;
    if disc <= 0.0 {
        return Err(SiError::runtime(
            "radii polynomial failed: discriminant (1 - Z)^2 - 2 L Y <= 0",
        ));
    }
    let s = disc.sqrt();
    // Numerically stable smaller root: 2 Y / (margin + sqrt(disc)).
    let rho_min = if y_bound == 0.0 {
        0.0
    } else {
        (2.0 * y_bound) / (margin + s)
    };
    let rho_max = (margin + s) / lip_l;
    let contraction = z_bound + lip_l * rho_min;
    if contraction >= 1.0 {
        return Err(SiError::runtime(
            "radii polynomial failed: contraction Z + L rho >= 1",
        ));
    }
    Ok(RadiiCert {
        y_bound,
        z_bound,
        lip_l,
        rho_min,
        rho_max,
        contraction,
    })
}

/// Output-specific DWR corrections and rigorous error enclosures for the action
/// `S_*` and log-prefactor `A_*` at the certified stationary point `x_*`.
#[derive(Debug, Clone, PartialEq)]
pub struct DwrCorrection {
    /// Newton displacement `d = −H⁻¹ r`.
    pub newton_step: Vec<f64>,
    /// Output-corrected action `S_corr = S − ½ rᵀ H⁻¹ r`.
    pub s_corr: f64,
    /// Output-corrected log-prefactor `A_corr = A + ∇Aᵀ d`.
    pub a_corr: f64,
    /// `‖H‖₂` (spectral norm of the Hessian at `x`).
    pub hess_norm: f64,
    /// `‖H⁻¹‖₂` (spectral norm of the inverse Hessian at `x`).
    pub inv_hess_norm: f64,
    /// Quadratic Newton remainder `Δ = ‖H⁻¹‖₂ M ρ² / 2` bounding `‖(x_* − x) − d‖₂`.
    pub delta: f64,
    /// Rigorous upper bound `|S_* − S_corr| ≤ M ρ³ / 6 + ‖H‖₂ Δ² / 2`.
    pub s_error_bound: f64,
    /// Rigorous upper bound `|A_* − A_corr| ≤ ‖∇A‖₂ Δ + L_A ρ² / 2`.
    pub a_error_bound: f64,
}

/// Compute DWR output-specific corrections `(S_corr, A_corr)` and their
/// deterministic error bounds from the residual `r = ∇S(x)`, symmetric
/// non-singular Hessian `H = ∇²S(x)` (`n × n`), log-prefactor gradient `∇A(x)`,
/// Lipschitz bounds `(M, L_A)`, and certified orbit radius `ρ`.
#[allow(clippy::too_many_arguments)]
pub fn dwr_output_correction(
    s0: f64,
    a0: f64,
    r: &[f64],
    h: &[f64],
    grad_a: &[f64],
    hess_lip_m: f64,
    grad_a_lip_la: f64,
    rho: f64,
) -> Result<DwrCorrection, SiError> {
    let n = r.len();
    if n == 0
        || h.len() != n * n
        || grad_a.len() != n
        || !s0.is_finite()
        || !a0.is_finite()
        || !hess_lip_m.is_finite()
        || hess_lip_m < 0.0
        || !grad_a_lip_la.is_finite()
        || grad_a_lip_la < 0.0
        || !rho.is_finite()
        || rho < 0.0
        || r.iter().chain(h).chain(grad_a).any(|x| !x.is_finite())
    {
        return Err(SiError::value("invalid DWR correction inputs"));
    }
    let evals = linalg::eigvalsh(h, n)?;
    let hess_norm = evals.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
    let gap = evals.iter().fold(f64::INFINITY, |acc, x| acc.min(x.abs()));
    if !gap.is_finite() || gap <= 1e-14 * hess_norm.max(1.0) {
        return Err(SiError::runtime(
            "DWR correction requires a non-singular Hessian",
        ));
    }
    let inv_hess_norm = 1.0 / gap;
    let h_inv_r = linalg::solve(h, n, r)?;
    let newton_step: Vec<f64> = h_inv_r.iter().map(|&v| -v).collect();
    let r_hinv_r: f64 = r.iter().zip(&h_inv_r).map(|(ri, hi)| ri * hi).sum();
    let s_corr = s0 - 0.5 * r_hinv_r;
    let ga_dot_d: f64 = grad_a.iter().zip(&newton_step).map(|(g, d)| g * d).sum();
    let a_corr = a0 + ga_dot_d;
    let grad_a_norm = grad_a.iter().map(|g| g * g).sum::<f64>().sqrt();

    let delta = 0.5 * inv_hess_norm * hess_lip_m * rho * rho;
    let s_error_bound = (hess_lip_m * rho.powi(3)) / 6.0 + 0.5 * hess_norm * delta * delta;
    let a_error_bound = grad_a_norm * delta + 0.5 * grad_a_lip_la * rho * rho;

    Ok(DwrCorrection {
        newton_step,
        s_corr,
        a_corr,
        hess_norm,
        inv_hess_norm,
        delta,
        s_error_bound,
        a_error_bound,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Coupled 2D anharmonic saddle action with an exact stationary point `x_*`:
    /// S(x) = -0.6 x0^2 + 1.4 x1^2 + 0.15 x0^3 + 0.25 x0 x1^2 - 0.12 x0 + 0.18 x1.
    /// Log-prefactor A(x) = -0.5 ln |det ∇²S(x)| (exact determinant amplitude).
    fn action_2d(x: [f64; 2]) -> (f64, [f64; 2], [f64; 4], f64, [f64; 2]) {
        let (x0, x1) = (x[0], x[1]);
        let s = -0.6 * x0 * x0 + 1.4 * x1 * x1 + 0.15 * x0.powi(3) + 0.25 * x0 * x1 * x1
            - 0.12 * x0
            + 0.18 * x1;
        let g = [
            -1.2 * x0 + 0.45 * x0 * x0 + 0.25 * x1 * x1 - 0.12,
            2.8 * x1 + 0.5 * x0 * x1 + 0.18,
        ];
        let h00 = -1.2 + 0.9 * x0;
        let h01 = 0.5 * x1;
        let h11 = 2.8 + 0.5 * x0;
        let h = [h00, h01, h01, h11];
        // A(x) = -0.5 ln |h00 h11 - h01^2|.
        let det = h00 * h11 - h01 * h01;
        let a = -0.5 * det.abs().ln();
        // d(det)/dx0 = 0.9 h11 + 0.5 h00, d(det)/dx1 = -2 h01 * 0.5 = -h01.
        let ddet_0 = 0.9 * h11 + 0.5 * h00;
        let ddet_1 = -h01;
        let grad_a = [-0.5 * ddet_0 / det, -0.5 * ddet_1 / det];
        (s, g, h, a, grad_a)
    }

    #[test]
    fn radii_polynomial_and_dwr_bounds_certify_coupled_saddle_orbit() {
        // Solve exact stationary point x_* to machine precision by Newton's method.
        let mut x_star = [0.0, 0.0];
        for _ in 0..30 {
            let (_, g, h, _, _) = action_2d(x_star);
            let step = linalg::solve(&h, 2, &g).unwrap();
            x_star[0] -= step[0];
            x_star[1] -= step[1];
        }
        let (s_star, g_star, _, a_star, _) = action_2d(x_star);
        assert!(g_star[0].abs() < 1e-14 && g_star[1].abs() < 1e-14);

        // Perturbed approximate orbit x = x_* + δx with ‖δx‖ ~ 1e-2.
        let x = [x_star[0] + 0.008, x_star[1] - 0.006];
        let true_dist = ((x[0] - x_star[0]).powi(2) + (x[1] - x_star[1]).powi(2)).sqrt();
        let (s0, r, h, a0, grad_a) = action_2d(x);

        // Exact inverse B = H(x)^{-1} => Z = 0, Y = ‖H(x)^{-1} r‖₂.
        let h_inv_r = linalg::solve(&h, 2, &r).unwrap();
        let y_bound = (h_inv_r[0] * h_inv_r[0] + h_inv_r[1] * h_inv_r[1]).sqrt();
        // Hessian derivative tensor is constant:
        // ∂H/∂x0 = diag(0.9, 0.5), ∂H/∂x1 = [[0, 0.5], [0.5, 0]] => M ≤ sqrt(0.9^2 + 0.5^2) < 1.1.
        let hess_lip_m = 1.1;
        let evals = linalg::eigvalsh(&h, 2).unwrap();
        let inv_h_norm = 1.0 / evals.iter().fold(f64::INFINITY, |acc, v| acc.min(v.abs()));
        let lip_l = inv_h_norm * hess_lip_m;

        let cert = certify_radii_polynomial(y_bound, 0.0, lip_l).unwrap();
        assert!(true_dist <= cert.rho_min, "{true_dist} > {}", cert.rho_min);
        assert!(cert.contraction < 1.0);
        assert!(cert.rho_min < cert.rho_max);

        // Bound ‖∇²A‖ on the ball conservatively by L_A = 1.0.
        let dwr =
            dwr_output_correction(s0, a0, &r, &h, &grad_a, hess_lip_m, 1.0, cert.rho_min).unwrap();
        let raw_s_err = (s_star - s0).abs();
        let corr_s_err = (s_star - dwr.s_corr).abs();
        let raw_a_err = (a_star - a0).abs();
        let corr_a_err = (a_star - dwr.a_corr).abs();

        // Output correction dramatically beats raw S0 and A0 and obeys its rigorous bounds.
        assert!(corr_s_err < 2e-2 * raw_s_err, "{corr_s_err} vs {raw_s_err}");
        assert!(corr_a_err < 5e-2 * raw_a_err, "{corr_a_err} vs {raw_a_err}");
        assert!(
            corr_s_err <= dwr.s_error_bound,
            "S error {corr_s_err} > bound {}",
            dwr.s_error_bound
        );
        assert!(
            corr_a_err <= dwr.a_error_bound,
            "A error {corr_a_err} > bound {}",
            dwr.a_error_bound
        );
    }

    #[test]
    fn radii_polynomial_refuses_non_contractive_inputs() {
        assert!(certify_radii_polynomial(0.1, 1.0, 1.0).is_err());
        assert!(certify_radii_polynomial(0.5, 0.2, 2.0).is_err());
    }
}
