//! A soft mode integrated whole instead of expanded about its Gaussian.
//!
//! Near a crossover the smallest fluctuation eigenvalue of the orbit passes
//! through zero, and the Gaussian width of that mode diverges. Splitting the
//! fluctuation into a soft direction `u` and hard directions `y` with
//! positive Hessian `H_h`, the hard modes relax to `y*(u) = −½ H_h⁻¹ C_h[u,u]
//! + O(u³)` (Lyapunov–Schmidt), and the reduced action along `u` carries the
//! effective quartic
//!
//! ```text
//! Q_eff[u⁴] = Q[u⁴] − 3 C_h[u,u]ᵀ H_h⁻¹ C_h[u,u],
//! ```
//!
//! not the bare one. For a pair of soft modes related by a rotation, the
//! cosine and sine of the first Matsubara harmonic at the crossover, the
//! reduced action is `a r²/2 + b r⁴/4` and its integral over the plane is
//!
//! ```text
//! ∫ exp[−(a r²/2 + b r⁴/4)/ħ] d²x = π √(πħ/b) erfcx(a / (2 √(bħ))),
//! ```
//!
//! finite through `a = 0` and continued to `a < 0`. With `r ~ ħ^{1/4}` near
//! `a = 0`, sextic and octic terms of the action enter at relative orders
//! `ħ^{1/2}` and `ħ`, so a fourth-order expansion about the Gaussian is not
//! uniform there; integrating the reduced action whole is.
//!
//! References: N. Berglund and B. Gentz, Markov Process. Relat. Fields 16,
//! 549 (2010), arXiv:0807.1681; H. Schomerus and M. Sieber, J. Phys. A 30,
//! 4537 (1997), arXiv:chao-dyn/9701022.

use crate::{linalg, SiError};
use std::f64::consts::PI;

/// `Q[u⁴] − 3 cᵀ H_h⁻¹ c` with `c = C_h[u,u]` the mixed third derivative
/// `∂³S/∂u∂u∂y_i` and `H_h` the positive hard Hessian (`m × m`).
pub fn effective_quartic(q_uuuu: f64, c: &[f64], h_hard: &[f64]) -> Result<f64, SiError> {
    let m = c.len();
    if h_hard.len() != m * m
        || !q_uuuu.is_finite()
        || c.iter().chain(h_hard).any(|x| !x.is_finite())
    {
        return Err(SiError::value("invalid soft-mode reduction input"));
    }
    if m == 0 {
        return Ok(q_uuuu);
    }
    let w = linalg::eigvalsh(h_hard, m)?;
    if !(w.iter().all(|x| *x > 0.)) {
        return Err(SiError::runtime("the hard Hessian is not positive"));
    }
    let x = linalg::solve(h_hard, m, c)?;
    Ok(q_uuuu - 3. * c.iter().zip(&x).map(|(a, b)| a * b).sum::<f64>())
}

/// `ln erfcx(z)`, `erfcx(z) = exp(z²) erfc(z)`, for every finite `z`.
pub fn ln_erfcx(z: f64) -> Result<f64, SiError> {
    if !z.is_finite() {
        return Err(SiError::value("erfcx argument is not finite"));
    }
    if z < 0. {
        // erfcx(z) = 2 exp(z²) − erfcx(−z), and erfcx(−z) exp(−z²) ≤ 1.
        let rest = (-z * z + ln_erfcx(-z)?).exp();
        return Ok(z * z + (2. - rest).ln());
    }
    // erfc stays a normal number to z = 25, where its subnormal range is
    // still far away; past that the series is accurate to rounding.
    if z < 25. {
        let e = libm::erfc(z);
        if e > 0. {
            return Ok(z * z + e.ln());
        }
    }
    // Asymptotic series 1/(z√π) Σ (−1)^k (2k−1)!!/(2z²)^k, stopped at its
    // smallest term; for z ≥ 25 that term is below 1e-270.
    let x = 1. / (2. * z * z);
    let (mut term, mut sum) = (1., 1.);
    for k in 1..40 {
        let next = -term * (2 * k - 1) as f64 * x;
        if next.abs() >= term.abs() || next == 0. {
            break;
        }
        term = next;
        sum += term;
    }
    Ok(sum.ln() - (z * PI.sqrt()).ln())
}

/// `ln ∫ exp[−(a r²/2 + b r⁴/4)/ħ] d²x` for `b > 0` and `ħ > 0`.
pub fn ln_radial_quartic(a: f64, b: f64, hbar: f64) -> Result<f64, SiError> {
    if !(b > 0. && hbar > 0. && a.is_finite() && b.is_finite() && hbar.is_finite()) {
        return Err(SiError::value(
            "the radial quartic needs b > 0 and hbar > 0",
        ));
    }
    let z = a / (2. * (b * hbar).sqrt());
    Ok(PI.ln() + 0.5 * (PI * hbar / b).ln() + ln_erfcx(z)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad_radial(a: f64, b: f64, hbar: f64) -> f64 {
        // π ∫_0^∞ exp[−(a v/2 + b v²/4)/ħ] dv by Simpson's rule on a long
        // grid; the integrand is smooth and decays like exp(−b v²/4ħ).
        let vmax = (a.abs() / b) * 4. + 40. * (hbar / b).sqrt() + 1.;
        let n = 400_000;
        let h = vmax / n as f64;
        let mut s = 0.;
        for i in 0..=n {
            let v = i as f64 * h;
            let w = if i == 0 || i == n {
                1.
            } else if i % 2 == 1 {
                4.
            } else {
                2.
            };
            s += w * (-(a * v / 2. + b * v * v / 4.) / hbar).exp();
        }
        PI * s * h / 3.
    }

    #[test]
    fn the_radial_integral_matches_quadrature_through_the_crossover() {
        for (a, b, hbar) in [
            (2.0, 0.5, 0.1),
            (0.0, 0.5, 0.1),
            (-0.4, 0.5, 0.1),
            (0.3, 3.0, 0.02),
        ] {
            let got = ln_radial_quartic(a, b, hbar).unwrap();
            let want = quad_radial(a, b, hbar).ln();
            assert!((got - want).abs() < 1e-9, "{a} {b} {hbar}: {got} {want}");
        }
        // Deep on the stable side it is the Gaussian 2πħ/a.
        let g = ln_radial_quartic(50.0, 0.5, 0.01).unwrap();
        assert!((g - (2. * PI * 0.01 / 50.0).ln()).abs() < 1e-3);
    }

    #[test]
    fn ln_erfcx_is_continuous_across_its_branches() {
        for z in [-3.0, -0.5, 0.0, 0.5, 10.0, 26.4, 26.5, 1e3] {
            let v = ln_erfcx(z).unwrap();
            assert!(v.is_finite());
            if z.abs() < 20. {
                let direct = (z * z).exp() * libm::erfc(z);
                assert!((v - direct.ln()).abs() < 1e-12, "{z}");
            }
        }
        let lo = ln_erfcx(25.0 - 1e-9).unwrap();
        let hi = ln_erfcx(25.0 + 1e-9).unwrap();
        assert!((lo - hi).abs() < 1e-8);
    }

    #[test]
    fn relaxing_the_hard_modes_lowers_the_quartic() {
        // S(u, y) = ½ yᵀHy + ½ u² cᵀy + q u⁴/24: minimizing over y leaves
        // q u⁴/24 − u⁴ cᵀH⁻¹c/8 exactly.
        let h = [2.0, 0.3, 0.3, 1.0];
        let c = [0.7, -0.4];
        let q = 1.3;
        let eff = effective_quartic(q, &c, &h).unwrap();
        let x = linalg::solve(&h, 2, &c).unwrap();
        let relaxed = q / 24. - (c[0] * x[0] + c[1] * x[1]) / 8.;
        assert!((eff / 24. - relaxed).abs() < 1e-14);
        assert!(effective_quartic(q, &c, &[1.0, 0.0, 0.0, -1.0]).is_err());
    }
}
