//! Fluctuation jet from exact line jets of the surface.
//!
//! A field is a set of points `x_j`, directions `ψ_j` and weights `w_j`.
//! Its jet is the contraction
//!
//! ```text
//! J_k = Σ_j w_j D^k V(x_j)[ψ_j, …, ψ_j],
//! ```
//!
//! with a kinetic term added to `J_2`. One point with weight one is the
//! static jet along one direction. The nodes of a closed orbit with weights
//! `β / n` give the action of a fluctuation held along `ψ_j`, with the
//! orbit integral replaced by that node sum; the jet is of the node sum.
//!
//! Each `D^k V(x_j)[ψ_j^k] = k! c_k` comes from [`Pes::taylor_jet`], an
//! interval enclosure of the exact Taylor coefficient. Nothing is
//! differenced. A surface without an exact jet is refused.

use maryada::{EnclosureOps, Interval, IntervalOps};

use crate::cbe::saddle_modes;
use crate::error::SiError;
use crate::pes::Pes;
use crate::resurgence::{Refusal, Series, SeriesEnd};

fn exact(value: f64) -> Interval {
    Interval::new(value, value)
}

/// Points, directions and weights of the contraction, `n × d` row-major.
#[derive(Debug, Clone, Copy)]
pub struct JetField<'a> {
    pub points: &'a [f64],
    pub directions: &'a [f64],
    pub weights: &'a [f64],
    pub d: usize,
}

/// `J_0, …, J_N` of a field and the expansion parameter `ε` of `exp(-J(q)/ε)`.
#[derive(Debug, Clone)]
pub struct FluctuationJet {
    /// `derivatives[k]` encloses `J_k`. `J_2` includes the kinetic term.
    pub derivatives: Vec<Interval>,
    pub epsilon: f64,
}

/// The contracted jet of `field` through `order`.
pub fn fluctuation_jet<P: Pes>(
    pes: &mut P,
    field: &JetField<'_>,
    kinetic: Interval,
    epsilon: f64,
    order: usize,
) -> Result<FluctuationJet, Refusal> {
    let d = field.d;
    let n = field.weights.len();
    if d == 0 || n == 0 || field.points.len() != n * d || field.directions.len() != n * d {
        return Err(SiError::value("jet field shape").into());
    }
    if order < 2 {
        return Err(SiError::value("the jet needs the curvature, order 2").into());
    }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(SiError::value("the expansion parameter ε must be positive").into());
    }
    if field.weights.iter().any(|value| !value.is_finite())
        || field.points.iter().any(|value| !value.is_finite())
        || field.directions.iter().any(|value| !value.is_finite())
        || !kinetic.is_bounded()
    {
        return Err(SiError::value("a fluctuation jet coefficient is not finite").into());
    }
    let mut factorials = vec![Interval::ONE];
    for k in 1..=order {
        factorials.push(factorials[k - 1] * exact(k as f64));
    }
    let mut derivatives = vec![Interval::ZERO; order + 1];
    for (j, weight) in field.weights.iter().enumerate() {
        let x = &field.points[j * d..(j + 1) * d];
        let psi = &field.directions[j * d..(j + 1) * d];
        let jet = pes.taylor_jet(x, psi, order)?;
        if jet.len() != order + 1 {
            return Err(SiError::runtime("the surface returned a jet of the wrong length").into());
        }
        for (k, c) in jet.iter().enumerate() {
            derivatives[k] += exact(*weight) * factorials[k] * *c;
        }
    }
    derivatives[2] += kinetic;
    if derivatives.iter().any(|term| !term.is_bounded()) {
        return Err(SiError::value("a fluctuation jet coefficient is not finite").into());
    }
    Ok(FluctuationJet {
        derivatives,
        epsilon,
    })
}

fn is_zero(value: Interval) -> bool {
    value.inf() == 0.0 && value.sup() == 0.0
}

impl Series {
    /// `Γ_0 = 1, Γ_1, …` of the jet's single-coordinate integral.
    ///
    /// With `q = sqrt(ε) s`, `(J(q) - J_2 q² / 2) / ε = Σ_j t^j a_j s^{j+2}`,
    /// `t = sqrt(ε)`, `a_j = J_{j+2} / (j+2)!`. Writing `P_n(s)` for the
    /// coefficient of `t^n` in the exponential of minus that sum,
    /// `P_n = -(1/n) Σ_j j a_j s^{j+2} P_{n-j}`, and
    /// `Γ_n = ε^n Σ_m [s^m] P_{2n} (m-1)!! / J_2^{m/2}` over even `m`.
    /// `Γ_n` is a polynomial in the `J_k / J_2^{k/2}` with even total power
    /// of the odd `J_k`, the same rational function of `J_2` on both sides
    /// of zero; at a barrier top it is the series of the integral rotated
    /// onto the imaginary axis.
    ///
    /// `Γ_n` needs `J_3, …, J_{2n+2}`. The series ends at the first `n` for
    /// which a needed `J_k` is past the jet, or encloses zero without being
    /// exactly zero, or for which `Γ_n` itself encloses zero.
    pub fn from_jet(jet: &FluctuationJet) -> Result<Self, Refusal> {
        let lambda = match jet.derivatives.get(2) {
            Some(lambda) => *lambda,
            None => return Err(SiError::value("the jet has no curvature").into()),
        };
        if lambda.contains(0.0) {
            return Err(Refusal::Curvature { lambda });
        }
        let epsilon = exact(jet.epsilon);
        let mut coefficients = vec![Interval::ONE];
        let mut a = vec![Interval::ZERO];
        let mut factorial = exact(2.0);
        let mut p: Vec<Vec<Interval>> = vec![vec![Interval::ONE]];
        let mut odd_factorials = vec![Interval::ONE];
        let mut index = 1usize;
        let end = loop {
            let mut stop = None;
            for k in [2 * index + 1, 2 * index + 2] {
                let value = match jet.derivatives.get(k) {
                    Some(value) => *value,
                    None => {
                        stop = Some(SeriesEnd::Jet { order: k });
                        break;
                    }
                };
                if value.contains(0.0) && !is_zero(value) {
                    stop = Some(SeriesEnd::JetSign { order: k, value });
                    break;
                }
                factorial *= exact(k as f64);
                a.push(value / factorial);
            }
            if let Some(stop) = stop {
                break stop;
            }
            for n in [2 * index - 1, 2 * index] {
                let mut row = vec![Interval::ZERO; 3 * n + 1];
                for j in 1..=n {
                    let factor = exact(-(j as f64)) * a[j];
                    for (m, value) in p[n - j].iter().enumerate() {
                        row[m + j + 2] += factor * *value;
                    }
                }
                let n_exact = exact(n as f64);
                for value in &mut row {
                    *value /= n_exact;
                }
                p.push(row);
            }
            let row = &p[2 * index];
            while 2 * odd_factorials.len() < row.len() {
                let m = 2 * odd_factorials.len();
                let last = odd_factorials[odd_factorials.len() - 1];
                odd_factorials.push(last * exact((m - 1) as f64));
            }
            let mut sum = Interval::ZERO;
            for (half, value) in row.iter().step_by(2).enumerate() {
                sum += *value * odd_factorials[half] / lambda.pown(half as i32);
            }
            let gamma = sum * epsilon.pown(index as i32);
            if gamma.contains(0.0) {
                break SeriesEnd::GammaSign {
                    index,
                    value: gamma,
                };
            }
            coefficients.push(gamma);
            index += 1;
        };
        Ok(Series { coefficients, end })
    }
}

/// The saddle vibration of `rank` in ascending mass-weighted curvature.
///
/// Rank 0 is the reaction coordinate. The direction is the mass-weighted
/// eigenvector `e` as a Cartesian displacement `e_i / sqrt(m_i)`, so that
/// `Σ m_i ψ_i² = 1`. The spectrum is the Lanczos spectrum of the saddle
/// with the Eckart rigid motions projected out when `motion` asks for them.
pub fn saddle_vibration<P: Pes>(
    pes: &mut P,
    x: &[f64],
    masses: &[f64],
    motion: crate::spectral::ExternalMotion,
    rank: usize,
) -> Result<(f64, Vec<f64>), SiError> {
    let modes = saddle_modes(pes, x, masses, motion)?;
    let mut order: Vec<usize> = (0..modes.values.len()).collect();
    order.sort_by(|left, right| modes.values[*left].total_cmp(&modes.values[*right]));
    let chosen = match order.get(rank) {
        Some(chosen) => *chosen,
        None => {
            return Err(SiError::value(
                "the saddle has fewer vibrations than the rank",
            ))
        }
    };
    let direction = modes.vectors[chosen]
        .iter()
        .zip(masses)
        .map(|(component, mass)| component / mass.sqrt())
        .collect();
    Ok((modes.values[chosen], direction))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::{Pes, PesDeriv, TaylorRefusal};

    struct Flat;

    impl Pes for Flat {
        fn evaluate(&mut self, _xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn taylor_jet(
            &mut self,
            _x: &[f64],
            _v: &[f64],
            order: usize,
        ) -> Result<Vec<Interval>, TaylorRefusal> {
            Ok(vec![Interval::ZERO; order + 1])
        }
    }

    fn field<'a>(weights: &'a [f64]) -> JetField<'a> {
        JetField {
            points: &[0.0],
            directions: &[1.0],
            weights,
            d: 1,
        }
    }

    #[test]
    fn an_infinite_expansion_parameter_is_not_a_fluctuation_jet() {
        let err = fluctuation_jet(&mut Flat, &field(&[1.0]), Interval::ZERO, f64::INFINITY, 2)
            .expect_err("infinite ε");
        assert!(matches!(err, Refusal::Surface(SiError::Value(_))));
    }

    #[test]
    fn a_non_finite_weight_is_not_a_fluctuation_jet() {
        let err = fluctuation_jet(&mut Flat, &field(&[f64::NAN]), Interval::ZERO, 1.0, 2)
            .expect_err("NaN weight");
        assert!(matches!(err, Refusal::Surface(SiError::Value(_))));
    }
}
