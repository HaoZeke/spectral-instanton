//! Rigorous MPFR arithmetic for the CoupledWell Chebyshev HVP path.
//!
//! Every arithmetic and transcendental endpoint is an MPFR evaluation through
//! `rug`, with an explicit rounding direction. The caller supplies the
//! precision. Constructors refuse a precision below two bits or above
//! 1_048_576 bits. They also refuse a Chebyshev degree above that same limit.
//!
//! # Integration assumptions
//!
//! * [`ChirpedCosineOrbit::coeff`] is the finite, coordinate-major-within-mode
//!   array used by `chirp`: `coeff[2 * k + axis]` multiplies `cos(k φ)`.
//! * The Chebyshev variable is `u = 2 τ / (β/2) - 1`, hence
//!   `θ = π(u + 1)/2` on the half period.  The period itself is unnecessary.
//! * [`sample_coupled_well_hvp`] evaluates the closed-form Hessian of
//!   `doublewell::CoupledWell` in this module.
//! * Callers should retain the returned intervals until their final outward
//!   conversion.  [`MpfrInterval::bounds_f64`] performs that conversion.
//! * The Bernstein bound supplied to [`bernstein_remainder`] must already be
//!   a proof of the Hessian norm on the requested ellipse.  This module does
//!   not infer that analytic bound from real-axis samples.

use rug::float::{Constant, Round};
use rug::Float;

pub use crate::mpfr_error::{MpfrChebError, MAX_CHEBYSHEV_DEGREE, MAX_PRECISION, MIN_PRECISION};

/// MPFR context shared by all values in one certificate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MpfrContext {
    precision: u32,
}

impl MpfrContext {
    /// Construct a context at the requested MPFR precision.
    pub fn new(precision: u32) -> Result<Self, MpfrChebError> {
        if precision < MIN_PRECISION {
            return Err(MpfrChebError::Precision {
                bits: precision,
                required: MIN_PRECISION,
            });
        }
        if precision > MAX_PRECISION {
            return Err(MpfrChebError::Precision {
                bits: precision,
                required: MAX_PRECISION,
            });
        }
        Ok(Self { precision })
    }

    /// MPFR precision in bits.
    pub fn precision(self) -> u32 {
        self.precision
    }

    /// An interval containing the supplied binary64 value.
    ///
    /// A binary64 value has a 53-bit significand.
    /// At 53 bits or more, the interval is the exact point.
    /// Below 53 bits the value may not be representable.
    /// The endpoints are rounded outward, so the value stays enclosed.
    pub fn exact_f64(self, value: f64) -> Result<MpfrInterval, MpfrChebError> {
        if !value.is_finite() {
            return Err(MpfrChebError::Domain("an MPFR input is not finite"));
        }
        let (lower, _) = Float::with_val_round(self.precision, value, Round::Down);
        let (upper, _) = Float::with_val_round(self.precision, value, Round::Up);
        owned(lower, upper)
    }

    /// An interval containing the integer, with the same outward rounding as
    /// [`Self::exact_f64`]. A short `precision` widens the interval past the integer.
    pub(crate) fn exact_usize(self, value: usize) -> Result<MpfrInterval, MpfrChebError> {
        let (lower, _) = Float::with_val_round(self.precision, value, Round::Down);
        let (upper, _) = Float::with_val_round(self.precision, value, Round::Up);
        owned(lower, upper)
    }

    /// An interval containing π.
    pub fn pi(self) -> Result<MpfrInterval, MpfrChebError> {
        let (lower, _) = Float::with_val_round(self.precision, Constant::Pi, Round::Down);
        let (upper, _) = Float::with_val_round(self.precision, Constant::Pi, Round::Up);
        owned(lower, upper)
    }
}

/// A closed MPFR interval with outward-rounded endpoints.
#[derive(Clone, Debug)]
pub struct MpfrInterval {
    lower: Float,
    upper: Float,
}

impl MpfrInterval {
    /// Construct a closed interval from MPFR endpoints at one precision.
    pub fn from_bounds(lower: Float, upper: Float) -> Result<Self, MpfrChebError> {
        if lower.prec() < MIN_PRECISION || upper.prec() < MIN_PRECISION {
            return Err(MpfrChebError::Precision {
                bits: lower.prec().min(upper.prec()),
                required: MIN_PRECISION,
            });
        }
        if lower.prec() > MAX_PRECISION || upper.prec() > MAX_PRECISION {
            return Err(MpfrChebError::Precision {
                bits: lower.prec().max(upper.prec()),
                required: MAX_PRECISION,
            });
        }
        if lower.prec() != upper.prec() {
            return Err(MpfrChebError::Precision {
                bits: lower.prec().min(upper.prec()),
                required: lower.prec().max(upper.prec()),
            });
        }
        if !lower.is_finite() || !upper.is_finite() || lower > upper {
            return Err(MpfrChebError::Domain(
                "MPFR interval endpoints are not finite and ordered",
            ));
        }
        Ok(Self { lower, upper })
    }

    /// Lower MPFR endpoint.
    pub fn lower(&self) -> &Float {
        &self.lower
    }

    /// Upper MPFR endpoint.
    pub fn upper(&self) -> &Float {
        &self.upper
    }

    /// Precision carried by this interval.
    pub fn precision(&self) -> u32 {
        self.lower.prec()
    }

    /// Whether `value` belongs to this interval exactly as an MPFR value.
    pub fn contains_f64(&self, value: f64) -> bool {
        value.is_finite() && self.lower <= value && self.upper >= value
    }

    /// Convert both endpoints to binary64 with outward rounding.
    pub fn bounds_f64(&self) -> Result<(f64, f64), MpfrChebError> {
        let lower = self.lower.to_f64_round(Round::Down);
        let upper = self.upper.to_f64_round(Round::Up);
        if !lower.is_finite() || !upper.is_finite() {
            return Err(MpfrChebError::Indeterminate(
                "an MPFR endpoint is outside the binary64 range",
            ));
        }
        Ok((lower, upper))
    }

    /// Convert this interval to midpoint-radius ball form.
    pub fn to_ball(&self) -> Result<MpfrBall, MpfrChebError> {
        let precision = self.precision();
        // Downward rounding leaves the computed centre inside [lower, upper]:
        // 2*lower is itself representable and no greater than lower+upper.
        let (sum, _) = Float::with_val_round(precision, &self.lower + &self.upper, Round::Down);
        let (center, _) = Float::with_val_round(precision, sum / 2, Round::Down);
        let (left, _) = Float::with_val_round(precision, &center - &self.lower, Round::Up);
        let (right, _) = Float::with_val_round(precision, &self.upper - &center, Round::Up);
        if !left.is_finite() || !right.is_finite() {
            return Err(MpfrChebError::Indeterminate(NON_FINITE_ENDPOINT));
        }
        let radius = if left >= right { left } else { right };
        if !center.is_finite() || !radius.is_finite() || radius < 0 {
            return Err(MpfrChebError::Indeterminate(NON_FINITE_ENDPOINT));
        }
        Ok(MpfrBall { center, radius })
    }

    /// Outward-rounded interval addition.
    pub fn add(&self, rhs: &Self) -> Result<Self, MpfrChebError> {
        let precision = common_precision(self, rhs)?;
        let (lower, _) = Float::with_val_round(precision, &self.lower + &rhs.lower, Round::Down);
        let (upper, _) = Float::with_val_round(precision, &self.upper + &rhs.upper, Round::Up);
        owned(lower, upper)
    }

    /// Outward-rounded interval subtraction.
    pub fn sub(&self, rhs: &Self) -> Result<Self, MpfrChebError> {
        let precision = common_precision(self, rhs)?;
        let (lower, _) = Float::with_val_round(precision, &self.lower - &rhs.upper, Round::Down);
        let (upper, _) = Float::with_val_round(precision, &self.upper - &rhs.lower, Round::Up);
        owned(lower, upper)
    }

    /// Outward-rounded interval negation.
    pub fn neg(&self) -> Result<Self, MpfrChebError> {
        let precision = self.precision();
        let (lower, _) = Float::with_val_round(precision, -&self.upper, Round::Down);
        let (upper, _) = Float::with_val_round(precision, -&self.lower, Round::Up);
        owned(lower, upper)
    }

    /// Outward-rounded interval multiplication.
    pub fn mul(&self, rhs: &Self) -> Result<Self, MpfrChebError> {
        let precision = common_precision(self, rhs)?;
        self.mul_at(rhs, precision)
    }

    /// Multiplication at a precision the caller has already established as
    /// the precision of both operands.
    fn mul_at(&self, rhs: &Self, precision: u32) -> Result<Self, MpfrChebError> {
        let down = [
            Float::with_val_round(precision, &self.lower * &rhs.lower, Round::Down).0,
            Float::with_val_round(precision, &self.lower * &rhs.upper, Round::Down).0,
            Float::with_val_round(precision, &self.upper * &rhs.lower, Round::Down).0,
            Float::with_val_round(precision, &self.upper * &rhs.upper, Round::Down).0,
        ];
        let up = [
            Float::with_val_round(precision, &self.lower * &rhs.lower, Round::Up).0,
            Float::with_val_round(precision, &self.lower * &rhs.upper, Round::Up).0,
            Float::with_val_round(precision, &self.upper * &rhs.lower, Round::Up).0,
            Float::with_val_round(precision, &self.upper * &rhs.upper, Round::Up).0,
        ];
        owned(min_float(down)?, max_float(up)?)
    }

    /// Outward-rounded interval division.
    pub fn div(&self, rhs: &Self) -> Result<Self, MpfrChebError> {
        let precision = common_precision(self, rhs)?;
        if rhs.lower <= 0 && rhs.upper >= 0 {
            return Err(MpfrChebError::Indeterminate(
                "division by an interval containing zero",
            ));
        }
        let down = [
            Float::with_val_round(precision, &self.lower / &rhs.lower, Round::Down).0,
            Float::with_val_round(precision, &self.lower / &rhs.upper, Round::Down).0,
            Float::with_val_round(precision, &self.upper / &rhs.lower, Round::Down).0,
            Float::with_val_round(precision, &self.upper / &rhs.upper, Round::Down).0,
        ];
        let up = [
            Float::with_val_round(precision, &self.lower / &rhs.lower, Round::Up).0,
            Float::with_val_round(precision, &self.lower / &rhs.upper, Round::Up).0,
            Float::with_val_round(precision, &self.upper / &rhs.lower, Round::Up).0,
            Float::with_val_round(precision, &self.upper / &rhs.upper, Round::Up).0,
        ];
        owned(min_float(down)?, max_float(up)?)
    }

    /// Outward-rounded square root of a nonnegative interval.
    pub fn sqrt(&self) -> Result<Self, MpfrChebError> {
        if self.lower < 0 {
            return Err(MpfrChebError::Domain(
                "square root requires a nonnegative interval",
            ));
        }
        let precision = self.precision();
        let (lower, _) = Float::with_val_round(precision, self.lower.sqrt_ref(), Round::Down);
        let (upper, _) = Float::with_val_round(precision, self.upper.sqrt_ref(), Round::Up);
        owned(lower, upper)
    }

    /// Outward-rounded square, retaining the exact zero lower endpoint when
    /// the interval straddles zero.
    pub fn square(&self) -> Result<Self, MpfrChebError> {
        let precision = self.precision();
        if self.lower <= 0 && self.upper >= 0 {
            let lower = Float::with_val(precision, 0);
            let lower_abs = Float::with_val(precision, -&self.lower);
            if !lower_abs.is_finite() {
                return Err(MpfrChebError::Indeterminate(NON_FINITE_ENDPOINT));
            }
            let magnitude = if lower_abs >= self.upper {
                lower_abs
            } else {
                self.upper.clone()
            };
            let (upper, _) = Float::with_val_round(precision, &magnitude * &magnitude, Round::Up);
            owned(lower, upper)
        } else {
            self.mul_at(self, precision)
        }
    }

    /// Outward-rounded absolute value.
    pub fn abs(&self) -> Result<Self, MpfrChebError> {
        let precision = self.precision();
        if self.lower <= 0 && self.upper >= 0 {
            let lower = Float::with_val(precision, 0);
            let lower_abs = Float::with_val(precision, -&self.lower);
            if !lower_abs.is_finite() {
                return Err(MpfrChebError::Indeterminate(NON_FINITE_ENDPOINT));
            }
            let upper = if lower_abs >= self.upper {
                lower_abs
            } else {
                self.upper.clone()
            };
            owned(lower, upper)
        } else if self.upper < 0 {
            self.neg()
        } else {
            owned(self.lower.clone(), self.upper.clone())
        }
    }

    /// Outward-rounded natural logarithm of a positive interval.
    pub fn ln(&self) -> Result<Self, MpfrChebError> {
        if self.lower <= 0 {
            return Err(MpfrChebError::Domain(
                "logarithm requires a positive interval",
            ));
        }
        let precision = self.precision();
        let (lower, _) = Float::with_val_round(precision, self.lower.ln_ref(), Round::Down);
        let (upper, _) = Float::with_val_round(precision, self.upper.ln_ref(), Round::Up);
        owned(lower, upper)
    }

    /// Outward-rounded inverse hyperbolic sine.
    pub fn asinh(&self) -> Result<Self, MpfrChebError> {
        let precision = self.precision();
        let (lower, _) = Float::with_val_round(precision, self.lower.asinh_ref(), Round::Down);
        let (upper, _) = Float::with_val_round(precision, self.upper.asinh_ref(), Round::Up);
        owned(lower, upper)
    }

    /// Outward-rounded arccosine for an interval contained in `[-1, 1]`.
    pub fn acos(&self) -> Result<Self, MpfrChebError> {
        if self.lower < -1 || self.upper > 1 {
            return Err(MpfrChebError::Domain(
                "arccos requires an interval contained in [-1, 1]",
            ));
        }
        let precision = self.precision();
        let (lower, _) = Float::with_val_round(precision, self.upper.acos_ref(), Round::Down);
        let (upper, _) = Float::with_val_round(precision, self.lower.acos_ref(), Round::Up);
        owned(lower, upper)
    }

    /// Rigorous cosine enclosure based on `|cos x - cos c| <= |x-c|`.
    ///
    /// This formula is valid on the whole real line.
    /// It therefore needs no range-reduction branch or tuned proximity test.
    pub fn cos(&self) -> Result<Self, MpfrChebError> {
        let precision = self.precision();
        // The lower endpoint is an exact member of the interval.  Using it
        // as the Lipschitz centre avoids any assumption about midpoint
        // rounding.
        let center = self.lower.clone();
        let (radius, _) = Float::with_val_round(precision, &self.upper - &self.lower, Round::Up);
        if !radius.is_finite() {
            return Err(MpfrChebError::Indeterminate(NON_FINITE_ENDPOINT));
        }
        let (cos_lower, _) = Float::with_val_round(precision, center.cos_ref(), Round::Down);
        let (cos_upper, _) = Float::with_val_round(precision, center.cos_ref(), Round::Up);
        let (lower, _) = Float::with_val_round(precision, &cos_lower - &radius, Round::Down);
        let (upper, _) = Float::with_val_round(precision, &cos_upper + &radius, Round::Up);
        owned(lower, upper)
    }
}

/// Midpoint-radius MPFR ball.
#[derive(Clone, Debug)]
pub struct MpfrBall {
    center: Float,
    radius: Float,
}

impl MpfrBall {
    /// Ball midpoint.
    pub fn center(&self) -> &Float {
        &self.center
    }

    /// Nonnegative outward-rounded ball radius.
    pub fn radius(&self) -> &Float {
        &self.radius
    }

    /// Convert the ball to a closed outward-rounded interval.
    pub fn to_interval(&self) -> Result<MpfrInterval, MpfrChebError> {
        if !self.center.is_finite() || !self.radius.is_finite() || self.radius < 0 {
            return Err(MpfrChebError::Indeterminate(NON_FINITE_ENDPOINT));
        }
        let precision = self.center.prec();
        let (lower, _) = Float::with_val_round(precision, &self.center - &self.radius, Round::Down);
        let (upper, _) = Float::with_val_round(precision, &self.center + &self.radius, Round::Up);
        owned(lower, upper)
    }
}

const NON_FINITE_ENDPOINT: &str = "an MPFR interval operation produced a non-finite endpoint";

fn owned(lower: Float, upper: Float) -> Result<MpfrInterval, MpfrChebError> {
    if !lower.is_finite() || !upper.is_finite() || lower > upper {
        return Err(MpfrChebError::Indeterminate(NON_FINITE_ENDPOINT));
    }
    Ok(MpfrInterval { lower, upper })
}

fn common_precision(lhs: &MpfrInterval, rhs: &MpfrInterval) -> Result<u32, MpfrChebError> {
    if lhs.precision() != rhs.precision() {
        return Err(MpfrChebError::Precision {
            bits: lhs.precision().min(rhs.precision()),
            required: lhs.precision().max(rhs.precision()),
        });
    }
    Ok(lhs.precision())
}

fn min_float(values: [Float; 4]) -> Result<Float, MpfrChebError> {
    let mut result = values[0].clone();
    if !result.is_finite() {
        return Err(MpfrChebError::Indeterminate(NON_FINITE_ENDPOINT));
    }
    for value in values.into_iter().skip(1) {
        if !value.is_finite() {
            return Err(MpfrChebError::Indeterminate(NON_FINITE_ENDPOINT));
        }
        if value < result {
            result = value;
        }
    }
    Ok(result)
}

fn max_float(values: [Float; 4]) -> Result<Float, MpfrChebError> {
    let mut result = values[0].clone();
    if !result.is_finite() {
        return Err(MpfrChebError::Indeterminate(NON_FINITE_ENDPOINT));
    }
    for value in values.into_iter().skip(1) {
        if !value.is_finite() {
            return Err(MpfrChebError::Indeterminate(NON_FINITE_ENDPOINT));
        }
        if value > result {
            result = value;
        }
    }
    Ok(result)
}

/// Finite two-coordinate chirped-cosine orbit.
#[derive(Clone, Copy, Debug)]
pub struct ChirpedCosineOrbit<'a> {
    /// `2 * k_count` coefficients, with the coordinate index varying fastest.
    pub coeff: &'a [f64],
    /// Number of finite cosine modes, including mode zero.
    pub k_count: usize,
    /// Kink centre `θ*` in `(0, π)`.
    pub theta_star: f64,
    /// Positive chirp width in `cos θ`.
    pub sigma: f64,
}

impl ChirpedCosineOrbit<'_> {
    fn validate(&self) -> Result<(), MpfrChebError> {
        let expected = self.k_count.checked_mul(2).ok_or(MpfrChebError::Dimension(
            "the chirped-cosine coefficient length overflowed",
        ))?;
        if self.k_count == 0 || self.coeff.len() != expected {
            return Err(MpfrChebError::Dimension(
                "a CoupledWell orbit needs two coordinates in every finite mode",
            ));
        }
        if self.coeff.iter().any(|value| !value.is_finite()) {
            return Err(MpfrChebError::Domain(
                "a chirped-cosine coefficient is not finite",
            ));
        }
        if !(self.theta_star > 0.0
            && self.theta_star < std::f64::consts::PI
            && self.theta_star.is_finite())
        {
            return Err(MpfrChebError::Domain(
                "the chirp centre must be finite and inside (0, pi)",
            ));
        }
        if !(self.sigma > 0.0 && self.sigma.is_finite()) {
            return Err(MpfrChebError::Domain(
                "the chirp width must be positive and finite",
            ));
        }
        Ok(())
    }
}

/// Parameters of the analytic two-coordinate CoupledWell potential.
#[derive(Clone, Copy, Debug)]
pub struct CoupledWellSpec {
    /// Positive well height.
    v0: f64,
}

impl CoupledWellSpec {
    /// Construct a positive finite CoupledWell energy scale.
    pub fn new(v0: f64) -> Result<Self, MpfrChebError> {
        if !(v0 > 0.0 && v0.is_finite()) {
            return Err(MpfrChebError::Domain(
                "the CoupledWell energy scale must be positive and finite",
            ));
        }
        Ok(Self { v0 })
    }

    /// Positive well height.
    pub fn v0(self) -> f64 {
        self.v0
    }
}

/// One rigorously enclosed CoupledWell Lobatto node.
#[derive(Clone, Debug)]
pub struct CoupledWellNode {
    /// Chebyshev coordinate `cos(j π/n)`.
    pub u: MpfrInterval,
    /// Physical half-period angle `π(u + 1)/2`.
    pub theta: MpfrInterval,
    /// Chirped cosine angle.
    pub phi: MpfrInterval,
    /// Two-coordinate orbit geometry.
    pub geometry: [MpfrInterval; 2],
}

/// Generate degree-`degree` Chebyshev-Lobatto nodes and the finite orbit on
/// those nodes.
pub fn coupled_well_lobatto_nodes(
    context: MpfrContext,
    degree: usize,
    orbit: &ChirpedCosineOrbit<'_>,
) -> Result<Vec<CoupledWellNode>, MpfrChebError> {
    if degree == 0 {
        return Err(MpfrChebError::Domain(
            "a Lobatto interpolant requires positive degree",
        ));
    }
    if degree > MAX_CHEBYSHEV_DEGREE {
        return Err(MpfrChebError::Domain(
            "the Chebyshev degree exceeds 1048576",
        ));
    }
    orbit.validate()?;
    let count = degree.checked_add(1).ok_or(MpfrChebError::Dimension(
        "the Lobatto node count overflowed",
    ))?;
    let one = context.exact_f64(1.0)?;
    let two = context.exact_f64(2.0)?;
    let pi = context.pi()?;
    let denominator = context.exact_usize(degree)?;
    let mut nodes = Vec::with_capacity(count);
    for j in 0..=degree {
        let u = if j == 0 {
            one.clone()
        } else if j == degree {
            context.exact_f64(-1.0)?
        } else {
            pi.mul(&context.exact_usize(j)?)?.div(&denominator)?.cos()?
        };
        let theta = if j == 0 {
            pi.clone()
        } else if j == degree {
            context.exact_f64(0.0)?
        } else {
            pi.mul(&u.add(&one)?)?.div(&two)?
        };
        let phi = chirp_forward(context, &theta, orbit, j == degree, j == 0)?;
        let geometry = finite_orbit(context, &phi, orbit)?;
        nodes.push(CoupledWellNode {
            u,
            theta,
            phi,
            geometry,
        });
    }
    Ok(nodes)
}

fn chirp_forward(
    context: MpfrContext,
    theta: &MpfrInterval,
    orbit: &ChirpedCosineOrbit<'_>,
    at_zero: bool,
    at_pi: bool,
) -> Result<MpfrInterval, MpfrChebError> {
    if at_zero {
        return context.exact_f64(0.0);
    }
    if at_pi {
        return context.pi();
    }
    let sigma = context.exact_f64(orbit.sigma)?;
    let theta_star = context.exact_f64(orbit.theta_star)?;
    let u_star = theta_star.cos()?;
    let one = context.exact_f64(1.0)?;
    let two = context.exact_f64(2.0)?;
    let s_plus = one.sub(&u_star)?.div(&sigma)?.asinh()?;
    let s_minus = one.neg()?.sub(&u_star)?.div(&sigma)?.asinh()?;
    let s = theta.cos()?.sub(&u_star)?.div(&sigma)?.asinh()?;
    let numerator = two.mul(&s)?.sub(&s_plus)?.sub(&s_minus)?;
    let denominator = s_plus.sub(&s_minus)?;
    numerator.div(&denominator)?.acos()
}

fn finite_orbit(
    context: MpfrContext,
    phi: &MpfrInterval,
    orbit: &ChirpedCosineOrbit<'_>,
) -> Result<[MpfrInterval; 2], MpfrChebError> {
    let zero = context.exact_f64(0.0)?;
    let one = context.exact_f64(1.0)?;
    let mut geometry = [zero.clone(), zero];
    for k in 0..orbit.k_count {
        let basis = if k == 0 {
            one.clone()
        } else {
            phi.mul(&context.exact_usize(k)?)?.cos()?
        };
        for (axis, coordinate) in geometry.iter_mut().enumerate() {
            let coefficient = context.exact_f64(orbit.coeff[2 * k + axis])?;
            *coordinate = coordinate.add(&coefficient.mul(&basis)?)?;
        }
    }
    Ok(geometry)
}

fn coupled_well_hvp(
    context: MpfrContext,
    well: CoupledWellSpec,
    geometry: &[MpfrInterval; 2],
    direction: &[MpfrInterval; 2],
) -> Result<[MpfrInterval; 2], MpfrChebError> {
    let v0 = context.exact_f64(well.v0)?;
    let x0 = context.exact_f64(5.0)?.mul(&v0.sqrt()?)?;
    let alpha = context.exact_f64(1.0)?.div(&x0)?;
    let spring = context.exact_f64(8.0)?.mul(&v0)?.div(&x0.mul(&x0)?)?;
    let u = geometry[0].div(&x0)?;
    let u2 = u.mul(&u)?;
    let base = context.exact_f64(4.0)?.mul(&v0)?.div(&x0.mul(&x0)?)?.mul(
        &context
            .exact_f64(3.0)?
            .mul(&u2)?
            .sub(&context.exact_f64(1.0)?)?,
    )?;
    let x2 = geometry[0].mul(&geometry[0])?;
    let transverse = geometry[1].sub(&alpha.mul(&x2)?)?;
    let dp_dx = context.exact_f64(-2.0)?.mul(&alpha)?.mul(&geometry[0])?;
    let hxx = base.add(
        &spring.mul(
            &dp_dx
                .mul(&dp_dx)?
                .sub(&context.exact_f64(2.0)?.mul(&alpha)?.mul(&transverse)?)?,
        )?,
    )?;
    let hxy = spring.mul(&dp_dx)?;
    let first = hxx.mul(&direction[0])?.add(&hxy.mul(&direction[1])?)?;
    let second = hxy.mul(&direction[0])?.add(&spring.mul(&direction[1])?)?;
    Ok([first, second])
}

/// Sampled, interval-valued HVP interpolant on CoupledWell Lobatto nodes.
#[derive(Clone, Debug)]
pub struct CoupledWellHvpInterpolant {
    precision: u32,
    degree: usize,
    nodes: Vec<MpfrInterval>,
    values: Vec<[MpfrInterval; 2]>,
}

impl CoupledWellHvpInterpolant {
    /// Polynomial degree.
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Rigorous node intervals.
    pub fn nodes(&self) -> &[MpfrInterval] {
        &self.nodes
    }

    /// Rigorous closed-form HVP samples.
    pub fn samples(&self) -> &[[MpfrInterval; 2]] {
        &self.values
    }

    /// Return the HVP sample at a Lobatto node.
    pub fn sample_at_node(&self, index: usize) -> Result<&[MpfrInterval; 2], MpfrChebError> {
        self.values.get(index).ok_or(MpfrChebError::Dimension(
            "the Lobatto sample index is out of range",
        ))
    }

    /// Evaluate the Lobatto interpolant by the first barycentric formula.
    ///
    /// The argument must be proved disjoint from every node interval.
    /// The denominator must be proved not to contain zero.
    /// Certification is refused otherwise. Use [`Self::sample_at_node`] at a node.
    pub fn evaluate(&self, argument: &MpfrInterval) -> Result<[MpfrInterval; 2], MpfrChebError> {
        if argument.precision() != self.precision {
            return Err(MpfrChebError::Precision {
                bits: argument.precision().min(self.precision),
                required: argument.precision().max(self.precision),
            });
        }
        let context = MpfrContext::new(self.precision)?;
        let zero = context.exact_f64(0.0)?;
        let mut overlapping = None;
        for (index, node) in self.nodes.iter().enumerate() {
            let difference = argument.sub(node)?;
            if difference.lower <= 0 && difference.upper >= 0 {
                if overlapping.is_some() {
                    return Err(MpfrChebError::Indeterminate(
                        "the barycentric argument overlaps multiple Lobatto node intervals",
                    ));
                }
                overlapping = Some(index);
            }
        }
        if let Some(index) = overlapping {
            // Multiply the first barycentric formula by `x - x_j`.
            // This is the same polynomial identity with its removable pole cancelled.
            // The identity stays regular on an interval that contains node `j`.
            // Evaluation stays on this identity.
            let node = &self.nodes[index];
            let displacement = argument.sub(node)?;
            let sign = if index % 2 == 0 { 1.0 } else { -1.0 };
            let endpoint = if index == 0 || index == self.degree {
                0.5
            } else {
                1.0
            };
            let central_weight = context.exact_f64(sign * endpoint)?;
            let mut numerator = [
                central_weight.mul(&self.values[index][0])?,
                central_weight.mul(&self.values[index][1])?,
            ];
            let mut denominator = central_weight;
            for (other, (other_node, value)) in self.nodes.iter().zip(&self.values).enumerate() {
                if other == index {
                    continue;
                }
                let sign = if other % 2 == 0 { 1.0 } else { -1.0 };
                let endpoint = if other == 0 || other == self.degree {
                    0.5
                } else {
                    1.0
                };
                let weight = context.exact_f64(sign * endpoint)?;
                let difference = argument.sub(other_node)?;
                if difference.lower <= 0 && difference.upper >= 0 {
                    return Err(MpfrChebError::Indeterminate(
                        "the recentered barycentric denominator overlaps another node",
                    ));
                }
                let term = displacement.mul(&weight.div(&difference)?)?;
                denominator = denominator.add(&term)?;
                for axis in 0..2 {
                    numerator[axis] = numerator[axis].add(&term.mul(&value[axis])?)?;
                }
            }
            if denominator.lower <= 0 && denominator.upper >= 0 {
                return Err(MpfrChebError::Indeterminate(
                    "the recentered barycentric denominator interval contains zero",
                ));
            }
            return Ok([
                numerator[0].div(&denominator)?,
                numerator[1].div(&denominator)?,
            ]);
        }
        let mut numerator = [zero.clone(), zero.clone()];
        let mut denominator = zero;
        for (j, (node, value)) in self.nodes.iter().zip(&self.values).enumerate() {
            let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
            let endpoint = if j == 0 || j == self.degree { 0.5 } else { 1.0 };
            let weight = context.exact_f64(sign * endpoint)?;
            let difference = argument.sub(node)?;
            let term = weight.div(&difference)?;
            denominator = denominator.add(&term)?;
            for axis in 0..2 {
                numerator[axis] = numerator[axis].add(&term.mul(&value[axis])?)?;
            }
        }
        if denominator.lower <= 0 && denominator.upper >= 0 {
            return Err(MpfrChebError::Indeterminate(
                "the barycentric denominator interval contains zero",
            ));
        }
        Ok([
            numerator[0].div(&denominator)?,
            numerator[1].div(&denominator)?,
        ])
    }

    /// Evaluate at a certified exact algebraic Lobatto node or use the
    /// barycentric identity away from every node.
    pub fn evaluate_including_exact_nodes(
        &self,
        argument: &MpfrInterval,
    ) -> Result<[MpfrInterval; 2], MpfrChebError> {
        if argument.lower == argument.upper {
            if argument.lower == 1 {
                return Ok(self.values[0].clone());
            }
            if argument.lower == -1 {
                return Ok(self.values[self.degree].clone());
            }
            if self.degree % 2 == 0 && argument.lower == 0 {
                return Ok(self.values[self.degree / 2].clone());
            }
        }
        self.evaluate(argument)
    }

    /// Evaluate at an exact finite binary64 Chebyshev coordinate.
    pub fn evaluate_f64(&self, argument: f64) -> Result<[MpfrInterval; 2], MpfrChebError> {
        self.evaluate(&MpfrContext::new(self.precision)?.exact_f64(argument)?)
    }
}

/// Generate Lobatto nodes and sample the exact analytic CoupledWell HVP.
pub fn sample_coupled_well_hvp(
    context: MpfrContext,
    well: CoupledWellSpec,
    orbit: &ChirpedCosineOrbit<'_>,
    direction: [f64; 2],
    degree: usize,
) -> Result<CoupledWellHvpInterpolant, MpfrChebError> {
    if direction.iter().any(|value| !value.is_finite()) {
        return Err(MpfrChebError::Domain(
            "an HVP direction component is not finite",
        ));
    }
    let nodes = coupled_well_lobatto_nodes(context, degree, orbit)?;
    let direction = [
        context.exact_f64(direction[0])?,
        context.exact_f64(direction[1])?,
    ];
    let mut abscissae = Vec::with_capacity(nodes.len());
    let mut values = Vec::with_capacity(nodes.len());
    for node in nodes {
        values.push(coupled_well_hvp(context, well, &node.geometry, &direction)?);
        abscissae.push(node.u);
    }
    Ok(CoupledWellHvpInterpolant {
        precision: context.precision(),
        degree,
        nodes: abscissae,
        values,
    })
}

/// Rigorous operator-norm Bernstein interpolation remainder
///
/// `4 M ρ^{-degree} / (ρ - 1)`.
///
/// `max_norm` and `rho` are accepted as intervals so a caller can preserve
/// the proof that produced them.  `max_norm` must be nonnegative and `rho`
/// must be strictly greater than one over their complete intervals.
pub fn bernstein_remainder(
    context: MpfrContext,
    max_norm: &MpfrInterval,
    rho: &MpfrInterval,
    degree: usize,
) -> Result<MpfrInterval, MpfrChebError> {
    if max_norm.precision() != context.precision() || rho.precision() != context.precision() {
        let bits = max_norm
            .precision()
            .min(rho.precision())
            .min(context.precision());
        return Err(MpfrChebError::Precision {
            bits,
            required: context.precision(),
        });
    }
    if degree > MAX_CHEBYSHEV_DEGREE {
        return Err(MpfrChebError::Domain(
            "the Chebyshev degree exceeds 1048576",
        ));
    }
    if max_norm.lower < 0 {
        return Err(MpfrChebError::Domain(
            "the Bernstein Hessian bound must be nonnegative",
        ));
    }
    if rho.lower <= 1 {
        return Err(MpfrChebError::Domain(
            "the complete Bernstein rho interval must exceed one",
        ));
    }
    let one = context.exact_f64(1.0)?;
    let mut power = one.clone();
    let mut base = rho.clone();
    let mut exponent = degree;
    while exponent != 0 {
        if exponent & 1 == 1 {
            power = power.mul(&base)?;
        }
        exponent >>= 1;
        if exponent != 0 {
            base = base.mul(&base)?;
        }
    }
    context
        .exact_f64(4.0)?
        .mul(max_norm)?
        .div(&power.mul(&rho.sub(&one)?)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context() -> MpfrContext {
        MpfrContext::new(96).expect("MPFR context")
    }

    fn contains_binary64_rounding(interval: &MpfrInterval, value: f64) -> bool {
        let (lower, upper) = interval.bounds_f64().expect("binary64 bounds");
        lower <= value && value <= upper
    }

    #[test]
    fn mpfr_library_minimum_is_enforced() {
        assert_eq!(
            MpfrContext::new(MIN_PRECISION - 1),
            Err(MpfrChebError::Precision {
                bits: MIN_PRECISION - 1,
                required: MIN_PRECISION,
            })
        );
        assert_eq!(
            MpfrContext::new(MAX_PRECISION + 1),
            Err(MpfrChebError::Precision {
                bits: MAX_PRECISION + 1,
                required: MAX_PRECISION,
            })
        );
        assert!(MpfrContext::new(MAX_PRECISION).is_ok());
    }

    #[test]
    fn interval_and_ball_round_trip_contains_the_source() {
        let context = context();
        let one = context.exact_f64(1.0).expect("one");
        let three = context.exact_f64(3.0).expect("three");
        let third = one.div(&three).expect("one third");
        let interval = third
            .to_ball()
            .expect("ball")
            .to_interval()
            .expect("interval");
        let (lower, upper) = interval.bounds_f64().expect("binary64 bounds");
        assert!(lower <= 1.0 / 3.0 && upper >= 1.0 / 3.0);
        assert!(interval.to_ball().expect("ball").radius() >= &0);
    }

    #[test]
    fn lobatto_nodes_and_chirped_orbit_include_endpoints() {
        let context = context();
        let orbit = ChirpedCosineOrbit {
            coeff: &[0.25, -0.5, 0.75, 0.125],
            k_count: 2,
            theta_star: 1.2,
            sigma: 0.15,
        };
        let nodes = coupled_well_lobatto_nodes(context, 8, &orbit).expect("CoupledWell nodes");
        assert_eq!(nodes.len(), 9);
        assert!(nodes[0].u.contains_f64(1.0));
        assert!(nodes[8].u.contains_f64(-1.0));
        assert!(contains_binary64_rounding(
            &nodes[0].phi,
            std::f64::consts::PI
        ));
        assert!(nodes[8].phi.contains_f64(0.0));
        // q(0) = c0 + c1 and q(pi) = c0 - c1.
        assert!(nodes[8].geometry[0].contains_f64(1.0));
        assert!(nodes[8].geometry[1].contains_f64(-0.375));
        assert!(nodes[0].geometry[0].contains_f64(-0.5));
        assert!(nodes[0].geometry[1].contains_f64(-0.625));
    }

    #[test]
    fn interior_lobatto_phi_matches_the_chirp_map() {
        let context = context();
        let theta_star = 1.2;
        let sigma = 0.15;
        let orbit = ChirpedCosineOrbit {
            coeff: &[0.25, -0.5, 0.75, 0.125],
            k_count: 2,
            theta_star,
            sigma,
        };
        let nodes = coupled_well_lobatto_nodes(context, 8, &orbit).expect("CoupledWell nodes");
        let node = &nodes[4];
        for endpoint in [node.theta.lower(), node.theta.upper()] {
            let image = chirp_phi(endpoint, theta_star, sigma);
            assert!(
                wide(node.phi.lower()) <= image && image <= wide(node.phi.upper()),
                "phi enclosure misses the high-precision image of a theta endpoint"
            );
        }
        let theta_mid = (node.theta.lower().clone() + node.theta.upper().clone()) / 2;
        let image = chirp_phi(&theta_mid, theta_star, sigma);
        assert!(
            wide(node.phi.lower()) <= image && image <= wide(node.phi.upper()),
            "phi enclosure misses the high-precision image of the theta midpoint"
        );
        // The MPFR theta interval excludes the binary64 midpoint of the outward `f64` bounds.
        // Its image is not required to lie in `node.phi`.
        // `ChirpMap::forward` is the production binary64 map.
        // The comparison checks that map against an independent high-precision image of the same binary64 input.
        // The certificate interval keeps the width of the enclosure.
        let (theta_lo, theta_hi) = node.theta.bounds_f64().expect("theta bounds");
        let theta = (theta_lo + theta_hi) * 0.5;
        let map = crate::chirp::ChirpMap::new(theta_star, sigma).expect("chirp map");
        let phi_ref = map.forward(theta).expect("forward");
        let image_f64 = chirp_phi(&Float::with_val(WIDE, theta), theta_star, sigma).to_f64();
        let gap = (phi_ref - image_f64).abs();
        let gap_scale = if phi_ref.abs() > 1.0 {
            phi_ref.abs()
        } else {
            1.0
        };
        assert!(
            gap <= 16.0 * f64::EPSILON * gap_scale,
            "binary64 chirp cross-check {phi_ref} differs from the high-precision image {image_f64} by {gap:e}"
        );
        let (phi_lo, phi_hi) = node.phi.bounds_f64().expect("phi bounds");
        assert!(
            (image_f64 - theta).abs() > 1.0e-2,
            "chirp image {image_f64} sits on theta {theta}"
        );
        assert!(
            phi_hi < theta - 1.0e-3 || phi_lo > theta + 1.0e-3,
            "phi [{phi_lo}, {phi_hi}] meets theta {theta}"
        );
    }

    /// Point evaluation of the chirp formula, independent of the interval code.
    fn chirp_phi(theta: &Float, theta_star: f64, sigma: f64) -> Float {
        let theta = Float::with_val(WIDE, theta);
        let theta_star = Float::with_val(WIDE, theta_star);
        let sigma = Float::with_val(WIDE, sigma);
        let u_star = theta_star.cos();
        let one = Float::with_val(WIDE, 1);
        let s_plus = ((one - u_star.clone()) / sigma.clone()).asinh();
        let s_minus = ((Float::with_val(WIDE, -1) - u_star.clone()) / sigma.clone()).asinh();
        let s = ((theta.cos() - u_star) / sigma).asinh();
        let numerator = Float::with_val(WIDE, 2) * s.clone() - s_plus.clone() - s_minus.clone();
        (numerator / (s_plus - s_minus)).acos()
    }

    #[test]
    fn closed_form_hvp_and_barycentric_constant_are_enclosed() {
        let context = context();
        let orbit = ChirpedCosineOrbit {
            coeff: &[0.0, 0.0],
            k_count: 1,
            theta_star: 1.0,
            sigma: 0.2,
        };
        let interpolant = sample_coupled_well_hvp(
            context,
            CoupledWellSpec::new(1.0).expect("well"),
            &orbit,
            [2.0, -3.0],
            7,
        )
        .expect("closed-form HVP samples");
        // At x=y=0: H = diag(-4/25, 8/25).
        for sample in interpolant.samples() {
            assert!(contains_binary64_rounding(&sample[0], -8.0 / 25.0));
            assert!(contains_binary64_rounding(&sample[1], -24.0 / 25.0));
        }
        let value = interpolant.evaluate_f64(0.137).expect("barycentric HVP");
        assert!(contains_binary64_rounding(&value[0], -8.0 / 25.0));
        assert!(contains_binary64_rounding(&value[1], -24.0 / 25.0));
    }

    #[test]
    fn closed_form_hvp_matches_coupled_well_directional_at_nonzero_geometry() {
        use crate::{CoupledWell, Pes};

        let context = context();
        let geometry = [1.25, -0.3];
        let direction = [0.4, -0.7];
        let interval_geometry = [
            context.exact_f64(geometry[0]).expect("x"),
            context.exact_f64(geometry[1]).expect("y"),
        ];
        let interval_direction = [
            context.exact_f64(direction[0]).expect("vx"),
            context.exact_f64(direction[1]).expect("vy"),
        ];
        let enclosed = coupled_well_hvp(
            context,
            CoupledWellSpec::new(1.0).expect("well"),
            &interval_geometry,
            &interval_direction,
        )
        .expect("interval HVP");
        let truth = coupled_hvp_wide(1.0, geometry[0], geometry[1], direction[0], direction[1]);
        let uncoupled = uncoupled_hxx_wide(1.0, geometry[0]) * Float::with_val(WIDE, direction[0]);
        assert!(
            truth[0] != uncoupled,
            "the alpha coupling left the longitudinal product unchanged"
        );
        for (interval, value) in enclosed.iter().zip(&truth) {
            assert!(
                wide(interval.lower()) <= *value && *value <= wide(interval.upper()),
                "interval misses the high-precision coupled product"
            );
        }
        let mut pes = CoupledWell::new(1.0);
        let reference = pes
            .directional(&geometry, &direction)
            .expect("CoupledWell directional product");
        let roundoff = reference.roundoff();
        for (interval, value) in enclosed.iter().zip(&reference.value) {
            let (lower, upper) = interval.bounds_f64().expect("binary64 bounds");
            assert!(lower - roundoff <= *value && *value <= upper + roundoff);
        }
    }

    /// Closed-form coupled product at high precision, independent of the interval code.
    fn coupled_hvp_wide(v0: f64, x: f64, y: f64, vx: f64, vy: f64) -> [Float; 2] {
        let v0 = Float::with_val(WIDE, v0);
        let x = Float::with_val(WIDE, x);
        let y = Float::with_val(WIDE, y);
        let vx = Float::with_val(WIDE, vx);
        let vy = Float::with_val(WIDE, vy);
        let x0 = Float::with_val(WIDE, 5) * v0.clone().sqrt();
        let u = x.clone() / x0.clone();
        let hess_x = Float::with_val(WIDE, 4) * v0.clone() / x0.clone().square()
            * (Float::with_val(WIDE, 3) * u.square() - 1);
        let alpha = x0.clone().recip();
        let spring = Float::with_val(WIDE, 8) * v0 / x0.square();
        let transverse = y - alpha.clone() * x.clone().square();
        let dp_dx = Float::with_val(WIDE, -2) * alpha.clone() * x;
        let hxx = hess_x
            + spring.clone()
                * (dp_dx.clone().square() + transverse * (Float::with_val(WIDE, -2) * alpha));
        let hxy = spring.clone() * dp_dx;
        [
            hxx * vx.clone() + hxy.clone() * vy.clone(),
            hxy * vx + spring * vy,
        ]
    }

    fn uncoupled_hxx_wide(v0: f64, x: f64) -> Float {
        let v0 = Float::with_val(WIDE, v0);
        let x0 = Float::with_val(WIDE, 5) * v0.clone().sqrt();
        let u = Float::with_val(WIDE, x) / x0.clone();
        Float::with_val(WIDE, 4) * v0 / x0.square() * (Float::with_val(WIDE, 3) * u.square() - 1)
    }

    #[test]
    fn bernstein_remainder_encloses_the_formula() {
        let context = context();
        let max_norm = context.exact_f64(3.0).expect("M");
        let rho = context.exact_f64(2.0).expect("rho");
        let remainder = bernstein_remainder(context, &max_norm, &rho, 10).expect("remainder");
        assert!(remainder.contains_f64(12.0 / 1024.0));
    }

    const WIDE: u32 = 2000;

    fn rounded(bits: u32, value: f64) -> Float {
        Float::with_val(bits, value)
    }

    fn interval(bits: u32, lower: f64, upper: f64) -> MpfrInterval {
        MpfrInterval::from_bounds(rounded(bits, lower), rounded(bits, upper)).expect("interval")
    }

    fn wide(value: &Float) -> Float {
        Float::with_val(WIDE, value)
    }

    fn ulp(value: &Float, bits: u32) -> Float {
        let exponent = value.get_exp().expect("finite nonzero endpoint") - bits as i32;
        Float::with_val(WIDE, Float::i_exp(1, exponent))
    }

    /// `result` must enclose `[low, high]` and be no wider than one unit in
    /// the last place on each side. The endpoints are not representable at
    /// `bits`, so the enclosure must be strict.
    fn assert_outward(name: &str, result: &MpfrInterval, low: &Float, high: &Float, bits: u32) {
        assert!(
            Float::with_val(bits, low) != *low && Float::with_val(bits, high) != *high,
            "{name}: the test data must make both endpoints inexact"
        );
        let lower = wide(result.lower());
        let upper = wide(result.upper());
        assert!(lower < *low, "{name}: lower {lower:?} is not below {low:?}");
        assert!(
            upper > *high,
            "{name}: upper {upper:?} is not above {high:?}"
        );
        assert!(
            Float::with_val(WIDE, low - &lower) <= ulp(low, bits),
            "{name}: lower endpoint is more than one ulp wide"
        );
        assert!(
            Float::with_val(WIDE, &upper - high) <= ulp(high, bits),
            "{name}: upper endpoint is more than one ulp wide"
        );
    }

    fn corners(
        a: &MpfrInterval,
        b: &MpfrInterval,
        f: impl Fn(Float, Float) -> Float,
    ) -> (Float, Float) {
        let values = [
            f(wide(a.lower()), wide(b.lower())),
            f(wide(a.lower()), wide(b.upper())),
            f(wide(a.upper()), wide(b.lower())),
            f(wide(a.upper()), wide(b.upper())),
        ];
        let mut low = values[0].clone();
        let mut high = values[0].clone();
        for value in &values[1..] {
            if *value < low {
                low = value.clone();
            }
            if *value > high {
                high = value.clone();
            }
        }
        (low, high)
    }

    #[test]
    fn binary_interval_operations_round_every_endpoint_outward() {
        let bits = 10;
        let tiny = 2.0_f64.powi(-20);
        let small = [interval(bits, 1.0, 1.125), interval(bits, tiny, 1.5 * tiny)];
        let sum = small[0].add(&small[1]).expect("sum");
        let (low, high) = corners(&small[0], &small[1], |x, y| x + y);
        assert_outward("add", &sum, &low, &high, bits);
        let difference = small[0].sub(&small[1]).expect("difference");
        let (low, high) = corners(&small[0], &small[1], |x, y| x - y);
        assert_outward("sub", &difference, &low, &high, bits);

        let factors = [
            interval(bits, 1.0 + 2.0_f64.powi(-6), 1.0 + 2.0_f64.powi(-5)),
            interval(bits, -(1.0 + 2.0_f64.powi(-7)), 1.0 + 2.0_f64.powi(-6)),
        ];
        let product = factors[0].mul(&factors[1]).expect("product");
        let (low, high) = corners(&factors[0], &factors[1], |x, y| x * y);
        assert_outward("mul", &product, &low, &high, bits);

        for denominator in [interval(bits, 3.0, 5.0), interval(bits, -5.0, -3.0)] {
            let numerator = interval(bits, 1.0, 2.0);
            let quotient = numerator.div(&denominator).expect("quotient");
            let (low, high) = corners(&numerator, &denominator, |x, y| x / y);
            assert_outward("div", &quotient, &low, &high, bits);
        }
    }

    #[test]
    fn unary_interval_functions_round_every_endpoint_outward() {
        let bits = 10;
        let monotone = |name: &str,
                        input: &MpfrInterval,
                        output: &MpfrInterval,
                        f: fn(Float) -> Float,
                        decreasing: bool| {
            let first = f(wide(input.lower()));
            let second = f(wide(input.upper()));
            let (low, high) = if decreasing {
                (second, first)
            } else {
                (first, second)
            };
            assert_outward(name, output, &low, &high, bits);
        };
        let positive = interval(bits, 2.0, 3.0);
        monotone(
            "sqrt",
            &positive,
            &positive.sqrt().expect("sqrt"),
            |x| x.sqrt(),
            false,
        );
        let logarithmic = interval(bits, 3.0, 5.0);
        monotone(
            "ln",
            &logarithmic,
            &logarithmic.ln().expect("ln"),
            |x| x.ln(),
            false,
        );
        let signed = interval(bits, -0.6875, 0.3125);
        monotone(
            "asinh",
            &signed,
            &signed.asinh().expect("asinh"),
            |x| x.asinh(),
            false,
        );
        monotone(
            "acos",
            &signed,
            &signed.acos().expect("acos"),
            |x| x.acos(),
            true,
        );
    }

    #[test]
    fn cosine_enclosure_contains_every_sampled_value() {
        for bits in [10, 53] {
            for (lower, upper) in [
                (0.3125, 0.4375),
                (-1.0, 0.001_953_125),
                (3.0, 3.25),
                (0.0, 7.0),
            ] {
                let x = interval(bits, lower, upper);
                let cosine = x.cos().expect("cosine");
                let low = wide(cosine.lower());
                let high = wide(cosine.upper());
                let start = wide(x.lower());
                let span = Float::with_val(WIDE, wide(x.upper()) - &start);
                for step in 0..=64 {
                    let point =
                        Float::with_val(WIDE, &start + Float::with_val(WIDE, &span * step) / 64);
                    let value = point.clone().cos();
                    assert!(
                        low <= value && value <= high,
                        "bits {bits}: cos {point:?} = {value:?} outside [{low:?}, {high:?}]"
                    );
                }
                let radius = Float::with_val(WIDE, wide(x.upper()) - wide(x.lower()));
                let width = Float::with_val(WIDE, &high - &low);
                assert!(
                    width <= Float::with_val(WIDE, &radius * 2) + Float::with_val(WIDE, 4 * ulp(&Float::with_val(WIDE, 1), bits)),
                    "bits {bits}: cos enclosure of [{lower}, {upper}] is wider than the Lipschitz bound"
                );
            }
        }
    }

    #[test]
    fn cosine_enclosure_is_valid_next_to_a_turning_point_of_the_cosine() {
        // The Lipschitz bound `|cos x - cos c| <= |x - c|` is nearly tight when `sin c = +-1`.
        // Each directed rounding of `cos c` is visible there.
        let half_pi = Float::with_val(WIDE, rug::float::Constant::Pi) / 2;
        let three_half_pi = Float::with_val(WIDE, &half_pi * 3);
        for bits in [6_u32, 8, 10, 12, 16] {
            for centre in [&half_pi, &three_half_pi] {
                let nearest = Float::with_val(bits, centre);
                let grain = Float::with_val(
                    WIDE,
                    Float::i_exp(1, nearest.get_exp().expect("exp") - bits as i32),
                );
                for shift in -3..=3 {
                    let lower = Float::with_val(
                        bits,
                        Float::with_val(WIDE, &nearest + Float::with_val(WIDE, &grain * shift)),
                    );
                    for width in [2.0_f64.powi(-3), 2.0_f64.powi(-4), 2.0_f64.powi(-5)] {
                        let upper = Float::with_val(bits, &lower + width);
                        let x = MpfrInterval::from_bounds(lower.clone(), upper.clone())
                            .expect("interval");
                        let cosine = x.cos().expect("cosine");
                        let low = wide(cosine.lower());
                        let high = wide(cosine.upper());
                        let start = wide(x.lower());
                        let span = Float::with_val(WIDE, wide(x.upper()) - &start);
                        for step in 0..=64 {
                            let point = Float::with_val(
                                WIDE,
                                &start + Float::with_val(WIDE, &span * step) / 64,
                            );
                            let value = point.clone().cos();
                            assert!(
                                low <= value && value <= high,
                                "bits {bits} shift {shift} width {width}: cos {point:?} = {value:?} outside [{low:?}, {high:?}]"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn domain_checks_refuse_exactly_the_undefined_inputs() {
        let bits = 24;
        let numerator = interval(bits, 1.0, 2.0);
        for (lower, upper) in [(0.0, 1.0), (-1.0, 0.0), (-1.0, 1.0), (0.0, 0.0)] {
            assert_eq!(
                numerator.div(&interval(bits, lower, upper)).err(),
                Some(MpfrChebError::Indeterminate(
                    "division by an interval containing zero"
                )),
                "division by [{lower}, {upper}] must be refused"
            );
        }
        let positive = numerator
            .div(&interval(bits, 2.0_f64.powi(-30), 1.0))
            .expect("positive quotient");
        assert!(positive.contains_f64(1.0));
        assert!(positive.contains_f64(2.0_f64.powi(31)));
        let negative = numerator
            .div(&interval(bits, -1.0, -2.0_f64.powi(-30)))
            .expect("negative quotient");
        assert!(negative.contains_f64(-1.0));
        assert!(negative.contains_f64(-(2.0_f64.powi(31))));

        let root = interval(bits, 0.0, 4.0).sqrt().expect("square root");
        assert!(root.contains_f64(0.0));
        assert!(root.contains_f64(2.0));
        assert_eq!(
            interval(bits, -2.0_f64.powi(-30), 4.0).sqrt().err(),
            Some(MpfrChebError::Domain(
                "square root requires a nonnegative interval"
            ))
        );
        let log = interval(bits, 2.0_f64.powi(-30), 1.0)
            .ln()
            .expect("logarithm");
        assert!(log.contains_f64(0.0));
        assert!(log.contains_f64(-30.0 * 2.0_f64.ln()));
        for lower in [0.0, -1.0] {
            assert_eq!(
                interval(bits, lower, 1.0).ln().err(),
                Some(MpfrChebError::Domain(
                    "logarithm requires a positive interval"
                ))
            );
        }
        let angle = interval(bits, -1.0, 1.0).acos().expect("arccos");
        assert!(angle.contains_f64(0.0));
        assert!(angle.contains_f64(std::f64::consts::PI));
        assert_eq!(
            interval(bits, -1.5, 0.0).acos().err(),
            Some(MpfrChebError::Domain(
                "arccos requires an interval contained in [-1, 1]"
            ))
        );
        assert_eq!(
            interval(bits, 0.0, 1.5).acos().err(),
            Some(MpfrChebError::Domain(
                "arccos requires an interval contained in [-1, 1]"
            ))
        );
        assert_eq!(
            MpfrInterval::from_bounds(rounded(bits, 1.0), rounded(bits, 0.5)).err(),
            Some(MpfrChebError::Domain(
                "MPFR interval endpoints are not finite and ordered"
            ))
        );
        assert_eq!(
            MpfrInterval::from_bounds(rounded(bits, 0.5), rounded(bits + 1, 1.0)).err(),
            Some(MpfrChebError::Precision {
                bits,
                required: bits + 1,
            })
        );
        assert_eq!(
            numerator.add(&interval(bits + 1, 1.0, 2.0)).err(),
            Some(MpfrChebError::Precision {
                bits,
                required: bits + 1,
            })
        );
    }

    #[test]
    fn from_bounds_needs_two_bits_and_two_finite_endpoints() {
        assert_eq!(
            MpfrInterval::from_bounds(rounded(1, 0.5), rounded(1, 1.0)).err(),
            Some(MpfrChebError::Precision {
                bits: 1,
                required: MIN_PRECISION,
            })
        );
        let narrowest =
            MpfrInterval::from_bounds(rounded(MIN_PRECISION, 0.5), rounded(MIN_PRECISION, 1.0))
                .expect("two-bit interval");
        assert_eq!(narrowest.precision(), MIN_PRECISION);
        let unbounded = "MPFR interval endpoints are not finite and ordered";
        for (lower, upper) in [
            (f64::NEG_INFINITY, 0.0),
            (0.0, f64::INFINITY),
            (f64::NAN, 0.0),
            (0.0, f64::NAN),
        ] {
            assert_eq!(
                MpfrInterval::from_bounds(rounded(16, lower), rounded(16, upper)).err(),
                Some(MpfrChebError::Domain(unbounded)),
                "[{lower}, {upper}]"
            );
        }
    }

    #[test]
    fn contains_f64_is_closed_and_refuses_values_outside_or_not_finite() {
        let unit = interval(16, 1.0, 2.0);
        for inside in [1.0, 1.5, 2.0] {
            assert!(unit.contains_f64(inside), "{inside}");
        }
        for outside in [0.5, 2.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(!unit.contains_f64(outside), "{outside}");
        }
    }

    #[test]
    fn squares_absolute_values_and_negation_keep_their_signs() {
        let bits = 10;
        let straddling = interval(bits, -3.0, 2.0);
        let square = straddling.square().expect("square");
        assert!(square.lower() == &0 && square.upper() >= &9);
        let absolute = straddling.abs().expect("absolute value");
        assert!(absolute.lower() == &0 && absolute.upper() >= &3);
        let negative = interval(bits, -3.0, -2.0);
        let negative_abs = negative.abs().expect("absolute value");
        assert!(negative_abs.lower() >= &2 && negative_abs.upper() >= &3);
        let positive = interval(bits, 2.0, 3.0);
        let positive_abs = positive.abs().expect("absolute value");
        assert!(positive_abs.lower() <= &2 && positive_abs.upper() >= &3);
        let inexact = interval(bits, 1.0 + 2.0_f64.powi(-9), 1.0 + 3.0 * 2.0_f64.powi(-9));
        let squared = inexact.square().expect("square");
        assert!(wide(squared.lower()) <= Float::with_val(WIDE, wide(inexact.lower()).square()));
        assert!(wide(squared.upper()) >= Float::with_val(WIDE, wide(inexact.upper()).square()));
        let negated = inexact.neg().expect("negation");
        assert!(negated.lower() == &Float::with_val(bits, -inexact.upper()));
        assert!(negated.upper() == &Float::with_val(bits, -inexact.lower()));
        let reflected = straddling.neg().expect("negation");
        assert!(reflected.lower() == &-2 && reflected.upper() == &3);
    }

    #[test]
    fn balls_enclose_their_intervals_and_stay_tight() {
        let bits = 10;
        for (lower, upper) in [
            (1.0, 1.0 + 3.0 * 2.0_f64.powi(-9)),
            (-3.0, 2.0),
            (2.0_f64.powi(-14), 1.0 + 2.0_f64.powi(-9)),
        ] {
            let source = interval(bits, lower, upper);
            let ball = source.to_ball().expect("ball");
            let low = Float::with_val(WIDE, wide(ball.center()) - wide(ball.radius()));
            let high = Float::with_val(WIDE, wide(ball.center()) + wide(ball.radius()));
            assert!(low <= wide(source.lower()) && high >= wide(source.upper()));
            let half = Float::with_val(WIDE, (wide(source.upper()) - wide(source.lower())) / 2);
            let slack = Float::with_val(WIDE, wide(ball.radius()) - &half);
            assert!(
                slack
                    <= Float::with_val(
                        WIDE,
                        4 * ulp(&Float::with_val(WIDE, half.clone() + 1), bits)
                    ),
                "the ball radius of [{lower}, {upper}] is loose by {slack:?}"
            );
            let back = ball.to_interval().expect("interval");
            assert!(back.lower() <= source.lower() && back.upper() >= source.upper());
            let exact_midpoint =
                Float::with_val(WIDE, (wide(source.lower()) + wide(source.upper())) / 2);
            assert!(
                *ball.center() == Float::with_val_round(bits, &exact_midpoint, Round::Down).0,
                "the ball centre of [{lower}, {upper}] is the midpoint rounded down"
            );
            let exact_low = Float::with_val(WIDE, wide(ball.center()) - wide(ball.radius()));
            let exact_high = Float::with_val(WIDE, wide(ball.center()) + wide(ball.radius()));
            assert!(
                wide(back.lower()) <= exact_low && wide(back.upper()) >= exact_high,
                "to_interval must round outward for [{lower}, {upper}]"
            );
            assert!(
                Float::with_val(WIDE, &exact_low - wide(back.lower()))
                    <= ulp(&Float::with_val(WIDE, exact_low.clone().abs() + 1), bits)
                    && Float::with_val(WIDE, wide(back.upper()) - &exact_high)
                        <= ulp(&Float::with_val(WIDE, exact_high.clone().abs() + 1), bits),
                "to_interval is more than one ulp wide for [{lower}, {upper}]"
            );
        }
    }

    #[test]
    fn a_ball_converts_to_the_outward_interval_of_its_exact_endpoints() {
        let bits = 10;
        for (center, radius) in [
            (1.0_f64, 2.0_f64.powi(-20)),
            (-1.0, 3.0 * 2.0_f64.powi(-17)),
            (0.75, 2.0_f64.powi(-12)),
        ] {
            let ball = MpfrBall {
                center: rounded(bits, center),
                radius: rounded(bits, radius),
            };
            let exact_low = Float::with_val(WIDE, wide(ball.center()) - wide(ball.radius()));
            let exact_high = Float::with_val(WIDE, wide(ball.center()) + wide(ball.radius()));
            assert!(
                Float::with_val(bits, &exact_low) != exact_low
                    && Float::with_val(bits, &exact_high) != exact_high,
                "the test ball must have inexact endpoints"
            );
            let interval = ball.to_interval().expect("interval");
            assert!(wide(interval.lower()) < exact_low && wide(interval.upper()) > exact_high);
            assert!(
                Float::with_val(WIDE, &exact_low - wide(interval.lower())) <= ulp(&exact_low, bits)
                    && Float::with_val(WIDE, wide(interval.upper()) - &exact_high)
                        <= ulp(&exact_high, bits)
            );
        }
    }

    #[test]
    fn binary64_inputs_are_enclosed_below_fifty_three_bits_and_exact_above() {
        let third = 1.0_f64 / 3.0;
        let narrow = MpfrContext::new(10).expect("context");
        let enclosure = narrow.exact_f64(third).expect("enclosure");
        assert!(wide(enclosure.lower()) < Float::with_val(WIDE, third));
        assert!(wide(enclosure.upper()) > Float::with_val(WIDE, third));
        assert!(
            Float::with_val(WIDE, wide(enclosure.upper()) - wide(enclosure.lower()))
                <= ulp(&Float::with_val(WIDE, third), 10)
        );
        let representable = narrow.exact_f64(0.75).expect("point");
        assert!(representable.lower() == representable.upper() && representable.lower() == &0.75);
        for bits in [53, 54, 100] {
            let context = MpfrContext::new(bits).expect("context");
            let point = context.exact_f64(third).expect("point");
            assert!(point.lower() == point.upper());
            assert!(Float::with_val(WIDE, point.lower()) == Float::with_val(WIDE, third));
        }
        let fifty_two = MpfrContext::new(52).expect("context");
        let low = fifty_two
            .exact_f64(1.0 + 2.0_f64.powi(-52))
            .expect("enclosure");
        assert!(low.lower() != low.upper());
        assert_eq!(
            narrow.exact_f64(f64::NAN).err(),
            Some(MpfrChebError::Domain("an MPFR input is not finite"))
        );
        assert_eq!(
            narrow.exact_f64(f64::INFINITY).err(),
            Some(MpfrChebError::Domain("an MPFR input is not finite"))
        );
        let outside = MpfrInterval::from_bounds(
            Float::with_val(53, Float::i_exp(1, 2000)),
            Float::with_val(53, Float::i_exp(1, 2001)),
        )
        .expect("huge finite interval");
        assert_eq!(
            outside.bounds_f64().err(),
            Some(MpfrChebError::Indeterminate(
                "an MPFR endpoint is outside the binary64 range"
            ))
        );
        let eleven = MpfrContext::new(3)
            .expect("context")
            .exact_usize(11)
            .expect("eleven");
        assert!(eleven.lower() < &11 && eleven.upper() > &11);
        let exact = MpfrContext::new(100)
            .expect("context")
            .exact_usize(11)
            .expect("eleven");
        assert!(exact.lower() == &11 && exact.upper() == &11);
    }

    #[test]
    fn chirped_orbit_rejects_every_invalid_input() {
        let context = context();
        let valid = [0.25, -0.5];
        let nodes = |orbit: ChirpedCosineOrbit<'_>| coupled_well_lobatto_nodes(context, 4, &orbit);
        let base = ChirpedCosineOrbit {
            coeff: &valid,
            k_count: 1,
            theta_star: 1.0,
            sigma: 0.2,
        };
        let built = nodes(base).expect("valid orbit");
        assert_eq!(built.len(), 5);
        assert!(built[0].u.contains_f64(1.0));
        assert!(built[4].u.contains_f64(-1.0));
        assert!(built[4].phi.contains_f64(0.0));
        assert!(contains_binary64_rounding(
            &built[0].phi,
            std::f64::consts::PI
        ));
        let dimension = MpfrChebError::Dimension(
            "a CoupledWell orbit needs two coordinates in every finite mode",
        );
        assert_eq!(
            nodes(ChirpedCosineOrbit { k_count: 0, ..base }).err(),
            Some(dimension.clone())
        );
        assert_eq!(
            nodes(ChirpedCosineOrbit { k_count: 2, ..base }).err(),
            Some(dimension)
        );
        assert_eq!(
            nodes(ChirpedCosineOrbit {
                coeff: &[0.25, f64::NAN],
                ..base
            })
            .err(),
            Some(MpfrChebError::Domain(
                "a chirped-cosine coefficient is not finite"
            ))
        );
        for theta_star in [
            0.0,
            std::f64::consts::PI,
            -0.5,
            4.0,
            f64::NAN,
            f64::INFINITY,
        ] {
            assert_eq!(
                nodes(ChirpedCosineOrbit { theta_star, ..base }).err(),
                Some(MpfrChebError::Domain(
                    "the chirp centre must be finite and inside (0, pi)"
                )),
                "theta_star {theta_star}"
            );
        }
        for sigma in [0.0, -0.1, f64::NAN, f64::INFINITY] {
            assert_eq!(
                nodes(ChirpedCosineOrbit { sigma, ..base }).err(),
                Some(MpfrChebError::Domain(
                    "the chirp width must be positive and finite"
                )),
                "sigma {sigma}"
            );
        }
        assert_eq!(
            coupled_well_lobatto_nodes(context, 0, &base).err(),
            Some(MpfrChebError::Domain(
                "a Lobatto interpolant requires positive degree"
            ))
        );
        assert_eq!(
            coupled_well_lobatto_nodes(context, MAX_CHEBYSHEV_DEGREE + 1, &base).err(),
            Some(MpfrChebError::Domain(
                "the Chebyshev degree exceeds 1048576"
            ))
        );
        for v0 in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                CoupledWellSpec::new(v0).err(),
                Some(MpfrChebError::Domain(
                    "the CoupledWell energy scale must be positive and finite"
                ))
            );
        }
        assert_eq!(CoupledWellSpec::new(2.5).expect("well").v0(), 2.5);
        assert_eq!(
            sample_coupled_well_hvp(
                context,
                CoupledWellSpec::new(1.0).expect("well"),
                &base,
                [1.0, f64::NAN],
                4
            )
            .err(),
            Some(MpfrChebError::Domain(
                "an HVP direction component is not finite"
            ))
        );
    }

    fn cubic(context: MpfrContext, u: &MpfrInterval) -> [MpfrInterval; 2] {
        let three = context.exact_f64(3.0).expect("three");
        let value = three
            .mul(&u.mul(u).expect("u^2"))
            .expect("3u^2")
            .mul(u)
            .expect("3u^3")
            .sub(u)
            .expect("3u^3 - u");
        let twice = context
            .exact_f64(2.0)
            .expect("two")
            .mul(&value)
            .expect("2f");
        [value, twice]
    }

    fn cubic_interpolant(context: MpfrContext, degree: usize) -> CoupledWellHvpInterpolant {
        let pi = context.pi().expect("pi");
        let mut nodes = Vec::new();
        for j in 0..=degree {
            let node = if j == 0 {
                context.exact_f64(1.0).expect("one")
            } else if j == degree {
                context.exact_f64(-1.0).expect("minus one")
            } else {
                pi.mul(&context.exact_usize(j).expect("index"))
                    .expect("j pi")
                    .div(&context.exact_usize(degree).expect("degree"))
                    .expect("j pi / n")
                    .cos()
                    .expect("node")
            };
            nodes.push(node);
        }
        let values = nodes.iter().map(|node| cubic(context, node)).collect();
        CoupledWellHvpInterpolant {
            precision: context.precision(),
            degree,
            nodes,
            values,
        }
    }

    fn true_cubic(point: &Float) -> Float {
        Float::with_val(WIDE, 3 * point.clone().square() * point - point)
    }

    #[test]
    fn barycentric_evaluation_reproduces_a_cubic_everywhere() {
        let context = MpfrContext::new(160).expect("context");
        for degree in [4usize, 5] {
            let interpolant = cubic_interpolant(context, degree);
            assert_eq!(interpolant.degree(), degree);
            for argument in [0.3_f64, -0.77, 0.9990234375, -0.0009765625] {
                let value = interpolant
                    .evaluate_f64(argument)
                    .expect("barycentric value");
                let exact = true_cubic(&Float::with_val(WIDE, argument));
                for (axis, scale) in [1, 2].into_iter().enumerate() {
                    let truth = Float::with_val(WIDE, &exact * scale);
                    assert!(
                        wide(value[axis].lower()) <= truth && truth <= wide(value[axis].upper()),
                        "degree {degree}, u {argument}, axis {axis}"
                    );
                    let width = Float::with_val(
                        WIDE,
                        wide(value[axis].upper()) - wide(value[axis].lower()),
                    );
                    assert!(width < Float::with_val(WIDE, Float::i_exp(1, -100)));
                }
            }
            for (argument, index) in [(1.0, 0), (-1.0, degree)] {
                let exact_node = context.exact_f64(argument).expect("node");
                let value = interpolant
                    .evaluate_including_exact_nodes(&exact_node)
                    .expect("exact node");
                let truth = true_cubic(&Float::with_val(WIDE, argument));
                assert!(wide(value[0].lower()) <= truth && truth <= wide(value[0].upper()));
                assert!(value[0].lower() == interpolant.values[index][0].lower());
            }
            let central =
                interpolant.evaluate_including_exact_nodes(&context.exact_f64(0.0).expect("zero"));
            if degree % 2 == 0 {
                let value = central.expect("central node");
                assert!(value[0].lower() == interpolant.values[degree / 2][0].lower());
                assert!(value[0].contains_f64(0.0));
            } else {
                let value = central.expect("barycentric value away from the nodes");
                assert!(value[0].contains_f64(0.0));
            }
        }
    }

    #[test]
    fn barycentric_evaluation_encloses_an_argument_interval_overlapping_a_node() {
        let context = MpfrContext::new(160).expect("context");
        let interpolant = cubic_interpolant(context, 6);
        // The argument `[x_j - d, x_j + 3 d]` is asymmetric about the node.
        // A wrong sign or weight in the recentred sum moves an endpoint out of the true range.
        // That endpoint is from the enclosure of `f(x_j) + f'(x_j) * (x - x_j)`.
        let below = context.exact_f64(2.0_f64.powi(-40)).expect("below");
        let above = context.exact_f64(3.0 * 2.0_f64.powi(-40)).expect("above");
        for index in 0..=6usize {
            let node = interpolant.nodes()[index].clone();
            let argument = node
                .sub(&below)
                .and_then(|lower| node.add(&above).map(|upper| (lower, upper)))
                .map(|(lower, upper)| {
                    MpfrInterval::from_bounds(lower.lower().clone(), upper.upper().clone())
                        .expect("argument")
                })
                .expect("argument interval");
            let value = interpolant
                .evaluate(&argument)
                .expect("recentred evaluation");
            let mut truths = Vec::new();
            for endpoint in [argument.lower(), argument.upper()] {
                truths.push(true_cubic(&wide(endpoint)));
            }
            for (axis, scale) in [1, 2].into_iter().enumerate() {
                for truth in &truths {
                    let truth = Float::with_val(WIDE, truth * scale);
                    assert!(
                        wide(value[axis].lower()) <= truth && truth <= wide(value[axis].upper()),
                        "node {index}, axis {axis}"
                    );
                }
                let range = Float::with_val(WIDE, &truths[1] - &truths[0]).abs() * scale;
                let width =
                    Float::with_val(WIDE, wide(value[axis].upper()) - wide(value[axis].lower()));
                assert!(
                    width <= Float::with_val(WIDE, &range * 16),
                    "node {index}, axis {axis}: the enclosure {width:?} is looser than sixteen times the range {range:?}"
                );
            }
        }
        let wide_argument = interval(160, 0.0, 0.9);
        assert!(matches!(
            interpolant.evaluate(&wide_argument),
            Err(MpfrChebError::Indeterminate(_))
        ));
        let other_precision = interval(96, 0.1, 0.1);
        assert!(matches!(
            interpolant.evaluate(&other_precision),
            Err(MpfrChebError::Precision { .. })
        ));
        let sample = interpolant.sample_at_node(6).expect("endpoint sample");
        assert!(sample[0].contains_f64(-2.0));
        assert!(sample[1].contains_f64(-4.0));
        assert!(matches!(
            interpolant.sample_at_node(7),
            Err(MpfrChebError::Dimension(_))
        ));
    }

    #[test]
    fn the_recentred_sum_weights_an_odd_node_and_its_neighbours_by_their_signs() {
        let context = MpfrContext::new(160).expect("context");
        let point = |value: f64| context.exact_f64(value).expect("point");
        let f = |u: f64| u + u * u;
        let interpolant = CoupledWellHvpInterpolant {
            precision: 160,
            degree: 2,
            nodes: [1.0, 0.0, -1.0].map(point).to_vec(),
            values: [1.0, 0.0, -1.0].map(|u| [point(f(u)), point(0.0)]).to_vec(),
        };
        let d = 2.0_f64.powi(-20);
        let argument =
            MpfrInterval::from_bounds(Float::with_val(160, -d), Float::with_val(160, 3.0 * d))
                .expect("argument around the middle node");
        let value = interpolant.evaluate(&argument).expect("recentred value");
        for u in [-d, 3.0 * d] {
            let truth = Float::with_val(
                WIDE,
                Float::with_val(WIDE, u) + Float::with_val(WIDE, u) * u,
            );
            assert!(
                wide(value[0].lower()) <= truth && truth <= wide(value[0].upper()),
                "the recentred enclosure misses f({u})"
            );
        }
        assert!(value[1].lower() <= &0 && value[1].upper() >= &0);
    }

    fn lagrange_basis(nodes: &[Float], index: usize, point: &Float) -> Float {
        let mut value = Float::with_val(WIDE, 1);
        for (other, node) in nodes.iter().enumerate() {
            if other != index {
                value *= Float::with_val(WIDE, point - node);
                value /= Float::with_val(WIDE, &nodes[index] - node);
            }
        }
        value
    }

    #[test]
    fn a_one_sided_argument_at_a_node_follows_the_lagrange_basis_on_its_own_side() {
        let context = MpfrContext::new(160).expect("context");
        let degree = 6usize;
        let template = cubic_interpolant(context, degree);
        let centers: Vec<Float> = template
            .nodes()
            .iter()
            .map(|node| wide(node.to_ball().expect("ball").center()))
            .collect();
        let step = Float::with_val(160, Float::i_exp(1, -40));
        for index in 0..=degree {
            let mut values = Vec::new();
            for node in 0..=degree {
                let height = context
                    .exact_f64(if node == index { 1.0 } else { 0.0 })
                    .expect("height");
                values.push([height, context.exact_f64(0.0).expect("zero")]);
            }
            let interpolant = CoupledWellHvpInterpolant {
                values,
                ..template.clone()
            };
            let node = &interpolant.nodes()[index];
            for direction in [1.0_f64, -1.0] {
                let far = if direction > 0.0 {
                    Float::with_val(160, node.upper() + &step)
                } else {
                    Float::with_val(160, node.lower() - &step)
                };
                let near = if direction > 0.0 {
                    node.lower().clone()
                } else {
                    node.upper().clone()
                };
                let argument = if direction > 0.0 {
                    MpfrInterval::from_bounds(near.clone(), far.clone())
                } else {
                    MpfrInterval::from_bounds(far.clone(), near.clone())
                }
                .expect("one-sided argument");
                let value = interpolant.evaluate(&argument).expect("recentred value");
                let at_far = lagrange_basis(&centers, index, &wide(&far));
                let at_near = lagrange_basis(&centers, index, &wide(&near));
                let range = Float::with_val(WIDE, &at_far - &at_near).abs();
                let width = Float::with_val(WIDE, wide(value[0].upper()) - wide(value[0].lower()));
                for (label, truth) in [("far", &at_far), ("near", &at_near)] {
                    assert!(
                        wide(value[0].lower()) <= *truth && *truth <= wide(value[0].upper()),
                        "node {index} direction {direction}: the enclosure misses the Lagrange basis at the {label} end"
                    );
                }
                assert!(
                    wide(value[1].lower()) <= 0 && wide(value[1].upper()) >= 0,
                    "node {index}: the zero axis"
                );
                // The recentred sum is `1 / (1 + sum_i * t_i / w_j)`.
                // Here `t_i = d * w_i / (d + c_i)` and `c_i = x_j - x_i`.
                // Each term enters once.
                // The enclosure is at most `sum |w_i / c_i| / |sum w_i / c_i|` times the true range.
                let mut signed = Float::with_val(WIDE, 0);
                let mut absolute = Float::with_val(WIDE, 0);
                for (other, other_center) in centers.iter().enumerate() {
                    if other != index {
                        let sign = if other % 2 == 0 { 1.0 } else { -1.0 };
                        let endpoint = if other == 0 || other == degree {
                            0.5
                        } else {
                            1.0
                        };
                        let distance = Float::with_val(WIDE, &centers[index] - other_center);
                        let term = Float::with_val(
                            WIDE,
                            Float::with_val(WIDE, sign * endpoint) / distance,
                        );
                        absolute += term.clone().abs();
                        signed += term;
                    }
                }
                if signed.clone().abs() > 1.0e-12 {
                    let amplification = Float::with_val(WIDE, &absolute / signed.abs());
                    let allowed = Float::with_val(
                        WIDE,
                        Float::with_val(WIDE, &range * &amplification) * 1.001,
                    );
                    assert!(
                        width <= allowed && width >= range,
                        "node {index} direction {direction}: width {width:?} outside [{range:?}, {allowed:?}]"
                    );
                }
            }
        }
    }

    #[test]
    fn bernstein_remainder_encloses_the_formula_for_every_degree_bit_pattern() {
        let context = MpfrContext::new(64).expect("context");
        let rho_value = 1.2_f64;
        let rho = context.exact_f64(rho_value).expect("rho");
        let max_norm = context.exact_f64(3.0).expect("M");
        for degree in [0usize, 1, 2, 3, 5, 6, 7, 10, 201] {
            let remainder =
                bernstein_remainder(context, &max_norm, &rho, degree).expect("remainder");
            let truth = Float::with_val(
                WIDE,
                4 * Float::with_val(WIDE, 3)
                    / (rug::ops::Pow::pow(Float::with_val(WIDE, rho_value), degree as u32)
                        * (Float::with_val(WIDE, rho_value) - 1)),
            );
            assert!(
                wide(remainder.lower()) <= truth && truth <= wide(remainder.upper()),
                "degree {degree}"
            );
            let tight = Float::with_val(WIDE, wide(remainder.upper()) / &truth);
            assert!(
                tight < Float::with_val(WIDE, 1.0 + 2.0_f64.powi(-40)),
                "degree {degree}"
            );
        }
        assert_eq!(
            bernstein_remainder(context, &context.exact_f64(-1.0).expect("M"), &rho, 4).err(),
            Some(MpfrChebError::Domain(
                "the Bernstein Hessian bound must be nonnegative"
            ))
        );
        let flat = bernstein_remainder(context, &context.exact_f64(0.0).expect("M"), &rho, 4)
            .expect("a zero Hessian bound");
        assert!(flat.lower() == &0 && flat.upper() == &0);
        for bad in [1.0, 0.5] {
            assert_eq!(
                bernstein_remainder(context, &max_norm, &context.exact_f64(bad).expect("rho"), 4)
                    .err(),
                Some(MpfrChebError::Domain(
                    "the complete Bernstein rho interval must exceed one"
                ))
            );
        }
        let narrow = MpfrContext::new(32).expect("context");
        assert_eq!(
            bernstein_remainder(context, &narrow.exact_f64(3.0).expect("M"), &rho, 4).err(),
            Some(MpfrChebError::Precision {
                bits: 32,
                required: context.precision(),
            })
        );
        assert_eq!(
            bernstein_remainder(context, &max_norm, &narrow.exact_f64(1.2).expect("rho"), 4).err(),
            Some(MpfrChebError::Precision {
                bits: 32,
                required: context.precision(),
            })
        );
        assert_eq!(
            bernstein_remainder(context, &max_norm, &rho, MAX_CHEBYSHEV_DEGREE + 1).err(),
            Some(MpfrChebError::Domain(
                "the Chebyshev degree exceeds 1048576"
            ))
        );
    }
}
