//! Bernstein remainder and degree for a matrix-free Chebyshev Hessian action.
//!
//! A surface proof supplies `M` on the selected Bernstein ellipse. The degree
//! uses `M`, the ellipse, the smallest mass, and the tolerance. The remainder
//! `4 M ρ^{−n} / (ρ − 1)` is an enclosure of the interpolation tail. It is
//! not, by itself, a rate. `ln κ` stays outside this module.
//!
//! [`HillHessian::Lobatto`] names the curvature a later determinant can
//! request. Nothing here returns `Ok` for a non-finite ellipse, mass,
//! tolerance, or remainder.

use crate::error::{CertifiedQuantity, SiError, Uncertified};

#[cfg(test)]
const PI: f64 = std::f64::consts::PI;

/// Bernstein ellipse on which `q` and `H(q)` are assumed analytic.
#[derive(Clone, Copy, Debug)]
pub struct BernsteinEllipse {
    /// Sum of the semi-axes. Must exceed 1.
    rho: f64,
}

#[cfg(any(feature = "certify-mpfr", test))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct CertifiedEllipse {
    pub(crate) rho: f64,
    /// Complex-ellipse Hessian majorant used only in the Chebyshev remainder.
    pub(crate) max_norm: f64,
    /// Real-segment Hessian bound checked with the ellipse.
    pub(crate) real_max_norm: f64,
}

/// How a Hill determinant applies curvature.
///
/// [`HillHessian::SectorProducts`] is the historical propagator.
/// [`HillHessian::Lobatto`] asks for a Chebyshev interpolant of `τ ↦ H(q(τ)) v`.
/// `tolerance` is the positive finite budget of that interpolant. This module
/// sizes the degree. The determinant stays outside this module.
#[derive(Clone, Copy, Debug)]
pub enum HillHessian {
    SectorProducts,
    Lobatto(LobattoCurvature),
}

/// Ellipse and tolerance for a Lobatto Hessian sample.
///
/// [`HillHessian::lobatto`] checks both values before storing them.
#[derive(Clone, Copy, Debug)]
pub struct LobattoCurvature {
    ellipse: BernsteinEllipse,
    tolerance: f64,
}

impl BernsteinEllipse {
    /// Refuse a parameter that is not strictly above 1.
    pub fn new(rho: f64) -> Result<Self, SiError> {
        if !(rho.is_finite() && rho > 1.0) {
            return Err(SiError::uncertified(Uncertified::Invalid(
                CertifiedQuantity::BernsteinEllipse,
            )));
        }
        Ok(Self { rho })
    }

    /// Sum of the semi-axes.
    pub fn rho(self) -> f64 {
        self.rho
    }
}

impl HillHessian {
    /// Lobatto curvature with a checked ellipse and a positive finite tolerance.
    pub fn lobatto(rho: f64, tolerance: f64) -> Result<Self, SiError> {
        if !(tolerance > 0.0 && tolerance.is_finite()) {
            return Err(SiError::uncertified(Uncertified::Invalid(
                CertifiedQuantity::InterpolationTolerance,
            )));
        }
        Ok(Self::Lobatto(LobattoCurvature {
            ellipse: BernsteinEllipse::new(rho)?,
            tolerance,
        }))
    }
}

impl LobattoCurvature {
    /// Checked Bernstein ellipse.
    pub fn ellipse(self) -> BernsteinEllipse {
        self.ellipse
    }

    /// Positive finite interpolation tolerance.
    pub fn tolerance(self) -> f64 {
        self.tolerance
    }
}

#[cfg(any(feature = "certify-mpfr", test))]
fn ellipse_ok(ellipse: &CertifiedEllipse) -> Result<(), SiError> {
    if !(ellipse.rho.is_finite() && ellipse.rho > 1.0)
        || !(ellipse.max_norm.is_finite() && ellipse.max_norm > 0.0)
        || !(ellipse.real_max_norm.is_finite() && ellipse.real_max_norm > 0.0)
    {
        return Err(SiError::uncertified(Uncertified::Invalid(
            CertifiedQuantity::BernsteinEllipse,
        )));
    }
    Ok(())
}

/// Error-free sum. `s + e` equals `a + b` when `a + b` is finite.
#[cfg(any(feature = "certify-mpfr", test))]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let b_virtual = s - a;
    let a_virtual = s - b_virtual;
    let e = (a - a_virtual) + (b - b_virtual);
    (s, e)
}

/// Error-free product via a fused multiply-add. `p + e` equals `a * b`
/// when that product is finite and normalised.
#[cfg(any(feature = "certify-mpfr", test))]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let e = a.mul_add(b, -p);
    (p, e)
}

/// Lower bound of a product, kept as `hi + lo`.
///
/// Each cross product takes one `next_down`.
/// Each sum of those products takes one `next_down`.
/// `lo` takes one `next_down` from the residual, or is `0.0` when that residual is `0.0`.
#[cfg(any(feature = "certify-mpfr", test))]
fn dd_mul_lower(a: (f64, f64), b: (f64, f64)) -> Option<(f64, f64)> {
    let (p, e) = two_prod(a.0, b.0);
    let cross = f64::next_down(
        f64::next_down(a.0 * b.1)
            + f64::next_down(f64::next_down(a.1 * b.0) + f64::next_down(a.1 * b.1)),
    );
    let (s, r) = two_sum(p, e);
    let (h, l) = two_sum(s, cross);
    let (lh, ll) = two_sum(l, r);
    let (hi, mid) = two_sum(h, lh);
    let low = mid + ll;
    let lo = if low == 0.0 { 0.0 } else { f64::next_down(low) };
    if hi.is_finite() && lo.is_finite() {
        Some((hi, lo))
    } else {
        None
    }
}

/// Lower bound of `rho^n` as `hi + lo`.
#[cfg(any(feature = "certify-mpfr", test))]
fn rho_pow_lower(rho: f64, n: usize) -> Option<(f64, f64)> {
    if n == 0 {
        return Some((1.0, 0.0));
    }
    let mut base = (rho, 0.0);
    let mut acc = (1.0, 0.0);
    let mut exponent = n;
    while exponent != 0 {
        if exponent & 1 == 1 {
            acc = dd_mul_lower(acc, base)?;
        }
        exponent >>= 1;
        if exponent != 0 {
            base = dd_mul_lower(base, base)?;
        }
    }
    Some(acc)
}

/// Lower bound of `ρ − 1`. Subtraction is exact on `(1, 2]` by Sterbenz.
#[cfg(any(feature = "certify-mpfr", test))]
fn rho_gap_lower(rho: f64) -> f64 {
    if rho <= 2.0 {
        rho - 1.0
    } else {
        f64::next_down(rho - 1.0)
    }
}

/// Upper bound of `(nh + nl) / (dh + dl)`, one ulp above a double-word quotient.
#[cfg(any(feature = "certify-mpfr", test))]
fn quotient_up(num: (f64, f64), den: (f64, f64)) -> Option<f64> {
    let (nh, nl) = num;
    let (dh, dl) = den;
    if !(dh.is_finite() && dh > 0.0 && (dh + dl).is_finite() && dh + dl > 0.0) {
        return None;
    }
    let q0 = nh / dh;
    if !q0.is_finite() {
        return None;
    }
    let (p, e) = two_prod(q0, dh);
    let (a, a_lo) = two_sum(nh, -p);
    let (b, b_lo) = two_sum(a, -e);
    let (c, c_lo) = two_sum(b, nl);
    let (d, d_lo) = two_sum(c, -(q0 * dl));
    let residual = d + a_lo + b_lo + c_lo + d_lo;
    let q = q0 + residual / dh;
    if !q.is_finite() {
        return None;
    }
    let up = f64::next_up(q);
    if up.is_finite() {
        Some(up)
    } else {
        None
    }
}

/// `4 M ρ^{−n} / (ρ − 1)`, rounded outward.
#[cfg(any(feature = "certify-mpfr", test))]
fn chebyshev_remainder(ellipse: &CertifiedEllipse, n: usize) -> Result<f64, SiError> {
    ellipse_ok(ellipse)?;
    let overflow =
        || SiError::uncertified(Uncertified::Overflow(CertifiedQuantity::ChebyshevRemainder));
    let invalid =
        || SiError::uncertified(Uncertified::Invalid(CertifiedQuantity::ChebyshevRemainder));
    let power = rho_pow_lower(ellipse.rho, n).ok_or_else(overflow)?;
    let gap = rho_gap_lower(ellipse.rho);
    if !(gap.is_finite() && gap > 0.0) {
        return Err(invalid());
    }
    let denominator = dd_mul_lower((gap, 0.0), power).ok_or_else(overflow)?;
    let numerator = two_prod(4.0, ellipse.max_norm);
    if !numerator.0.is_finite() || !numerator.1.is_finite() || numerator.0 <= 0.0 {
        return Err(overflow());
    }
    quotient_up(numerator, denominator).ok_or_else(overflow)
}

/// Refuse a degree whose remainder exceeds `tolerance`.
#[cfg(test)]
fn accept_degree(ellipse: &CertifiedEllipse, n: usize, tolerance: f64) -> Result<f64, SiError> {
    let remainder = chebyshev_remainder(ellipse, n)?;
    if !(tolerance > 0.0 && tolerance.is_finite()) {
        return Err(SiError::uncertified(Uncertified::Invalid(
            CertifiedQuantity::InterpolationTolerance,
        )));
    }
    if remainder > tolerance {
        return Err(SiError::uncertified(Uncertified::DegreeRemainder {
            degree: n,
            remainder,
            tolerance,
        }));
    }
    Ok(remainder)
}

pub(crate) fn add_up(a: f64, b: f64) -> Result<f64, SiError> {
    if !a.is_finite() || !b.is_finite() {
        return Err(SiError::uncertified(Uncertified::Invalid(
            CertifiedQuantity::OutwardSum,
        )));
    }
    let result = f64::next_up(a + b);
    if !result.is_finite() {
        return Err(SiError::uncertified(Uncertified::Overflow(
            CertifiedQuantity::OutwardSum,
        )));
    }
    Ok(result)
}

pub(crate) fn mul_up(a: f64, b: f64) -> Result<f64, SiError> {
    if !a.is_finite() || !b.is_finite() {
        return Err(SiError::uncertified(Uncertified::Invalid(
            CertifiedQuantity::OutwardProduct,
        )));
    }
    let result = f64::next_up(a * b);
    if !result.is_finite() {
        return Err(SiError::uncertified(Uncertified::Overflow(
            CertifiedQuantity::OutwardProduct,
        )));
    }
    Ok(result)
}

/// Rigorous upper bound for `exp(x)`, `x >= 0`, from a fixed Taylor
/// remainder. Range reduction uses `x = m r`, `0 <= r <= 1`, followed by
/// outward-rounded integer exponentiation; no tolerance or cap is used.
pub(crate) fn exp_upper(x: f64) -> Result<f64, SiError> {
    if !(x >= 0.0 && x.is_finite()) {
        return Err(SiError::uncertified(Uncertified::Invalid(
            CertifiedQuantity::ExponentialArgument,
        )));
    }
    if x == 0.0 {
        return Ok(1.0);
    }
    let m_float = x.ceil();
    if m_float > u32::MAX as f64 {
        return Err(SiError::uncertified(Uncertified::Overflow(
            CertifiedQuantity::ExponentialRange,
        )));
    }
    let m = m_float as u32;
    let r = f64::next_up(x / m as f64);
    if !r.is_finite() {
        return Err(SiError::uncertified(Uncertified::Overflow(
            CertifiedQuantity::ExponentialRange,
        )));
    }
    let overflow = || SiError::uncertified(Uncertified::ExponentialOverflow { argument: x });
    const ORDER: u32 = 32;
    let mut sum = 1.0;
    let mut term = 1.0;
    for n in 1..=ORDER {
        let product = mul_up(term, r).map_err(|_| overflow())?;
        term = f64::next_up(product / n as f64);
        if !term.is_finite() {
            return Err(overflow());
        }
        sum = add_up(sum, term).map_err(|_| overflow())?;
    }
    let product = mul_up(term, r).map_err(|_| overflow())?;
    let next = f64::next_up(product / (ORDER + 1) as f64);
    if !next.is_finite() {
        return Err(overflow());
    }
    let tail_gap = (ORDER + 2) as f64 - r;
    if !(tail_gap.is_finite() && tail_gap > 0.0) {
        return Err(overflow());
    }
    let tail_factor = f64::next_up((ORDER + 2) as f64 / tail_gap);
    if !tail_factor.is_finite() {
        return Err(overflow());
    }
    let tail = mul_up(next, tail_factor).map_err(|_| overflow())?;
    let mut base = add_up(sum, tail).map_err(|_| overflow())?;
    let mut exponent = m;
    let mut result = 1.0;
    while exponent != 0 {
        if exponent & 1 == 1 {
            result = mul_up(result, base).map_err(|_| overflow())?;
        }
        exponent >>= 1;
        if exponent != 0 {
            base = mul_up(base, base).map_err(|_| overflow())?;
        }
    }
    Ok(result)
}

#[cfg(any(feature = "certify-mpfr", test))]
pub(crate) struct Comparison {
    pub(crate) m_min: f64,
}

#[cfg(any(feature = "certify-mpfr", test))]
pub(crate) fn comparison(
    masses: &[f64],
    ellipse: &CertifiedEllipse,
) -> Result<Comparison, SiError> {
    ellipse_ok(ellipse)?;
    if masses.is_empty() {
        return Err(SiError::uncertified(Uncertified::Invalid(
            CertifiedQuantity::LobattoMass,
        )));
    }
    let mut m_min = masses[0];
    for mass in masses.iter().copied() {
        if !(mass > 0.0 && mass.is_finite()) {
            return Err(SiError::uncertified(Uncertified::Invalid(
                CertifiedQuantity::LobattoMass,
            )));
        }
        if mass < m_min {
            m_min = mass;
        }
    }
    Ok(Comparison { m_min })
}

/// Largest degree [`chebyshev_degree`] will certify. A larger estimate is refused.
#[cfg(any(feature = "certify-mpfr", test))]
const MAX_CHEBYSHEV_DEGREE: usize = 1_048_576;

/// Lower bound of `tolerance * m_min`.
///
/// `next_down` of the binary64 product stays at or below the exact product.
/// Multiplication by one is exact, so that case keeps the tolerance itself.
#[cfg(any(feature = "certify-mpfr", test))]
fn scaled_tolerance_limit(tolerance: f64, m_min: f64) -> Option<f64> {
    if !(tolerance.is_finite() && tolerance > 0.0 && m_min.is_finite() && m_min > 0.0) {
        return None;
    }
    if m_min == 1.0 {
        return Some(tolerance);
    }
    let product = tolerance * m_min;
    if product.is_finite() && product > 0.0 {
        Some(f64::next_down(product))
    } else {
        None
    }
}

#[cfg(any(feature = "certify-mpfr", test))]
fn outward_remainder_meets(remainder: f64, tolerance: f64, m_min: f64) -> bool {
    match scaled_tolerance_limit(tolerance, m_min) {
        Some(limit) => remainder.is_finite() && remainder <= limit,
        None => false,
    }
}

#[cfg(any(feature = "certify-mpfr", test))]
pub(crate) fn chebyshev_degree(
    ellipse: &CertifiedEllipse,
    tolerance: f64,
    scale: &Comparison,
    minimum: usize,
) -> Result<usize, SiError> {
    ellipse_ok(ellipse)?;
    if !(scale.m_min.is_finite() && scale.m_min > 0.0) {
        return Err(SiError::uncertified(Uncertified::Invalid(
            CertifiedQuantity::LobattoMass,
        )));
    }
    if !(tolerance > 0.0 && tolerance.is_finite()) {
        return Err(SiError::uncertified(Uncertified::Invalid(
            CertifiedQuantity::InterpolationTolerance,
        )));
    }
    if scaled_tolerance_limit(tolerance, scale.m_min).is_none() {
        return Err(SiError::uncertified(Uncertified::NoChebyshevDegree {
            tolerance,
        }));
    }
    // `need` comes from `f64` logarithms.
    // It can land on an integer while the outward remainder is still above the tolerance.
    // It can collapse to zero while a positive degree is still required.
    // The search starts at the estimate or at `minimum`, then walks until that remainder fits.
    let ln_eta = tolerance.ln() + scale.m_min.ln();
    let ln_pref = (4.0 * ellipse.max_norm).ln() - (ellipse.rho - 1.0).ln();
    let need = (ln_pref - ln_eta) / ellipse.rho.ln();
    if !need.is_finite() || need > MAX_CHEBYSHEV_DEGREE as f64 {
        return Err(SiError::uncertified(Uncertified::NoChebyshevDegree {
            tolerance,
        }));
    }
    let mut degree = if need <= 0.0 {
        minimum
    } else {
        let required = need.ceil() as usize;
        if required < minimum {
            minimum
        } else {
            required
        }
    };
    if degree > MAX_CHEBYSHEV_DEGREE {
        return Err(SiError::uncertified(Uncertified::NoChebyshevDegree {
            tolerance,
        }));
    }
    loop {
        let remainder = chebyshev_remainder(ellipse, degree)?;
        if outward_remainder_meets(remainder, tolerance, scale.m_min) {
            while degree > minimum {
                let previous = chebyshev_remainder(ellipse, degree - 1)?;
                if outward_remainder_meets(previous, tolerance, scale.m_min) {
                    degree -= 1;
                } else {
                    break;
                }
            }
            return Ok(degree);
        }
        if degree >= MAX_CHEBYSHEV_DEGREE {
            return Err(SiError::uncertified(Uncertified::DegreeRemainder {
                degree,
                remainder,
                tolerance,
            }));
        }
        degree += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t8(u: f64) -> f64 {
        (8.0 * u.acos()).cos()
    }

    #[test]
    fn chebyshev_t8_on_the_first_two_degrees_is_not_certified() {
        let rho = 2.0;
        let ellipse = CertifiedEllipse {
            rho,
            max_norm: 0.5 * (rho.powi(8) + rho.powi(-8)),
            real_max_norm: 1.0,
        };
        let tolerance = 1.0e-6;
        for n in [1usize, 2] {
            let remainder = chebyshev_remainder(&ellipse, n).expect("remainder");
            assert!(
                remainder > 2.0,
                "degree {n} remainder {remainder} does not cover the alias of size 2"
            );
            let err = accept_degree(&ellipse, n, tolerance).expect_err("aliased degree");
            assert!(
                matches!(
                    err,
                    SiError::Uncertified(Uncertified::DegreeRemainder { degree, .. }) if degree == n
                ),
                "degree {n} returned {err:?}"
            );
            let nodes: Vec<f64> = (0..=n).map(|j| (PI * j as f64 / n as f64).cos()).collect();
            let samples: Vec<f64> = nodes.iter().copied().map(t8).collect();
            let mut lo = samples[0];
            let mut hi = samples[0];
            for value in samples.iter().copied() {
                lo = lo.min(value);
                hi = hi.max(value);
            }
            assert!(
                hi - lo <= 4.0 * f64::EPSILON,
                "T_8 is not constant on the n={n} Lobatto nodes: {samples:?}"
            );
        }
        let away = (PI / 8.0).cos();
        assert!((t8(away) + 1.0).abs() <= 4.0 * f64::EPSILON);
        assert!((t8(1.0) - 1.0).abs() <= 4.0 * f64::EPSILON);
    }

    #[test]
    fn lobatto_and_directed_rounding_refuse_non_finite_inputs() {
        let hill = HillHessian::lobatto(1.01, 1.0e-6).expect("lobatto");
        match hill {
            HillHessian::Lobatto(curvature) => {
                assert_eq!(curvature.ellipse().rho(), 1.01);
                assert_eq!(curvature.tolerance(), 1.0e-6);
            }
            HillHessian::SectorProducts => panic!("expected Lobatto curvature"),
        }
        for rho in [1.0, 0.5, f64::NAN, f64::INFINITY] {
            assert!(
                matches!(
                    BernsteinEllipse::new(rho),
                    Err(SiError::Uncertified(Uncertified::Invalid(
                        CertifiedQuantity::BernsteinEllipse
                    )))
                ),
                "rho {rho}"
            );
            assert!(
                matches!(
                    HillHessian::lobatto(rho, 1.0e-6),
                    Err(SiError::Uncertified(Uncertified::Invalid(
                        CertifiedQuantity::BernsteinEllipse
                    )))
                ),
                "rho {rho}"
            );
        }
        for tolerance in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                matches!(
                    HillHessian::lobatto(1.2, tolerance),
                    Err(SiError::Uncertified(Uncertified::Invalid(
                        CertifiedQuantity::InterpolationTolerance
                    )))
                ),
                "tolerance {tolerance}"
            );
        }
        for (a, b) in [
            (f64::NAN, 1.0),
            (1.0, f64::INFINITY),
            (f64::NEG_INFINITY, 1.0),
        ] {
            assert!(matches!(
                add_up(a, b),
                Err(SiError::Uncertified(Uncertified::Invalid(
                    CertifiedQuantity::OutwardSum
                )))
            ));
            assert!(matches!(
                mul_up(a, b),
                Err(SiError::Uncertified(Uncertified::Invalid(
                    CertifiedQuantity::OutwardProduct
                )))
            ));
        }
        assert!(matches!(
            add_up(f64::MAX, f64::MAX),
            Err(SiError::Uncertified(Uncertified::Overflow(
                CertifiedQuantity::OutwardSum
            )))
        ));
        assert!(matches!(
            mul_up(f64::MAX, f64::MAX),
            Err(SiError::Uncertified(Uncertified::Overflow(
                CertifiedQuantity::OutwardProduct
            )))
        ));
        assert_eq!(add_up(1.0, 1.0).expect("sum"), f64::next_up(2.0));
        assert_eq!(mul_up(1.5, 2.0).expect("product"), f64::next_up(3.0));
    }

    #[test]
    fn exp_upper_encloses_the_exact_exponential_without_inflating_it() {
        let cases = [
            (1.0e-9, 1.0000000009999999, 1.000000001),
            (0.1, 1.1051709180756475, 1.1051709180756477),
            (0.5, 1.648721270700128, 1.6487212707001282),
            (1.0, std::f64::consts::E, 2.7182818284590455),
            (1.0000001, 2.7182821002872415, 2.718282100287242),
            (2.5, 12.182493960703473, 12.182493960703475),
            (7.3, 1480.2999275845448, 1480.299927584545),
            (30.0, 10686474581524.46, 10686474581524.463),
            (
                700.0,
                1.014_232_054_735_004_5e304,
                1.014_232_054_735_004_6e304,
            ),
        ];
        for (x, down, up) in cases {
            let bound = exp_upper(x).expect("exponential bound");
            assert!(
                bound >= down,
                "exp_upper({x}) = {bound:e} < exp({x}) rounded down {down:e}"
            );
            assert!(
                bound <= up * (1.0 + 1.0e-13 * (1.0 + x)),
                "exp_upper({x}) = {bound:e} is loose against {up:e}"
            );
        }
        assert_eq!(exp_upper(0.0).expect("zero"), 1.0);
        for bad in [-1.0, (-0.0_f64).next_down(), f64::NAN, f64::INFINITY] {
            assert!(
                matches!(
                    exp_upper(bad),
                    Err(SiError::Uncertified(Uncertified::Invalid(
                        CertifiedQuantity::ExponentialArgument
                    )))
                ),
                "exp_upper({bad}) must refuse"
            );
        }
        for large in [800.0, u32::MAX as f64] {
            assert!(matches!(
                exp_upper(large),
                Err(SiError::Uncertified(Uncertified::ExponentialOverflow { argument })) if argument == large
            ));
        }
        assert!(matches!(
            exp_upper(1.0e10),
            Err(SiError::Uncertified(Uncertified::Overflow(
                CertifiedQuantity::ExponentialRange
            )))
        ));
    }

    #[test]
    fn exp_upper_is_monotone_and_dominates_the_binary64_exponential() {
        let mut previous = 0.0;
        for index in 1..=2000 {
            let x = index as f64 * 0.0173;
            let bound = exp_upper(x).expect("bound");
            assert!(bound > previous, "monotone at {x}");
            assert!(
                bound >= x.exp() * (1.0 - 4.0 * f64::EPSILON),
                "exp_upper({x}) = {bound:e} is below exp({x}) = {:e}",
                x.exp()
            );
            previous = bound;
        }
    }

    #[test]
    fn chebyshev_remainder_is_four_m_over_rho_to_the_n_times_rho_minus_one() {
        let cases = [
            (2.0, 2.0, 3, 1.0, 1.0),
            (3.0, 1.5, 5, 3.1604938271604937, 3.160493827160494),
            (
                0.7,
                1.2,
                201,
                1.7009736270964665e-15,
                1.7009736270964667e-15,
            ),
            (40.0, 1.05, 60, 171.3136759887811, 171.31367598878114),
        ];
        for (max_norm, rho, degree, down, up) in cases {
            let ellipse = CertifiedEllipse {
                rho,
                max_norm,
                real_max_norm: 1.0,
            };
            let remainder = chebyshev_remainder(&ellipse, degree).expect("remainder");
            assert!(
                remainder >= down,
                "M={max_norm} rho={rho} n={degree}: {remainder:e} < {down:e}"
            );
            assert!(
                remainder <= up * (1.0 + 1.0e-13),
                "M={max_norm} rho={rho} n={degree}: {remainder:e} > {up:e}"
            );
        }
    }

    #[test]
    fn chebyshev_remainder_and_degree_acceptance_refuse_invalid_inputs() {
        let good = CertifiedEllipse {
            rho: 1.5,
            max_norm: 2.0,
            real_max_norm: 1.0,
        };
        for bad in [
            CertifiedEllipse { rho: 1.0, ..good },
            CertifiedEllipse {
                rho: f64::NAN,
                ..good
            },
            CertifiedEllipse {
                max_norm: 0.0,
                ..good
            },
            CertifiedEllipse {
                max_norm: f64::INFINITY,
                ..good
            },
            CertifiedEllipse {
                real_max_norm: 0.0,
                ..good
            },
            CertifiedEllipse {
                real_max_norm: f64::NAN,
                ..good
            },
        ] {
            assert!(matches!(
                chebyshev_remainder(&bad, 10),
                Err(SiError::Uncertified(Uncertified::Invalid(
                    CertifiedQuantity::BernsteinEllipse
                )))
            ));
        }
        let remainder = chebyshev_remainder(&good, 20).expect("remainder");
        assert_eq!(
            accept_degree(&good, 20, remainder).expect("equal tolerance"),
            remainder
        );
        assert!(matches!(
            accept_degree(&good, 20, remainder * 0.999),
            Err(SiError::Uncertified(Uncertified::DegreeRemainder {
                degree: 20,
                ..
            }))
        ));
        for tolerance in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                matches!(
                    accept_degree(&good, 20, tolerance),
                    Err(SiError::Uncertified(Uncertified::Invalid(
                        CertifiedQuantity::InterpolationTolerance
                    )))
                ),
                "tolerance {tolerance}"
            );
        }
    }

    #[test]
    fn comparison_keeps_the_lightest_mass() {
        let ellipse = CertifiedEllipse {
            rho: 1.2,
            max_norm: 9.0,
            real_max_norm: 3.0,
        };
        let scale = comparison(&[6.0, 2.0, 4.0], &ellipse).expect("comparison");
        assert_eq!(scale.m_min, 2.0);
        let mass = CertifiedQuantity::LobattoMass;
        for masses in [
            &[][..],
            &[1.0, 0.0][..],
            &[1.0, -2.0][..],
            &[1.0, f64::NAN][..],
            &[f64::INFINITY][..],
        ] {
            assert!(
                matches!(
                    comparison(masses, &ellipse),
                    Err(SiError::Uncertified(Uncertified::Invalid(got))) if got == mass
                ),
                "{masses:?}"
            );
        }
        let heavy = comparison(
            &[1.0e-320],
            &CertifiedEllipse {
                real_max_norm: 1.0e300,
                ..ellipse
            },
        )
        .expect("comparison");
        assert_eq!(heavy.m_min, 1.0e-320);
    }

    #[test]
    fn chebyshev_degree_is_the_smallest_degree_whose_scaled_remainder_meets_the_tolerance() {
        for (max_norm, rho, tolerance, m_min) in [
            (2.0, 2.0, 1.0e-3, 1.0),
            (40.0, 1.05, 1.0e-6, 3.0),
            (9.0, 1.2, 1.0e-9, 1822.0),
            (0.5, 1.7, 1.0e-12, 0.25),
            (300.0, 1.01, 1.0e-4, 7.0),
        ] {
            let ellipse = CertifiedEllipse {
                rho,
                max_norm,
                real_max_norm: 1.0,
            };
            let scale = comparison(&[m_min], &ellipse).expect("comparison");
            let degree = chebyshev_degree(&ellipse, tolerance, &scale, 1).expect("degree");
            let at = chebyshev_remainder(&ellipse, degree).expect("remainder at degree");
            let below = chebyshev_remainder(&ellipse, degree - 1).expect("remainder below");
            assert!(
                outward_remainder_meets(at, tolerance, m_min)
                    && !outward_remainder_meets(below, tolerance, m_min),
                "M={max_norm} rho={rho}: degree {degree} remainder {at:e}, previous {below:e}"
            );
            let raised = chebyshev_degree(&ellipse, tolerance, &scale, degree + 7).expect("raised");
            assert_eq!(raised, degree + 7);
        }
    }

    #[test]
    fn chebyshev_degree_refuses_an_unusable_tolerance_or_scale() {
        let ellipse = CertifiedEllipse {
            rho: 1.2,
            max_norm: 9.0,
            real_max_norm: 3.0,
        };
        let scale = comparison(&[2.0], &ellipse).expect("comparison");
        for tolerance in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                matches!(
                    chebyshev_degree(&ellipse, tolerance, &scale, 1),
                    Err(SiError::Uncertified(Uncertified::Invalid(
                        CertifiedQuantity::InterpolationTolerance
                    )))
                ),
                "tolerance {tolerance}"
            );
        }
        assert_eq!(
            chebyshev_degree(&ellipse, 1.0e12, &scale, 5).expect("loose"),
            5
        );
        assert!(matches!(
            chebyshev_degree(
                &ellipse,
                1.0e-300,
                &Comparison {
                    m_min: 1.0e-300,
                    ..scale
                },
                1
            ),
            Err(SiError::Uncertified(Uncertified::NoChebyshevDegree { tolerance }))
                if tolerance == 1.0e-300
        ));
        let wide = CertifiedEllipse {
            rho: 1.02,
            max_norm: 10.0,
            real_max_norm: 1.0,
        };
        let wide_scale = comparison(&[1.0], &wide).expect("wide comparison");
        let wide_degree = chebyshev_degree(&wide, 1.0e-20, &wide_scale, 1).expect("wide degree");
        let wide_remainder = chebyshev_remainder(&wide, wide_degree).expect("wide remainder");
        assert!(wide_degree > 1000);
        assert!(wide_remainder <= 1.0e-20);
        assert!(matches!(
            chebyshev_degree(
                &CertifiedEllipse {
                    rho: 1.0 + 1.0e-15,
                    ..ellipse
                },
                1.0e-6,
                &scale,
                1
            ),
            Err(SiError::Uncertified(Uncertified::NoChebyshevDegree { tolerance }))
                if tolerance == 1.0e-6
        ));
    }

    #[test]
    fn chebyshev_degree_raises_the_log_estimate_when_the_outward_remainder_is_still_above_tolerance(
    ) {
        let tolerance = f64::from_bits(0x3a23ffffffffffff);
        let ellipse = CertifiedEllipse {
            rho: 2.0,
            max_norm: 40.0,
            real_max_norm: 1.0,
        };
        let scale = comparison(&[1.0], &ellipse).expect("comparison");
        let degree = chebyshev_degree(&ellipse, tolerance, &scale, 1).expect("degree");
        assert_eq!(degree, 101);
        let remainder = chebyshev_remainder(&ellipse, degree).expect("remainder");
        assert!(remainder <= tolerance);
        let previous = chebyshev_remainder(&ellipse, 100).expect("previous");
        assert!(previous > tolerance);
    }

    #[test]
    fn chebyshev_degree_holds_the_outward_remainder_near_integer_estimates() {
        let cases = [(40.0, 2.0, 1.0), (8.0, 1.5, 2.5), (3.0, 1.25, 4.0)];
        for (max_norm, rho, m_min) in cases {
            let ellipse = CertifiedEllipse {
                rho,
                max_norm,
                real_max_norm: 1.0,
            };
            let scale = comparison(&[m_min], &ellipse).expect("comparison");
            let ln_pref = (4.0 * max_norm).ln() - (rho - 1.0).ln();
            for boundary in [5.0_f64, 12.0, 20.0, 40.0] {
                let guess = ((ln_pref - boundary * rho.ln()) - m_min.ln()).exp();
                assert!(guess.is_finite() && guess > 0.0);
                let mut tol = f64::next_down(guess);
                for _ in 0..6 {
                    let degree = chebyshev_degree(&ellipse, tol, &scale, 1).expect("degree");
                    let remainder = chebyshev_remainder(&ellipse, degree).expect("remainder");
                    assert!(
                        outward_remainder_meets(remainder, tol, m_min),
                        "rho {rho} boundary {boundary} tol {tol:e} degree {degree} remainder {remainder:e}"
                    );
                    if degree > 1 {
                        let previous = chebyshev_remainder(&ellipse, degree - 1).expect("previous");
                        assert!(
                            !outward_remainder_meets(previous, tol, m_min),
                            "rho {rho} boundary {boundary} degree {degree} previous {previous:e}"
                        );
                    }
                    tol = f64::next_up(tol);
                }
            }
        }
    }

    #[test]
    fn chebyshev_degree_checks_a_nearly_integral_log_estimate_outwardly() {
        let tolerance = f64::from_bits(0x412248eb6e1270e6);
        let m_min = 7.0;
        let ellipse = CertifiedEllipse {
            rho: 1.0 + 2.0_f64.powi(-20),
            max_norm: 1.0,
            real_max_norm: 1.0,
        };
        let scale = comparison(&[m_min], &ellipse).expect("comparison");
        let degree = chebyshev_degree(&ellipse, tolerance, &scale, 1).expect("degree");
        assert_eq!(degree, 50);
        let remainder = chebyshev_remainder(&ellipse, degree).expect("remainder");
        let previous = chebyshev_remainder(&ellipse, degree - 1).expect("previous");
        assert!(outward_remainder_meets(remainder, tolerance, m_min));
        assert!(!outward_remainder_meets(previous, tolerance, m_min));
    }

    #[test]
    fn chebyshev_degree_raises_the_returned_minimum_until_the_outward_remainder_fits() {
        let tight = CertifiedEllipse {
            rho: f64::next_up(1.0),
            max_norm: 1.0,
            real_max_norm: 1.0,
        };
        let tight_scale = comparison(&[7.0], &tight).expect("comparison");
        let tight_tolerance = 2573485501354549.0;
        let tight_degree =
            chebyshev_degree(&tight, tight_tolerance, &tight_scale, 1).expect("degree 36");
        assert_eq!(tight_degree, 36);
        assert!(outward_remainder_meets(
            chebyshev_remainder(&tight, tight_degree).expect("remainder"),
            tight_tolerance,
            7.0
        ));
        assert!(!outward_remainder_meets(
            chebyshev_remainder(&tight, tight_degree - 1).expect("previous"),
            tight_tolerance,
            7.0
        ));

        let tail = CertifiedEllipse {
            rho: 1.5,
            max_norm: 1.0,
            real_max_norm: 1.0,
        };
        let tail_scale = comparison(&[1.0], &tail).expect("comparison");
        let tail_tolerance = f64::next_down(8.0);
        let tail_degree =
            chebyshev_degree(&tail, tail_tolerance, &tail_scale, 0).expect("degree above 0");
        assert_eq!(tail_degree, 1);
        let degree_zero = chebyshev_remainder(&tail, 0).expect("degree 0 tail");
        assert!(degree_zero >= 8.0);
        assert!(!outward_remainder_meets(degree_zero, tail_tolerance, 1.0));
        assert!(outward_remainder_meets(
            chebyshev_remainder(&tail, tail_degree).expect("remainder"),
            tail_tolerance,
            1.0
        ));
    }
}
