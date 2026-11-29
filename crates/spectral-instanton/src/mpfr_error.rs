//! Typed refusals of the MPFR certificate arithmetic.
//!
//! These types carry no MPFR values.
//! They are compiled whether or not the optional `certify-mpfr` feature is on.
//! [`crate::error::Uncertified`] embeds them and callers match on their variants.

use std::error::Error;
use std::fmt;

/// MPFR's smallest supported precision.
pub const MIN_PRECISION: u32 = 2;

/// Largest MPFR precision the certificate will run.
pub const MAX_PRECISION: u32 = 1_048_576;

/// Largest Chebyshev degree the certificate will run. A larger estimate is refused.
pub const MAX_CHEBYSHEV_DEGREE: usize = MAX_PRECISION as usize;

/// Errors reported by the rigorous Chebyshev primitives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MpfrChebError {
    /// `bits` differs from the precision `required`.
    Precision { bits: u32, required: u32 },
    /// Input dimensions differ from a two-coordinate finite orbit.
    Dimension(&'static str),
    /// A numeric input was outside its documented mathematical domain.
    Domain(&'static str),
    /// An interval operation was undefined, for example division by an
    /// interval containing zero.
    Indeterminate(&'static str),
}

impl fmt::Display for MpfrChebError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Precision { bits, required } => write!(
                f,
                "MPFR precision {bits} does not meet the required {required} bits"
            ),
            Self::Dimension(message) | Self::Domain(message) | Self::Indeterminate(message) => {
                f.write_str(message)
            }
        }
    }
}

impl Error for MpfrChebError {}

/// Sector refusal reserved for a later unit. This change stops at the Chebyshev sample and the Bernstein degree.
#[derive(Clone, Debug, PartialEq)]
pub enum MpfrSectorError {
    Interval(MpfrChebError),
    Shape(&'static str),
    Indeterminate(&'static str),
    MidpointQrResidual {
        residual_upper: f64,
        singular_lower: f64,
    },
    DeterminantContainsZero {
        sector: SectorKind,
        panels: usize,
        lower: f64,
        upper: f64,
    },
    ConjugatePoint {
        sector: SectorKind,
        panels: usize,
    },
}

impl fmt::Display for MpfrSectorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Interval(error) => error.fmt(f),
            Self::Shape(message) | Self::Indeterminate(message) => f.write_str(message),
            Self::MidpointQrResidual {
                residual_upper,
                singular_lower,
            } => write!(
                f,
                "the midpoint QR residual {residual_upper:.6e} does not verify the singular lower bound {singular_lower:.6e}"
            ),
            Self::ConjugatePoint { sector, panels } => {
                write!(
                    f,
                    "{sector:?} bordered determinant contains zero on the {panels}-panel grid"
                )
            }
            Self::DeterminantContainsZero {
                sector,
                panels,
                lower,
                upper,
            } => write!(
                f,
                "{sector:?} bordered determinant interval [{lower:.6e}, {upper:.6e}] contains zero on the {panels}-panel grid"
            ),
        }
    }
}

impl Error for MpfrSectorError {}

impl From<MpfrChebError> for MpfrSectorError {
    fn from(value: MpfrChebError) -> Self {
        Self::Interval(value)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SectorKind {
    Dirichlet,
    Neumann,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_refusal_displays_its_message() {
        let cheb = [
            (
                MpfrChebError::Precision {
                    bits: 1,
                    required: MIN_PRECISION,
                },
                "MPFR precision 1 does not meet the required 2 bits",
            ),
            (
                MpfrChebError::Precision {
                    bits: 32,
                    required: 96,
                },
                "MPFR precision 32 does not meet the required 96 bits",
            ),
            (
                MpfrChebError::Precision {
                    bits: MAX_PRECISION + 1,
                    required: MAX_PRECISION,
                },
                "MPFR precision 1048577 does not meet the required 1048576 bits",
            ),
            (MpfrChebError::Dimension("dimension text"), "dimension text"),
            (MpfrChebError::Domain("domain text"), "domain text"),
            (
                MpfrChebError::Indeterminate("indeterminate text"),
                "indeterminate text",
            ),
        ];
        for (error, expected) in cheb {
            assert_eq!(error.to_string(), expected);
        }
        let sector = [
            (
                MpfrSectorError::Interval(MpfrChebError::Precision {
                    bits: 1,
                    required: MIN_PRECISION,
                }),
                "MPFR precision 1 does not meet the required 2 bits",
            ),
            (MpfrSectorError::Shape("shape text"), "shape text"),
            (
                MpfrSectorError::Indeterminate("indeterminate text"),
                "indeterminate text",
            ),
            (
                MpfrSectorError::MidpointQrResidual {
                    residual_upper: 0.25,
                    singular_lower: 0.125,
                },
                "the midpoint QR residual 2.500000e-1 does not verify the singular lower bound 1.250000e-1",
            ),
            (
                MpfrSectorError::ConjugatePoint {
                    sector: SectorKind::Neumann,
                    panels: 8,
                },
                "Neumann bordered determinant contains zero on the 8-panel grid",
            ),
            (
                MpfrSectorError::DeterminantContainsZero {
                    sector: SectorKind::Dirichlet,
                    panels: 16,
                    lower: -0.5,
                    upper: 2.0,
                },
                "Dirichlet bordered determinant interval [-5.000000e-1, 2.000000e0] contains zero on the 16-panel grid",
            ),
        ];
        for (error, expected) in sector {
            assert_eq!(error.to_string(), expected);
        }
    }
}
