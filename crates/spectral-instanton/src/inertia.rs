//! Finite-Galerkin inertia from a Rayleigh matrix, a numerical symmetric
//! eigensolve, and a rigorous Weyl radius.
//!
//! This is not an LDLᵀ pivot certificate. The product callback encloses every
//! component of `A q`. Interval arithmetic encloses the Rayleigh assembly.
//! The eigensolver is checked a posteriori: matrix-multiplication roundoff,
//! the congruence residual, the eigenvector Gram defect, and the product
//! enclosure are all included in one Weyl radius. Sylvester's law transfers
//! the certified inertia through the two verified nonsingular bases.

use maryada::{EnclosureOps, Interval, IntervalOps};

use crate::error::{InertiaStage, MorseIndexRefusal, SiError};
use crate::pes::EnclosedProduct;

#[derive(Debug, Clone, PartialEq)]
pub enum InertiaFailure {
    EmptyBasis,
    BasisCount {
        expected: usize,
        actual: usize,
    },
    BasisDimension {
        vector: usize,
        expected: usize,
        actual: usize,
    },
    NonFiniteBasis {
        vector: usize,
        component: usize,
    },
    SingularBasis {
        defect: f64,
    },
    ProductDimension {
        product: usize,
        expected: usize,
        actual: usize,
    },
    NonFiniteProduct {
        product: usize,
        component: usize,
    },
    InconsistentSymmetry {
        row: usize,
        column: usize,
    },
    NonFiniteArithmetic {
        stage: InertiaStage,
    },
    Unresolved {
        certified_negative: usize,
        certified_positive: usize,
        unresolved: usize,
        radius: f64,
        dimension: usize,
    },
}

impl From<InertiaFailure> for MorseIndexRefusal {
    fn from(failure: InertiaFailure) -> Self {
        match failure {
            InertiaFailure::EmptyBasis => Self::EmptyBasis,
            InertiaFailure::BasisCount { expected, actual } => {
                Self::BasisCount { expected, actual }
            }
            InertiaFailure::BasisDimension {
                vector,
                expected,
                actual,
            } => Self::BasisDimension {
                vector,
                expected,
                actual,
            },
            InertiaFailure::NonFiniteBasis { vector, component } => {
                Self::NonFiniteBasis { vector, component }
            }
            InertiaFailure::SingularBasis { defect } => Self::SingularBasis { defect },
            InertiaFailure::ProductDimension {
                product,
                expected,
                actual,
            } => Self::ProductDimension {
                product,
                expected,
                actual,
            },
            InertiaFailure::NonFiniteProduct { product, component } => {
                Self::NonFiniteProduct { product, component }
            }
            InertiaFailure::InconsistentSymmetry { row, column } => {
                Self::InconsistentSymmetry { row, column }
            }
            InertiaFailure::NonFiniteArithmetic { stage } => Self::NonFiniteArithmetic { stage },
            InertiaFailure::Unresolved {
                certified_negative,
                certified_positive,
                unresolved,
                radius,
                dimension,
            } => Self::Unresolved {
                certified_negative,
                certified_positive,
                unresolved,
                radius,
                dimension,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InertiaCertificate {
    pub negative: usize,
    pub positive: usize,
    pub radius: f64,
    pub dimension: usize,
}

fn fail<T>(failure: InertiaFailure) -> Result<T, SiError> {
    Err(SiError::morse_index(failure.into()))
}

fn finite_interval(value: Interval) -> bool {
    !value.is_empty() && value.inf().is_finite() && value.sup().is_finite()
}

fn interval_frobenius(values: &[Interval], stage: InertiaStage) -> Result<f64, SiError> {
    let mut sum = Interval::ZERO;
    for value in values {
        if !finite_interval(*value) {
            return fail(InertiaFailure::NonFiniteArithmetic { stage });
        }
        sum += *value * *value;
        if !finite_interval(sum) {
            return fail(InertiaFailure::NonFiniteArithmetic { stage });
        }
    }
    let norm = sum.sqrt().sup();
    if !norm.is_finite() {
        return fail(InertiaFailure::NonFiniteArithmetic { stage });
    }
    Ok(norm)
}

fn point_frobenius(values: &[f64], stage: InertiaStage) -> Result<f64, SiError> {
    let mut enclosed = Vec::with_capacity(values.len());
    for value in values {
        if !value.is_finite() {
            return fail(InertiaFailure::NonFiniteArithmetic { stage });
        }
        enclosed.push(Interval::new(*value, *value));
    }
    interval_frobenius(&enclosed, stage)
}

fn exact_count(value: usize, stage: InertiaStage) -> Result<Interval, SiError> {
    if (value as u128) > (1_u128 << 53) {
        return fail(InertiaFailure::NonFiniteArithmetic { stage });
    }
    Ok(Interval::new(value as f64, value as f64))
}

fn matrix_product(
    left: &[f64],
    right: &[f64],
    dimension: usize,
    stage: InertiaStage,
) -> Result<Vec<f64>, SiError> {
    let mut out = vec![0.0; dimension * dimension];
    for row in 0..dimension {
        for column in 0..dimension {
            let mut value = 0.0;
            for inner in 0..dimension {
                value += left[row * dimension + inner] * right[inner * dimension + column];
            }
            if !value.is_finite() {
                return fail(InertiaFailure::NonFiniteArithmetic { stage });
            }
            out[row * dimension + column] = value;
        }
    }
    Ok(out)
}

fn product_roundoff(
    left: &[f64],
    right: &[f64],
    dimension: usize,
    stage: InertiaStage,
) -> Result<f64, SiError> {
    let left_norm = point_frobenius(left, stage)?;
    let right_norm = point_frobenius(right, stage)?;
    let operations = dimension
        .checked_mul(2)
        .ok_or_else(|| SiError::morse_index(MorseIndexRefusal::NonFiniteArithmetic { stage }))?;
    let scaled =
        exact_count(operations, stage)? * Interval::new(0.5 * f64::EPSILON, 0.5 * f64::EPSILON);
    if !finite_interval(scaled) || scaled.sup() >= 1.0 {
        return fail(InertiaFailure::NonFiniteArithmetic { stage });
    }
    let gamma = scaled / (Interval::ONE - scaled);
    let entries = dimension
        .checked_mul(dimension)
        .and_then(|value| value.checked_mul(2))
        .ok_or_else(|| SiError::morse_index(MorseIndexRefusal::NonFiniteArithmetic { stage }))?;
    let underflow =
        exact_count(entries, stage)? * Interval::new(f64::MIN_POSITIVE, f64::MIN_POSITIVE);
    let bound = gamma * Interval::new(left_norm, left_norm) * Interval::new(right_norm, right_norm)
        + underflow;
    if !finite_interval(bound) {
        return fail(InertiaFailure::NonFiniteArithmetic { stage });
    }
    Ok(bound.sup())
}

fn transpose(matrix: &[f64], dimension: usize) -> Vec<f64> {
    let mut out = vec![0.0; matrix.len()];
    for row in 0..dimension {
        for column in 0..dimension {
            out[column * dimension + row] = matrix[row * dimension + column];
        }
    }
    out
}

fn gram_defect_from_basis(basis: &[Vec<f64>], dimension: usize) -> Result<f64, SiError> {
    let mut defect = Vec::with_capacity(dimension * dimension);
    for left in 0..dimension {
        for right in 0..dimension {
            let mut dot = Interval::ZERO;
            for component in 0..dimension {
                let a = basis[left][component];
                let b = basis[right][component];
                if a != 0.0 && b != 0.0 {
                    dot += Interval::new(a, a) * Interval::new(b, b);
                }
            }
            if left == right {
                dot -= Interval::ONE;
            }
            defect.push(dot);
        }
    }
    interval_frobenius(&defect, InertiaStage::BasisGram)
}

fn is_canonical_basis(basis: &[Vec<f64>]) -> bool {
    for (row, values) in basis.iter().enumerate() {
        for (column, value) in values.iter().enumerate() {
            let expected = if row == column { 1.0 } else { 0.0 };
            if *value != expected {
                return false;
            }
        }
    }
    true
}

fn gram_defect_from_matrix(matrix: &[f64], dimension: usize) -> Result<f64, SiError> {
    let transposed = transpose(matrix, dimension);
    let gram = matrix_product(
        &transposed,
        matrix,
        dimension,
        InertiaStage::EigenvectorGram,
    )?;
    let rounding = product_roundoff(
        &transposed,
        matrix,
        dimension,
        InertiaStage::EigenvectorGram,
    )?;
    let mut difference = Vec::with_capacity(gram.len());
    for row in 0..dimension {
        for column in 0..dimension {
            let identity = if row == column {
                Interval::ONE
            } else {
                Interval::ZERO
            };
            difference.push(
                Interval::new(
                    gram[row * dimension + column],
                    gram[row * dimension + column],
                ) - identity,
            );
        }
    }
    let nominal = interval_frobenius(&difference, InertiaStage::EigenvectorGram)?;
    let enclosed = Interval::new(nominal, nominal) + Interval::new(rounding, rounding);
    if !finite_interval(enclosed) {
        return fail(InertiaFailure::NonFiniteArithmetic {
            stage: InertiaStage::EigenvectorGram,
        });
    }
    Ok(enclosed.sup())
}

/// Certify the inertia of a symmetric operator on a complete finite basis.
///
/// `apply(j, q_j)` must enclose the exact-real product `A q_j`. A result is
/// returned only when every Weyl interval lies strictly on one side of zero.
pub fn rayleigh_jacobi_weyl_inertia<F>(
    ambient: usize,
    basis: &[Vec<f64>],
    mut apply: F,
) -> Result<InertiaCertificate, SiError>
where
    F: FnMut(usize, &[f64]) -> Result<EnclosedProduct, SiError>,
{
    if ambient == 0 {
        return fail(InertiaFailure::EmptyBasis);
    }
    if basis.len() != ambient {
        return fail(InertiaFailure::BasisCount {
            expected: ambient,
            actual: basis.len(),
        });
    }
    for (vector, values) in basis.iter().enumerate() {
        if values.len() != ambient {
            return fail(InertiaFailure::BasisDimension {
                vector,
                expected: ambient,
                actual: values.len(),
            });
        }
        for (component, value) in values.iter().enumerate() {
            if !value.is_finite() {
                return fail(InertiaFailure::NonFiniteBasis { vector, component });
            }
        }
    }
    let canonical_basis = is_canonical_basis(basis);
    let basis_defect = if canonical_basis {
        0.0
    } else {
        gram_defect_from_basis(basis, ambient)?
    };
    if !basis_defect.is_finite() || basis_defect >= 1.0 {
        return fail(InertiaFailure::SingularBasis {
            defect: basis_defect,
        });
    }

    let mut products = Vec::with_capacity(ambient);
    for (index, vector) in basis.iter().enumerate() {
        let product = apply(index, vector)?;
        if product.value.len() != ambient || product.enclosure.len() != ambient {
            let actual = if product.value.len() != ambient {
                product.value.len()
            } else {
                product.enclosure.len()
            };
            return fail(InertiaFailure::ProductDimension {
                product: index,
                expected: ambient,
                actual,
            });
        }
        for component in 0..ambient {
            let interval = product.enclosure[component];
            if !product.value[component].is_finite()
                || !finite_interval(interval)
                || !interval.contains(product.value[component])
            {
                return fail(InertiaFailure::NonFiniteProduct {
                    product: index,
                    component,
                });
            }
        }
        products.push(product);
    }

    let mut rayleigh = vec![Interval::ZERO; ambient * ambient];
    if canonical_basis {
        for row in 0..ambient {
            for column in 0..ambient {
                rayleigh[row * ambient + column] = products[column].enclosure[row];
            }
        }
    } else {
        for row in 0..ambient {
            for column in 0..ambient {
                let mut value = Interval::ZERO;
                for component in 0..ambient {
                    let coefficient = basis[row][component];
                    if coefficient != 0.0 {
                        value += Interval::new(coefficient, coefficient)
                            * products[column].enclosure[component];
                    }
                }
                if !finite_interval(value) {
                    return fail(InertiaFailure::NonFiniteArithmetic {
                        stage: InertiaStage::RayleighAssembly,
                    });
                }
                rayleigh[row * ambient + column] = value;
            }
        }
    }

    let mut center = vec![0.0; ambient * ambient];
    let mut uncertainty = vec![Interval::ZERO; ambient * ambient];
    for row in 0..ambient {
        for column in row..ambient {
            let shared =
                rayleigh[row * ambient + column].intersection(rayleigh[column * ambient + row]);
            if shared.is_empty() || !finite_interval(shared) {
                return fail(InertiaFailure::InconsistentSymmetry { row, column });
            }
            let midpoint = shared.mid();
            if !midpoint.is_finite() {
                return fail(InertiaFailure::NonFiniteArithmetic {
                    stage: InertiaStage::RayleighAssembly,
                });
            }
            let delta = shared - Interval::new(midpoint, midpoint);
            center[row * ambient + column] = midpoint;
            center[column * ambient + row] = midpoint;
            uncertainty[row * ambient + column] = delta;
            uncertainty[column * ambient + row] = delta;
        }
    }
    let matrix_radius = interval_frobenius(&uncertainty, InertiaStage::RayleighAssembly)?;

    let (eigenvalues, eigenvectors) = crate::linalg::eigh(&center, ambient).map_err(|_| {
        SiError::morse_index(MorseIndexRefusal::NonFiniteArithmetic {
            stage: InertiaStage::Eigensolver,
        })
    })?;
    if eigenvalues.len() != ambient || eigenvectors.len() != ambient * ambient {
        return fail(InertiaFailure::NonFiniteArithmetic {
            stage: InertiaStage::Eigensolver,
        });
    }
    if eigenvalues.iter().any(|value| !value.is_finite())
        || eigenvectors.iter().any(|value| !value.is_finite())
    {
        return fail(InertiaFailure::NonFiniteArithmetic {
            stage: InertiaStage::Eigensolver,
        });
    }
    let eigenvector_defect = gram_defect_from_matrix(&eigenvectors, ambient)?;
    if !eigenvector_defect.is_finite() || eigenvector_defect >= 1.0 {
        return fail(InertiaFailure::SingularBasis {
            defect: eigenvector_defect,
        });
    }

    let transposed = transpose(&eigenvectors, ambient);
    let temporary = matrix_product(&center, &eigenvectors, ambient, InertiaStage::Congruence)?;
    let first_rounding =
        product_roundoff(&center, &eigenvectors, ambient, InertiaStage::Congruence)?;
    let congruence = matrix_product(&transposed, &temporary, ambient, InertiaStage::Congruence)?;
    let second_rounding =
        product_roundoff(&transposed, &temporary, ambient, InertiaStage::Congruence)?;
    let eigenvector_norm = point_frobenius(&eigenvectors, InertiaStage::Congruence)?;
    let congruence_rounding = Interval::new(eigenvector_norm, eigenvector_norm)
        * Interval::new(first_rounding, first_rounding)
        + Interval::new(second_rounding, second_rounding);

    let mut residual = Vec::with_capacity(congruence.len());
    for row in 0..ambient {
        for column in 0..ambient {
            let diagonal = if row == column {
                Interval::new(eigenvalues[row], eigenvalues[row])
            } else {
                Interval::ZERO
            };
            residual.push(
                Interval::new(
                    congruence[row * ambient + column],
                    congruence[row * ambient + column],
                ) - diagonal,
            );
        }
    }
    let residual_norm = interval_frobenius(&residual, InertiaStage::Congruence)?;
    let basis_scale = Interval::ONE + Interval::new(eigenvector_defect, eigenvector_defect);
    let radius = Interval::new(residual_norm, residual_norm)
        + congruence_rounding
        + basis_scale * Interval::new(matrix_radius, matrix_radius);
    if !finite_interval(radius) {
        return fail(InertiaFailure::NonFiniteArithmetic {
            stage: InertiaStage::Radius,
        });
    }
    let radius = radius.sup();
    let mut negative = 0usize;
    let mut positive = 0usize;
    let mut unresolved = 0usize;
    for value in eigenvalues {
        let enclosure = Interval::new(value, value) + Interval::new(-radius, radius);
        if enclosure.sup() < 0.0 {
            negative += 1;
        } else if enclosure.inf() > 0.0 {
            positive += 1;
        } else {
            unresolved += 1;
        }
    }
    if unresolved != 0 {
        return fail(InertiaFailure::Unresolved {
            certified_negative: negative,
            certified_positive: positive,
            unresolved,
            radius,
            dimension: ambient,
        });
    }
    Ok(InertiaCertificate {
        negative,
        positive,
        radius,
        dimension: ambient,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exact_columns(matrix: &[f64], dimension: usize) -> Vec<EnclosedProduct> {
        let mut columns = Vec::with_capacity(dimension);
        for column in 0..dimension {
            let mut value = Vec::with_capacity(dimension);
            let mut enclosure = Vec::with_capacity(dimension);
            for row in 0..dimension {
                let entry = matrix[row * dimension + column];
                value.push(entry);
                enclosure.push(Interval::new(entry, entry));
            }
            columns.push(EnclosedProduct { value, enclosure });
        }
        columns
    }

    fn identity(dimension: usize) -> Vec<Vec<f64>> {
        let mut basis = vec![vec![0.0; dimension]; dimension];
        for (index, row) in basis.iter_mut().enumerate() {
            row[index] = 1.0;
        }
        basis
    }

    fn certify_exact(matrix: &[f64], dimension: usize) -> Result<InertiaCertificate, SiError> {
        let columns = exact_columns(matrix, dimension);
        rayleigh_jacobi_weyl_inertia(dimension, &identity(dimension), |column, _| {
            Ok(columns[column].clone())
        })
    }

    #[test]
    fn whole_space_finds_the_barrier_spike() -> Result<(), SiError> {
        let mut matrix = vec![0.0; 16];
        for (index, diagonal) in [-4.0, 1.0, 2.0, -2.0].iter().enumerate() {
            matrix[index * 4 + index] = *diagonal;
        }
        let certificate = certify_exact(&matrix, 4)?;
        assert_eq!(certificate.negative, 2);
        Ok(())
    }

    #[test]
    fn a_minus_ten_with_eight_modes_has_index_three() -> Result<(), SiError> {
        let mut matrix = vec![0.0; 64];
        for mode in 1..=8 {
            matrix[(mode - 1) * 8 + mode - 1] = (mode * mode) as f64 - 10.0;
        }
        let certificate = certify_exact(&matrix, 8)?;
        assert_eq!(certificate.negative, 3);
        Ok(())
    }

    #[test]
    fn injected_second_negative_survives_f32_products() -> Result<(), SiError> {
        let matrix = [
            -3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, -0.125,
        ];
        let mut columns = Vec::new();
        for column in 0..4 {
            let mut value = Vec::new();
            let mut enclosure = Vec::new();
            for row in 0..4 {
                let exact = matrix[row * 4 + column];
                let rounded = (exact as f32) as f64;
                let interval = if exact < rounded {
                    Interval::new(exact, rounded)
                } else {
                    Interval::new(rounded, exact)
                };
                value.push(rounded);
                enclosure.push(interval);
            }
            columns.push(EnclosedProduct { value, enclosure });
        }
        let certificate =
            rayleigh_jacobi_weyl_inertia(4, &identity(4), |column, _| Ok(columns[column].clone()))?;
        assert_eq!(certificate.negative, 2);
        Ok(())
    }

    #[test]
    fn nonfinite_basis_maps_to_its_typed_variant() -> Result<(), SiError> {
        let result = rayleigh_jacobi_weyl_inertia(1, &[vec![f64::NAN]], |_, _| {
            Ok(EnclosedProduct {
                value: vec![1.0],
                enclosure: vec![Interval::ONE],
            })
        });
        match result {
            Err(SiError::MorseIndex(MorseIndexRefusal::NonFiniteBasis {
                vector: 0,
                component: 0,
            })) => Ok(()),
            Err(error) => Err(error),
            Ok(_) => Err(SiError::runtime(
                "non-finite basis returned an inertia certificate",
            )),
        }
    }
}
