use std::path::PathBuf;

use spectral_instanton::{dense_hessian, CbePes, DirectionalProduct, Pes, PesDeriv, SiError};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("testdata")
        .join(name)
}

fn cbe_library() -> PathBuf {
    spectral_instanton::locate_cbe_library().expect("libcbe")
}

fn load_f64(name: &str) -> Vec<f64> {
    let bytes = std::fs::read(fixture(name)).expect("fixture");
    bytes
        .chunks_exact(8)
        .map(|word| f64::from_le_bytes(word.try_into().expect("f64")))
        .collect()
}

/// A surface that answers products of a fixed matrix, and nothing else.
struct Operator {
    matrix: Vec<f64>,
    side: usize,
    answer_len: usize,
    poison: Option<usize>,
    fail: Option<usize>,
    calls: usize,
    /// Per-call `(ops, scale)`; `None` makes the surface a product-only one.
    rounding: Option<Vec<(u64, f64)>>,
}

impl Operator {
    fn answer(&mut self, v: &[f64]) -> Result<Vec<f64>, SiError> {
        let call = self.calls;
        self.calls += 1;
        if self.fail == Some(call) {
            return Err(SiError::runtime("the surface refused a product"));
        }
        let mut out: Vec<f64> = (0..self.side)
            .map(|i| {
                (0..self.side)
                    .map(|j| self.matrix[i * self.side + j] * v[j])
                    .sum()
            })
            .collect();
        if self.poison == Some(call) {
            out[0] = f64::NAN;
        }
        out.truncate(self.answer_len);
        Ok(out)
    }
}

impl Pes for Operator {
    fn evaluate(&mut self, _xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
        PesDeriv {
            energy: vec![0.0; n_geom],
            gradient: None,
            hessian: None,
        }
    }

    fn has_directional_second_derivative(&self) -> bool {
        self.rounding.is_some()
    }

    fn product(&mut self, _x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        self.answer(v)
    }

    fn directional(&mut self, _x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        let call = self.calls;
        let value = self.answer(v)?;
        let (ops, scale) = self.rounding.as_ref().expect("bounded surface")[call];
        Ok(DirectionalProduct::quadratic(value, ops, scale))
    }
}

fn operator(side: usize) -> Operator {
    Operator {
        matrix: (0..side * side)
            .map(|k| (k * k) as f64 + 0.5 * k as f64 - 3.0)
            .collect(),
        side,
        answer_len: side,
        poison: None,
        fail: None,
        calls: 0,
        rounding: None,
    }
}

fn symmetric_part(matrix: &[f64], side: usize) -> Vec<f64> {
    let mut out = vec![0.0; side * side];
    for i in 0..side {
        for j in 0..side {
            out[i * side + j] = 0.5 * (matrix[i * side + j] + matrix[j * side + i]);
        }
    }
    out
}

#[test]
fn the_columns_are_the_products_with_the_unit_vectors_and_the_matrix_is_their_symmetric_part() {
    let side = 5;
    let mut pes = operator(side);
    let expected = symmetric_part(&pes.matrix, side);
    let h = dense_hessian(&mut pes, &vec![0.0; side]).expect("matrix");
    assert_eq!(h, expected);
    for i in 0..side {
        for j in 0..side {
            assert_eq!(h[i * side + j], h[j * side + i], "exactly symmetric");
        }
    }
    assert_eq!(pes.calls, side);
}

#[test]
fn a_symmetric_operator_is_returned_bit_for_bit() {
    let side = 4;
    let mut pes = operator(side);
    for i in 0..side {
        for j in 0..i {
            pes.matrix[j * side + i] = pes.matrix[i * side + j];
        }
    }
    let expected = pes.matrix.clone();
    let h = dense_hessian(&mut pes, &vec![0.0; side]).expect("matrix");
    assert_eq!(h, expected);
}

#[test]
fn an_asymmetry_beyond_the_two_columns_bounds_is_refused() {
    let side = 3;
    let mut pes = operator(side);
    pes.matrix = vec![1.0, 2.0, 0.0, 2.0 + 1e-3, 1.0, 0.0, 0.0, 0.0, 1.0];
    pes.rounding = Some(vec![(1, 1e-8), (1, 1e-8), (1, 1e-8)]);
    let err = dense_hessian(&mut pes, &[0.0; 3]).expect_err("asymmetric");
    match err {
        SiError::AsymmetricOperator {
            row,
            column,
            difference,
            bound,
        } => {
            assert_eq!((row, column), (1, 0));
            assert!((difference - 1e-3).abs() < 1e-12);
            assert!((bound - 2.0 * f64::EPSILON * 1e-8).abs() < 1e-30);
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn the_pair_is_judged_by_the_sum_of_its_own_two_columns_bounds() {
    let side = 3;
    let gap = 1e-6;
    let build = |bounds: [f64; 3]| {
        let mut pes = operator(side);
        pes.matrix = vec![1.0, 2.0, 0.0, 2.0 + gap, 1.0, 0.0, 0.0, 0.0, 1.0];
        let eps = f64::EPSILON;
        pes.rounding = Some(bounds.iter().map(|b| (1, b / eps)).collect());
        pes
    };
    // The pair (1, 0) takes columns 0 and 1. A large bound on column 2 does not
    // vouch for it, and neither does a bound spent on one column alone.
    let mut only_third = build([0.0, 0.0, 1.0]);
    assert!(matches!(
        dense_hessian(&mut only_third, &[0.0; 3]),
        Err(SiError::AsymmetricOperator { .. })
    ));
    let mut first = build([1.0, 0.0, 0.0]);
    assert!(dense_hessian(&mut first, &[0.0; 3]).is_ok());
    let mut half_each = build([0.6 * gap, 0.6 * gap, 0.0]);
    assert!(dense_hessian(&mut half_each, &[0.0; 3]).is_ok());
    let mut short = build([0.4 * gap, 0.4 * gap, 0.0]);
    assert!(matches!(
        dense_hessian(&mut short, &[0.0; 3]),
        Err(SiError::AsymmetricOperator { .. })
    ));
}

#[test]
fn a_bounded_asymmetry_is_averaged() {
    let side = 3;
    let mut pes = operator(side);
    pes.matrix = vec![1.0, 2.0, 0.0, 2.0 + 1e-9, 1.0, 0.0, 0.0, 0.0, 1.0];
    pes.rounding = Some(vec![(1_000_000, 1e3); 3]);
    let expected = symmetric_part(&pes.matrix, side);
    let h = dense_hessian(&mut pes, &[0.0; 3]).expect("within the bounds");
    assert_eq!(h, expected);
    assert_eq!(h[1], h[3]);
}

#[test]
fn a_product_only_surface_has_no_bound_so_only_the_symmetric_part_is_kept() {
    let side = 3;
    let mut pes = operator(side);
    pes.matrix = vec![1.0, 5.0, 0.0, -3.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    assert!(pes.rounding.is_none());
    let h = dense_hessian(&mut pes, &[0.0; 3]).expect("no bound to judge against");
    assert_eq!(h, symmetric_part(&pes.matrix, side));
}

#[test]
fn a_bound_that_is_not_finite_is_the_error() {
    let mut pes = operator(2);
    pes.rounding = Some(vec![(1, 1.0), (1, f64::INFINITY)]);
    let err = dense_hessian(&mut pes, &[0.0; 2]).expect_err("bound");
    assert!(matches!(err, SiError::Runtime(_)), "{err:?}");
}

/// Operations whose count, times `f64::EPSILON`, is exactly one, so that the
/// reported bound of a call is its `scale`.
const UNIT_OPS: u64 = 1 << 52;

fn pair_surface(upper: f64, lower: f64, bound: f64) -> Operator {
    let mut pes = operator(3);
    pes.matrix = vec![1.0, upper, 0.0, lower, 1.0, 0.0, 0.0, 0.0, 1.0];
    pes.rounding = Some(vec![(UNIT_OPS, bound); 3]);
    pes
}

#[test]
fn two_finite_bounds_whose_sum_overflows_are_the_error_not_an_unlimited_allowance() {
    let bound = 0.75 * f64::MAX;
    assert!((bound + bound).is_infinite());
    for (upper, lower) in [(2.0, 2.0 + 1.0e3), (2.0, 2.0), (-4.0, 4.0)] {
        let mut pes = pair_surface(upper, lower, bound);
        let err = dense_hessian(&mut pes, &[0.0; 3]).expect_err("the combined bound is infinite");
        assert!(matches!(err, SiError::Runtime(_)), "{err:?}");
    }
}

#[test]
fn bounds_near_the_largest_float_still_judge_the_pair_when_their_sum_is_finite() {
    let bound = 0.4 * f64::MAX;
    let gap = 0.9 * f64::MAX;
    let mut beyond = pair_surface(0.45 * f64::MAX, -0.45 * f64::MAX, bound);
    match dense_hessian(&mut beyond, &[0.0; 3]) {
        Err(SiError::AsymmetricOperator {
            difference,
            bound: combined,
            ..
        }) => {
            assert!(combined.is_finite() && difference.is_finite());
            assert_eq!(combined, bound + bound);
            assert_eq!(difference, gap);
        }
        other => panic!("{other:?}"),
    }
    let mut within = pair_surface(0.45 * f64::MAX, -0.45 * f64::MAX, 0.5 * f64::MAX);
    let h = dense_hessian(&mut within, &[0.0; 3]).expect("0.9 MAX is inside 1.0 MAX");
    assert_eq!(h[1], 0.0);
    assert_eq!(h[3], 0.0);
}

#[test]
fn a_difference_that_overflows_is_an_asymmetry_and_not_a_pass() {
    let mut pes = pair_surface(f64::MAX, -f64::MAX, 0.25 * f64::MAX);
    match dense_hessian(&mut pes, &[0.0; 3]) {
        Err(SiError::AsymmetricOperator {
            difference, bound, ..
        }) => {
            assert!(difference.is_infinite());
            assert!(bound.is_finite());
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn two_finite_entries_near_the_largest_float_have_a_finite_symmetric_part() {
    let mut pes = operator(3);
    pes.matrix = vec![
        1.0,
        0.9 * f64::MAX,
        -0.9 * f64::MAX,
        0.8 * f64::MAX,
        1.0,
        -0.8 * f64::MAX,
        -0.8 * f64::MAX,
        -0.9 * f64::MAX,
        1.0,
    ];
    assert!(pes.rounding.is_none());
    let (m, d) = (pes.matrix.clone(), 3);
    assert!((m[1] + m[d]).is_infinite(), "the plain sum overflows");
    let h = dense_hessian(&mut pes, &[0.0; 3]).expect("the symmetric part is representable");
    assert!(h.iter().all(|v| v.is_finite()));
    assert_eq!(h[1], 0.5 * m[1] + 0.5 * m[d]);
    assert_eq!(h[1], h[d]);
    assert_eq!(h[2], 0.5 * m[2] + 0.5 * m[2 * d]);
    assert_eq!(h[d + 2], 0.5 * m[d + 2] + 0.5 * m[2 * d + 1]);
}

#[test]
fn a_symmetric_operator_at_the_largest_float_is_returned_bit_for_bit() {
    let mut pes = operator(3);
    pes.matrix = vec![
        f64::MAX,
        f64::MAX,
        -f64::MAX,
        f64::MAX,
        1.0,
        0.0,
        -f64::MAX,
        0.0,
        f64::from_bits(1),
    ];
    let expected = pes.matrix.clone();
    let h = dense_hessian(&mut pes, &[0.0; 3]).expect("symmetric");
    assert_eq!(h, expected);
}

#[test]
fn a_refused_product_is_the_error() {
    let mut pes = operator(4);
    pes.fail = Some(2);
    let err = dense_hessian(&mut pes, &[0.0; 4]).expect_err("refusal");
    assert!(matches!(err, SiError::Runtime(_)), "{err:?}");
    assert_eq!(pes.calls, 3, "no product after the refusal");
}

#[test]
fn a_product_of_the_wrong_length_is_the_error() {
    let mut pes = operator(4);
    pes.answer_len = 3;
    let err = dense_hessian(&mut pes, &[0.0; 4]).expect_err("length");
    assert!(matches!(err, SiError::Value(_)), "{err:?}");
}

#[test]
fn a_product_that_is_not_finite_is_the_error() {
    let mut pes = operator(4);
    pes.poison = Some(1);
    let err = dense_hessian(&mut pes, &[0.0; 4]).expect_err("non-finite");
    assert!(matches!(err, SiError::Runtime(_)), "{err:?}");
}

#[test]
fn an_empty_geometry_is_the_error() {
    let mut pes = operator(1);
    let err = dense_hessian(&mut pes, &[]).expect_err("empty");
    assert!(matches!(err, SiError::Value(_)), "{err:?}");
    assert_eq!(pes.calls, 0);
}

#[test]
#[cfg_attr(
    not(feature = "cbe-surface"),
    ignore = "needs the H + CH4 surface: build with --features cbe-surface"
)]
fn the_cbe_saddle_matrix_is_symmetric_and_every_pair_sits_inside_its_own_columns_bounds() {
    let mut pes = CbePes::open(&cbe_library()).expect("CBE");
    let saddle = load_f64("cbe_saddle_x.f64");
    assert_eq!(saddle.len(), 18);
    let h = dense_hessian(&mut pes, &saddle).expect("saddle Hessian from products");
    assert_eq!(h.len(), 18 * 18);
    assert!(h.iter().all(|v| v.is_finite()));

    let mut columns = Vec::new();
    let mut bounds = Vec::new();
    let mut unit = vec![0.0; 18];
    for j in 0..18 {
        unit[j] = 1.0;
        let p = pes.directional(&saddle, &unit).expect("column");
        unit[j] = 0.0;
        bounds.push(p.roundoff());
        columns.push(p.value);
    }
    assert!(
        bounds.windows(2).any(|w| w[0] != w[1]),
        "the columns' bounds differ, so the last call's bound is not every column's"
    );
    for i in 0..18 {
        for j in 0..i {
            assert_eq!(h[i * 18 + j], h[j * 18 + i], "exactly symmetric");
            let gap = (columns[j][i] - columns[i][j]).abs();
            assert!(gap.is_finite());
            assert!(
                gap <= bounds[i] + bounds[j],
                "pair ({i},{j}): {gap:e} above {:e}",
                bounds[i] + bounds[j]
            );
            assert_eq!(h[i * 18 + j], 0.5 * (columns[j][i] + columns[i][j]));
        }
    }
}
