//! Newton refinement of a saddle on a Hessian kept current by Powell's
//! symmetric Broyden update. The update is rgsaddle's; the linear solve is
//! the crate's LAPACK `dgesv`.
use ndarray::{Array1, Array2, ArrayView1};
use spectral_instanton::{dense_solve, SiError};

/// A refined saddle: position, energy, gradient and the updated Hessian
/// (row-major, `d * d`).
pub struct Refined {
    pub x: Vec<f64>,
    pub energy: f64,
    pub gradient: Vec<f64>,
    pub hessian: Vec<f64>,
}

/// Newton steps `-H^-1 g`, capped so no component moves more than `cap`,
/// until the largest gradient component is below `tol`. `oracle` returns the
/// energy and gradient at a point. `observe` sees each step's index, energy
/// and largest gradient component before the convergence test.
///
/// Every oracle result, the solve, the step and the trial point are checked
/// for length and finiteness before they are used, so a refinement that
/// returns `Ok` carries finite data.
pub fn refine_saddle<F, O>(
    mut oracle: F,
    mut observe: O,
    x0: &[f64],
    h0: &[f64],
    tol: f64,
    cap: f64,
    max_steps: usize,
) -> Result<Refined, SiError>
where
    F: FnMut(&[f64]) -> (f64, Vec<f64>),
    O: FnMut(usize, f64, f64),
{
    let d = x0.len();
    if d.checked_mul(d) != Some(h0.len()) {
        return Err(SiError::value("saddle Hessian is not d * d"));
    }
    if !(tol.is_finite() && tol > 0.0 && cap.is_finite() && cap > 0.0) {
        return Err(SiError::value(
            "refinement tolerance and cap must be positive and finite",
        ));
    }
    if !all_finite(x0) || !all_finite(h0) {
        return Err(SiError::value("saddle seed is not finite"));
    }
    let mut x = x0.to_vec();
    let mut h = Array2::from_shape_vec((d, d), h0.to_vec())
        .map_err(|error| SiError::runtime(format!("saddle Hessian shape: {error}")))?;
    let (mut e, mut g) = evaluate(&mut oracle, &x)?;
    for step in 0..max_steps {
        let gmax = sup_norm(&g);
        observe(step, e, gmax);
        if gmax < tol {
            break;
        }
        let flat: Vec<f64> = h.iter().copied().collect();
        let mut s = dense_solve(&flat, d, &g)?;
        for v in s.iter_mut() {
            *v = -*v;
        }
        if s.len() != d || !all_finite(&s) {
            return Err(SiError::value("Newton step is not finite"));
        }
        let smax = sup_norm(&s);
        if smax > cap {
            for v in s.iter_mut() {
                *v *= cap / smax;
            }
        }
        let xn: Vec<f64> = x.iter().zip(&s).map(|(a, b)| a + b).collect();
        if !all_finite(&xn) {
            return Err(SiError::value("trial point is not finite"));
        }
        let (en, gn) = evaluate(&mut oracle, &xn)?;
        let y: Array1<f64> = gn.iter().zip(&g).map(|(a, b)| a - b).collect();
        if !y.iter().all(|v| v.is_finite()) {
            return Err(SiError::value("gradient change is not finite"));
        }
        rgsaddle::powell_update(&mut h, ArrayView1::from(&s), y.view()).map_err(
            |error| match error {
                rgsaddle::SaddleError::NonFinite(_) => {
                    SiError::value("updated saddle Hessian is not finite")
                }
                other => SiError::runtime(format!("Powell update: {other}")),
            },
        )?;
        if !h.iter().all(|v| v.is_finite()) {
            return Err(SiError::value("updated saddle Hessian is not finite"));
        }
        x = xn;
        e = en;
        g = gn;
    }
    if !h.iter().all(|v| v.is_finite()) {
        return Err(SiError::value("saddle Hessian is not finite"));
    }
    Ok(Refined {
        x,
        energy: e,
        gradient: g,
        hessian: h.iter().copied().collect(),
    })
}

/// Largest absolute component. A NaN anywhere makes the result NaN, where
/// `f64::max` would drop it.
fn sup_norm(values: &[f64]) -> f64 {
    values.iter().fold(0.0f64, |m, v| {
        let a = v.abs();
        if a.is_nan() || m.is_nan() {
            f64::NAN
        } else if a > m {
            a
        } else {
            m
        }
    })
}

fn all_finite(values: &[f64]) -> bool {
    values.iter().all(|v| v.is_finite())
}

fn evaluate<F>(oracle: &mut F, x: &[f64]) -> Result<(f64, Vec<f64>), SiError>
where
    F: FnMut(&[f64]) -> (f64, Vec<f64>),
{
    let (energy, gradient) = oracle(x);
    if gradient.len() != x.len() {
        return Err(SiError::value(
            "oracle gradient length differs from the point",
        ));
    }
    if !energy.is_finite() || !all_finite(&gradient) {
        return Err(SiError::value(
            "oracle returned a non-finite energy or gradient",
        ));
    }
    Ok((energy, gradient))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// f = x0^2 - y0^2 style saddle plus a quartic coupling, so the Newton
    /// step on the seed Hessian is not exact and the update has work to do.
    fn surface(x: &[f64]) -> (f64, Vec<f64>) {
        let (a, b) = (x[0], x[1]);
        let e = 0.5 * a * a - 0.5 * b * b + 0.1 * a * a * b * b + 0.05 * a * b;
        let ga = a + 0.2 * a * b * b + 0.05 * b;
        let gb = -b + 0.2 * a * a * b + 0.05 * a;
        (e, vec![ga, gb])
    }

    #[test]
    fn newton_with_powell_reaches_an_indefinite_stationary_point() {
        let seed = [1.0, 0.0, 0.0, -1.0];
        let mut seen = 0usize;
        let refined = refine_saddle(
            surface,
            |_, _, _| seen += 1,
            &[0.3, -0.2],
            &seed,
            1e-10,
            0.5,
            40,
        )
        .unwrap();
        let gmax = refined.gradient.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(gmax < 1e-10, "max gradient {gmax}");
        assert!(seen > 1);
        let (_, g) = surface(&refined.x);
        assert_eq!(g, refined.gradient);
    }

    #[test]
    fn a_step_is_capped_by_its_largest_component() {
        let seed = [1.0, 0.0, 0.0, -1.0];
        let mut energies = Vec::new();
        let refined = refine_saddle(
            surface,
            |_, e, _| energies.push(e),
            &[2.0, 2.0],
            &seed,
            1e-30,
            0.01,
            1,
        )
        .unwrap();
        let moved = refined
            .x
            .iter()
            .zip([2.0, 2.0])
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        assert!((moved - 0.01).abs() < 1e-15, "largest move {moved}");
        assert_eq!(energies.len(), 1);
    }

    fn refused<T>(result: Result<T, SiError>) -> bool {
        matches!(result, Err(SiError::Value(_)))
    }

    #[test]
    fn an_all_nan_oracle_is_refused_at_the_seed() {
        let seed = [1.0, 0.0, 0.0, -1.0];
        let result = refine_saddle(
            |_: &[f64]| (f64::NAN, vec![f64::NAN, f64::NAN]),
            |_, _, _| {},
            &[0.3, -0.2],
            &seed,
            1e-8,
            0.5,
            40,
        );
        assert!(refused(result));
    }

    #[test]
    fn a_mixed_finite_and_nan_gradient_is_refused() {
        let seed = [1.0, 0.0, 0.0, -1.0];
        let result = refine_saddle(
            |_: &[f64]| (0.0, vec![1e-12, f64::NAN]),
            |_, _, _| {},
            &[0.3, -0.2],
            &seed,
            1e-8,
            0.5,
            40,
        );
        assert!(refused(result));
    }

    #[test]
    fn a_nan_after_a_step_is_refused_before_it_is_accepted() {
        let seed = [1.0, 0.0, 0.0, -1.0];
        let mut calls = 0usize;
        let result = refine_saddle(
            |x: &[f64]| {
                calls += 1;
                if calls == 1 {
                    surface(x)
                } else {
                    (f64::NAN, vec![f64::NAN, f64::NAN])
                }
            },
            |_, _, _| {},
            &[0.3, -0.2],
            &seed,
            1e-8,
            0.5,
            40,
        );
        assert!(refused(result));
        assert_eq!(calls, 2);
    }

    #[test]
    fn a_gradient_of_the_wrong_length_is_refused() {
        let seed = [1.0, 0.0, 0.0, -1.0];
        let result = refine_saddle(
            |_: &[f64]| (0.0, vec![1.0]),
            |_, _, _| {},
            &[0.3, -0.2],
            &seed,
            1e-8,
            0.5,
            40,
        );
        assert!(refused(result));
    }

    #[test]
    fn a_non_finite_or_misshapen_seed_is_refused_without_an_oracle_call() {
        let mut calls = 0usize;
        let mut run = |x0: &[f64], h0: &[f64]| {
            refine_saddle(
                |x: &[f64]| {
                    calls += 1;
                    surface(x)
                },
                |_, _, _| {},
                x0,
                h0,
                1e-8,
                0.5,
                40,
            )
        };
        assert!(refused(run(&[0.3, -0.2], &[1.0, 0.0, 0.0])));
        assert!(refused(run(&[0.3, f64::NAN], &[1.0, 0.0, 0.0, -1.0])));
        assert!(refused(run(&[0.3, -0.2], &[1.0, 0.0, f64::INFINITY, -1.0])));
        assert_eq!(calls, 0);
    }

    #[test]
    fn a_singular_seed_hessian_is_refused_before_a_second_oracle_call() {
        let mut calls = 0usize;
        let result = refine_saddle(
            |x: &[f64]| {
                calls += 1;
                surface(x)
            },
            |_, _, _| {},
            &[0.3, -0.2],
            &[0.0, 0.0, 0.0, 0.0],
            1e-8,
            0.5,
            40,
        );
        assert!(matches!(result, Err(SiError::Runtime(_))));
        assert_eq!(calls, 1);
    }

    #[test]
    fn sup_norm_propagates_a_nan() {
        assert_eq!(sup_norm(&[]), 0.0);
        assert_eq!(sup_norm(&[1.0, -3.0, 2.0]), 3.0);
        assert!(sup_norm(&[1e-12, f64::NAN]).is_nan());
        assert!(sup_norm(&[f64::NAN, 1.0]).is_nan());
        assert!(sup_norm(&[f64::NAN]).is_nan());
    }

    #[test]
    fn a_powell_overflow_in_two_dimensions_is_refused() {
        let mut calls = 0usize;
        let result = refine_saddle(
            |_: &[f64]| {
                calls += 1;
                if calls == 1 {
                    (1.0, vec![1.5e308, 1.5e308])
                } else {
                    (0.0, vec![0.0, 0.0])
                }
            },
            |_, _, _| {},
            &[0.0, 0.0],
            &[1.0, 0.0, 0.0, 1.0],
            1e-8,
            1.0,
            40,
        );
        assert!(refused(result));
    }

    #[test]
    fn a_powell_overflow_in_four_dimensions_is_refused() {
        let mut calls = 0usize;
        let mut seed = [0.0; 16];
        for i in 0..4 {
            seed[i * 4 + i] = 1.0;
        }
        let result = refine_saddle(
            |_: &[f64]| {
                calls += 1;
                if calls == 1 {
                    (1.0, vec![1.5e308, -1.5e308, 1.5e308, -1.5e308])
                } else {
                    (0.0, vec![0.0; 4])
                }
            },
            |_, _, _| {},
            &[0.0; 4],
            &seed,
            1e-8,
            0.5,
            40,
        );
        assert!(refused(result));
    }
}
