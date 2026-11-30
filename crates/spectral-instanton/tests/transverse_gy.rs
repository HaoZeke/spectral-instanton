//! Separable transverse Gelfand–Yaglom checks.
//!
//! Acceptance is the method's summed bar against the exact harmonic product
//! `-Σ ln(2 sinh(β ω_j / 2))`. A bar above `1e-4` is not a certification.

use std::f64::consts::PI;

use spectral_instanton::{
    log_two_sinh, transverse_monodromy_log_det, transverse_monodromy_log_det_with_options,
    DirectionalProduct, Pes, PesDeriv, SiError, TransverseOptions, TransverseProblem,
    LN_KAPPA_CERTIFICATION_BAR,
};

struct Harmonic {
    w: Vec<f64>,
    directionals: u64,
    hessian_requests: u64,
}

impl Pes for Harmonic {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        if deriv >= 2 {
            self.hessian_requests += 1;
        }
        let mut energy = Vec::with_capacity(n_geom);
        let mut gradient = Vec::with_capacity(n_geom * n_dof);
        for g in 0..n_geom {
            let mut e = 0.0;
            for i in 0..n_dof {
                let q = xs[g * n_dof + i];
                e += 0.5 * self.w[i] * q * q;
                if deriv >= 1 {
                    gradient.push(self.w[i] * q);
                }
            }
            energy.push(e);
        }
        PesDeriv {
            energy,
            gradient: if deriv >= 1 { Some(gradient) } else { None },
            hessian: None,
        }
    }

    fn directional(&mut self, _x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        self.directionals += 1;
        let mut scale = 0.0_f64;
        let mut value = Vec::with_capacity(v.len());
        for (&w, &vi) in self.w.iter().zip(v) {
            let mag = w.abs();
            if mag > scale {
                scale = mag;
            }
            value.push(w * vi);
        }
        Ok(DirectionalProduct::quadratic(value, v.len() as u64, scale))
    }
}

struct PanicPes;

impl Pes for PanicPes {
    fn evaluate(&mut self, _: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
        panic!("input refusal must happen before a surface call");
    }

    fn directional(&mut self, _: &[f64], _: &[f64]) -> Result<DirectionalProduct, SiError> {
        panic!("input refusal must happen before a surface call");
    }
}

fn frequency_bound(w: &[f64], masses: &[f64]) -> f64 {
    let mut bound = 0.0_f64;
    for (&wi, &mi) in w.iter().zip(masses) {
        let omega = (wi.abs() / mi).sqrt();
        if omega > bound {
            bound = omega;
        }
    }
    bound
}

fn assert_exact_within_bar(got: f64, exact: f64, bar: f64) {
    assert!(bar.is_finite() && bar >= 0.0);
    assert!(
        bar <= LN_KAPPA_CERTIFICATION_BAR,
        "summed bar {bar} is above 1e-4"
    );
    assert!(
        (got - exact).abs() <= bar,
        "got {got} exact {exact} summed bar {bar}"
    );
}

#[test]
fn separable_harmonic_matches_exact_sinh_inside_the_summed_bar() {
    let beta = 8.0_f64;
    let masses = [1.5_f64, 0.75_f64];
    let omega_t = 0.65_f64;
    let w = [-0.25 * masses[0], omega_t * omega_t * masses[1]];
    let mut pes = Harmonic {
        w: w.to_vec(),
        directionals: 0,
        hessian_requests: 0,
    };
    let x0 = [0.6, 0.0];
    let x1 = [-0.6, 0.0];
    let got = transverse_monodromy_log_det(
        &TransverseProblem {
            beta,
            masses: &masses,
            x_zero: &x0,
            x_half: &x1,
            orbit_at: |tau: f64| vec![0.6 * (2.0 * PI * tau / beta).cos(), 0.0],
            tau_star: 0.25 * beta,
            omega_max: frequency_bound(&w, &masses),
        },
        &mut pes,
        LN_KAPPA_CERTIFICATION_BAR,
    )
    .expect("separable harmonic transverse monodromy");
    let exact = -log_two_sinh(0.5 * beta * omega_t).expect("exact sinh");
    assert_exact_within_bar(got.log_det_perp, exact, got.estimate);
    assert_eq!(got.sector_sign, 1);
    assert_eq!(got.transverse_negative_modes, 0);
    assert_eq!(got.products, pes.directionals);
    assert_eq!(pes.hessian_requests, 0);
    let omega = got.single_effective_omega().expect("one frequency");
    let omega_bar = got.exponent_estimates().expect("one bar")[0] / beta;
    assert!((omega - omega_t).abs() <= omega_bar);
}

#[test]
fn two_separable_transverse_modes_match_the_exact_product() {
    let beta = 1000.0_f64;
    let masses = [1.0, 1.0, 1.0];
    let omega_soft = 1.0e-3_f64;
    let omega_stiff = 0.05_f64;
    let w = [
        -((2.0 * PI / beta).powi(2)),
        omega_soft * omega_soft,
        omega_stiff * omega_stiff,
    ];
    let mut pes = Harmonic {
        w: w.to_vec(),
        directionals: 0,
        hessian_requests: 0,
    };
    let x0 = [0.5, 0.0, 0.0];
    let x1 = [-0.5, 0.0, 0.0];
    let got = transverse_monodromy_log_det(
        &TransverseProblem {
            beta,
            masses: &masses,
            x_zero: &x0,
            x_half: &x1,
            orbit_at: |tau: f64| vec![0.5 * (2.0 * PI * tau / beta).cos(), 0.0, 0.0],
            tau_star: 0.25 * beta,
            omega_max: frequency_bound(&w, &masses),
        },
        &mut pes,
        LN_KAPPA_CERTIFICATION_BAR,
    )
    .expect("two-mode harmonic transverse monodromy");
    let exact = -log_two_sinh(0.5 * beta * omega_soft).expect("soft sinh")
        - log_two_sinh(0.5 * beta * omega_stiff).expect("stiff sinh");
    assert_exact_within_bar(got.log_det_perp, exact, got.estimate);
    assert_eq!(got.sector_sign, 1);
    assert_eq!(got.transverse_negative_modes, 0);
    assert_eq!(got.products, pes.directionals);
    assert_eq!(pes.hessian_requests, 0);
    let exps = got.stability_exponents().expect("exponents");
    let bars = got.exponent_estimates().expect("bars");
    assert_eq!(exps.len(), 2);
    assert_eq!(bars.len(), 2);
    assert!((exps[0] - beta * omega_soft).abs() <= bars[0]);
    assert!((exps[1] - beta * omega_stiff).abs() <= bars[1]);
}

#[test]
fn non_finite_inputs_refuse_before_the_surface() {
    let masses = [1.0_f64, 1.0];
    let x0 = [0.6_f64, 0.0];
    let x1 = [-0.6_f64, 0.0];
    let mut pes = PanicPes;
    let orbit = |tau: f64| vec![0.6 * tau.cos(), 0.0];

    assert!(matches!(
        transverse_monodromy_log_det(
            &TransverseProblem {
                beta: f64::NAN,
                masses: &masses,
                x_zero: &x0,
                x_half: &x1,
                orbit_at: &orbit,
                tau_star: 2.0,
                omega_max: 1.0,
            },
            &mut pes,
            1.0e-4,
        ),
        Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("beta")
        })
    ));
    assert!(matches!(
        transverse_monodromy_log_det(
            &TransverseProblem {
                beta: 8.0,
                masses: &masses,
                x_zero: &x0,
                x_half: &x1,
                orbit_at: &orbit,
                tau_star: 2.0,
                omega_max: f64::INFINITY,
            },
            &mut pes,
            1.0e-4,
        ),
        Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("omega_max")
        })
    ));
    assert!(matches!(
        transverse_monodromy_log_det(
            &TransverseProblem {
                beta: -8.0,
                masses: &masses,
                x_zero: &x0,
                x_half: &x1,
                orbit_at: &orbit,
                tau_star: 2.0,
                omega_max: 1.0,
            },
            &mut pes,
            1.0e-4,
        ),
        Err(SiError::Value(message)) if message == "beta must be positive"
    ));
    let nan_point = [f64::NAN, 0.0];
    assert!(matches!(
        transverse_monodromy_log_det(
            &TransverseProblem {
                beta: 8.0,
                masses: &masses,
                x_zero: &nan_point,
                x_half: &x1,
                orbit_at: &orbit,
                tau_star: 2.0,
                omega_max: 1.0,
            },
            &mut pes,
            1.0e-4,
        ),
        Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("turning point")
        })
    ));
    assert!(matches!(
        TransverseOptions::with_tol(f64::NAN, 2),
        Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("transverse tolerance")
        })
    ));
    assert!(matches!(
        transverse_monodromy_log_det_with_options(
            &TransverseProblem {
                beta: 8.0,
                masses: &masses,
                x_zero: &x0,
                x_half: &x1,
                orbit_at: &orbit,
                tau_star: 2.0,
                omega_max: 1.0,
            },
            &mut pes,
            TransverseOptions {
                tol: 1.0e-4,
                max_qr_sweeps: 0,
            },
        ),
        Err(SiError::Value(message)) if message == "periodic QR needs at least one sweep"
    ));
}

struct NanProduct;

impl Pes for NanProduct {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let mut energy = vec![0.0; n_geom];
        let mut gradient = Vec::new();
        if deriv >= 1 {
            for g in 0..n_geom {
                let x = xs[g * n_dof];
                energy[g] = -0.125 * x * x;
                gradient.push(-0.25 * x);
                gradient.push(0.0);
            }
        }
        PesDeriv {
            energy,
            gradient: if deriv >= 1 { Some(gradient) } else { None },
            hessian: None,
        }
    }

    fn directional(&mut self, _: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        let mut value = vec![0.0; v.len()];
        value[0] = f64::NAN;
        Ok(DirectionalProduct::quadratic(value, 1, 1.0))
    }
}

struct NegativeScale;

impl Pes for NegativeScale {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let mut energy = vec![0.0; n_geom];
        let mut gradient = Vec::new();
        if deriv >= 1 {
            for g in 0..n_geom {
                let x = xs[g * n_dof];
                energy[g] = -0.125 * x * x;
                gradient.push(-0.25 * x);
                gradient.push(0.0);
            }
        }
        PesDeriv {
            energy,
            gradient: if deriv >= 1 { Some(gradient) } else { None },
            hessian: None,
        }
    }

    fn directional(&mut self, _: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        Ok(DirectionalProduct {
            value: vec![0.0; v.len()],
            cubic: vec![0.0; v.len()],
            quartic: vec![0.0; v.len()],
            ops: 1,
            scale: -1.0,
        })
    }
}

fn straight() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    (vec![1.0, 1.0], vec![0.6, 0.0], vec![-0.6, 0.0])
}

#[test]
fn non_finite_and_negative_products_refuse() {
    let beta = 8.0_f64;
    let (masses, x0, x1) = straight();
    let mut nan = NanProduct;
    assert!(matches!(
        transverse_monodromy_log_det(
            &TransverseProblem {
                beta,
                masses: &masses,
                x_zero: &x0,
                x_half: &x1,
                orbit_at: |tau: f64| vec![0.6 * (2.0 * PI * tau / beta).cos(), 0.0],
                tau_star: 0.25 * beta,
                omega_max: (0.25_f64).sqrt(),
            },
            &mut nan,
            1.0e-4,
        ),
        Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("directional product")
        })
    ));
    let mut neg = NegativeScale;
    assert!(matches!(
        transverse_monodromy_log_det(
            &TransverseProblem {
                beta,
                masses: &masses,
                x_zero: &x0,
                x_half: &x1,
                orbit_at: |tau: f64| vec![0.6 * (2.0 * PI * tau / beta).cos(), 0.0],
                tau_star: 0.25 * beta,
                omega_max: (0.25_f64).sqrt(),
            },
            &mut neg,
            1.0e-4,
        ),
        Err(SiError::Value(message))
            if message == "directional product scale must be non-negative"
    ));
}

#[test]
fn omega_max_1e18_refuses_before_a_directional_product() {
    assert_panel_storage_refused(1.0e18);
}

#[test]
fn omega_max_two_to_the_64_refuses_before_a_directional_product() {
    assert_panel_storage_refused(2.0_f64.powi(64));
}

fn assert_panel_storage_refused(omega_max: f64) {
    let masses = [1.0_f64, 1.0, 1.0];
    let x0 = [0.2_f64, 0.0, 0.0];
    let x1 = [-0.2_f64, 0.0, 0.0];
    let mut pes = PanicPes;
    assert!(
        matches!(
            transverse_monodromy_log_det(
                &TransverseProblem {
                    beta: 2.0,
                    masses: &masses,
                    x_zero: &x0,
                    x_half: &x1,
                    orbit_at: |tau: f64| vec![0.2 * tau.cos(), 0.0, 0.0],
                    tau_star: 0.5,
                    omega_max,
                },
                &mut pes,
                1.0e-4,
            ),
            Err(SiError::Runtime(message)) if message == "transverse panel storage overflowed"
        ),
        "omega_max={omega_max}"
    );
}
