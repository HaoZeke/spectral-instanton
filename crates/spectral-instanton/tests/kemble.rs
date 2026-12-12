//! Kemble uniform rate.

use spectral_instanton::{
    exact_eckart_rate, kemble_barrier_ln_kappa, kemble_ln_kappa, semiclassical_eckart_rate, Eckart,
    KembleCurvature, KembleQuery, KembleRefusal, Pes, PesDeriv, SiError, KB_DEFAULT,
};

fn curvature(x_ff: f64, beta: f64, reactant: f64) -> KembleCurvature {
    KembleCurvature {
        barrier: 1.0,
        barrier_radius: 0.0,
        omega: 1.0,
        omega_radius: 0.0,
        x_ff,
        x_ff_radius: 0.0,
        hbar: 1.0,
        beta,
        reactant_energy: reactant,
    }
}

#[test]
fn zero_anharmonicity_reproduces_the_parabolic_bell_value() {
    let beta = std::f64::consts::PI;
    let rate = kemble_barrier_ln_kappa(curvature(0.0, beta, -80.0)).expect("bell enclosure");
    let bell = (std::f64::consts::PI / 2.0).ln();
    assert!(rate.bar <= 1.0e-6, "bar {}", rate.bar);
    assert!(
        rate.lo <= bell && bell <= rate.hi,
        "bell {bell} outside [{}, {}]",
        rate.lo,
        rate.hi
    );
    assert!((rate.ln_kappa - bell).abs() <= rate.bar);
}

fn branch_root(x_ff: f64) -> f64 {
    let mut low = -2.0;
    let mut high = 2.0;
    for _ in 0..80 {
        let mid = 0.5 * (low + high);
        let delta = 1.0 - mid;
        let radicand = 1.0 + 4.0 * x_ff * delta;
        if radicand >= 0.0 {
            high = mid;
        } else {
            low = mid;
        }
    }
    high
}

#[test]
fn a_negative_radicand_is_refused() {
    let x_ff = -1.0;
    let err = kemble_barrier_ln_kappa(curvature(x_ff, 1.0, -1.0)).expect_err("radicand");
    let root = branch_root(x_ff);
    assert!((root - 0.75).abs() < 1.0e-12, "root {root}");
    assert_eq!(err.to_string(), "kemble_refusal:radicand:-1");
}

#[test]
fn a_positive_x_ff_names_the_branch_energy() {
    let err = kemble_barrier_ln_kappa(curvature(1.0, 1.0, 0.0)).expect_err("branch");
    assert_eq!(err.to_string(), "kemble_refusal:radicand:1.25");
}

struct IndexTwo;

impl Pes for IndexTwo {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let _ = (n_geom, n_dof);
        let x = xs[0];
        let y = xs[1];
        let mut gradient = None;
        if deriv >= 1 {
            gradient = Some(vec![-2.0 * x, -4.0 * y]);
        }
        PesDeriv {
            energy: vec![1.0 - x * x - 2.0 * y * y],
            gradient,
            hessian: None,
        }
    }

    fn directional(
        &mut self,
        x: &[f64],
        v: &[f64],
    ) -> Result<spectral_instanton::DirectionalProduct, SiError> {
        let _ = x;
        Ok(spectral_instanton::DirectionalProduct {
            value: vec![-2.0 * v[0], -4.0 * v[1]],
            cubic: vec![0.0, 0.0],
            quartic: vec![0.0, 0.0],
            ops: 2,
            scale: 4.0,
        })
    }
}

#[test]
fn an_index_two_saddle_is_refused() {
    let err = kemble_ln_kappa(
        IndexTwo,
        KembleQuery {
            coordinate: &[0.0, 0.0],
            masses: &[1.0, 1.0],
            temperature: 300.0,
            boltzmann: KB_DEFAULT,
            hbar: 1.0,
            reactant_energy: 0.0,
        },
    )
    .expect_err("index");
    match err {
        SiError::Index {
            expected: 1,
            found: 2,
            ..
        } => {}
        other => panic!("index refusal was {other}"),
    }
}

#[test]
fn bad_scalars_are_refused() {
    let barrier = Eckart {
        barrier: 1.0,
        width: 1.0,
        mass: 1.0,
    };
    let nan = kemble_ln_kappa(
        barrier.clone(),
        KembleQuery {
            coordinate: &[0.0],
            masses: &[1.0],
            temperature: f64::NAN,
            boltzmann: KB_DEFAULT,
            hbar: 1.0,
            reactant_energy: 0.0,
        },
    )
    .expect_err("nan");
    assert_eq!(
        nan.to_string(),
        KembleRefusal::Temperature { value: f64::NAN }.to_string()
    );
    let negative = kemble_ln_kappa(
        barrier.clone(),
        KembleQuery {
            coordinate: &[0.0],
            masses: &[1.0],
            temperature: -1.0,
            boltzmann: KB_DEFAULT,
            hbar: 1.0,
            reactant_energy: 0.0,
        },
    )
    .expect_err("negative");
    assert_eq!(
        negative.to_string(),
        KembleRefusal::Temperature { value: -1.0 }.to_string()
    );
    let mass = kemble_ln_kappa(
        barrier,
        KembleQuery {
            coordinate: &[0.0],
            masses: &[0.0],
            temperature: 300.0,
            boltzmann: KB_DEFAULT,
            hbar: 1.0,
            reactant_energy: 0.0,
        },
    )
    .expect_err("mass");
    assert_eq!(
        mass.to_string(),
        KembleRefusal::Mass {
            index: 0,
            value: 0.0
        }
        .to_string()
    );
}

struct Hill;

impl Pes for Hill {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let _ = (n_geom, n_dof);
        let x = xs[0];
        let mut gradient = None;
        if deriv >= 1 {
            gradient = Some(vec![-2.0 * x]);
        }
        PesDeriv {
            energy: vec![1.0 - x * x],
            gradient,
            hessian: None,
        }
    }

    fn directional(
        &mut self,
        x: &[f64],
        v: &[f64],
    ) -> Result<spectral_instanton::DirectionalProduct, SiError> {
        let _ = x;
        Ok(spectral_instanton::DirectionalProduct {
            value: vec![-2.0 * v[0]],
            cubic: vec![0.0],
            quartic: vec![0.0],
            ops: 2,
            scale: 2.0,
        })
    }
}

#[test]
fn a_reactant_above_the_barrier_is_refused() {
    let err = kemble_ln_kappa(
        Hill,
        KembleQuery {
            coordinate: &[0.0],
            masses: &[1.0],
            temperature: 300.0,
            boltzmann: KB_DEFAULT,
            hbar: 1.0,
            reactant_energy: 2.0,
        },
    )
    .expect_err("reactant");
    assert_eq!(
        err.to_string(),
        "kemble_refusal:reactant_above:energy=2:barrier=1"
    );
}

fn eckart_opacity_64() -> Eckart {
    let opacity = 64.0;
    let barrier = 1.0;
    let mass = 1.0;
    let omega = 2.0 * std::f64::consts::PI * barrier / opacity;
    let width = (2.0 * barrier / (mass * omega * omega)).sqrt();
    Eckart {
        barrier,
        width,
        mass,
    }
}

fn crossover_kelvin() -> f64 {
    1.0 / (KB_DEFAULT * 64.0)
}

fn branch_curvature(omega: f64, beta: f64) -> KembleCurvature {
    KembleCurvature {
        barrier: 1.0,
        barrier_radius: 0.0,
        omega,
        omega_radius: 0.0,
        x_ff: -omega * omega / 4.0,
        x_ff_radius: 0.0,
        hbar: 1.0,
        beta,
        reactant_energy: 0.0,
    }
}

fn harmonic_bell(omega: f64, beta: f64) -> spectral_instanton::KembleRate {
    kemble_barrier_ln_kappa(KembleCurvature {
        barrier: 1.0,
        barrier_radius: 0.0,
        omega,
        omega_radius: 0.0,
        x_ff: 0.0,
        x_ff_radius: 0.0,
        hbar: 1.0,
        beta,
        reactant_energy: 0.0,
    })
    .expect("harmonic bell")
}

fn steepest_descent(opacity: f64, reduced_beta: f64) -> f64 {
    let log_prefactor =
        2.0_f64.ln() + 0.5 * (std::f64::consts::PI.ln() + opacity.ln() - reduced_beta.ln());
    let gap = reduced_beta - 1.0;
    log_prefactor + opacity * gap * (gap / reduced_beta)
}

#[test]
fn eckart_kemble_beats_the_harmonic_bell_through_crossover() {
    let barrier = eckart_opacity_64();
    let omega = (2.0 * barrier.barrier / (barrier.mass * barrier.width * barrier.width)).sqrt();
    let opacity = barrier.opacity();
    let t_c = crossover_kelvin();
    // The derivative enclosure of x_FF crosses the branch, so a corner
    // radicand is negative and the surface call names the reactant.
    let surface = kemble_ln_kappa(
        barrier.clone(),
        KembleQuery {
            coordinate: &[0.0],
            masses: &[barrier.mass],
            temperature: t_c,
            boltzmann: KB_DEFAULT,
            hbar: 1.0,
            reactant_energy: 0.0,
        },
    )
    .expect_err("branch enclosure");
    assert_eq!(surface.to_string(), "kemble_refusal:radicand:0");
    let ratios = [0.8_f64, 0.9, 1.0, 1.1, 1.25, 1.5];
    // Fifty-digit values from checks/kemble_mpmath.py.
    let mpmath = [
        (0.9_f64, 3.854700486589332_f64),
        (1.0, 2.5796218352377),
        (1.25, 1.31356474394028),
    ];
    for ratio in ratios {
        let temperature = ratio * t_c;
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let rate = kemble_barrier_ln_kappa(branch_curvature(omega, beta)).expect("eckart kemble");
        assert!(rate.bar <= 1.0e-6, "bar {} at {ratio}", rate.bar);
        assert!(rate.ln_kappa.is_finite());
        let exact = exact_eckart_rate(&barrier, temperature).expect("exact");
        let bell = harmonic_bell(omega, beta);
        let kemble_gap = (rate.ln_kappa - exact.log_kappa).abs();
        let bell_gap = (bell.ln_kappa - exact.log_kappa).abs();
        assert!(
            kemble_gap < bell_gap,
            "ratio {ratio}: kemble {kemble_gap} bell {bell_gap}"
        );
        let reduced = beta * barrier.barrier / opacity;
        let instanton = steepest_descent(opacity, reduced);
        if ratio < 1.0 {
            let library = semiclassical_eckart_rate(&barrier, temperature).expect("instanton");
            assert!((library - instanton).abs() <= 1.0e-9);
        } else {
            assert!(semiclassical_eckart_rate(&barrier, temperature).is_err());
        }
        let instanton_gap = (instanton - exact.log_kappa).abs();
        if (ratio - 0.9).abs() < 1.0e-12 || (ratio - 1.1).abs() < 1.0e-12 {
            assert!(
                kemble_gap < instanton_gap,
                "ratio {ratio}: kemble {kemble_gap} instanton {instanton_gap}"
            );
        }
        for (marked, value) in mpmath {
            if (marked - ratio).abs() < 1.0e-12 {
                assert!(
                    rate.lo <= value && value <= rate.hi,
                    "mpmath {value} outside [{}, {}] at {ratio}",
                    rate.lo,
                    rate.hi
                );
            }
        }
    }
}

#[test]
fn ln_kappa_is_continuous_through_crossover() {
    let omega = 2.0 * std::f64::consts::PI / 64.0;
    let x_ff = -omega * omega / 4.0;
    let beta_c = 64.0;
    let step = 2.0_f64.powi(-20);
    let mut rates = [0.0; 2];
    for (index, sign) in [-1.0_f64, 1.0].iter().enumerate() {
        let beta = beta_c / (1.0 + sign * step);
        let rate = kemble_barrier_ln_kappa(KembleCurvature {
            barrier: 1.0,
            barrier_radius: 0.0,
            omega,
            omega_radius: 0.0,
            x_ff,
            x_ff_radius: 0.0,
            hbar: 1.0,
            beta,
            reactant_energy: 0.0,
        })
        .expect("continuity");
        assert!(rate.bar <= 1.0e-6);
        rates[index] = rate.ln_kappa;
    }
    assert!((rates[0] - rates[1]).abs() < 1.0e-4);
}

fn within_one_second<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = sender.send(work());
    });
    match receiver.recv_timeout(std::time::Duration::from_secs(1)) {
        Ok(value) => value,
        Err(_) => panic!("kemble call exceeded 1s"),
    }
}

fn touching_reactant() -> KembleCurvature {
    KembleCurvature {
        barrier: 1.0,
        barrier_radius: 0.0,
        omega: 1.0,
        omega_radius: 0.0,
        x_ff: -0.25,
        x_ff_radius: 0.0,
        hbar: 1.0,
        beta: 3.0,
        reactant_energy: 0.0,
    }
}

#[test]
fn a_radicand_touching_zero_at_the_reactant_returns() {
    let outcome = within_one_second(|| kemble_barrier_ln_kappa(touching_reactant()));
    let err = outcome.expect_err("sliver");
    assert_eq!(
        err.to_string(),
        "kemble_refusal:sliver:0.000000000000000000007776574581578769"
    );
}

#[test]
fn an_x_ff_interval_across_the_branch_returns() {
    let mut spec = touching_reactant();
    spec.x_ff = -0.22;
    spec.x_ff_radius = 0.03;
    let outcome = within_one_second(move || kemble_barrier_ln_kappa(spec));
    let err = outcome.expect_err("sliver");
    assert_eq!(
        err.to_string(),
        "kemble_refusal:sliver:0.0000000000000000004844929708719114"
    );
}

#[test]
fn a_reactant_just_above_the_branch_stays_enclosed() {
    let mut spec = touching_reactant();
    spec.x_ff = -0.249;
    let rate = kemble_barrier_ln_kappa(spec).expect("near branch");
    // Independent quadrature of the same curvature, 50 decimal digits.
    let reference = 0.2740596395900657;
    assert!(rate.bar <= 1.0e-6, "bar {}", rate.bar);
    assert!(
        rate.lo <= reference && reference <= rate.hi,
        "mpmath {reference} outside [{}, {}]",
        rate.lo,
        rate.hi
    );
}

fn eckart_box(x_ff: f64, radius: f64) -> KembleCurvature {
    let omega = 2.0 * std::f64::consts::PI / 64.0;
    KembleCurvature {
        barrier: 1.0,
        barrier_radius: 0.0,
        omega,
        omega_radius: 0.0,
        x_ff,
        x_ff_radius: radius,
        hbar: 1.0,
        beta: 64.0,
        reactant_energy: 0.0,
    }
}

#[test]
fn an_x_ff_box_with_a_negative_corner_is_refused() {
    let omega = 2.0 * std::f64::consts::PI / 64.0;
    let nominal = -omega * omega / 4.0;
    let point = kemble_barrier_ln_kappa(eckart_box(nominal - 1.0e-14, 0.0)).expect_err("point");
    assert_eq!(point.to_string(), "kemble_refusal:radicand:0");
    for radius in [1.0e-16, 1.0e-14, 1.0e-11] {
        let err = kemble_barrier_ln_kappa(eckart_box(nominal, radius)).expect_err("box");
        assert_eq!(err.to_string(), point.to_string(), "radius {radius}");
    }
}

#[test]
fn an_admissible_x_ff_box_keeps_the_mpmath_value() {
    let omega = 2.0 * std::f64::consts::PI / 64.0;
    let nominal = -omega * omega / 4.0;
    let rate = kemble_barrier_ln_kappa(eckart_box(nominal / 2.0, 1.0e-12)).expect("admissible");
    // Independent quadrature at the center of the box, 50 decimal digits.
    let reference = 2.947556639095474;
    assert!(rate.bar <= 1.0e-6, "bar {}", rate.bar);
    assert!(
        rate.lo <= reference && reference <= rate.hi,
        "mpmath {reference} outside [{}, {}]",
        rate.lo,
        rate.hi
    );
}

struct EmptyEnergy;

impl Pes for EmptyEnergy {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let _ = (xs, n_geom);
        PesDeriv {
            energy: Vec::new(),
            gradient: if deriv >= 1 {
                Some(vec![0.0; n_dof])
            } else {
                None
            },
            hessian: None,
        }
    }
}

#[test]
fn an_empty_pes_energy_is_an_error() {
    let err = kemble_ln_kappa(
        EmptyEnergy,
        KembleQuery {
            coordinate: &[0.0],
            masses: &[1.0],
            temperature: 300.0,
            boltzmann: KB_DEFAULT,
            hbar: 1.0,
            reactant_energy: 0.0,
        },
    )
    .expect_err("empty energy");
    assert_eq!(
        err.to_string(),
        "rgsaddle index: invalid parameter: point evaluation returned no energy"
    );
}

#[test]
fn a_subnormal_mass_is_refused() {
    let mass = f64::from_bits(1);
    let err = kemble_ln_kappa(
        Hill,
        KembleQuery {
            coordinate: &[0.0],
            masses: &[mass],
            temperature: 300.0,
            boltzmann: KB_DEFAULT,
            hbar: 1.0,
            reactant_energy: 0.0,
        },
    )
    .expect_err("subnormal mass");
    assert_eq!(
        err.to_string(),
        KembleRefusal::Mass {
            index: 0,
            value: mass
        }
        .to_string()
    );
}
