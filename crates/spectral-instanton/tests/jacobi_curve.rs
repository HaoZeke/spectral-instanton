//! Fixed-energy orbits on the Jacobi curve: refusals, the Legendre
//! identities on the proton well, and a timed comparison with the fixed-β
//! cold path.

use std::path::PathBuf;
use std::time::Instant;

use spectral_instanton::{
    cbe_masses, cold_ln_kappa_jacobi, cold_ln_kappa_with_options, coupled_masses, jacobi_orbit,
    pre_codata_kelvin, CbePes, ColdOptions, ColdRate, ColdSystem, CoupledWell, JacobiRate, Pes,
    PesDeriv, SiError, KB_DEFAULT,
};

/// Surface calls made before a refusal.
struct Counted {
    well: CoupledWell,
    calls: usize,
}

impl Pes for Counted {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.calls += 1;
        self.well.evaluate(xs, n_geom, n_dof, deriv)
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        self.calls += 1;
        self.well.product(x, v)
    }
}

fn proton_beta(kelvin: f64) -> f64 {
    1.0 / (KB_DEFAULT * pre_codata_kelvin(kelvin))
}

fn proton_e_ts() -> f64 {
    CoupledWell::new(1.0).evaluate(&[0.0, 0.0], 1, 2, 0).energy[0]
}

#[test]
fn a_non_finite_or_unbound_request_is_refused_before_any_surface_call() {
    let masses = coupled_masses();
    let x_ts = vec![0.0, 0.0];
    let system = ColdSystem {
        masses: &masses,
        x_ts: &x_ts,
        e_ts: proton_e_ts(),
        molecule: false,
        periodic: false,
    };
    let beta = proton_beta(150.0);
    let mut pes = Counted {
        well: CoupledWell::new(1.0),
        calls: 0,
    };
    for energy in [f64::NAN, 0.0, 1.0e-3, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(jacobi_orbit(&mut pes, &system, energy, beta, ColdOptions::default()).is_err());
    }
    for beta_max in [f64::NAN, f64::INFINITY] {
        assert!(
            jacobi_orbit(&mut pes, &system, -1.0e-2, beta_max, ColdOptions::default()).is_err()
        );
    }
    for beta in [f64::NAN, f64::INFINITY, 0.0, -beta] {
        assert!(cold_ln_kappa_jacobi(&mut pes, &system, beta, ColdOptions::default()).is_err());
    }
    let nan_ts = ColdSystem {
        e_ts: f64::NAN,
        ..system
    };
    assert!(cold_ln_kappa_jacobi(&mut pes, &nan_ts, beta, ColdOptions::default()).is_err());
    assert_eq!(pes.calls, 0);
}

/// On the proton well at 150 K the certified rate at the orbit's own period
/// agrees with the fixed-β rate at that period within their two bars, and
/// the Jacobi action `W(E)` obeys
/// `dW/dE = −β(E)`, and the bordered tangent's `dβ/dE` matches the central
/// difference of the solved periods. The step `h` moves `β` by about one
/// unit; both differences are compared within the second difference of the
/// periods, the size of their own truncation, plus the reported rounding.
#[test]
fn the_jacobi_action_is_the_legendre_transform_of_the_period() -> Result<(), SiError> {
    let masses = coupled_masses();
    let x_ts = vec![0.0, 0.0];
    let system = ColdSystem {
        masses: &masses,
        x_ts: &x_ts,
        e_ts: proton_e_ts(),
        molecule: false,
        periodic: false,
    };
    let beta = proton_beta(150.0);
    let rate = cold_ln_kappa_jacobi(
        &mut CoupledWell::new(1.0),
        &system,
        beta,
        ColdOptions::default(),
    )?;
    let fixed = cold_ln_kappa_with_options(
        &mut CoupledWell::new(1.0),
        &system,
        rate.orbit.beta,
        ColdOptions::default(),
    )?;
    let apart = (rate.at_orbit.log_kappa - fixed.log_kappa).abs();
    eprintln!(
        "jacobi at_orbit beta' {:.16e} ln {:.16} bar {:.3e}; fixed-beta at beta' ln {:.16} bar {:.3e}; apart {apart:.3e}",
        rate.orbit.beta, rate.at_orbit.log_kappa, rate.at_orbit.bar, fixed.log_kappa, fixed.bar
    );
    assert!(apart <= rate.at_orbit.bar + fixed.bar);
    let centre = rate.orbit;
    let beta_max = 2.0 * beta;
    let h = (centre.dbeta_denergy.abs()).recip();
    let solve = |energy: f64| {
        jacobi_orbit(
            &mut CoupledWell::new(1.0),
            &system,
            energy,
            beta_max,
            ColdOptions::default(),
        )
    };
    let plus = solve(centre.energy + h)?;
    let mid = solve(centre.energy)?;
    let minus = solve(centre.energy - h)?;
    let curvature = (plus.beta - 2.0 * mid.beta + minus.beta).abs();
    let rounding = plus.energy_rounding + minus.energy_rounding;
    let dw_de = (plus.jacobi_action - minus.jacobi_action) / (2.0 * h);
    let dbeta_de = (plus.beta - minus.beta) / (2.0 * h);
    eprintln!(
        "jacobi legendre E {:.12e} h {h:.3e} beta {:.12e} dW/dE {dw_de:.12e} dbeta/dE tangent {:.6e} difference {dbeta_de:.6e} curvature {curvature:.3e}",
        mid.energy, mid.beta, mid.dbeta_denergy
    );
    assert!(
        (dw_de + mid.beta).abs() <= curvature + rounding / h,
        "dW/dE {dw_de:.12e} beta {:.12e}",
        mid.beta
    );
    assert!(
        (mid.dbeta_denergy - dbeta_de).abs() * h <= curvature + rounding / h,
        "tangent {:.6e} difference {dbeta_de:.6e}",
        mid.dbeta_denergy
    );
    let retained = (mid.jacobi_action - mid.kinetic_integral).abs();
    assert!(
        (retained - mid.energy_gap).abs() <= mid.energy_rounding * mid.beta,
        "W − B {retained:.3e} energy gap {:.3e}",
        mid.energy_gap
    );
    Ok(())
}

fn cbe_library() -> PathBuf {
    spectral_instanton::locate_cbe_library().expect("libcbe")
}

fn load_f64(name: &str) -> Vec<f64> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("testdata")
        .join(name);
    let bytes = std::fs::read(path).expect("fixture");
    bytes
        .chunks_exact(8)
        .map(|word| f64::from_le_bytes(word.try_into().expect("f64")))
        .collect()
}

/// One arm's deterministic outputs. `bar` is `None` for an uncertified
/// value; `note` is printed once.
struct Row {
    log_kappa: f64,
    bar: Option<f64>,
    forces: u64,
    hvps: u64,
    k: usize,
    note: String,
}

fn fixed_row(r: ColdRate) -> Row {
    Row {
        log_kappa: r.log_kappa,
        bar: Some(r.bar),
        forces: r.forces,
        hvps: r.hvps,
        k: r.k_count,
        note: "certified at the requested beta".to_string(),
    }
}

/// The Jacobi arm's headline is the uncertified transfer to the requested
/// `β`; the certified rate at the orbit's own period is in the note.
fn jacobi_row(j: JacobiRate) -> Row {
    let a = &j.at_orbit;
    let t = &j.transfer;
    Row {
        log_kappa: t.log_kappa,
        bar: None,
        forces: a.forces,
        hvps: a.hvps,
        k: a.k_count,
        note: format!(
            "uncertified transfer to beta={:.16e}; certified at_orbit beta'={:.16e} ln={:.16} bar={:.3e}; lam_mismatch={:.3e} action_transfer={:.3e} legendre_term={:.3e} term_drift={:.3e} energy_updates={}",
            t.beta_target, j.orbit.beta, a.log_kappa, a.bar, t.lam_mismatch, t.action_transfer, t.legendre_term, t.term_drift, j.energy_updates
        ),
    }
}

/// One timed arm: the wall time of each of `samples` repeats, then the last
/// repeat's outputs or refusal.
fn time_arm<F>(label: &str, kelvin: f64, referee: f64, samples: usize, mut run: F)
where
    F: FnMut() -> Result<Row, SiError>,
{
    let mut times = Vec::with_capacity(samples);
    let mut last = None;
    for _ in 0..samples {
        let start = Instant::now();
        let got = run();
        times.push(start.elapsed().as_secs_f64() * 1.0e3);
        last = Some(got);
    }
    let raw: Vec<String> = times.iter().map(|t| format!("{t:.3}")).collect();
    match last.expect("at least one sample") {
        Ok(row) => {
            let bar = match row.bar {
                Some(bar) => format!("{bar:.3e}"),
                None => "none".to_string(),
            };
            println!(
                "BENCH arm={label} T={kelvin} ln={:.16} referee={referee} gap={:.3e} bar={bar} forces={} hvps={} k={} ms=[{}]",
                row.log_kappa,
                (row.log_kappa - referee).abs(),
                row.forces,
                row.hvps,
                row.k,
                raw.join(",")
            );
            println!("BENCH arm={label} T={kelvin} note {}", row.note);
        }
        Err(e) => println!(
            "BENCH arm={label} T={kelvin} ERR {e} ms=[{}]",
            raw.join(",")
        ),
    }
}

/// Proton 150–5 K against the GY referees and H + CH4 300 K, both arms, six
/// wall-time samples each. Ignored by default; run with `--ignored`.
#[test]
#[ignore = "timing benchmark"]
fn jacobi_curve_benchmark() {
    let samples = 6;
    // The GY referees as deposited, digits beyond f64 included.
    let referees = [
        (150.0, "1114.3970945219859"),
        (100.0, "2150.6218435445658"),
        (50.0, "5274.948415490536"),
        (20.0, "14647.750782643439461"),
        (10.0, "30268.254155744762329"),
        (5.0, "61508.567754766848121157997121391161"),
    ];
    let masses = coupled_masses();
    let x_ts = vec![0.0, 0.0];
    let system = ColdSystem {
        masses: &masses,
        x_ts: &x_ts,
        e_ts: proton_e_ts(),
        molecule: false,
        periodic: false,
    };
    for (kelvin, digits) in referees {
        let referee: f64 = digits.parse().expect("referee");
        let beta = proton_beta(kelvin);
        time_arm("fixed-beta", kelvin, referee, samples, || {
            let r = cold_ln_kappa_with_options(
                &mut CoupledWell::new(1.0),
                &system,
                beta,
                ColdOptions::default(),
            )?;
            Ok(fixed_row(r))
        });
        time_arm("jacobi", kelvin, referee, samples, || {
            let j = cold_ln_kappa_jacobi(
                &mut CoupledWell::new(1.0),
                &system,
                beta,
                ColdOptions::default(),
            )?;
            Ok(jacobi_row(j))
        });
    }

    // The independent H + CH4 referee at 300 K is 2.27340607912810677; the
    // i-PI deposited value is 2.273429139.
    let referee: f64 = "2.27340607912810677".parse().expect("referee");
    let ipi = 2.273429139;
    let saddle = load_f64("cbe_saddle_x.f64");
    let cbe = cbe_masses();
    let mut pes = CbePes::open(&cbe_library()).expect("libcbe");
    let e_ts = pes.evaluate(&saddle, 1, saddle.len(), 0).energy[0];
    let system = ColdSystem {
        masses: &cbe,
        x_ts: &saddle,
        e_ts,
        molecule: true,
        periodic: false,
    };
    let beta = 1.0 / (KB_DEFAULT * 300.0);
    println!("BENCH H+CH4 300 K independent referee 2.27340607912810677, i-PI deposited {ipi}; gap= is to the independent referee");
    time_arm("fixed-beta", 300.0, referee, samples, || {
        let r = cold_ln_kappa_with_options(&mut pes, &system, beta, ColdOptions::default())?;
        Ok(fixed_row(r))
    });
    time_arm("jacobi", 300.0, referee, samples, || {
        let j = cold_ln_kappa_jacobi(&mut pes, &system, beta, ColdOptions::default())?;
        Ok(jacobi_row(j))
    });
}
