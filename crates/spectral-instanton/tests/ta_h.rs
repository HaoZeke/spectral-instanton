//! Integration and unit tests for the periodic crystal DFT setup.
//!
//! Unit tests check `CrystalLayout` minimum-image unwrapping across
//! multi-frame inputs, atomic masses from the `.con` files, Hessian-free
//! `GpCurvaturePes` active curvature probing on pinned gpridge ABI 1.12, and
//! `verified_hill_ratio`. The full serial DFT run is marked `#[ignore]`.

use std::path::PathBuf;
#[cfg(feature = "gpridge")]
use std::path::Path;
use std::process::Command;

#[cfg(feature = "gpridge")]
use spectral_instanton::dft::active_curvature_refine;
use spectral_instanton::dft::{
    enforce_monotonic_instanton_policy, verified_hill_ratio, CrystalFrame, CrystalLayout,
    HillVerifyOrbit, AMU_TO_AU, BOHR_PER_ANGSTROM,
};
#[cfg(feature = "gpridge")]
use spectral_instanton::{GpAtomsSpec, GpCurvaturePes, HillPolicy, Pes, PesDeriv, Phase};
use spectral_instanton::{
    coupled_masses, solved_coupled_orbit, CallCounter, CoupledWell, ExternalMotion, SiError,
    KB_DEFAULT,
};

struct SimpleCon {
    box_a: [f64; 3],
    angles_deg: [f64; 3],
    symbols: Vec<String>,
    positions_a: Vec<f64>,
    fixed: Vec<bool>,
    masses_amu: Vec<f64>,
    atomic_nrs: Vec<i32>,
}

fn parse_simple_con(path: &std::path::Path) -> SimpleCon {
    let text = std::fs::read_to_string(path).expect("read .con");
    let lines: Vec<&str> = text.lines().collect();
    let bx: Vec<f64> = lines[2]
        .split_whitespace()
        .take(3)
        .map(|s| s.parse().expect("box"))
        .collect();
    let ang: Vec<f64> = lines[3]
        .split_whitespace()
        .take(3)
        .map(|s| s.parse().expect("angles"))
        .collect();
    let ntypes: usize = lines[6].trim().parse().expect("ntypes");
    let counts: Vec<usize> = lines[7]
        .split_whitespace()
        .take(ntypes)
        .map(|s| s.parse().expect("counts"))
        .collect();
    let type_masses: Vec<f64> = lines[8]
        .split_whitespace()
        .take(ntypes)
        .map(|s| s.parse().expect("mass"))
        .collect();
    let mut i = 9usize;
    let mut symbols = Vec::new();
    let mut positions_a = Vec::new();
    let mut fixed = Vec::new();
    let mut masses_amu = Vec::new();
    let mut atomic_nrs = Vec::new();
    for (type_idx, &count) in counts.iter().take(ntypes).enumerate() {
        let sym = lines[i].trim().to_string();
        let z = match sym.as_str() {
            "H" => 1,
            "Ta" => 73,
            other => panic!("unexpected test symbol {other}"),
        };
        let mass = type_masses[type_idx];
        i += 2;
        for _ in 0..count {
            let p: Vec<&str> = lines[i].split_whitespace().collect();
            symbols.push(sym.clone());
            masses_amu.push(mass);
            atomic_nrs.push(z);
            for val in &p[..3] {
                positions_a.push(val.parse().expect("coord"));
            }
            fixed.push(p[3] != "0");
            i += 1;
        }
    }
    SimpleCon {
        box_a: [bx[0], bx[1], bx[2]],
        angles_deg: [ang[0], ang[1], ang[2]],
        symbols,
        positions_a,
        fixed,
        masses_amu,
        atomic_nrs,
    }
}

#[test]
fn ta_h_crystal_unwraps_nearest_ta_across_pbc() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ts = parse_simple_con(&root.join("testdata/ta_h/ts.con"));
    let td1 = parse_simple_con(&root.join("testdata/ta_h/td1.con"));
    let td2 = parse_simple_con(&root.join("testdata/ta_h/td2.con"));

    let ts_frame = CrystalFrame {
        box_a: ts.box_a,
        angles_deg: ts.angles_deg,
        symbols: &ts.symbols,
        fixed: &ts.fixed,
        masses_amu: &ts.masses_amu,
        atomic_nrs: &ts.atomic_nrs,
        positions_a: &ts.positions_a,
    };
    let companions = [
        CrystalFrame {
            box_a: td1.box_a,
            angles_deg: td1.angles_deg,
            symbols: &td1.symbols,
            fixed: &td1.fixed,
            masses_amu: &td1.masses_amu,
            atomic_nrs: &td1.atomic_nrs,
            positions_a: &td1.positions_a,
        },
        CrystalFrame {
            box_a: td2.box_a,
            angles_deg: td2.angles_deg,
            symbols: &td2.symbols,
            fixed: &td2.fixed,
            masses_amu: &td2.masses_amu,
            atomic_nrs: &td2.atomic_nrs,
            positions_a: &td2.positions_a,
        },
    ];
    let layout = CrystalLayout::from_frames(ts_frame, &companions, None).expect("crystal layout");
    assert_eq!(layout.n_atoms, 17);
    assert_eq!(layout.mobile_atoms.len(), 6);
    assert_eq!(layout.n_mobile_dof(), 18);
    assert_eq!(layout.anchor_atom, 16);
    assert_eq!(layout.gp_anchor_atoms.len(), 11);

    let layout_two_shells =
        CrystalLayout::from_frames(ts_frame, &companions, Some(2)).expect("2-shell layout");
    assert_eq!(layout_two_shells.gp_anchor_atoms.len(), 5);

    let expected_ta = 180.94788 * AMU_TO_AU;
    let expected_h = 1.00782503 * AMU_TO_AU;
    for m in &layout.masses_au[..15] {
        assert!((*m - expected_ta).abs() <= 16.0 * f64::EPSILON * expected_ta);
    }
    for m in &layout.masses_au[15..] {
        assert!((*m - expected_h).abs() <= 16.0 * f64::EPSILON * expected_h);
    }

    let x_ts = layout
        .mobile_bohr(&ts.positions_a, &ts.positions_a)
        .expect("ts bohr");
    let x_td1 = layout
        .mobile_bohr(&td1.positions_a, &ts.positions_a)
        .expect("td1 bohr");
    let h_bohr = &x_ts[15..18];
    let half_box_bohr = 0.5 * ts.box_a[0] * BOHR_PER_ANGSTROM;
    for ta in 0..5 {
        let mut r2 = 0.0;
        for k in 0..3 {
            let d = x_ts[3 * ta + k] - h_bohr[k];
            r2 += d * d;
        }
        assert!(
            r2.sqrt() < half_box_bohr,
            "mobile Ta {ta} distance {} exceeds half box {half_box_bohr}",
            r2.sqrt()
        );
    }
    let mut hop2 = 0.0;
    for k in 0..3 {
        let d = x_ts[15 + k] - x_td1[15 + k];
        hop2 += d * d;
    }
    let hop_half_a = hop2.sqrt() / BOHR_PER_ANGSTROM;
    assert!(
        hop_half_a > 0.4 && hop_half_a < 0.8,
        "half-hop {hop_half_a} A"
    );
}

#[cfg(feature = "gpridge")]
struct Harmonic3DSaddle;

#[cfg(feature = "gpridge")]
impl Pes for Harmonic3DSaddle {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let k = [-0.04_f64, 0.08, 0.10];
        let mut energy = Vec::with_capacity(n_geom);
        let mut gradient = if deriv >= 1 {
            Some(Vec::with_capacity(n_geom * n_dof))
        } else {
            None
        };
        for i in 0..n_geom {
            let x = &xs[i * n_dof..(i + 1) * n_dof];
            let e = 0.5 * (k[0] * x[0] * x[0] + k[1] * x[1] * x[1] + k[2] * x[2] * x[2]);
            energy.push(e);
            if let Some(ref mut g) = gradient {
                for a in 0..3 {
                    g.push(k[a] * x[a]);
                }
            }
        }
        PesDeriv {
            energy,
            gradient,
            hessian: None,
        }
    }
}

#[cfg(feature = "gpridge")]
#[test]
#[ignore = "needs GPR_CAPI"]
fn ta_h_active_curvature_refine_probes_using_abi_1_12_variance() {
    let capi = std::env::var("GPR_CAPI").expect("GPR_CAPI");
    let x_ts = [0.0, 0.0, 0.0];
    let spec = GpAtomsSpec {
        atom_types: vec![0],
        atomic_nrs: vec![1],
        fixed_tail: Vec::new(),
    };
    let mut pes = GpCurvaturePes::without_saddle_hessian(
        Harmonic3DSaddle,
        Path::new(&capi),
        &x_ts,
        0.0,
        &spec,
        HillPolicy::Gp,
        |cfg| {
            cfg.sigma2 = 1e-10;
            cfg.jitter_sigma2 = 1e-12;
        },
    )
    .expect("gpridge without_saddle_hessian");
    let init_xs = [-0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0];
    pes.set_phase(Phase::Orbit);
    let _ = pes.evaluate(&init_xs, 3, 3, 1);
    let masses = [1822.8885; 3];
    let beta = 1.0 / (KB_DEFAULT * 160.0);
    let outcome = active_curvature_refine(&mut pes, &x_ts, &masses, 0.05, 1e-5, beta, Some(1));
    match outcome {
        Ok(done) => {
            assert!(done.settled, "an Ok refinement is settled");
            assert!(
                done.probes_added > 0,
                "expected transverse active probes, got {done:?}"
            );
            assert!(done.passes_run >= 1);
        }
        Err(SiError::UnsettledCurvature {
            probes_added,
            passes_run,
            worst_ratio,
        }) => {
            assert!(
                probes_added > 0,
                "probes={probes_added} ratio={worst_ratio}"
            );
            assert!(passes_run >= 1);
            assert!(worst_ratio.is_finite());
        }
        Err(err) => panic!("active_curvature_refine: {err}"),
    }

    // An impossible negative-mode count cannot settle. That is a typed refusal,
    // not an Ok report with settled == false, and it is not a rate.
    let exhausted = active_curvature_refine(&mut pes, &x_ts, &masses, 0.05, 1e-5, beta, Some(99));
    match exhausted {
        Err(SiError::UnsettledCurvature { passes_run, .. }) => {
            assert!(passes_run >= 1);
        }
        other => panic!("impossible mode target must be refused, got {other:?}"),
    }
}

#[test]
fn ta_h_verified_hill_ratio_accepts_analytic_double_well_instanton() {
    let mut well = CoupledWell::new(1.0);
    let masses = coupled_masses();
    let beta = 1.0 / (KB_DEFAULT * 150.0);
    let inst = solved_coupled_orbit(beta).expect("coupled well orbit");
    let mut counter = CallCounter::default();
    let hill_orbit = HillVerifyOrbit {
        coeff: &inst.coeff,
        k_count: inst.k_count,
        beta,
        masses: &masses,
        min_nq: 64,
        tol: 1e-4,
        motion: ExternalMotion::None,
    };
    let (ratio, _hvps, nodes, gap) =
        verified_hill_ratio(&mut well, &hill_orbit, &mut counter).expect("verified_hill_ratio");
    assert_eq!(ratio.n_negative_kept, 1);
    assert!(nodes >= 128);
    assert!(ratio.raw.is_finite());
    assert!(gap.is_finite() && gap <= 1e-4);
    let err = enforce_monotonic_instanton_policy(Some((120.0, 20.5 + 5.0e-4)), 100.0, 25.0, 1.0e-3)
        .expect_err("cooling inversion");
    match err {
        SiError::NonMonotonicInstantonRate {
            temperature_k,
            ln_k_s,
            prev_temperature_k,
            prev_ln_k_s,
        } => {
            assert_eq!(temperature_k, 100.0);
            assert_eq!(ln_k_s, 25.0);
            assert_eq!(prev_temperature_k, 120.0);
            assert_eq!(prev_ln_k_s, 20.5 + 5.0e-4);
            assert_eq!(
                err.to_string(),
                format!(
                    "non-monotonic instanton rate at 100.00 K: ln_k_s=25.000000 exceeds previous 120.00 K rate ln_k_s={:.6}",
                    20.5 + 5.0e-4
                )
            );
        }
        other => panic!("expected NonMonotonicInstantonRate, got {other}"),
    }
}

#[test]
#[ignore = "serial GPAW PW91 PAW 250 eV Ta16+H1 diffusion ladder (300 to 100 K)"]
fn ta_h_gpaw_pw91_serial_ladder() {
    let capi = std::env::var("GPR_CAPI").expect("GPR_CAPI");
    let dft_cmd = std::env::var("TAH_DFT_CMD").expect("TAH_DFT_CMD");
    let out = std::env::var("CARGO_TARGET_TMPDIR").expect("CARGO_TARGET_TMPDIR");
    let manifest = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let status = Command::new("rustup")
        .args([
            "run",
            "1.89.0",
            "cargo",
            "run",
            "--offline",
            "--release",
            "--manifest-path",
            manifest,
            "--features",
            "con,gpridge",
            "--bin",
            "si-gpridge-cpmd",
            "--",
            "--dft",
            "--dft-cmd",
            &dft_cmd,
            "--capi",
            &capi,
            "--saddle",
            root.join("testdata/ta_h/ts.con").to_str().expect("ts"),
            "--reactant",
            root.join("testdata/ta_h/td1.con").to_str().expect("td1"),
            "--product",
            root.join("testdata/ta_h/td2.con").to_str().expect("td2"),
            "--temperatures",
            "300,250,200,160,140,120,100",
            "--samples",
            "6",
            "--gradient-noise",
            "1.94469e-4",
            "--surrogate-passes",
            "8",
            "--gp-max-iter",
            "400",
            "--out",
            &out,
        ])
        .env("OMP_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1")
        .env("NUMEXPR_NUM_THREADS", "1")
        .status()
        .expect("spawn si-gpridge-cpmd --dft");
    assert!(status.success(), "si-gpridge-cpmd --dft exited {status}");
}
