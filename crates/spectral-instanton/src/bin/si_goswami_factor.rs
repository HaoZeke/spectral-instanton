//! Scores the Dunham–Kemble factor `G(β)` against exact and referee rates.
//!
//! Usage: `si-goswami-factor [eckart|gaussian|proton|cbe]...`; no argument
//! runs every system. Each row prints `ln κ` errors as `estimate - exact`.
//! On the Gaussian the instanton column is the family's own one-dimensional
//! steepest-descent value; on Eckart it is the cold solver's converted rate.

#[cfg(feature = "capnp-wire")]
use spectral_instanton::capnp_io::{
    write_goswami_factor_report, GoswamiFactorRowData, HostProvenanceData,
};
use spectral_instanton::{
    cbe_masses, cold_eckart_rate, cold_ln_kappa, coupled_masses, dunham_family, exact_eckart_rate,
    pre_codata_kelvin, spectral_kappa, CbePes, ColdSystem, CoupledWell, DirectionalProduct,
    DunhamFactor, DunhamFamily, Eckart, Pes, PesDeriv, SiError, KB_DEFAULT,
};

const RHOS: [f64; 8] = [0.8, 1.0, 1.2, 4.0 / 3.0, 1.5, 2.0, 3.0, 6.0];
const INTERVALS: usize = 24;

/// `V = V0 exp(-x²)` with `V0 = 1` and `m = (α/π)²/2`, so `β_c V0 = α`.
#[derive(Clone)]
struct Gaussian;

impl Gaussian {
    fn local(x: f64) -> [f64; 5] {
        let v = (-x * x).exp();
        let x2 = x * x;
        [
            v,
            -2.0 * x * v,
            (4.0 * x2 - 2.0) * v,
            (-8.0 * x2 * x + 12.0 * x) * v,
            (16.0 * x2 * x2 - 48.0 * x2 + 12.0) * v,
        ]
    }
}

impl Pes for Gaussian {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        assert_eq!(n_dof, 1);
        assert_eq!(xs.len(), n_geom);
        let jets: Vec<[f64; 5]> = xs.iter().map(|&x| Gaussian::local(x)).collect();
        PesDeriv {
            energy: jets.iter().map(|j| j[0]).collect(),
            gradient: (deriv >= 1).then(|| jets.iter().map(|j| j[1]).collect()),
            hessian: None,
        }
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        if x.len() != 1 || v.len() != 1 {
            return Err(SiError::value("Gaussian directional-product length"));
        }
        let j = Gaussian::local(x[0]);
        Ok(DirectionalProduct {
            value: vec![j[2] * v[0]],
            cubic: vec![j[3] * v[0] * v[0]],
            quartic: vec![j[4] * v[0] * v[0] * v[0]],
            ops: 16,
            scale: j[2].abs().max(j[3].abs()).max(j[4].abs()).max(1.0),
        })
    }
}

/// `opacity, ρ, ln κ` from `gauss_referee.py` (DOP853 transmission, 64
/// Gauss–Legendre panels; the 32-panel change is below 1e-13 on every row).
const GAUSSIAN_REFEREE: &[(f64, f64, f64)] = &[
    (6.0, 0.8, 1.117091893909),
    (6.0, 1.0, 1.672721446751),
    (6.0, 1.2, 2.329138060309),
    (6.0, 4.0 / 3.0, 2.817555837545),
    (6.0, 1.5, 3.478416529855),
    (6.0, 2.0, 5.720737188131),
    (6.0, 3.0, 10.855982040185),
    (12.0, 0.8, 1.186260175518),
    (12.0, 1.0, 1.931943155523),
    (12.0, 1.2, 2.942131466432),
    (12.0, 4.0 / 3.0, 3.774990980907),
    (12.0, 1.5, 4.986743002680),
    (12.0, 2.0, 9.458618383004),
    (12.0, 3.0, 20.061162580814),
];

/// The instanton with the first-order-in-`ħ` correction `Γ1 = -W2 + C1`
/// of the same family, as `ln(1 + Γ1)` and as the cumulant `Γ1`.
fn first_hbar(inst: Option<f64>, gamma1: Option<f64>) -> (Option<f64>, Option<f64>) {
    match (inst, gamma1) {
        (Some(i), Some(g)) if g > -1.0 => (Some(i + g.ln_1p()), Some(i + g)),
        (Some(i), Some(g)) => (None, Some(i + g)),
        _ => (None, None),
    }
}

fn pct(gap: f64) -> f64 {
    100.0 * gap.exp_m1()
}

fn family_line(name: &str, family: &DunhamFamily) {
    let spread = family
        .samples
        .iter()
        .fold(0.0_f64, |a, s| a.max(s.energy_spread));
    println!(
        "{name}.family beta_c={:.10e} beta_max={:.10e} nodes={} skipped={:?} forces={} hvps={} max_energy_spread={:.3e}",
        family.beta_c,
        family.beta_max,
        family.samples.len(),
        family.skipped,
        family.forces,
        family.hvps,
        spread
    );
}

fn factor_line(name: &str, f: &DunhamFactor) {
    println!(
        "{name}.factor beta={:.10e} ln_g={} factor_bar={:.2e} flux_bar={:.2e} gamma1={} c1={} w2_star={} w2_top={:.6e} family={:.2e} family_g={:.2e} moment={:.2e} quad={:.2e} tail={:.2e} above={:.2e} w0_consistency={:.2e}",
        f.beta,
        f.log_g.map_or("none".into(), |g| format!("{g:+.8e}")),
        f.factor_bar,
        f.flux_bar,
        f.gamma1.map_or("none".into(), |g| format!("{g:+.6e}")),
        f.c1_saddle.map_or("none".into(), |c| format!("{c:+.6e}")),
        f.w2_star.map_or("none".into(), |w| format!("{w:+.6e}")),
        f.w2_top,
        f.family_change,
        f.family_change_g,
        f.moment_change,
        f.quadrature_change,
        f.tail,
        f.above_change,
        f.w0_consistency
    );
}

#[cfg(feature = "capnp-wire")]
fn push_capnp_row(
    rows: &mut Vec<GoswamiFactorRowData>,
    system: &str,
    alpha: f64,
    rho: f64,
    temperature_k: f64,
    exact: f64,
    inst: Option<f64>,
    kemble: f64,
    goswami: f64,
    lin_voros: f64,
) {
    rows.push(GoswamiFactorRowData {
        system: system.to_string(),
        alpha,
        rho,
        temperature_k,
        ln_kappa_exact: exact,
        instanton_rel_err: inst.map_or(f64::NAN, |v| pct(v - exact)),
        instanton_refused: inst.is_none(),
        kemble_rel_err: pct(kemble - exact),
        goswami_rel_err: pct(goswami - exact),
        goswami_lin_voros_rel_err: pct(lin_voros - exact),
    });
}

fn eckart(#[cfg(feature = "capnp-wire")] rows: &mut Vec<GoswamiFactorRowData>) -> Result<(), SiError> {
    let tc = 300.0;
    for opacity in [6.0, 12.0] {
        let barrier = Eckart::from_opacity(opacity, tc)?;
        let x_ts = [0.0];
        let masses = [barrier.mass];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: barrier.barrier,
            molecule: false,
            periodic: false,
        };
        let beta_c = 1.0 / (KB_DEFAULT * tc);
        let mut pes = barrier.clone();
        let family = dunham_family(&mut pes, &system, 4.0 * RHOS[7] * beta_c, INTERVALS)?
            .with_energy_floor(-barrier.barrier);
        let name = format!("eckart.a{opacity}");
        family_line(&name, &family);
        println!("{name}.header rho exact | inst rpi_pc kemble dk_flux dk_inst  (ln kappa error, percent in brackets)");
        for rho in RHOS {
            let temperature = tc / rho;
            let beta = 1.0 / (KB_DEFAULT * temperature);
            let exact = exact_eckart_rate(&barrier, temperature)?.log_kappa;
            let f = family.factor(beta)?;
            factor_line(&name, &f);
            let show = |v: Option<f64>| match v {
                Some(v) => format!("{:+.5e} [{:+.4}%]", v - exact, pct(v - exact)),
                None => "refused".to_string(),
            };
            let inst = if rho > 1.0 {
                cold_eckart_rate(&barrier, temperature)
                    .ok()
                    .map(|r| r.log_kappa)
            } else {
                None
            };
            let (lin, cum) = first_hbar(inst, f.gamma1);
            let dk_inst = match (inst, f.log_g) {
                (Some(i), Some(g)) => Some(i + g),
                _ => None,
            };
            #[cfg(feature = "capnp-wire")]
            push_capnp_row(
                rows,
                "eckart",
                opacity,
                rho,
                temperature,
                exact,
                inst,
                f.log_kemble,
                f.log_flux,
                f.log_flux_voros_linear,
            );
            println!(
                "{name}.row rho={rho:.6} exact={exact:.12e} inst={} first_lin={} first_cum={} kemble={} dk_flux={} dk_voros_lin={} dk_inst={}",
                show(inst),
                show(lin),
                show(cum),
                show(Some(f.log_kemble)),
                show(Some(f.log_flux)),
                show(Some(f.log_flux_voros_linear)),
                show(dk_inst)
            );
        }
    }
    Ok(())
}

fn gaussian(#[cfg(feature = "capnp-wire")] rows: &mut Vec<GoswamiFactorRowData>) -> Result<(), SiError> {
    for opacity in [6.0, 12.0] {
        let mass = (opacity / std::f64::consts::PI).powi(2) / 2.0;
        let x_ts = [0.0];
        let masses = [mass];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: 1.0,
            molecule: false,
            periodic: false,
        };
        let beta_c = opacity;
        let mut pes = Gaussian;
        let family = dunham_family(&mut pes, &system, 4.0 * 3.0 * beta_c, INTERVALS)?
            .with_energy_floor(-1.0);
        let name = format!("gaussian.a{opacity}");
        family_line(&name, &family);
        for &(a, rho, exact) in GAUSSIAN_REFEREE {
            if a != opacity {
                continue;
            }
            let beta = rho * beta_c;
            let f = family.factor(beta)?;
            factor_line(&name, &f);
            let show = |v: Option<f64>| match v {
                Some(v) => format!("{:+.5e} [{:+.4}%]", v - exact, pct(v - exact)),
                None => "refused".to_string(),
            };
            let (lin, cum) = first_hbar(f.log_steepest, f.gamma1);
            #[cfg(feature = "capnp-wire")]
            push_capnp_row(
                rows,
                "gaussian",
                opacity,
                rho,
                0.0,
                exact,
                f.log_steepest,
                f.log_kemble,
                f.log_flux,
                f.log_flux_voros_linear,
            );
            println!(
                "{name}.row rho={rho:.6} exact={exact:.12e} inst={} first_lin={} first_cum={} kemble={} dk_flux={} dk_voros_lin={}",
                show(f.log_steepest),
                show(lin),
                show(cum),
                show(Some(f.log_kemble)),
                show(Some(f.log_flux)),
                show(Some(f.log_flux_voros_linear))
            );
        }
    }
    Ok(())
}

fn proton() -> Result<(), SiError> {
    let referees = [
        (150.0, 1114.397094521986_f64),
        (100.0, 2150.6218435445658),
        (50.0, 5274.948415490536),
    ];
    let masses = coupled_masses();
    let mut pes = CoupledWell::new(1.0);
    let saddle = [0.0, 0.0];
    let e_ts = pes.evaluate(&saddle, 1, 2, 0).energy[0];
    let system = ColdSystem {
        masses: &masses,
        x_ts: &saddle,
        e_ts,
        molecule: false,
        periodic: false,
    };
    // Beyond about 5 β_c the orbit energy sits within 1e-4 of the well
    // bottom and `dE/dβ` falls below the orbit-energy noise, so the family
    // stops at 1.3 β(100 K) and the 50 K row has no stationary orbit in it.
    let beta_low = 1.0 / (KB_DEFAULT * pre_codata_kelvin(100.0));
    let floor = -e_ts;
    let family =
        dunham_family(&mut pes, &system, 1.3 * beta_low, INTERVALS)?.with_energy_floor(floor);
    family_line("proton", &family);
    for (t, referee) in referees {
        let beta = 1.0 / (KB_DEFAULT * pre_codata_kelvin(t));
        let base = cold_ln_kappa(&mut pes, &system, beta)?.log_kappa;
        let f = family.factor(beta)?;
        factor_line("proton", &f);
        let Some(g) = f.log_g else {
            println!(
                "proton.row T={t} referee_ln={:.12e} base_ln={:.12e} base_gap={:+.3e} dk=refused: no stationary orbit in the family rho={:.4}",
                referee,
                base,
                base - referee,
                beta / family.beta_c
            );
            continue;
        };
        println!(
            "proton.row T={t} referee_ln={:.12e} base_ln={:.12e} base_gap={:+.3e} dk_ln={:.12e} ln_g={:+.6e} [{:+.4}%] first_lin_shift={} rho={:.4}",
            referee,
            base,
            base - referee,
            base + g,
            g,
            pct(g),
            f.gamma1.map_or("none".into(), |x| format!("{:+.6e}", x.ln_1p())),
            beta / family.beta_c
        );
    }
    Ok(())
}

fn cbe() -> Result<(), SiError> {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut pes = CbePes::open_located()?;
    let bytes = std::fs::read(root.join("testdata/cbe_saddle_x.f64"))
        .map_err(|e| SiError::runtime(format!("cbe saddle: {e}")))?;
    let x_ts: Vec<f64> = bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let masses = cbe_masses();
    let e_ts = pes.evaluate(&x_ts, 1, x_ts.len(), 0).energy[0];
    let system = ColdSystem {
        masses: &masses,
        x_ts: &x_ts,
        e_ts,
        molecule: true,
        periodic: false,
    };
    let temperatures = [300.0, 250.0, 200.0];
    let beta_low = 1.0 / (KB_DEFAULT * pre_codata_kelvin(200.0));
    let family = dunham_family(&mut pes, &system, 2.0 * beta_low, INTERVALS)?;
    family_line("cbe", &family);
    for t in temperatures {
        let temperature = pre_codata_kelvin(t);
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let base = spectral_kappa(&mut pes, &x_ts, e_ts, temperature)?;
        let f = family.factor(beta)?;
        factor_line("cbe", &f);
        let g = f
            .log_g
            .ok_or_else(|| SiError::runtime("the CBE factor has no stationary orbit"))?;
        let referee = if t == 300.0 {
            format!("{:.12e}", 2.2734060791281068_f64)
        } else {
            "cross-route only".into()
        };
        println!(
            "cbe.row T={t} referee_ln={referee} base_ln={:.12e} dk_ln={:.12e} ln_g={:+.6e} [{:+.4}%] first_lin_shift={} rho={:.4}",
            base.log_kappa,
            base.log_kappa + g,
            g,
            pct(g),
            f.gamma1.map_or("none".into(), |x| format!("{:+.6e}", x.ln_1p())),
            beta / family.beta_c
        );
    }
    Ok(())
}

fn main() -> Result<(), SiError> {
    spectral_instanton::flags::check_or_exit(spectral_instanton::flags::Accepted {
        valued: &["--out-capnp"],
        switches: &[],
        positional: true,
    });
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let mut out_capnp: Option<std::path::PathBuf> = None;
    let mut args = Vec::new();
    let mut i = 0;
    while i < raw_args.len() {
        if raw_args[i] == "--out-capnp" && i + 1 < raw_args.len() {
            out_capnp = Some(std::path::PathBuf::from(&raw_args[i + 1]));
            i += 2;
        } else {
            args.push(raw_args[i].clone());
            i += 1;
        }
    }
    const FAMILIES: [&str; 4] = ["eckart", "gaussian", "proton", "cbe"];
    if let Some(unknown) = args.iter().find(|a| !FAMILIES.contains(&a.as_str())) {
        eprintln!(
            "si-goswami-factor: unknown family {unknown}; known families: {}",
            FAMILIES.join(" ")
        );
        std::process::exit(2);
    }
    #[cfg(feature = "capnp-wire")]
    let mut capnp_rows: Vec<GoswamiFactorRowData> = Vec::new();
    let all = args.is_empty();
    let want = |s: &str| all || args.iter().any(|a| a == s);
    if want("eckart") {
        eckart(
            #[cfg(feature = "capnp-wire")]
            &mut capnp_rows,
        )?;
    }
    if want("gaussian") {
        gaussian(
            #[cfg(feature = "capnp-wire")]
            &mut capnp_rows,
        )?;
    }
    if want("proton") {
        proton()?;
    }
    if want("cbe") {
        cbe()?;
    }
    if let Some(path) = out_capnp {
        #[cfg(feature = "capnp-wire")]
        {
            let hostname = std::fs::read_to_string("/proc/sys/kernel/hostname")
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|_| "unknown".to_string());
            let prov = HostProvenanceData {
                hostname,
                git_sha: option_env!("SPECTRAL_INSTANTON_GIT_SHA")
                    .unwrap_or("unknown")
                    .to_string(),
                slurm_job_id: std::env::var("SLURM_JOB_ID").unwrap_or_default(),
                slurm_partition: std::env::var("SLURM_JOB_PARTITION").unwrap_or_default(),
                stackhands_modules: std::env::var("LOADEDMODULES").unwrap_or_default(),
                ..Default::default()
            };
            write_goswami_factor_report(&path, &prov, &capnp_rows)?;
        }
        #[cfg(not(feature = "capnp-wire"))]
        {
            let _ = path;
            return Err(SiError::runtime(
                "--out-capnp requires building with --features capnp-wire (or --features hpc)",
            ));
        }
    }
    Ok(())
}
