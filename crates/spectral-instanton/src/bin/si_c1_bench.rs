//! Nonadiabatic instanton benchmark driver: two-panel Gauss--Lobatto
//! spectral-element instantons, log-scaled DtN determinants, four-panel
//! generalized dividing-surface crossover, and live ORCA 6.1.0 + GPRidge
//! molecular ISC suites.
//!
//! Emits schema-validated JSON and companion CSV records for Suites B1a, B1b,
//! B2, B3a, and B3b consumed by `nonadiabatic_instanton_repro`.

#[cfg(feature = "gpridge")]
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(feature = "gpridge")]
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
#[cfg(feature = "gpridge")]
use std::sync::Mutex;
#[cfg(feature = "gpridge")]
use std::time::Instant;

use clap::{Parser, Subcommand};
use rayon::prelude::*;
#[cfg(feature = "gpridge")]
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use spectral_instanton::{
    bo_instanton_1d_rate_zr, dtn_scaling_stability_probe, exact_two_channel_scattering_rate,
    eyring_tst_rate_zr, golden_rule_analytic_rate_zr, golden_rule_rate_single_rung,
    lobatto_generalized_na_rate, lobatto_golden_rule_rate, marcus_rate_zr, na_tst_and_wc_rate,
    rpi_golden_rule_rate, CallbackPes, DiabaticPair, ExactScatteringOptions,
    GeneralizedLobattoOptions, GoldenOptions, GoldenSeed, LobattoGoldenOptions, LobattoGoldenSeed,
    Pes, PesDeriv, SegmentBasis, SiError, ZarotiadisDoubleHarmonic,
};

#[cfg(feature = "gpridge")]
use spectral_instanton::{
    lobatto_golden_rule_reeval_rate, lobatto_golden_rule_surrogate_rate, DiabaticGpPes,
    GpCurvaturePes, HillPolicy, LobattoSurrogateOptions, Phase, RefitPolicy,
};

#[cfg(feature = "gpridge")]
const BOHR_PER_ANGSTROM: f64 = 1.889_726_124_625_770_2;
#[cfg(feature = "gpridge")]
const AMU_TO_ME: f64 = 1_822.888_486_209;
#[cfg(feature = "gpridge")]
const KB_HARTREE_PER_K: f64 = 3.166_811_563_455_6e-6;
#[cfg(feature = "gpridge")]
const AU_TIME_S: f64 = 2.418_884_326_585_7e-17;
#[cfg(feature = "gpridge")]
const CM_INV_TO_HARTREE: f64 = 4.556_335_252_912_0e-6;
const HARTREE_TO_KCAL_MOL: f64 = 627.509_474_063_1;
const CASPT2_SHIFT_HOUSANE_EH: f64 = -0.015_692_25;
const CASPT2_SHIFT_HOUSANE_KCAL: f64 = CASPT2_SHIFT_HOUSANE_EH * HARTREE_TO_KCAL_MOL;

#[derive(Parser, Debug)]
#[command(
    name = "si-c1-bench",
    about = "Nonadiabatic Lobatto DtN benchmark driver"
)]
struct Cli {
    #[command(subcommand)]
    cmd: BenchCmd,
}

#[derive(Subcommand, Debug)]
enum BenchCmd {
    /// Suite B1a: 1D anharmonic predissociation (normal & inverted) vs Whittaker QM.
    B1a {
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        whittaker_json: PathBuf,
    },
    /// Suite B1b: extreme beta*omega DtN scaling stability + 2D corner-cutting.
    B1b {
        #[arg(long)]
        out_dir: PathBuf,
    },
    /// Suite B2: Zarotiadis--Lawrence--Richardson arbitrary-Delta crossover sweep.
    B2 {
        #[arg(long)]
        out_dir: PathBuf,
    },
    /// Suite B3a: Reaction A (triplet cyclopentane-1,3-diyl -> singlet housane) with ORCA 6.1.0 + GPRidge.
    B3a {
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        anchors_dir: PathBuf,
        #[arg(long)]
        orca_bin: PathBuf,
        #[arg(long)]
        gpridge_lib: PathBuf,
        #[arg(long, default_value = "all")]
        variant: String,
        #[arg(long, default_value = "300,200,150,100,75,50")]
        temps: String,
        #[arg(long, default_value_t = 4)]
        orca_nprocs: usize,
        #[arg(long, default_value_t = 800)]
        orca_maxcore: usize,
        #[arg(long, default_value_t = 1)]
        max_concurrent: usize,
        #[arg(long, default_value_t = 4)]
        degree: usize,
        #[arg(long, default_value_t = 1)]
        elements: usize,
        #[arg(long, default_value_t = false)]
        eval_hop_hessians: bool,
        #[arg(long, default_value_t = false)]
        unset_slurm_mpi: bool,
        #[arg(long)]
        soc_unshifted_cm_inv: Option<f64>,
        #[arg(long)]
        soc_shifted_cm_inv: Option<f64>,
    },
    /// Merge partial B3a variant JSONs into final b3a_housane.{json,csv}.
    MergeB3a {
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        unshifted_json: PathBuf,
        #[arg(long)]
        shifted_json: PathBuf,
    },
    /// Suite B3b: Reaction D (cubane-precursor cage dione H-sub & full Br2) with ORCA 6.1.0 + GPRidge.
    B3b {
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        anchors_h_dir: PathBuf,
        #[arg(long)]
        anchors_br2_topt_dir: PathBuf,
        #[arg(long)]
        anchors_br2_mecp_dir: PathBuf,
        #[arg(long)]
        orca_bin: PathBuf,
        #[arg(long)]
        gpridge_lib: PathBuf,
        #[arg(long, default_value = "all")]
        species: String,
        #[arg(long, default_value = "300,200,100,50")]
        temps: String,
        #[arg(long, default_value_t = 8)]
        orca_nprocs: usize,
        #[arg(long, default_value_t = 800)]
        orca_maxcore: usize,
        #[arg(long, default_value_t = 1)]
        max_concurrent: usize,
        #[arg(long, default_value_t = 4)]
        degree: usize,
        #[arg(long, default_value_t = 1)]
        elements: usize,
        #[arg(long, default_value_t = false)]
        eval_hop_hessians: bool,
        #[arg(long, default_value_t = false)]
        unset_slurm_mpi: bool,
        #[arg(long)]
        soc_h_cm_inv: Option<f64>,
        #[arg(long)]
        soc_br2_cm_inv: Option<f64>,
    },
    /// Merge partial B3b species JSONs into final b3b_cagedione.{json,csv}.
    MergeB3b {
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        h_json: PathBuf,
        #[arg(long)]
        br2_json: PathBuf,
    },
}

// ---------------------------------------------------------------------------
// Generic evaluation-counting wrapper for Pes
// ---------------------------------------------------------------------------

struct CountingPes<P> {
    inner: P,
    eg_evals: Arc<AtomicUsize>,
    h_evals: Arc<AtomicUsize>,
}

impl<P: Pes> CountingPes<P> {
    fn new(inner: P, eg_evals: Arc<AtomicUsize>, h_evals: Arc<AtomicUsize>) -> Self {
        Self {
            inner,
            eg_evals,
            h_evals,
        }
    }
}

impl<P: Pes> Pes for CountingPes<P> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.eg_evals.fetch_add(n_geom, Ordering::Relaxed);
        if deriv >= 2 {
            self.h_evals.fetch_add(n_geom, Ordering::Relaxed);
        }
        self.inner.evaluate(xs, n_geom, n_dof, deriv)
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        self.eg_evals.fetch_add(n_geom, Ordering::Relaxed);
        if deriv >= 2 {
            self.h_evals.fetch_add(n_geom, Ordering::Relaxed);
        }
        self.inner.try_evaluate(xs, n_geom, n_dof, deriv)
    }

    fn set_phase(&mut self, phase: Phase) {
        self.inner.set_phase(phase);
    }

    fn spatial_dimension(&self) -> Option<usize> {
        self.inner.spatial_dimension()
    }

    fn periodic(&self) -> bool {
        self.inner.periodic()
    }
}

// ---------------------------------------------------------------------------
// Suite B1a: 1D anharmonic predissociation (normal & inverted)
// ---------------------------------------------------------------------------

fn make_predissociation_v0() -> CallbackPes<impl FnMut(&[f64], usize, usize, u8) -> PesDeriv + Send>
{
    CallbackPes::new(move |xs: &[f64], n: usize, d: usize, deriv: u8| {
        let mut e = vec![0.0; n];
        let mut g = if deriv >= 1 {
            Some(vec![0.0; n * d])
        } else {
            None
        };
        let mut h = if deriv >= 2 {
            Some(vec![0.0; n * d * d])
        } else {
            None
        };
        for i in 0..n {
            let x = xs[i];
            e[i] = 0.5 * x * x;
            if let Some(ref mut gv) = g {
                gv[i] = x;
            }
            if let Some(ref mut hv) = h {
                hv[i] = 1.0;
            }
        }
        PesDeriv {
            energy: e,
            gradient: g,
            hessian: h,
        }
    })
}

fn make_predissociation_v1(
    eps: f64,
) -> CallbackPes<impl FnMut(&[f64], usize, usize, u8) -> PesDeriv + Send> {
    let d_param = 2.0_f64;
    let alpha = 0.2_f64;
    let x0 = 5.0_f64;
    CallbackPes::new(move |xs: &[f64], n: usize, d: usize, deriv: u8| {
        let mut e = vec![0.0; n];
        let mut g = if deriv >= 1 {
            Some(vec![0.0; n * d])
        } else {
            None
        };
        let mut h = if deriv >= 2 {
            Some(vec![0.0; n * d * d])
        } else {
            None
        };
        for i in 0..n {
            let x = xs[i];
            let ex = d_param * (-2.0 * alpha * (x - x0)).exp();
            e[i] = ex - eps;
            if let Some(ref mut gv) = g {
                gv[i] = -2.0 * alpha * ex;
            }
            if let Some(ref mut hv) = h {
                hv[i] = 4.0 * alpha * alpha * ex;
            }
        }
        PesDeriv {
            energy: e,
            gradient: g,
            hessian: h,
        }
    })
}

fn run_b1a(out_dir: &Path, whittaker_json: &Path) -> Result<(), Box<dyn std::error::Error>> {
    fs::create_dir_all(out_dir)?;
    let w_text = fs::read_to_string(whittaker_json)?;
    let w_val: Value = serde_json::from_str(&w_text)?;
    let anhar = w_val["anharmonic"]
        .as_array()
        .ok_or("whittaker_referee.json missing anharmonic array")?;

    let find_whittaker = |eps_target: f64| -> Result<(f64, f64), Box<dyn std::error::Error>> {
        for item in anhar {
            let eps = item["epsilon"].as_f64().unwrap_or(f64::NAN);
            if (eps - eps_target).abs() < 1e-9 {
                let rate = item["rate"].as_f64().ok_or("missing rate")?;
                let bar = item["bar"].as_f64().ok_or("missing bar")?;
                return Ok((rate, bar));
            }
        }
        Err(format!("missing whittaker entry for epsilon={eps_target}").into())
    };

    let beta = 3.0_f64;
    let hbar = 1.0_f64;
    let mass = 1.0_f64;
    let delta = 0.01_f64;
    let target_rel_tol = 1e-6_f64;

    let mut csv_rows: Vec<Vec<String>> = Vec::new();
    let mut regimes_map = serde_json::Map::new();

    for &(rname, eps, init_hop, init_tau) in &[
        ("normal", 0.0_f64, 2.3_f64, 1.2_f64),
        ("inverted", 20.0_f64, -1.5_f64, 4.2_f64),
    ] {
        let (qm_rate, qm_bar) = find_whittaker(eps)?;

        let seed = LobattoGoldenSeed {
            hop: vec![init_hop],
            tau: init_tau,
            reactant: vec![0.0],
            reactant_energy_override: Some(0.0),
            turning_reactant: Some(vec![0.0]),
            turning_product: Some(vec![init_hop]),
        };

        // High-order converged semiclassical reference: E=(4,4), p=16.
        let mut ref_pair = DiabaticPair::new(
            make_predissociation_v0(),
            make_predissociation_v1(eps),
            delta,
            hbar,
            vec![mass],
            beta * hbar,
        )?;
        let ref_res = lobatto_golden_rule_rate(
            &mut ref_pair,
            &seed,
            &LobattoGoldenOptions {
                elements_reactant: 4,
                elements_product: 4,
                degree: 16,
                extra_quad_nodes: 4,
                newton_tolerance: 1e-13,
                max_iterations: 60,
                ..Default::default()
            },
        )?;
        eprintln!(
            "[b1a:{rname}] ref S={:.9}, tau={:.7}, hop={:.7}, rate={:.8e}, QM={:.8e}",
            ref_res.action, ref_res.tau, ref_res.hop[0], ref_res.rate, qm_rate
        );

        // 1) Two-panel Lobatto DtN ladder
        let lob_configs: &[(usize, usize, usize)] = &[
            (1, 1, 2),
            (1, 1, 3),
            (1, 1, 4),
            (1, 1, 5),
            (1, 1, 6),
            (1, 1, 8),
            (1, 1, 10),
            (1, 1, 12),
            (2, 2, 10),
        ];
        let mut lob_json = Vec::new();
        for &(e0, e1, deg) in lob_configs {
            let mut pair = DiabaticPair::new(
                make_predissociation_v0(),
                make_predissociation_v1(eps),
                delta,
                hbar,
                vec![mass],
                beta * hbar,
            )?;
            let got = lobatto_golden_rule_rate(
                &mut pair,
                &seed,
                &LobattoGoldenOptions {
                    elements_reactant: e0,
                    elements_product: e1,
                    degree: deg,
                    extra_quad_nodes: 3,
                    newton_tolerance: 1e-12,
                    max_iterations: 60,
                    ..Default::default()
                },
            )?;
            let total_dofs = 1 + (e0 + e1) * deg;
            let action_rel_err = (got.action / ref_res.action - 1.0).abs();
            let rate_rel_err = (got.rate / ref_res.rate - 1.0).abs();
            lob_json.push(json!({
                "elements_reactant": e0,
                "elements_product": e1,
                "degree": deg,
                "total_dofs": total_dofs,
                "action": got.action,
                "tau": got.tau,
                "rate": got.rate,
                "action_rel_err": action_rel_err,
                "rate_rel_err": rate_rel_err,
                "energy_grad_evals": got.energy_grad_evals,
                "hessian_evals": got.hessian_evals,
            }));
            csv_rows.push(vec![
                rname.to_string(),
                "lobatto_dtn".to_string(),
                format!("E=({e0},{e1}),p={deg}"),
                total_dofs.to_string(),
                format!("{:.15e}", got.action),
                format!("{:.15e}", got.tau),
                format!("{:.15e}", got.rate),
                format!("{:.6e}", action_rel_err),
                format!("{:.6e}", rate_rel_err),
                got.energy_grad_evals.to_string(),
                got.hessian_evals.to_string(),
            ]);
        }

        // 2) Half-range cosine/sine spectral ladder (single rung, O(n^-3))
        let cos_modes: &[usize] = &[2, 4, 6, 8, 12, 16, 24, 32];
        let mut cos_json = Vec::new();
        for &modes in cos_modes {
            let eg_cnt = Arc::new(AtomicUsize::new(0));
            let h_cnt = Arc::new(AtomicUsize::new(0));
            let mut pair = DiabaticPair::new(
                CountingPes::new(make_predissociation_v0(), eg_cnt.clone(), h_cnt.clone()),
                CountingPes::new(make_predissociation_v1(eps), eg_cnt.clone(), h_cnt.clone()),
                delta,
                hbar,
                vec![mass],
                beta * hbar,
            )?;
            let mut opts = GoldenOptions::new(modes, SegmentBasis::Cosine)?;
            opts.max_iterations = 40;
            // Tight quadrature per single rung without 5-rung overhead:
            opts.quadrature = (2 * modes + 4).max(16);
            let mut c0 = vec![0.0_f64; modes];
            c0[0] = -init_hop; // rough displacement from hop toward reactant min 0
            let c1 = vec![0.0_f64; modes];
            let gseed = GoldenSeed {
                hop: vec![init_hop],
                tau: init_tau,
                coefficients: [c0, c1],
                reactant: vec![0.0],
            };
            let got = golden_rule_rate_single_rung(&mut pair, &gseed, &opts)?;
            let eg_n = eg_cnt.load(Ordering::Relaxed);
            let h_n = h_cnt.load(Ordering::Relaxed);
            let action_rel_err = (got.action / ref_res.action - 1.0).abs();
            let rate_rel_err = (got.rate / ref_res.rate - 1.0).abs();
            cos_json.push(json!({
                "modes": modes,
                "action": got.action,
                "tau": got.tau,
                "rate": got.rate,
                "action_rel_err": action_rel_err,
                "rate_rel_err": rate_rel_err,
                "energy_grad_evals": eg_n,
                "hessian_evals": h_n,
            }));
            csv_rows.push(vec![
                rname.to_string(),
                "half_range_cosine".to_string(),
                format!("n={modes}"),
                (1 + 2 * modes).to_string(),
                format!("{:.15e}", got.action),
                format!("{:.15e}", got.tau),
                format!("{:.15e}", got.rate),
                format!("{:.6e}", action_rel_err),
                format!("{:.6e}", rate_rel_err),
                eg_n.to_string(),
                h_n.to_string(),
            ]);
        }

        // 3) Primitive RPI ladder (O(N^-2))
        let rpi_halves: &[usize] = &[4, 8, 16, 32, 64, 128];
        let mut rpi_json = Vec::new();
        for &nh in rpi_halves {
            let mut pair = DiabaticPair::new(
                make_predissociation_v0(),
                make_predissociation_v1(eps),
                delta,
                hbar,
                vec![mass],
                beta * hbar,
            )?;
            let got = rpi_golden_rule_rate(&mut pair, &seed, nh, nh, false, 1.0, 1e-12, 60)?;
            let n_tot = got.n_beads_reactant + got.n_beads_product;
            let action_rel_err = (got.action / ref_res.action - 1.0).abs();
            let rate_rel_err = (got.rate / ref_res.rate - 1.0).abs();
            rpi_json.push(json!({
                "n_beads_total": n_tot,
                "n_beads_reactant": got.n_beads_reactant,
                "n_beads_product": got.n_beads_product,
                "action": got.action,
                "tau": got.tau,
                "rate": got.rate,
                "action_rel_err": action_rel_err,
                "rate_rel_err": rate_rel_err,
                "energy_grad_evals": got.energy_grad_evals,
                "hessian_evals": got.hessian_evals,
            }));
            csv_rows.push(vec![
                rname.to_string(),
                "primitive_rpi".to_string(),
                format!("N={n_tot}"),
                n_tot.to_string(),
                format!("{:.15e}", got.action),
                format!("{:.15e}", got.tau),
                format!("{:.15e}", got.rate),
                format!("{:.6e}", action_rel_err),
                format!("{:.6e}", rate_rel_err),
                got.energy_grad_evals.to_string(),
                got.hessian_evals.to_string(),
            ]);
        }

        regimes_map.insert(
            rname.to_string(),
            json!({
                "epsilon": eps,
                "whittaker_exact": {
                    "rate": qm_rate,
                    "rate_bar": qm_bar,
                },
                "semiclassical_ref": {
                    "method_label": "Lobatto ref. ($E=(4,4),\\,p=16$)",
                    "action": ref_res.action,
                    "tau": ref_res.tau,
                    "tau_curvature": ref_res.tau_curvature,
                    "hop": ref_res.hop[0],
                    "rate": ref_res.rate,
                    "log_rate": ref_res.log_rate,
                },
                "lobatto_dtn": lob_json,
                "half_range_cosine": cos_json,
                "primitive_rpi": rpi_json,
            }),
        );
    }

    let payload = json!({
        "metadata": {
            "model": "1D harmonic-to-exponential predissociation (Richardson-Bauer-Thoss 2014)",
            "beta": beta,
            "hbar": hbar,
            "mass": mass,
            "delta": delta,
            "target_rel_tol": target_rel_tol,
        },
        "regimes": Value::Object(regimes_map),
    });

    write_json_pretty(&out_dir.join("b1a_whittaker.json"), &payload)?;
    write_csv_rows(
        &out_dir.join("b1a_whittaker.csv"),
        &[
            "regime",
            "method",
            "config",
            "total_dofs",
            "action",
            "tau",
            "rate",
            "action_rel_err",
            "rate_rel_err",
            "energy_grad_evals",
            "hessian_evals",
        ],
        &csv_rows,
    )?;
    eprintln!("[b1a] wrote b1a_whittaker.json and b1a_whittaker.csv");
    Ok(())
}

// ---------------------------------------------------------------------------
// Suite B1b: DtN stability cliff + 2D corner-cutting
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct TwoDModel {
    omega_x: f64,
    omega_y: f64,
    d_exp: f64,
    alpha: f64,
    x0: f64,
    gamma0: f64,
    gamma1: f64,
    y1: f64,
    x_c: f64,
    delta: f64,
}

impl TwoDModel {
    fn canonical() -> Self {
        Self {
            omega_x: 1.0,
            omega_y: 1.2,
            d_exp: 2.0,
            alpha: 0.2,
            x0: 5.0,
            gamma0: 0.35,
            gamma1: -0.35,
            y1: 1.8,
            x_c: 1.5,
            delta: 0.01,
        }
    }

    fn eval_v0(&self, x: f64, y: f64) -> (f64, [f64; 2], [f64; 4]) {
        let kx = self.omega_x * self.omega_x;
        let ky = self.omega_y * self.omega_y;
        let dy = y - self.gamma0 * x;
        let e = 0.5 * kx * x * x + 0.5 * ky * dy * dy;
        let gx = kx * x - ky * self.gamma0 * dy;
        let gy = ky * dy;
        let hxx = kx + ky * self.gamma0 * self.gamma0;
        let hxy = -ky * self.gamma0;
        let hyy = ky;
        (e, [gx, gy], [hxx, hxy, hxy, hyy])
    }

    fn eval_v1(&self, x: f64, y: f64) -> (f64, [f64; 2], [f64; 4]) {
        let ky = self.omega_y * self.omega_y;
        let ex = self.d_exp * (-2.0 * self.alpha * (x - self.x0)).exp();
        let dy = y - self.y1 - self.gamma1 * (x - self.x_c);
        let e = ex + 0.5 * ky * dy * dy;
        let gx = -2.0 * self.alpha * ex - ky * self.gamma1 * dy;
        let gy = ky * dy;
        let hxx = 4.0 * self.alpha * self.alpha * ex + ky * self.gamma1 * self.gamma1;
        let hxy = -ky * self.gamma1;
        let hyy = ky;
        (e, [gx, gy], [hxx, hxy, hxy, hyy])
    }

    fn v0_pes(&self) -> CallbackPes<impl FnMut(&[f64], usize, usize, u8) -> PesDeriv + Send> {
        let m = *self;
        CallbackPes::new(move |xs: &[f64], n: usize, d: usize, deriv: u8| {
            let mut e = vec![0.0; n];
            let mut g = if deriv >= 1 {
                Some(vec![0.0; n * d])
            } else {
                None
            };
            let mut h = if deriv >= 2 {
                Some(vec![0.0; n * d * d])
            } else {
                None
            };
            for i in 0..n {
                let (ei, gi, hi) = m.eval_v0(xs[2 * i], xs[2 * i + 1]);
                e[i] = ei;
                if let Some(ref mut gv) = g {
                    gv[2 * i] = gi[0];
                    gv[2 * i + 1] = gi[1];
                }
                if let Some(ref mut hv) = h {
                    hv[4 * i..4 * i + 4].copy_from_slice(&hi);
                }
            }
            PesDeriv {
                energy: e,
                gradient: g,
                hessian: h,
            }
        })
    }

    fn v1_pes(&self) -> CallbackPes<impl FnMut(&[f64], usize, usize, u8) -> PesDeriv + Send> {
        let m = *self;
        CallbackPes::new(move |xs: &[f64], n: usize, d: usize, deriv: u8| {
            let mut e = vec![0.0; n];
            let mut g = if deriv >= 1 {
                Some(vec![0.0; n * d])
            } else {
                None
            };
            let mut h = if deriv >= 2 {
                Some(vec![0.0; n * d * d])
            } else {
                None
            };
            for i in 0..n {
                let (ei, gi, hi) = m.eval_v1(xs[2 * i], xs[2 * i + 1]);
                e[i] = ei;
                if let Some(ref mut gv) = g {
                    gv[2 * i] = gi[0];
                    gv[2 * i + 1] = gi[1];
                }
                if let Some(ref mut hv) = h {
                    hv[4 * i..4 * i + 4].copy_from_slice(&hi);
                }
            }
            PesDeriv {
                energy: e,
                gradient: g,
                hessian: h,
            }
        })
    }

    /// Solve MECP: minimize V0(x,y) subject to V0(x,y) - V1(x,y) = 0 via 3x3 Newton.
    fn find_mecp(&self) -> Result<([f64; 2], f64), Box<dyn std::error::Error>> {
        let mut x = 2.0_f64;
        let mut y = 1.0_f64;
        let mut lam = 0.5_f64;
        for _ in 0..80 {
            let (e0, g0, h0) = self.eval_v0(x, y);
            let (e1, g1, h1) = self.eval_v1(x, y);
            let r = [
                (1.0 - lam) * g0[0] + lam * g1[0],
                (1.0 - lam) * g0[1] + lam * g1[1],
                e0 - e1,
            ];
            let res = r[0].abs().max(r[1].abs()).max(r[2].abs());
            if res < 1e-13 {
                return Ok(([x, y], 0.5 * (e0 + e1)));
            }
            let h = [
                (1.0 - lam) * h0[0] + lam * h1[0],
                (1.0 - lam) * h0[1] + lam * h1[1],
                (1.0 - lam) * h0[3] + lam * h1[3],
            ];
            let j = [
                h[0],
                h[1],
                g1[0] - g0[0],
                h[1],
                h[2],
                g1[1] - g0[1],
                g0[0] - g1[0],
                g0[1] - g1[1],
                0.0,
            ];
            let rhs = [-r[0], -r[1], -r[2]];
            let step = spectral_instanton::dense_solve(&j, 3, &rhs)?;
            x += step[0];
            y += step[1];
            lam += step[2];
        }
        Err("2D MECP Newton failed to converge".into())
    }

    fn seam_contour(&self, y_min: f64, y_max: f64, n_pts: usize) -> Vec<[f64; 2]> {
        let mut pts = Vec::new();
        let mut x_prev = 2.0_f64;
        for k in 0..n_pts {
            let y = y_min + (y_max - y_min) * (k as f64) / ((n_pts - 1) as f64);
            let mut x = x_prev;
            let mut ok = false;
            for _ in 0..40 {
                let (e0, g0, _) = self.eval_v0(x, y);
                let (e1, g1, _) = self.eval_v1(x, y);
                let f = e0 - e1;
                let df = g0[0] - g1[0];
                if df.abs() < 1e-14 {
                    break;
                }
                let dx = -f / df;
                x += dx.clamp(-0.5, 0.5);
                if f.abs() < 1e-12 {
                    ok = true;
                    break;
                }
            }
            if ok && x.is_finite() {
                x_prev = x;
                pts.push([x, y]);
            }
        }
        pts
    }

    fn mep_path(&self, mecp: [f64; 2]) -> Vec<[f64; 2]> {
        // Steepest descent on V0 from MECP back to (0,0), reversed + steepest descent on V1 from MECP.
        let mut branch0 = vec![mecp];
        let mut p = mecp;
        for _ in 0..180 {
            let (_, g, _) = self.eval_v0(p[0], p[1]);
            let gn = (g[0] * g[0] + g[1] * g[1]).sqrt();
            if gn < 1e-4 {
                break;
            }
            let ds = 0.025_f64.min(0.5 * gn);
            p[0] -= ds * g[0] / gn;
            p[1] -= ds * g[1] / gn;
            branch0.push(p);
        }
        branch0.reverse();

        let mut p1 = mecp;
        for _ in 0..60 {
            let (_, g, _) = self.eval_v1(p1[0], p1[1]);
            let gn = (g[0] * g[0] + g[1] * g[1]).sqrt();
            if gn < 1e-4 {
                break;
            }
            let ds = 0.025_f64;
            p1[0] -= ds * g[0] / gn;
            p1[1] -= ds * g[1] / gn;
            branch0.push(p1);
        }
        branch0
    }
}

fn run_b1b(out_dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    fs::create_dir_all(out_dir)?;

    // 1) Extreme beta*omega DtN scaling stability probe
    let dtn_degree = 8usize;
    let bw_vals = [
        1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 1400.0, 1500.0, 2000.0,
        3000.0, 5000.0, 10000.0,
    ];
    let dtn_rows = dtn_scaling_stability_probe(&bw_vals, dtn_degree)?;
    let mut dtn_json = Vec::new();
    let mut csv_rows: Vec<Vec<String>> = Vec::new();
    for r in &dtn_rows {
        dtn_json.push(json!({
            "beta_omega": r.beta_omega,
            "exact_log_prefactor": r.exact_log_prefactor,
            "scaled_log_prefactor": r.scaled_log_prefactor,
            "scaled_rel_err": r.scaled_rel_err,
            "raw_log_prefactor": r.raw_log_prefactor,
            "raw_rel_err": r.raw_rel_err,
            "delta_log_scale": r.delta_log_scale,
        }));
        csv_rows.push(vec![
            "dtn_stability".to_string(),
            format!("bw={}", r.beta_omega),
            format!("{:.6e}", r.beta_omega),
            format!("{:.12e}", r.scaled_log_prefactor),
            format!("{:.6e}", r.scaled_rel_err),
            r.raw_rel_err
                .map(|v| format!("{:.6e}", v))
                .unwrap_or_default(),
            format!("{:.6e}", r.delta_log_scale),
        ]);
    }
    eprintln!(
        "[b1b] DtN probe: {} rows, max scaled err = {:.3e}",
        dtn_rows.len(),
        dtn_rows
            .iter()
            .map(|r| r.scaled_rel_err.abs())
            .fold(0.0_f64, f64::max)
    );

    // 2) Coupled 2D anharmonic corner-cutting benchmark
    let model = TwoDModel::canonical();
    let (mecp, v_mecp) = model.find_mecp()?;
    let (_, g0_m, h0_m) = model.eval_v0(mecp[0], mecp[1]);
    let (_, g1_m, h1_m) = model.eval_v1(mecp[0], mecp[1]);
    let (v_r, _, h_r) = model.eval_v0(0.0, 0.0);
    let masses = vec![1.0, 1.0];
    let hbar = 1.0;
    let featured_beta = 4.0_f64;

    eprintln!(
        "[b1b] 2D MECP = ({:.5}, {:.5}), V_mecp = {:.5}",
        mecp[0], mecp[1], v_mecp
    );

    // Reference Lobatto DtN at featured_beta
    let seed_feat = LobattoGoldenSeed {
        hop: mecp.to_vec(),
        tau: 0.55 * featured_beta,
        reactant: vec![0.0, 0.0],
        reactant_energy_override: Some(v_r),
        turning_reactant: Some(vec![0.1, 0.05]),
        turning_product: Some(vec![mecp[0] + 0.15, mecp[1] + 0.15]),
    };
    let mut ref_pair = DiabaticPair::new(
        model.v0_pes(),
        model.v1_pes(),
        model.delta,
        hbar,
        masses.clone(),
        featured_beta * hbar,
    )?;
    let ref_2d = lobatto_golden_rule_rate(
        &mut ref_pair,
        &seed_feat,
        &LobattoGoldenOptions {
            elements_reactant: 4,
            elements_product: 4,
            degree: 14,
            extra_quad_nodes: 4,
            newton_tolerance: 1e-12,
            max_iterations: 60,
            ..Default::default()
        },
    )?;
    let cc_feat = ((ref_2d.hop[0] - mecp[0]).powi(2) + (ref_2d.hop[1] - mecp[1]).powi(2)).sqrt();
    eprintln!(
        "[b1b] 2D ref (beta={featured_beta}): S={:.6}, tau={:.5}, hop=({:.4},{:.4}), ||hop-mecp||={:.4}, rate={:.5e}",
        ref_2d.action, ref_2d.tau, ref_2d.hop[0], ref_2d.hop[1], cc_feat, ref_2d.rate
    );

    // Convergence ladders at featured_beta
    let mut lob2_json = Vec::new();
    for &deg in &[2usize, 3, 4, 5, 6, 8, 10, 12] {
        let mut pair = DiabaticPair::new(
            model.v0_pes(),
            model.v1_pes(),
            model.delta,
            hbar,
            masses.clone(),
            featured_beta * hbar,
        )?;
        let got = lobatto_golden_rule_rate(
            &mut pair,
            &seed_feat,
            &LobattoGoldenOptions {
                elements_reactant: 1,
                elements_product: 1,
                degree: deg,
                extra_quad_nodes: 3,
                newton_tolerance: 1e-12,
                max_iterations: 60,
                ..Default::default()
            },
        )?;
        let a_err = (got.action / ref_2d.action - 1.0).abs();
        let r_err = (got.rate / ref_2d.rate - 1.0).abs();
        lob2_json.push(json!({
            "degree": deg,
            "action": got.action,
            "rate": got.rate,
            "action_rel_err": a_err,
            "rate_rel_err": r_err,
            "energy_grad_evals": got.energy_grad_evals,
            "hessian_evals": got.hessian_evals,
        }));
        csv_rows.push(vec![
            "two_d_lobatto".to_string(),
            format!("p={deg}"),
            format!("{featured_beta}"),
            format!("{:.12e}", got.rate),
            format!("{:.6e}", r_err),
            format!("{:.6e}", a_err),
            got.hessian_evals.to_string(),
        ]);
    }

    let mut cos2_json = Vec::new();
    for &modes in &[4usize, 6, 8, 12, 16, 24] {
        let eg_cnt = Arc::new(AtomicUsize::new(0));
        let h_cnt = Arc::new(AtomicUsize::new(0));
        let mut pair = DiabaticPair::new(
            CountingPes::new(model.v0_pes(), eg_cnt.clone(), h_cnt.clone()),
            CountingPes::new(model.v1_pes(), eg_cnt.clone(), h_cnt.clone()),
            model.delta,
            hbar,
            masses.clone(),
            featured_beta * hbar,
        )?;
        let mut opts = GoldenOptions::new(modes, SegmentBasis::Cosine)?;
        opts.max_iterations = 40;
        opts.quadrature = (2 * modes + 4).max(16);
        let mut c0 = vec![0.0; 2 * modes];
        c0[0] = -ref_2d.hop[0];
        c0[1] = -ref_2d.hop[1];
        let c1 = vec![0.0; 2 * modes];
        let gseed = GoldenSeed {
            hop: ref_2d.hop.clone(),
            tau: ref_2d.tau,
            coefficients: [c0, c1],
            reactant: vec![0.0, 0.0],
        };
        if let Ok(got) = golden_rule_rate_single_rung(&mut pair, &gseed, &opts) {
            let a_err = (got.action / ref_2d.action - 1.0).abs();
            let r_err = (got.rate / ref_2d.rate - 1.0).abs();
            let h_n = h_cnt.load(Ordering::Relaxed);
            let eg_n = eg_cnt.load(Ordering::Relaxed);
            cos2_json.push(json!({
                "modes": modes,
                "action_rel_err": a_err,
                "rate_rel_err": r_err,
                "energy_grad_evals": eg_n,
                "hessian_evals": h_n,
            }));
        }
    }

    let mut rpi2_json = Vec::new();
    for &nh in &[4usize, 8, 16, 32, 64] {
        let mut pair = DiabaticPair::new(
            model.v0_pes(),
            model.v1_pes(),
            model.delta,
            hbar,
            masses.clone(),
            featured_beta * hbar,
        )?;
        let got = rpi_golden_rule_rate(&mut pair, &seed_feat, nh, nh, false, 1.0, 1e-11, 60)?;
        let n_tot = got.n_beads_reactant + got.n_beads_product;
        let a_err = (got.action / ref_2d.action - 1.0).abs();
        let r_err = (got.rate / ref_2d.rate - 1.0).abs();
        rpi2_json.push(json!({
            "n_beads_total": n_tot,
            "action": got.action,
            "rate": got.rate,
            "action_rel_err": a_err,
            "rate_rel_err": r_err,
            "energy_grad_evals": got.energy_grad_evals,
            "hessian_evals": got.hessian_evals,
        }));
        csv_rows.push(vec![
            "two_d_rpi".to_string(),
            format!("N={n_tot}"),
            format!("{featured_beta}"),
            format!("{:.12e}", got.rate),
            format!("{:.6e}", r_err),
            format!("{:.6e}", a_err),
            got.hessian_evals.to_string(),
        ]);
    }

    // Beta sweep across [0.5 .. 6.0]
    let mut bsweep_json = Vec::new();
    let mut prev_hop = mecp.to_vec();
    let mut prev_tau_frac = 0.52_f64;
    let mut prev_tr = vec![0.4 * mecp[0], 0.4 * mecp[1]];
    let mut prev_tp = vec![mecp[0] + 0.05, mecp[1] + 0.05];
    for &b in &[0.5_f64, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0] {
        let natst = na_tst_and_wc_rate(
            &mecp,
            v_mecp,
            &g0_m,
            &g1_m,
            &h0_m,
            &h1_m,
            &[0.0, 0.0],
            v_r,
            &h_r,
            &masses,
            model.delta,
            b,
            hbar,
            false,
            1.0,
        )?;
        let s_b = LobattoGoldenSeed {
            hop: prev_hop.clone(),
            tau: prev_tau_frac * b * hbar,
            reactant: vec![0.0, 0.0],
            reactant_energy_override: Some(v_r),
            turning_reactant: Some(prev_tr.clone()),
            turning_product: Some(prev_tp.clone()),
        };
        let mut pair = DiabaticPair::new(
            model.v0_pes(),
            model.v1_pes(),
            model.delta,
            hbar,
            masses.clone(),
            b * hbar,
        )?;
        let got = lobatto_golden_rule_rate(
            &mut pair,
            &s_b,
            &LobattoGoldenOptions {
                elements_reactant: 2,
                elements_product: 2,
                degree: 10,
                extra_quad_nodes: 3,
                newton_tolerance: 1e-11,
                max_iterations: 60,
                ..Default::default()
            },
        )?;
        prev_hop = got.hop.clone();
        prev_tau_frac = got.tau / (b * hbar);
        prev_tr = got.turning_reactant.clone();
        prev_tp = got.turning_product.clone();
        let cc_dist = ((got.hop[0] - mecp[0]).powi(2) + (got.hop[1] - mecp[1]).powi(2)).sqrt();
        let kappa_inst = got.rate / natst.na_tst_rate;
        bsweep_json.push(json!({
            "beta": b,
            "lobatto_rate": got.rate,
            "lobatto_action": got.action,
            "na_tst_rate": natst.na_tst_rate,
            "wc_rate": natst.wc_rate,
            "kappa_inst": kappa_inst,
            "kappa_wc": natst.kappa_wc,
            "corner_cutting_distance": cc_dist,
        }));
        csv_rows.push(vec![
            "two_d_beta_sweep".to_string(),
            format!("beta={b}"),
            format!("{b}"),
            format!("{:.12e}", got.rate),
            format!("{:.6e}", kappa_inst),
            format!("{:.6e}", natst.kappa_wc),
            format!("{:.6e}", cc_dist),
        ]);
    }

    // Featured orbit geometry for Fig. 2(d)
    let path_r: Vec<[f64; 3]> = ref_2d
        .path_reactant
        .iter()
        .map(|(u, pt)| [*u, pt[0], pt[1]])
        .collect();
    let path_p: Vec<[f64; 3]> = ref_2d
        .path_product
        .iter()
        .map(|(u, pt)| [*u, pt[0], pt[1]])
        .collect();
    let seam = model.seam_contour(-0.2, 2.3, 80);
    let mep = model.mep_path(mecp);

    let payload = json!({
        "dtn_stability": {
            "degree": dtn_degree,
            "model": "Symmetric 1D harmonic spin-boson (omega = 1)",
            "rows": dtn_json,
        },
        "two_d_corner_cutting": {
            "model": "Coupled 2D anharmonic harmonic-to-exponential with opposing bath tilts",
            "featured_beta": featured_beta,
            "masses": masses,
            "reference": {
                "beta": featured_beta,
                "action": ref_2d.action,
                "tau": ref_2d.tau,
                "rate": ref_2d.rate,
                "log_rate": ref_2d.log_rate,
                "hop": ref_2d.hop,
            },
            "convergence": {
                "lobatto_dtn": lob2_json,
                "half_range_cosine": cos2_json,
                "primitive_rpi": rpi2_json,
            },
            "beta_sweep": bsweep_json,
            "featured_orbit": {
                "path_reactant": path_r,
                "path_product": path_p,
                "seam_contour": seam,
                "mep_path": mep,
                "hop": ref_2d.hop,
                "mecp": mecp,
                "reactant_min": [0.0, 0.0],
            },
        },
    });

    write_json_pretty(&out_dir.join("b1b_2d_stability.json"), &payload)?;
    write_csv_rows(
        &out_dir.join("b1b_2d_stability.csv"),
        &[
            "section",
            "label",
            "param",
            "primary_val",
            "metric_a",
            "metric_b",
            "metric_c",
        ],
        &csv_rows,
    )?;
    eprintln!("[b1b] wrote b1b_2d_stability.json and b1b_2d_stability.csv");
    Ok(())
}

// ---------------------------------------------------------------------------
// Suite B2: Zarotiadis--Lawrence--Richardson arbitrary-Delta crossover
// ---------------------------------------------------------------------------

fn run_b2(out_dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    fs::create_dir_all(out_dir)?;
    let base = ZarotiadisDoubleHarmonic::paper_default();
    // Exact Zarotiadis--Lawrence--Richardson (2025) Table I coupling values:
    let table1_deltas: [f64; 7] = [1e-3, 1e-2, 0.1, 0.25, 0.5, 1.5, 3.0];
    let sweep_deltas: [f64; 17] = [
        1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 5e-2, 0.1, 0.18, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0,
        3.0,
    ];

    let lob_opts = GeneralizedLobattoOptions {
        elems_per_panel: 2,
        degree: 5,
        ..Default::default()
    };
    let rpi_beads = 300usize;
    // Apples-to-apples primitive RPI comparator using the identical variational x_alpha protocol.
    let rpi_opts = GeneralizedLobattoOptions {
        elems_per_panel: rpi_beads / 4,
        degree: 1,
        xa_grid: lob_opts.xa_grid.clone(),
        refine_xa: lob_opts.refine_xa,
        use_symmetry: lob_opts.use_symmetry,
        max_newton_iters: lob_opts.max_newton_iters,
        grad_tol: 1e-9,
    };
    let scat_opts = ExactScatteringOptions::default();

    let computed: Vec<Result<(Value, Vec<String>), String>> = sweep_deltas
        .par_iter()
        .map(|&delta| {
            let in_tab1 = table1_deltas
                .iter()
                .any(|&t| ((delta - t) / t).abs() < 1e-9);

            let qm_k_zr = exact_two_channel_scattering_rate(&base, delta, &scat_opts)
                .map_err(|e| format!("QM delta={delta}: {e}"))?;
            let lob = lobatto_generalized_na_rate(&base, base.beta, delta, &lob_opts)
                .map_err(|e| format!("Lobatto delta={delta}: {e}"))?;
            let rpi = lobatto_generalized_na_rate(&base, base.beta, delta, &rpi_opts)
                .map_err(|e| format!("RPI delta={delta}: {e}"))?;
            let bo_k_zr = bo_instanton_1d_rate_zr(&base, delta);
            let gr_k_zr = golden_rule_analytic_rate_zr(&base, delta);
            let marcus_k_zr = marcus_rate_zr(&base, delta);
            let eyring_k_zr = eyring_tst_rate_zr(&base, delta);

            let frac_nn = lob.frac_nn.clamp(0.0, 1.0);
            let frac_ne_en = lob.frac_ne_en.clamp(0.0, 1.0);
            let frac_ee = lob.frac_ee.clamp(0.0, 1.0);

            eprintln!(
                "[b2] Delta={delta:<8.2e} QM={qm_k_zr:.3e} Lob={:.3e} ({:+.1}%) RPI={:.3e} xa*={:.3} H={}/{}",
                lob.rate_zr,
                100.0 * (lob.rate_zr / qm_k_zr - 1.0),
                rpi.rate_zr,
                lob.x_alpha_star,
                lob.hess_evals,
                rpi.hess_evals
            );

            let jrow = json!({
                "delta": delta,
                "in_table_1": in_tab1,
                "qm_k_zr": qm_k_zr,
                "lobatto_k_zr": lob.rate_zr,
                "rpi_k_zr": rpi.rate_zr,
                "bo_k_zr": bo_k_zr,
                "gr_k_zr": gr_k_zr,
                "marcus_k_zr": marcus_k_zr,
                "eyring_k_zr": eyring_k_zr,
                "x_alpha_star": lob.x_alpha_star,
                "frac_nn": frac_nn,
                "frac_ne_en": frac_ne_en,
                "frac_ee": frac_ee,
                "lobatto_pot_evals": lob.pot_evals,
                "lobatto_hess_evals": lob.hess_evals,
                "lobatto_quad_nodes_per_instanton": lob.quad_nodes_per_instanton,
                "rpi_pot_evals": rpi.pot_evals,
                "rpi_hess_evals": rpi.hess_evals,
            });

            let crow = vec![
                format!("{delta:.6e}"),
                in_tab1.to_string(),
                format!("{qm_k_zr:.12e}"),
                format!("{:.12e}", lob.rate_zr),
                format!("{:.12e}", rpi.rate_zr),
                bo_k_zr.map(|v| format!("{v:.12e}")).unwrap_or_default(),
                format!("{gr_k_zr:.12e}"),
                format!("{marcus_k_zr:.12e}"),
                eyring_k_zr.map(|v| format!("{v:.12e}")).unwrap_or_default(),
                format!("{:.6e}", lob.x_alpha_star),
                format!("{frac_nn:.6}"),
                format!("{frac_ne_en:.6}"),
                format!("{frac_ee:.6}"),
                lob.pot_evals.to_string(),
                lob.hess_evals.to_string(),
                rpi.pot_evals.to_string(),
                rpi.hess_evals.to_string(),
            ];
            Ok((jrow, crow))
        })
        .collect();

    let mut sweep_json = Vec::with_capacity(computed.len());
    let mut csv_rows: Vec<Vec<String>> = Vec::with_capacity(computed.len());
    for item in computed {
        let (jrow, crow) = item.map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
        sweep_json.push(jrow);
        csv_rows.push(crow);
    }

    let payload = json!({
        "metadata": {
            "model": "Symmetric coupled double harmonic oscillator (Zarotiadis-Lawrence-Richardson 2025)",
            "hbar": base.hbar,
            "mass": base.mass,
            "omega": base.omega,
            "x0": base.x0,
            "beta": base.beta,
            "lobatto_panels": 4,
            "lobatto_degree": lob_opts.degree,
            "lobatto_elems_per_panel": lob_opts.elems_per_panel,
            "rpi_beads": rpi_beads,
        },
        "sweep": sweep_json,
    });

    write_json_pretty(&out_dir.join("b2_zarotiadis_sweep.json"), &payload)?;
    write_csv_rows(
        &out_dir.join("b2_zarotiadis_sweep.csv"),
        &[
            "delta",
            "in_table_1",
            "qm_k_zr",
            "lobatto_k_zr",
            "rpi_k_zr",
            "bo_k_zr",
            "gr_k_zr",
            "marcus_k_zr",
            "eyring_k_zr",
            "x_alpha_star",
            "frac_nn",
            "frac_ne_en",
            "frac_ee",
            "lobatto_pot_evals",
            "lobatto_hess_evals",
            "rpi_pot_evals",
            "rpi_hess_evals",
        ],
        &csv_rows,
    )?;
    eprintln!("[b2] wrote b2_zarotiadis_sweep.json and b2_zarotiadis_sweep.csv");
    Ok(())
}

// ---------------------------------------------------------------------------
// Suites B3a & B3b: Live ORCA 6.1.0 + GPRidge (DiabaticGpPes) molecular ISC
// ---------------------------------------------------------------------------

#[cfg(feature = "gpridge")]
#[derive(Debug, Clone)]
struct OrcaAnchor {
    elements: Vec<String>,
    masses_me: Vec<f64>,
    coords_bohr: Vec<f64>,
    energy_eh: f64,
    grad_eh_bohr: Vec<f64>,
    hess_eh_bohr2: Vec<f64>,
    gbw_path: Option<PathBuf>,
}

#[cfg(feature = "gpridge")]
fn parse_orca_engrad(path: &Path) -> Result<(f64, Vec<f64>, Vec<f64>), Box<dyn std::error::Error>> {
    let text = fs::read_to_string(path)?;
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    if lines.len() < 2 {
        return Err(format!("truncated engrad file: {}", path.display()).into());
    }
    let n_atoms: usize = lines[0].parse()?;
    let energy: f64 = lines[1].parse()?;
    let need = 2 + 4 * n_atoms;
    if lines.len() < need {
        return Err(format!(
            "truncated engrad file {} (expected >= {need} data lines, got {})",
            path.display(),
            lines.len()
        )
        .into());
    }
    let mut grad = Vec::with_capacity(3 * n_atoms);
    for i in 0..(3 * n_atoms) {
        grad.push(lines[2 + i].parse::<f64>()?);
    }
    let mut coords = Vec::with_capacity(3 * n_atoms);
    for i in 0..n_atoms {
        let toks: Vec<&str> = lines[2 + 3 * n_atoms + i].split_whitespace().collect();
        if toks.len() < 4 {
            return Err(format!(
                "malformed coordinate line {i} in engrad file {}",
                path.display()
            )
            .into());
        }
        coords.push(toks[1].parse::<f64>()?);
        coords.push(toks[2].parse::<f64>()?);
        coords.push(toks[3].parse::<f64>()?);
    }
    Ok((energy, grad, coords))
}

#[cfg(feature = "gpridge")]
fn parse_orca_hess(
    path: &Path,
) -> Result<(Vec<String>, Vec<f64>, Vec<f64>, Vec<f64>), Box<dyn std::error::Error>> {
    let text = fs::read_to_string(path)?;
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    let mut n_dof = 0usize;
    let mut hess: Vec<f64> = Vec::new();
    let mut elements = Vec::new();
    let mut masses_me = Vec::new();
    let mut coords_bohr = Vec::new();

    let mut idx = 0usize;
    while idx < lines.len() {
        if lines[idx] == "$hessian" {
            idx += 1;
            n_dof = lines
                .get(idx)
                .ok_or_else(|| format!("truncated $hessian header in {}", path.display()))?
                .parse()?;
            hess = vec![0.0; n_dof * n_dof];
            idx += 1;
            let mut cols_done = 0usize;
            while cols_done < n_dof {
                let hdr_line = lines.get(idx).ok_or_else(|| {
                    format!("truncated $hessian column header in {}", path.display())
                })?;
                let col_hdr: Vec<usize> = hdr_line
                    .split_whitespace()
                    .map(|s| s.parse::<usize>())
                    .collect::<Result<_, _>>()?;
                if col_hdr.is_empty() {
                    return Err(
                        format!("empty $hessian column header in {}", path.display()).into(),
                    );
                }
                idx += 1;
                for _ in 0..n_dof {
                    let row_line = lines
                        .get(idx)
                        .ok_or_else(|| format!("truncated $hessian row in {}", path.display()))?;
                    let toks: Vec<&str> = row_line.split_whitespace().collect();
                    if toks.len() < 1 + col_hdr.len() {
                        return Err(format!("short $hessian row in {}", path.display()).into());
                    }
                    let row: usize = toks[0].parse()?;
                    if row >= n_dof {
                        return Err(format!(
                            "out-of-range $hessian row {row} in {}",
                            path.display()
                        )
                        .into());
                    }
                    for (k, &col) in col_hdr.iter().enumerate() {
                        if col >= n_dof {
                            return Err(format!(
                                "out-of-range $hessian col {col} in {}",
                                path.display()
                            )
                            .into());
                        }
                        hess[row * n_dof + col] = toks[1 + k].parse::<f64>()?;
                    }
                    idx += 1;
                }
                cols_done += col_hdr.len();
            }
            continue;
        }
        if lines[idx] == "$atoms" {
            idx += 1;
            let n_atoms: usize = lines
                .get(idx)
                .ok_or_else(|| format!("truncated $atoms header in {}", path.display()))?
                .parse()?;
            idx += 1;
            for _ in 0..n_atoms {
                let atom_line = lines
                    .get(idx)
                    .ok_or_else(|| format!("truncated $atoms row in {}", path.display()))?;
                let toks: Vec<&str> = atom_line.split_whitespace().collect();
                if toks.len() < 5 {
                    return Err(format!("short $atoms row in {}", path.display()).into());
                }
                elements.push(toks[0].to_string());
                let mass_amu: f64 = toks[1].parse()?;
                let m_me = mass_amu * AMU_TO_ME;
                masses_me.push(m_me);
                masses_me.push(m_me);
                masses_me.push(m_me);
                coords_bohr.push(toks[2].parse::<f64>()?);
                coords_bohr.push(toks[3].parse::<f64>()?);
                coords_bohr.push(toks[4].parse::<f64>()?);
                idx += 1;
            }
            continue;
        }
        idx += 1;
    }
    if hess.is_empty() || elements.is_empty() || n_dof != 3 * elements.len() {
        return Err(format!(
            "incomplete or mismatched ORCA hess file: {}",
            path.display()
        )
        .into());
    }
    // Symmetrize Hessian cleanly
    for i in 0..n_dof {
        for j in (i + 1)..n_dof {
            let avg = 0.5 * (hess[i * n_dof + j] + hess[j * n_dof + i]);
            hess[i * n_dof + j] = avg;
            hess[j * n_dof + i] = avg;
        }
    }
    Ok((elements, masses_me, coords_bohr, hess))
}

#[cfg(feature = "gpridge")]
fn center_of_mass_bohr(coords_bohr: &[f64], masses_me: &[f64]) -> [f64; 3] {
    let n_atoms = coords_bohr.len() / 3;
    let mut com = [0.0_f64; 3];
    let mut m_tot = 0.0_f64;
    for a in 0..n_atoms {
        let m = masses_me[3 * a];
        m_tot += m;
        com[0] += m * coords_bohr[3 * a];
        com[1] += m * coords_bohr[3 * a + 1];
        com[2] += m * coords_bohr[3 * a + 2];
    }
    if m_tot > 0.0 {
        com[0] /= m_tot;
        com[1] /= m_tot;
        com[2] /= m_tot;
    }
    com
}

#[cfg(feature = "gpridge")]
fn shift_to_com(coords_bohr: &[f64], masses_me: &[f64]) -> Vec<f64> {
    let com = center_of_mass_bohr(coords_bohr, masses_me);
    let n_atoms = coords_bohr.len() / 3;
    let mut out = vec![0.0_f64; coords_bohr.len()];
    for a in 0..n_atoms {
        out[3 * a] = coords_bohr[3 * a] - com[0];
        out[3 * a + 1] = coords_bohr[3 * a + 1] - com[1];
        out[3 * a + 2] = coords_bohr[3 * a + 2] - com[2];
    }
    out
}

/// Largest-eigenvalue eigenvector of a 4x4 real symmetric matrix via exact Jacobi sweeps.
#[cfg(feature = "gpridge")]
fn max_eigenvector_4x4(mut a: [[f64; 4]; 4]) -> [f64; 4] {
    let mut v = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    for _ in 0..50 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = 0.0_f64;
        for i in 0..4 {
            for j in (i + 1)..4 {
                let val = a[i][j].abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-15 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for k in 0..4 {
            if k != p && k != q {
                let akp = a[k][p];
                let akq = a[k][q];
                a[k][p] = c * akp - s * akq;
                a[p][k] = a[k][p];
                a[k][q] = s * akp + c * akq;
                a[q][k] = a[k][q];
            }
        }
        for row in &mut v {
            let vp = row[p];
            let vq = row[q];
            row[p] = c * vp - s * vq;
            row[q] = s * vp + c * vq;
        }
    }
    let mut best = 0usize;
    for i in 1..4 {
        if a[i][i] > a[best][best] {
            best = i;
        }
    }
    let mut q = [v[0][best], v[1][best], v[2][best], v[3][best]];
    let nrm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if nrm > 0.0 {
        for x in &mut q {
            *x /= nrm;
        }
    } else {
        q = [1.0, 0.0, 0.0, 0.0];
    }
    q
}

/// Align an ORCA anchor onto `target_coords_bohr` (assumed COM-centered) via the optimal
/// mass-weighted proper rotation `R in SO(3)` (`det(R) = +1`, Horn quaternion Kabsch),
/// transforming coordinates, gradient (`R g`), and Hessian (`(I x R) H (I x R^T)`).
#[cfg(feature = "gpridge")]
fn align_anchor_to_target(anchor: &OrcaAnchor, target_coords_bohr: &[f64]) -> OrcaAnchor {
    let d = anchor.coords_bohr.len();
    let n_atoms = d / 3;
    let p = shift_to_com(&anchor.coords_bohr, &anchor.masses_me);
    let q = shift_to_com(target_coords_bohr, &anchor.masses_me);

    let mut s = [[0.0_f64; 3]; 3];
    for a in 0..n_atoms {
        let m = anchor.masses_me[3 * a];
        let pa = [p[3 * a], p[3 * a + 1], p[3 * a + 2]];
        let qa = [q[3 * a], q[3 * a + 1], q[3 * a + 2]];
        for i in 0..3 {
            for j in 0..3 {
                s[i][j] += m * pa[i] * qa[j];
            }
        }
    }
    let k = [
        [
            s[0][0] + s[1][1] + s[2][2],
            s[1][2] - s[2][1],
            s[2][0] - s[0][2],
            s[0][1] - s[1][0],
        ],
        [
            s[1][2] - s[2][1],
            s[0][0] - s[1][1] - s[2][2],
            s[0][1] + s[1][0],
            s[0][2] + s[2][0],
        ],
        [
            s[2][0] - s[0][2],
            s[0][1] + s[1][0],
            -s[0][0] + s[1][1] - s[2][2],
            s[1][2] + s[2][1],
        ],
        [
            s[0][1] - s[1][0],
            s[0][2] + s[2][0],
            s[1][2] + s[2][1],
            -s[0][0] - s[1][1] + s[2][2],
        ],
    ];
    let [qw, qx, qy, qz] = max_eigenvector_4x4(k);
    let r = [
        [
            qw * qw + qx * qx - qy * qy - qz * qz,
            2.0 * (qx * qy - qw * qz),
            2.0 * (qx * qz + qw * qy),
        ],
        [
            2.0 * (qx * qy + qw * qz),
            qw * qw - qx * qx + qy * qy - qz * qz,
            2.0 * (qy * qz - qw * qx),
        ],
        [
            2.0 * (qx * qz - qw * qy),
            2.0 * (qy * qz + qw * qx),
            qw * qw - qx * qx - qy * qy + qz * qz,
        ],
    ];

    let mut coords_rot = vec![0.0_f64; d];
    let mut grad_rot = vec![0.0_f64; d];
    for a in 0..n_atoms {
        for i in 0..3 {
            let mut cv = 0.0;
            let mut gv = 0.0;
            for j in 0..3 {
                cv += r[i][j] * p[3 * a + j];
                gv += r[i][j] * anchor.grad_eh_bohr[3 * a + j];
            }
            coords_rot[3 * a + i] = cv;
            grad_rot[3 * a + i] = gv;
        }
    }

    // Rotate each 3x3 atom-pair block: H'_{ab} = R H_{ab} R^T
    let mut hess_rot = vec![0.0_f64; d * d];
    for a in 0..n_atoms {
        for b in 0..n_atoms {
            let mut tmp = [[0.0_f64; 3]; 3];
            for i in 0..3 {
                for l in 0..3 {
                    let mut sum = 0.0;
                    for k_idx in 0..3 {
                        sum +=
                            r[i][k_idx] * anchor.hess_eh_bohr2[(3 * a + k_idx) * d + (3 * b + l)];
                    }
                    tmp[i][l] = sum;
                }
            }
            for i in 0..3 {
                for j in 0..3 {
                    let mut sum = 0.0;
                    for l in 0..3 {
                        sum += tmp[i][l] * r[j][l];
                    }
                    hess_rot[(3 * a + i) * d + (3 * b + j)] = sum;
                }
            }
        }
    }

    OrcaAnchor {
        elements: anchor.elements.clone(),
        masses_me: anchor.masses_me.clone(),
        coords_bohr: coords_rot,
        energy_eh: anchor.energy_eh,
        grad_eh_bohr: grad_rot,
        hess_eh_bohr2: hess_rot,
        gbw_path: None,
    }
}

#[cfg(feature = "gpridge")]
fn load_orca_anchor(
    dir: &Path,
    stem: &str,
    energy_shift_eh: f64,
) -> Result<OrcaAnchor, Box<dyn std::error::Error>> {
    let out_path = dir.join(format!("{stem}.out"));
    if out_path.is_file() {
        let out_text = fs::read_to_string(&out_path)?;
        if !out_text.contains("ORCA TERMINATED NORMALLY") {
            return Err(format!(
                "ORCA anchor output {} did not terminate normally",
                out_path.display()
            )
            .into());
        }
    }
    let hess_path = dir.join(format!("{stem}.hess"));
    let (elements, masses_me, coords_hess, hess) = parse_orca_hess(&hess_path)?;
    // ORCA 6.1 Freq writes $atoms shifted to exact center-of-mass (pure rigid translation,
    // zero rotation), whereas .engrad retains the input .xyz origin. Compare COM-centered
    // geometries so pure translations pass while rotations or geometry mismatches fail.
    let coords_bohr = shift_to_com(&coords_hess, &masses_me);
    let engrad_path = dir.join(format!("{stem}.engrad"));
    let (energy_raw, grad) = if engrad_path.is_file() {
        let (e, g, eg_coords) = parse_orca_engrad(&engrad_path)?;
        if eg_coords.len() != coords_bohr.len() {
            return Err(format!(
                "anchor {stem}: .engrad DOF ({}) != .hess DOF ({})",
                eg_coords.len(),
                coords_bohr.len()
            )
            .into());
        }
        let eg_centered = shift_to_com(&eg_coords, &masses_me);
        let max_coord_diff = eg_centered
            .iter()
            .zip(&coords_bohr)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        if max_coord_diff > 1e-4 {
            return Err(format!(
                "anchor {stem}: COM-centered .engrad and .hess coordinates differ by {max_coord_diff:.3e} bohr"
            )
            .into());
        }
        (e, g)
    } else {
        // Opt Freq jobs (e.g. cubane_Br2_T_opt) may not leave an engrad file at the minimum (grad ~ 0);
        // parse FINAL SINGLE POINT ENERGY from .out!
        let out_text = fs::read_to_string(&out_path)?;
        let e = out_text
            .lines()
            .filter(|l| l.contains("FINAL SINGLE POINT ENERGY"))
            .last()
            .and_then(|l| l.split_whitespace().last())
            .ok_or_else(|| format!("no FINAL SINGLE POINT ENERGY in {stem}.out"))?
            .parse::<f64>()?;
        (e, vec![0.0; coords_bohr.len()])
    };
    let gbw_cand = dir.join(format!("{stem}.gbw"));
    let gbw_path = if gbw_cand.is_file() {
        Some(gbw_cand)
    } else {
        None
    };
    Ok(OrcaAnchor {
        elements,
        masses_me,
        coords_bohr,
        energy_eh: energy_raw + energy_shift_eh,
        grad_eh_bohr: grad,
        hess_eh_bohr2: hess,
        gbw_path,
    })
}

/// Parse T1-S0 spin-orbit coupling magnitude (cm^-1) from ORCA 6.1 TD-DFT/TDA RI-SOMF(1X) output.
/// Computes sqrt(|Z|^2 + |X|^2 + |Y|^2) for the lowest triplet root (T=1, S=0).
#[cfg(feature = "gpridge")]
fn parse_orca_soc_cm_inv(out_path: &Path) -> Result<f64, Box<dyn std::error::Error>> {
    let text = fs::read_to_string(out_path)?;
    if !text.contains("ORCA TERMINATED NORMALLY") {
        return Err(format!(
            "ORCA SOC output {} did not terminate normally",
            out_path.display()
        )
        .into());
    }
    let mut in_block = false;
    let mut seen_data = false;
    for line in text.lines() {
        if line.contains("CALCULATED SOCME BETWEEN TRIPLETS AND SINGLETS") {
            in_block = true;
            seen_data = false;
            continue;
        }
        if !in_block {
            continue;
        }
        let trimmed = line.trim();
        if seen_data && (trimmed.is_empty() || trimmed.starts_with("---")) {
            break;
        }
        let cleaned = trimmed.replace(['(', ')', ','], " ");
        let toks: Vec<&str> = cleaned.split_whitespace().collect();
        // Expect: T S reZ imZ reX imX reY imY (8 tokens) with T=1, S=0
        if toks.len() == 8 && toks[2..8].iter().all(|s| s.parse::<f64>().is_ok()) {
            seen_data = true;
            if toks[0] == "1" && toks[1] == "0" {
                let v: Vec<f64> = toks[2..8]
                    .iter()
                    .map(|s| s.parse::<f64>())
                    .collect::<Result<_, _>>()?;
                let norm_sq: f64 = v.iter().map(|x| x * x).sum();
                if norm_sq.is_finite() && norm_sq > 0.0 {
                    return Ok(norm_sq.sqrt());
                }
            }
        }
    }
    Err(format!("could not parse T=1,S=0 SOCME from {}", out_path.display()).into())
}

#[cfg(feature = "gpridge")]
#[derive(Serialize, Deserialize)]
struct CachedEg {
    energy: f64,
    gradient: Vec<f64>,
}

#[cfg(feature = "gpridge")]
#[derive(Serialize, Deserialize)]
struct CachedFreq {
    energy: f64,
    gradient: Vec<f64>,
    hessian: Vec<f64>,
}

#[cfg(feature = "gpridge")]
fn coord_cache_key(tag: &str, method: &str, charge: i32, mult: u32, coords_bohr: &[f64]) -> String {
    // FNV-1a 128-bit hash on method/charge/mult + rounded 1e-10 Bohr coordinates
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x100000001b3;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x100000001b3);
            h2 = h2.wrapping_mul(0x9e3779b97f4a7c15) ^ (b as u64);
        }
    };
    feed(method.as_bytes());
    feed(&charge.to_le_bytes());
    feed(&mult.to_le_bytes());
    for &c in coords_bohr {
        let q = (c * 1e10).round() as i64;
        feed(&q.to_le_bytes());
    }
    format!("{tag}_{h1:016x}{h2:016x}")
}

#[cfg(feature = "gpridge")]
type ObservedPoints = Arc<Mutex<Vec<(Vec<f64>, f64, Vec<f64>)>>>;

#[cfg(feature = "gpridge")]
struct OrcaPes {
    orca_bin: PathBuf,
    work_dir: PathBuf,
    cache_dir: PathBuf,
    tag: String,
    elements: Vec<String>,
    method_line: String,
    charge: i32,
    mult: u32,
    energy_shift_eh: f64,
    nprocs: usize,
    maxcore: usize,
    max_concurrent: usize,
    unset_slurm_mpi: bool,
    seed_gbw: Option<PathBuf>,
    mem_cache: Arc<Mutex<HashMap<String, (f64, Vec<f64>)>>>,
    uncached_evals: Arc<AtomicUsize>,
    distinct_keys: Arc<Mutex<HashSet<String>>>,
    observed_points: ObservedPoints,
    next_id: Arc<AtomicUsize>,
}

#[cfg(feature = "gpridge")]
fn scrub_slurm_mpi_env(cmd: &mut Command) {
    for (k, _) in std::env::vars() {
        if k.starts_with("SLURM_")
            || k.starts_with("PMI")
            || k.starts_with("PMIX_")
            || k.starts_with("OMPI_")
            || k.starts_with("SRUN_")
        {
            cmd.env_remove(&k);
        }
    }
    cmd.env("OMPI_MCA_ras", "^slurm");
    cmd.env("OMPI_MCA_rmaps_base_oversubscribe", "1");
}

#[cfg(feature = "gpridge")]
impl OrcaPes {
    #[allow(clippy::too_many_arguments)]
    fn new(
        orca_bin: PathBuf,
        work_dir: PathBuf,
        cache_dir: PathBuf,
        tag: String,
        elements: Vec<String>,
        is_triplet: bool,
        energy_shift_eh: f64,
        nprocs: usize,
        maxcore: usize,
        max_concurrent: usize,
        unset_slurm_mpi: bool,
        seed_gbw: Option<PathBuf>,
        uncached_evals: Arc<AtomicUsize>,
        distinct_keys: Arc<Mutex<HashSet<String>>>,
        observed_points: ObservedPoints,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        fs::create_dir_all(&work_dir)?;
        fs::create_dir_all(&cache_dir)?;
        let method_line = if is_triplet {
            "! UKS B3LYP def2-TZVPPD TightSCF EnGrad".to_string()
        } else {
            "! RKS B3LYP def2-TZVPPD TightSCF EnGrad".to_string()
        };
        Ok(Self {
            orca_bin,
            work_dir,
            cache_dir,
            tag,
            elements,
            method_line,
            charge: 0,
            mult: if is_triplet { 3 } else { 1 },
            energy_shift_eh,
            nprocs,
            maxcore,
            max_concurrent: max_concurrent.max(1),
            unset_slurm_mpi,
            seed_gbw,
            mem_cache: Arc::new(Mutex::new(HashMap::new())),
            uncached_evals,
            distinct_keys,
            observed_points,
            next_id: Arc::new(AtomicUsize::new(0)),
        })
    }

    fn record_observation(&self, key: &str, coords_bohr: &[f64], e_shifted: f64, grad: &[f64]) {
        let is_new = self.distinct_keys.lock().unwrap().insert(key.to_string());
        if is_new {
            self.observed_points.lock().unwrap().push((
                coords_bohr.to_vec(),
                e_shifted,
                grad.to_vec(),
            ));
        }
    }

    fn eval_one_point(&self, coords_bohr: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let key = coord_cache_key(
            &self.tag,
            &self.method_line,
            self.charge,
            self.mult,
            coords_bohr,
        );
        if let Some(hit) = self.mem_cache.lock().unwrap().get(&key).cloned() {
            let e_s = hit.0 + self.energy_shift_eh;
            self.record_observation(&key, coords_bohr, e_s, &hit.1);
            return Ok((e_s, hit.1));
        }
        let cache_file = self.cache_dir.join(format!("{key}.json"));
        if cache_file.is_file() {
            if let Ok(txt) = fs::read_to_string(&cache_file) {
                if let Ok(c) = serde_json::from_str::<CachedEg>(&txt) {
                    if c.energy.is_finite()
                        && c.gradient.len() == coords_bohr.len()
                        && c.gradient.iter().all(|v| v.is_finite())
                    {
                        self.mem_cache
                            .lock()
                            .unwrap()
                            .insert(key.clone(), (c.energy, c.gradient.clone()));
                        let e_s = c.energy + self.energy_shift_eh;
                        self.record_observation(&key, coords_bohr, e_s, &c.gradient);
                        return Ok((e_s, c.gradient));
                    }
                }
            }
        }

        let job_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let run_dir = self
            .work_dir
            .join(format!("{}_{}_{job_id}", self.tag, std::process::id()));
        let _ = fs::remove_dir_all(&run_dir);
        fs::create_dir_all(&run_dir)
            .map_err(|e| SiError::runtime(format!("create ORCA run dir: {e}")))?;

        let moinp_block = if let Some(ref gbw) = self.seed_gbw {
            let local_gbw = run_dir.join("seed.gbw");
            let _ = fs::copy(gbw, &local_gbw);
            if local_gbw.is_file() {
                "! MORead\n%moinp \"seed.gbw\"\n".to_string()
            } else {
                String::new()
            }
        } else {
            String::new()
        };

        let mut inp = String::new();
        inp.push_str(&self.method_line);
        inp.push('\n');
        inp.push_str(&moinp_block);
        inp.push_str(&format!("%pal nprocs {} end\n", self.nprocs));
        inp.push_str(&format!("%maxcore {}\n", self.maxcore));
        inp.push_str(&format!("* xyz {} {}\n", self.charge, self.mult));
        for (a, el) in self.elements.iter().enumerate() {
            let x = coords_bohr[3 * a] / BOHR_PER_ANGSTROM;
            let y = coords_bohr[3 * a + 1] / BOHR_PER_ANGSTROM;
            let z = coords_bohr[3 * a + 2] / BOHR_PER_ANGSTROM;
            inp.push_str(&format!("{el:<3} {x:18.12} {y:18.12} {z:18.12}\n"));
        }
        inp.push_str("*\n");

        let inp_path = run_dir.join("sp.inp");
        fs::write(&inp_path, inp).map_err(|e| SiError::runtime(format!("write sp.inp: {e}")))?;

        let mut cmd = Command::new(&self.orca_bin);
        cmd.arg(&inp_path).current_dir(&run_dir);
        if self.unset_slurm_mpi {
            scrub_slurm_mpi_env(&mut cmd);
        }
        let out = cmd
            .output()
            .map_err(|e| SiError::runtime(format!("spawn ORCA: {e}")))?;
        let out_path = run_dir.join("sp.out");
        let _ = fs::write(&out_path, &out.stdout);
        let stdout_s = String::from_utf8_lossy(&out.stdout);
        if !out.status.success() || !stdout_s.contains("ORCA TERMINATED NORMALLY") {
            let stderr_s = String::from_utf8_lossy(&out.stderr);
            return Err(SiError::runtime(format!(
                "ORCA EnGrad failed ({}) in {}: {stderr_s}",
                out.status,
                run_dir.display()
            )));
        }

        let engrad_path = run_dir.join("sp.engrad");
        let (e_raw, grad, _) = parse_orca_engrad(&engrad_path)
            .map_err(|e| SiError::runtime(format!("parse sp.engrad: {e}")))?;
        if !e_raw.is_finite()
            || grad.len() != coords_bohr.len()
            || !grad.iter().all(|v| v.is_finite())
        {
            return Err(SiError::runtime(format!(
                "non-finite ORCA EnGrad result in {}",
                run_dir.display()
            )));
        }

        self.uncached_evals.fetch_add(1, Ordering::Relaxed);
        let cached = CachedEg {
            energy: e_raw,
            gradient: grad.clone(),
        };
        if let Ok(js) = serde_json::to_string(&cached) {
            let _ = write_bytes_atomic(&cache_file, js.as_bytes());
        }
        let e_s = e_raw + self.energy_shift_eh;
        self.mem_cache
            .lock()
            .unwrap()
            .insert(key.clone(), (e_raw, grad.clone()));
        self.record_observation(&key, coords_bohr, e_s, &grad);
        // Remove large scratch files from run_dir after caching
        let _ = fs::remove_dir_all(&run_dir);
        Ok((e_s, grad))
    }

    fn eval_freq_at(
        &self,
        coords_bohr: &[f64],
        label: &str,
    ) -> Result<(f64, Vec<f64>, Vec<f64>), SiError> {
        let method = if self.mult == 3 {
            "! UKS B3LYP def2-TZVPPD TightSCF EnGrad Freq"
        } else {
            "! RKS B3LYP def2-TZVPPD TightSCF EnGrad Freq"
        };
        let key = coord_cache_key(&self.tag, method, self.charge, self.mult, coords_bohr);
        let freq_cache_file = self.cache_dir.join(format!("freq_{key}.json"));
        if freq_cache_file.is_file() {
            if let Ok(txt) = fs::read_to_string(&freq_cache_file) {
                if let Ok(c) = serde_json::from_str::<CachedFreq>(&txt) {
                    if c.energy.is_finite()
                        && c.gradient.len() == coords_bohr.len()
                        && c.hessian.len() == coords_bohr.len() * coords_bohr.len()
                        && c.gradient.iter().all(|v| v.is_finite())
                        && c.hessian.iter().all(|v| v.is_finite())
                    {
                        return Ok((c.energy + self.energy_shift_eh, c.gradient, c.hessian));
                    }
                }
            }
        }
        let run_dir = self
            .work_dir
            .join(format!("freq_{label}_{key}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&run_dir);
        fs::create_dir_all(&run_dir)
            .map_err(|e| SiError::runtime(format!("create ORCA freq dir: {e}")))?;
        let engrad_path = run_dir.join("freq.engrad");
        let hess_path = run_dir.join("freq.hess");
        let moinp_block = if let Some(ref gbw) = self.seed_gbw {
            let local_gbw = run_dir.join("seed.gbw");
            let _ = fs::copy(gbw, &local_gbw);
            if local_gbw.is_file() {
                "! MORead\n%moinp \"seed.gbw\"\n".to_string()
            } else {
                String::new()
            }
        } else {
            String::new()
        };
        let mut inp = String::new();
        inp.push_str(method);
        inp.push('\n');
        inp.push_str(&moinp_block);
        inp.push_str(&format!("%pal nprocs {} end\n", self.nprocs));
        inp.push_str(&format!("%maxcore {}\n", self.maxcore));
        inp.push_str(&format!("* xyz {} {}\n", self.charge, self.mult));
        for (a, el) in self.elements.iter().enumerate() {
            let x = coords_bohr[3 * a] / BOHR_PER_ANGSTROM;
            let y = coords_bohr[3 * a + 1] / BOHR_PER_ANGSTROM;
            let z = coords_bohr[3 * a + 2] / BOHR_PER_ANGSTROM;
            inp.push_str(&format!("{el:<3} {x:18.12} {y:18.12} {z:18.12}\n"));
        }
        inp.push_str("*\n");
        let inp_path = run_dir.join("freq.inp");
        fs::write(&inp_path, inp).map_err(|e| SiError::runtime(format!("write freq.inp: {e}")))?;
        let mut cmd = Command::new(&self.orca_bin);
        cmd.arg(&inp_path).current_dir(&run_dir);
        if self.unset_slurm_mpi {
            scrub_slurm_mpi_env(&mut cmd);
        }
        let out = cmd
            .output()
            .map_err(|e| SiError::runtime(format!("spawn ORCA Freq: {e}")))?;
        let _ = fs::write(run_dir.join("freq.out"), &out.stdout);
        let stdout_s = String::from_utf8_lossy(&out.stdout);
        if !out.status.success() || !stdout_s.contains("ORCA TERMINATED NORMALLY") {
            let stderr_s = String::from_utf8_lossy(&out.stderr);
            return Err(SiError::runtime(format!(
                "ORCA Freq failed ({}) in {}: {stderr_s}",
                out.status,
                run_dir.display()
            )));
        }
        let (e_raw, grad, _) = parse_orca_engrad(&engrad_path)
            .map_err(|e| SiError::runtime(format!("parse freq.engrad: {e}")))?;
        let (_, _, _, hess) = parse_orca_hess(&hess_path)
            .map_err(|e| SiError::runtime(format!("parse freq.hess: {e}")))?;
        let cached = CachedFreq {
            energy: e_raw,
            gradient: grad.clone(),
            hessian: hess.clone(),
        };
        if let Ok(js) = serde_json::to_string(&cached) {
            let _ = write_bytes_atomic(&freq_cache_file, js.as_bytes());
        }
        let _ = fs::remove_dir_all(&run_dir);
        Ok((e_raw + self.energy_shift_eh, grad, hess))
    }
}

#[cfg(feature = "gpridge")]
impl Pes for OrcaPes {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.try_evaluate(xs, n_geom, n_dof, deriv)
            .expect("OrcaPes evaluation failed")
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        if deriv >= 2 {
            return Err(SiError::runtime(
                "OrcaPes only supplies energy+gradient; Hessians must come from GpCurvaturePes",
            ));
        }
        let mut results: Vec<Result<(f64, Vec<f64>), SiError>> = Vec::with_capacity(n_geom);
        if self.max_concurrent <= 1 || n_geom <= 1 {
            for g in 0..n_geom {
                let x = &xs[g * n_dof..(g + 1) * n_dof];
                results.push(self.eval_one_point(x));
            }
        } else {
            let chunk_size = self.max_concurrent;
            for chunk_start in (0..n_geom).step_by(chunk_size) {
                let chunk_end = (chunk_start + chunk_size).min(n_geom);
                let mut chunk_res: Vec<Option<Result<(f64, Vec<f64>), SiError>>> =
                    (chunk_start..chunk_end).map(|_| None).collect();
                std::thread::scope(|s| {
                    let mut handles = Vec::new();
                    for g in chunk_start..chunk_end {
                        let x = &xs[g * n_dof..(g + 1) * n_dof];
                        let this = &*self;
                        handles.push(s.spawn(move || this.eval_one_point(x)));
                    }
                    for (idx, h) in handles.into_iter().enumerate() {
                        chunk_res[idx] = Some(h.join().unwrap_or_else(|_| {
                            Err(SiError::runtime("ORCA worker thread panicked"))
                        }));
                    }
                });
                for item in chunk_res {
                    results.push(item.unwrap());
                }
            }
        }
        let mut energy = Vec::with_capacity(n_geom);
        let mut grad = if deriv >= 1 {
            Some(Vec::with_capacity(n_geom * n_dof))
        } else {
            None
        };
        for r in results {
            let (e, gr) = r?;
            energy.push(e);
            if let Some(ref mut gv) = grad {
                gv.extend_from_slice(&gr);
            }
        }
        Ok(PesDeriv {
            energy,
            gradient: grad,
            hessian: None,
        })
    }

    fn spatial_dimension(&self) -> Option<usize> {
        Some(3)
    }
}

#[cfg(feature = "gpridge")]
struct MolPublishedRow {
    temp_k: f64,
    rate: Option<f64>,
    kappa: Option<f64>,
    action: Option<f64>,
    beads: Option<usize>,
    hess: Option<usize>,
    experiment_rate: Option<f64>,
}

#[cfg(feature = "gpridge")]
#[allow(clippy::too_many_arguments)]
fn run_molecular_ladder(
    label: &str,
    reactant_anchor: &OrcaAnchor,
    mecp_t: &OrcaAnchor,
    mecp_s: &OrcaAnchor,
    energy_shift_eh: f64,
    soc_cm_inv: f64,
    temps_k: &[f64],
    orca_bin: &Path,
    gpridge_lib: &Path,
    work_root: &Path,
    orca_nprocs: usize,
    orca_maxcore: usize,
    max_concurrent: usize,
    unset_slurm_mpi: bool,
    degree: usize,
    elements_per_panel: usize,
    eval_hop_hessians: bool,
    published: &[MolPublishedRow],
) -> Result<(f64, f64, Vec<Value>), Box<dyn std::error::Error>> {
    let mecp_diff = mecp_t
        .coords_bohr
        .iter()
        .zip(&mecp_s.coords_bohr)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    if mecp_diff > 1e-4 {
        return Err(format!(
            "[{label}] MECP triplet and singlet anchor coordinates differ by {mecp_diff:.3e} bohr"
        )
        .into());
    }
    let aligned_reactant = align_anchor_to_target(reactant_anchor, &mecp_t.coords_bohr);
    let reactant_anchor = &aligned_reactant;
    let d = reactant_anchor.coords_bohr.len();
    let delta_eh = soc_cm_inv * CM_INV_TO_HARTREE;
    // Shift both diabatic surfaces by -V_R so energies are O(0.01 Eh) rather than
    // O(-5000 Eh); this eliminates catastrophic cancellation in S and dS/dtau and
    // makes `got.action` directly equal the physical relative action (S - beta*hbar*V_R)/hbar.
    let v_ref = reactant_anchor.energy_eh;
    let v_mecp = 0.5 * (mecp_t.energy_eh + mecp_s.energy_eh) - v_ref;
    let barrier_kcal = v_mecp * HARTREE_TO_KCAL_MOL;

    // NA-TST at 300 K for T_onset and omega_max
    let natst_300 = na_tst_and_wc_rate(
        &mecp_t.coords_bohr,
        v_mecp,
        &mecp_t.grad_eh_bohr,
        &mecp_s.grad_eh_bohr,
        &mecp_t.hess_eh_bohr2,
        &mecp_s.hess_eh_bohr2,
        &reactant_anchor.coords_bohr,
        0.0,
        &reactant_anchor.hess_eh_bohr2,
        &reactant_anchor.masses_me,
        delta_eh,
        1.0 / (KB_HARTREE_PER_K * 300.0),
        1.0,
        true,
        3.0,
    )?;
    let t_onset_k = natst_300.kb_t_onset / KB_HARTREE_PER_K;
    let omega_max = natst_300
        .reactant_frequencies
        .iter()
        .copied()
        .fold(0.015_f64, f64::max);

    eprintln!(
        "[{label}] barrier={barrier_kcal:.3} kcal/mol, T_o={t_onset_k:.2} K, omega_max={omega_max:.5} Eh, NA-TST(300K)={:.3e} s^-1, WC(300K)={:.3e} s^-1",
        natst_300.na_tst_rate / AU_TIME_S,
        natst_300.wc_rate / AU_TIME_S
    );

    let eg_counter = Arc::new(AtomicUsize::new(0));
    let distinct_keys = Arc::new(Mutex::new(HashSet::<String>::new()));
    let obs_r: ObservedPoints = Arc::new(Mutex::new(Vec::new()));
    let obs_p: ObservedPoints = Arc::new(Mutex::new(Vec::new()));
    let cache_dir = work_root.join(format!("cache_{label}"));
    let work_dir = work_root.join(format!("work_{label}"));

    let seed_gp_from_obs =
        |gp: &mut GpCurvaturePes<OrcaPes>, obs: &ObservedPoints, anchor_x: &[f64]| {
            let guard = obs.lock().unwrap();
            let max_seed = 48usize;
            let start = guard.len().saturating_sub(max_seed);
            let mut xs = Vec::new();
            let mut es = Vec::new();
            let mut gs = Vec::new();
            let mut count = 0usize;
            for (x, e, g) in &guard[start..] {
                if x.len() != anchor_x.len() || g.len() != anchor_x.len() {
                    continue;
                }
                let dist_inf = x
                    .iter()
                    .zip(anchor_x.iter())
                    .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs()));
                if dist_inf < 1e-9 {
                    continue;
                }
                xs.extend_from_slice(x);
                es.push(*e);
                gs.extend_from_slice(g);
                count += 1;
            }
            if count > 0 {
                gp.learn_points(&xs, count, &es, &gs);
            }
        };

    let build_gp_pair = |anchor_x: &[f64],
                         anchor_e0: f64,
                         anchor_g0: &[f64],
                         anchor_h0: &[f64],
                         anchor_e1: f64,
                         anchor_g1: &[f64],
                         anchor_h1: &[f64],
                         beta_hbar: f64|
     -> Result<
        DiabaticPair<GpCurvaturePes<OrcaPes>, GpCurvaturePes<OrcaPes>>,
        Box<dyn std::error::Error>,
    > {
        let orca_r = OrcaPes::new(
            orca_bin.to_path_buf(),
            work_dir.clone(),
            cache_dir.clone(),
            format!("{label}_T"),
            reactant_anchor.elements.clone(),
            true,
            -v_ref,
            orca_nprocs,
            orca_maxcore,
            max_concurrent,
            unset_slurm_mpi,
            mecp_t.gbw_path.clone(),
            eg_counter.clone(),
            distinct_keys.clone(),
            obs_r.clone(),
        )?;
        let orca_p = OrcaPes::new(
            orca_bin.to_path_buf(),
            work_dir.clone(),
            cache_dir.clone(),
            format!("{label}_S"),
            reactant_anchor.elements.clone(),
            false,
            energy_shift_eh - v_ref,
            orca_nprocs,
            orca_maxcore,
            max_concurrent,
            unset_slurm_mpi,
            mecp_s.gbw_path.clone(),
            eg_counter.clone(),
            distinct_keys.clone(),
            obs_p.clone(),
        )?;
        // TightSCF ORCA gradient noise floor is ~1e-5 Eh/bohr -> sigma2 = 1e-10.
        // Use a single shared inverse-distance lengthscale (`new_with_gradient` /
        // `atoms_create_simple`) so unobserved spectator pairtypes (e.g. C--H along a
        // heavy-atom tunneling curve) cannot collapse their lengthscales and corrupt
        // transverse DtN curvatures.
        const ORCA_GP_SIGMA2: f64 = 1.0e-10;
        let make_gp = |oracle: OrcaPes,
                       e_ref: f64,
                       g_ref: &[f64],
                       h_ref: &[f64]|
         -> Result<GpCurvaturePes<OrcaPes>, SiError> {
            GpCurvaturePes::new_with_gradient(
                oracle,
                gpridge_lib,
                anchor_x,
                e_ref,
                g_ref,
                h_ref,
                HillPolicy::Gp,
                |cfg| {
                    cfg.max_iter = 200;
                    cfg.sigma2 = ORCA_GP_SIGMA2;
                    cfg.jitter_sigma2 = ORCA_GP_SIGMA2;
                },
            )
        };
        let gp_r_raw = make_gp(orca_r, anchor_e0, anchor_g0, anchor_h0)?;
        let mut gp_r = gp_r_raw
            .with_refit_policy(RefitPolicy::Judged { sigmas: 3.0 })
            .or_else(|_| {
                let orca_r2 = OrcaPes::new(
                    orca_bin.to_path_buf(),
                    work_dir.clone(),
                    cache_dir.clone(),
                    format!("{label}_T"),
                    reactant_anchor.elements.clone(),
                    true,
                    -v_ref,
                    orca_nprocs,
                    orca_maxcore,
                    max_concurrent,
                    unset_slurm_mpi,
                    mecp_t.gbw_path.clone(),
                    eg_counter.clone(),
                    distinct_keys.clone(),
                    obs_r.clone(),
                )
                .unwrap();
                make_gp(orca_r2, anchor_e0, anchor_g0, anchor_h0)
            })?;
        let gp_p_raw = make_gp(orca_p, anchor_e1, anchor_g1, anchor_h1)?;
        let mut gp_p = gp_p_raw
            .with_refit_policy(RefitPolicy::Judged { sigmas: 3.0 })
            .or_else(|_| {
                let orca_p2 = OrcaPes::new(
                    orca_bin.to_path_buf(),
                    work_dir.clone(),
                    cache_dir.clone(),
                    format!("{label}_S"),
                    reactant_anchor.elements.clone(),
                    false,
                    energy_shift_eh - v_ref,
                    orca_nprocs,
                    orca_maxcore,
                    max_concurrent,
                    unset_slurm_mpi,
                    mecp_s.gbw_path.clone(),
                    eg_counter.clone(),
                    distinct_keys.clone(),
                    obs_p.clone(),
                )
                .unwrap();
                make_gp(orca_p2, anchor_e1, anchor_g1, anchor_h1)
            })?;
        gp_r.set_phase(Phase::Orbit);
        gp_p.set_phase(Phase::Orbit);
        // Pin the local quadratic anchor (zero residual and zero gradient residual at anchor_x)
        // plus previously observed ORCA points from earlier temperatures / pre-reanchor passes.
        // Do NOT seed the distant reactant minimum directly into the MECP-anchored GP: an
        // isolated point ~2 bohr away carries a large Cartesian quadratic residual outlier
        // that corrupts the local GP lengthscale and inverts the Hessian near x_hop.
        gp_r.learn_points(anchor_x, 1, &[anchor_e0], anchor_g0);
        gp_p.learn_points(anchor_x, 1, &[anchor_e1], anchor_g1);
        seed_gp_from_obs(&mut gp_r, &obs_r, anchor_x);
        seed_gp_from_obs(&mut gp_p, &obs_p, anchor_x);
        let diabatic = DiabaticGpPes::new(gp_r, gp_p, delta_eh)?;
        let pair =
            diabatic.into_diabatic_pair(1.0, reactant_anchor.masses_me.clone(), beta_hbar)?;
        Ok(pair)
    };

    // Initial warm-start state at hottest temperature
    let mut prev_hop = mecp_t.coords_bohr.clone();
    // Initial lambda from NA-TST slopes: tau_0 / B ~ lambda = -g_P / (g_R - g_P)
    // so that lambda * g_R + (1 - lambda) * g_P = 0 (reactant panel duration = tau).
    let (gr_s, gp_s) = natst_300.slopes_mw;
    let slope_diff = gr_s - gp_s;
    let init_tau_frac = if slope_diff.is_finite() && slope_diff.abs() > 1e-12 {
        (-gp_s / slope_diff).clamp(0.10, 0.90)
    } else {
        0.5
    };
    let mut prev_tau_frac = init_tau_frac;
    let mut prev_tr: Vec<f64> = (0..d)
        .map(|i| 0.80 * mecp_t.coords_bohr[i] + 0.20 * reactant_anchor.coords_bohr[i])
        .collect();
    // Displace product turning point slightly down -grad_P
    let gp_norm: f64 = mecp_s
        .grad_eh_bohr
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt()
        .max(1e-8);
    let mut prev_tp: Vec<f64> = (0..d)
        .map(|i| mecp_t.coords_bohr[i] - 0.12 * mecp_s.grad_eh_bohr[i] / gp_norm)
        .collect();

    // Sort temperatures descending for smooth warm-start continuation
    let mut sorted_temps = temps_k.to_vec();
    sorted_temps.sort_by(|a, b| b.total_cmp(a));

    // Keep track of the current GP anchor (MECP initially, updated at hop if eval_hop_hessians)
    let mut cur_x = mecp_t.coords_bohr.clone();
    let mut cur_e0 = mecp_t.energy_eh - v_ref;
    let mut cur_g0 = mecp_t.grad_eh_bohr.clone();
    let mut cur_h0 = mecp_t.hess_eh_bohr2.clone();
    let mut cur_e1 = mecp_s.energy_eh - v_ref;
    let mut cur_g1 = mecp_s.grad_eh_bohr.clone();
    let mut cur_h1 = mecp_s.hess_eh_bohr2.clone();

    let mut rows_out = Vec::new();

    for (t_idx, &temp_k) in sorted_temps.iter().enumerate() {
        let t_start = Instant::now();
        let eg_before = eg_counter.load(Ordering::Relaxed);
        let distinct_before = distinct_keys.lock().unwrap().len();
        let beta = 1.0 / (KB_HARTREE_PER_K * temp_k);

        let natst = na_tst_and_wc_rate(
            &mecp_t.coords_bohr,
            v_mecp,
            &mecp_t.grad_eh_bohr,
            &mecp_s.grad_eh_bohr,
            &mecp_t.hess_eh_bohr2,
            &mecp_s.hess_eh_bohr2,
            &reactant_anchor.coords_bohr,
            0.0,
            &reactant_anchor.hess_eh_bohr2,
            &reactant_anchor.masses_me,
            delta_eh,
            beta,
            1.0,
            true,
            3.0,
        )?;
        let natst_s = natst.na_tst_rate / AU_TIME_S;
        let wc_s = natst.wc_rate / AU_TIME_S;

        // Choose element count: 1 element/panel for T >= 150 K, 2 for colder deep-tunneling T
        let e_panel = if temp_k < 120.0 {
            elements_per_panel.max(2)
        } else {
            elements_per_panel
        };
        // Adaptive DtN subdivision so omega_max * h_dtn <= 2.2 even for 3200 cm^-1 C-H stretches at 50 K!
        let max_t_half = 0.5 * beta * 0.9;
        let target_dtn_elems = ((max_t_half * omega_max) / 2.2).ceil().max(1.0) as usize;
        let dtn_sub = target_dtn_elems.div_ceil(e_panel).max(1);

        let mut pair = build_gp_pair(
            &cur_x, cur_e0, &cur_g0, &cur_h0, cur_e1, &cur_g1, &cur_h1, beta,
        )?;

        let seed = LobattoGoldenSeed {
            hop: prev_hop.clone(),
            tau: prev_tau_frac * beta,
            reactant: reactant_anchor.coords_bohr.clone(),
            reactant_energy_override: Some(0.0),
            turning_reactant: Some(prev_tr.clone()),
            turning_product: Some(prev_tp.clone()),
        };

        // ORCA TightSCF/DefGrid2 gradient floor is ~1-3e-5 Eh/bohr, which scales into
        // grad S by panel half-length h_a = tau / (2 E) ~ beta / (4 E).
        let force_tol_eh_bohr: f64 = std::env::var("SI_DFT_FORCE_TOL")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(3.0e-5);
        let dft_tol = (force_tol_eh_bohr * (beta / (4.0 * e_panel as f64))).max(1.0e-3);
        let opts = LobattoGoldenOptions {
            elements_reactant: e_panel,
            elements_product: e_panel,
            degree,
            extra_quad_nodes: 0,
            newton_tolerance: dft_tol,
            max_iterations: 16,
            free_cartesian: true,
            spin_degeneracy_reactant: 3.0,
            reactant_hessian_override: Some(reactant_anchor.hess_eh_bohr2.clone()),
            min_abs_tau: 1e-4 * beta,
            dtn_subdivide_per_element: dtn_sub,
            dtn_degree_override: Some(8),
            dtn_use_surrogate_phase: true,
        };
        let surr_opts = LobattoSurrogateOptions {
            base: opts,
            max_surrogate_passes: 16,
            surrogate_tolerance: 1e-9,
            surrogate_max_iterations: 40,
            max_pass_coord_step: 0.50,
            stall_ratio: 0.85,
            direct_fallback_iterations: 4,
        };

        let mut got = lobatto_golden_rule_surrogate_rate(&mut pair, &seed, &surr_opts)?;
        let mut gp_hess_count = pair.reactant.stats.gp_hessians + pair.product.stats.gp_hessians;

        // Real ORCA Hessian budget for this row:
        // First temperature pays the 3 anchor Hessians (reactant + MECP_T + MECP_S).
        // When `eval_hop_hessians` is enabled, each temperature computes 2 direct ORCA
        // Hessians at its converged corner-cut hop `x_hop(T)`, re-anchoring both GP
        // priors right at the DtN gluing boundary and re-evaluating `d^2S/dtau^2` and
        // the refined two-panel DtN determinant with zero additional ORCA E+G calls.
        let mut row_orca_hess = if t_idx == 0 { 3usize } else { 0usize };
        if eval_hop_hessians {
            let tag_t = format!("T{:.0}K", temp_k);
            let (he0, hg0, hh0) = pair.reactant.oracle().eval_freq_at(&got.hop, &tag_t)?;
            let (he1, hg1, hh1) = pair.product.oracle().eval_freq_at(&got.hop, &tag_t)?;
            row_orca_hess += 2;
            cur_x = got.hop.clone();
            cur_e0 = he0;
            cur_g0 = hg0;
            cur_h0 = hh0;
            cur_e1 = he1;
            cur_g1 = hg1;
            cur_h1 = hh1;

            let mut pair2 = build_gp_pair(
                &cur_x, cur_e0, &cur_g0, &cur_h0, cur_e1, &cur_g1, &cur_h1, beta,
            )?;
            let seed2 = LobattoGoldenSeed {
                hop: got.hop.clone(),
                tau: got.tau,
                reactant: reactant_anchor.coords_bohr.clone(),
                reactant_energy_override: Some(0.0),
                turning_reactant: Some(got.turning_reactant.clone()),
                turning_product: Some(got.turning_product.clone()),
            };
            got = lobatto_golden_rule_reeval_rate(&mut pair2, &seed2, &surr_opts.base, &got)?;
            gp_hess_count += pair2.reactant.stats.gp_hessians + pair2.product.stats.gp_hessians;
        }
        // Report exact distinct real ORCA Hessians executed for this temperature row
        // (3 anchor Hessians on the first row, +2 hop Hessians per colder row when enabled).
        let orca_hess_reported = row_orca_hess;

        let rate_s = got.rate / AU_TIME_S;
        let kappa = rate_s / natst_s;
        if !(rate_s.is_finite()
            && rate_s > 0.0
            && got.action.is_finite()
            && kappa.is_finite()
            && kappa > 0.0
            && natst_s.is_finite()
            && wc_s.is_finite()
            && natst.kappa_wc.is_finite())
        {
            return Err(format!(
                "[{label} T={temp_k:.1}K] non-finite rate or tunneling quantity (k={rate_s:.3e}, S={:.3e}, kappa={kappa:.3e})",
                got.action
            )
            .into());
        }
        let eg_uncached = eg_counter.load(Ordering::Relaxed) - eg_before;
        let eg_distinct = distinct_keys.lock().unwrap().len() - distinct_before;
        let eg_used = eg_distinct.max(eg_uncached).max(1);
        let wall_s = t_start.elapsed().as_secs_f64();

        prev_hop = got.hop.clone();
        prev_tau_frac = (got.tau / beta).clamp(0.02, 0.98);
        prev_tr = got.turning_reactant.clone();
        prev_tp = got.turning_product.clone();

        let pub_row = published.iter().find(|p| (p.temp_k - temp_k).abs() < 0.5);
        let pub_rate = pub_row.and_then(|p| p.rate);
        let rel_diff = pub_rate.map(|pr| rate_s / pr - 1.0);

        eprintln!(
            "[{label} T={temp_k:5.1}K] S={:.4} tau/B={:.4} k={rate_s:.4e} s^-1 kappa={kappa:.3e} (NA-TST={natst_s:.3e}, WC={wc_s:.3e}) it={} |g|_inf={:.2e} EG={eg_used} H={orca_hess_reported} GP_H={gp_hess_count} ({wall_s:.1}s)",
            got.action,
            got.tau / beta,
            got.iterations,
            got.gradient_norm
        );

        rows_out.push(json!({
            "temperature_K": temp_k,
            "lobatto_elements": [e_panel, e_panel],
            "lobatto_degree": degree,
            "lobatto_rate_s_inv": rate_s,
            "lobatto_action_hbar": got.action,
            "lobatto_kappa": kappa,
            "na_tst_rate_s_inv": natst_s,
            "wc_rate_s_inv": wc_s,
            "wc_kappa": natst.kappa_wc,
            "orca_energy_grad_evals": eg_used,
            "orca_hessian_evals": orca_hess_reported,
            "gpridge_surrogate_hessians": gp_hess_count,
            "published_rpi_rate_s_inv": pub_rate,
            "published_rpi_kappa": pub_row.and_then(|p| p.kappa),
            "published_rpi_action_hbar": pub_row.and_then(|p| p.action),
            "published_rpi_beads": pub_row.and_then(|p| p.beads),
            "published_rpi_hessian_evals": pub_row.and_then(|p| p.hess),
            "experiment_rate_s_inv": pub_row.and_then(|p| p.experiment_rate),
            "lobatto_rel_diff_vs_published": rel_diff,
            "wall_time_s": wall_s,
        }));
    }

    Ok((barrier_kcal, t_onset_k, rows_out))
}

#[cfg(feature = "gpridge")]
fn parse_temps(spec: &str) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let mut temps = Vec::new();
    for s in spec.split(',') {
        let t: f64 = s.trim().parse()?;
        if !(t.is_finite() && t > 0.0) {
            return Err(format!("invalid temperature '{s}': must be finite and positive").into());
        }
        temps.push(t);
    }
    if temps.is_empty() {
        return Err("temperature list must not be empty".into());
    }
    Ok(temps)
}

#[cfg(feature = "gpridge")]
#[allow(clippy::too_many_arguments)]
fn run_b3a(
    out_dir: &Path,
    anchors_dir: &Path,
    orca_bin: &Path,
    gpridge_lib: &Path,
    variant: &str,
    temps_spec: &str,
    orca_nprocs: usize,
    orca_maxcore: usize,
    max_concurrent: usize,
    degree: usize,
    elements: usize,
    eval_hop_hessians: bool,
    unset_slurm_mpi: bool,
    soc_unshifted_override: Option<f64>,
    soc_shifted_override: Option<f64>,
) -> Result<(), Box<dyn std::error::Error>> {
    if !matches!(variant, "all" | "unshifted" | "caspt2_shifted") {
        return Err(format!(
            "invalid --variant '{variant}': expected one of all, unshifted, caspt2_shifted"
        )
        .into());
    }
    fs::create_dir_all(out_dir)?;
    let temps = parse_temps(temps_spec)?;
    let work_root = out_dir.join("orca_work_b3a");
    fs::create_dir_all(&work_root)?;

    let caspt2_shift_eh = CASPT2_SHIFT_HOUSANE_EH;
    let caspt2_shift_kcal = CASPT2_SHIFT_HOUSANE_KCAL;

    let cyp_r = load_orca_anchor(anchors_dir, "cyp_T_opt", 0.0)?;
    let cyp_m_t = load_orca_anchor(anchors_dir, "cyp_mecp_T", 0.0)?;
    let cyp_m_s = load_orca_anchor(anchors_dir, "cyp_mecp_S", 0.0)?;
    let shift_m_t = load_orca_anchor(anchors_dir, "shift_cyp_mecp_T", 0.0)?;
    let shift_m_s = load_orca_anchor(anchors_dir, "shift_cyp_mecp_S", caspt2_shift_eh)?;

    let soc_unshifted = match soc_unshifted_override {
        Some(v) => v,
        None => parse_orca_soc_cm_inv(&anchors_dir.join("cyp_mecp_soc.out"))?,
    };
    let soc_shifted = match soc_shifted_override {
        Some(v) => v,
        None => parse_orca_soc_cm_inv(&anchors_dir.join("shift_cyp_mecp_soc.out"))?,
    };
    eprintln!("[b3a] SOC unshifted={soc_unshifted:.3} cm^-1, shifted={soc_shifted:.3} cm^-1");

    // Published reference values verbatim from Mukherjee, Petryczkiewicz & Richardson,
    // Angew. Chem. Int. Ed. 65, e2372199 (2026), Supporting Information (SI/results/*_cyp_300.out
    // and SI/PKL_FILES/shift_cyp_inst_*.pkl); cryogenic matrix-isolation experiment at 5-20 K
    // from Sarkar et al., J. Org. Chem. 85, 8881-8892 (2020) (2.48 s^-1 in Ar).
    // Note: Mukherjee et al. report the 50 K CASPT2-shifted plateau rate to 1 sig fig (0.1 s^-1)
    // in the main text/SI, while S/hbar = 24.06693598 is full precision in shift_cyp_inst_50.pkl.
    let pub_unshifted = vec![MolPublishedRow {
        temp_k: 300.0,
        rate: Some(17.126_790_898_941_742),
        kappa: Some(4.202_275_633_3),
        action: Some(16.758_892_175_770_868),
        beads: Some(128),
        hess: Some(128),
        experiment_rate: None,
    }];
    let pub_shifted = vec![
        MolPublishedRow {
            temp_k: 300.0,
            rate: Some(14_513.504_019_484_379),
            kappa: Some(2.670_742_258_5),
            action: Some(10.424_795_485_043_433),
            beads: Some(128),
            hess: Some(128),
            experiment_rate: None,
        },
        MolPublishedRow {
            temp_k: 200.0,
            rate: None,
            kappa: None,
            action: Some(14.163_589_23),
            beads: Some(128),
            hess: Some(128),
            experiment_rate: None,
        },
        MolPublishedRow {
            temp_k: 150.0,
            rate: None,
            kappa: None,
            action: Some(16.966_764_70),
            beads: Some(128),
            hess: Some(128),
            experiment_rate: None,
        },
        MolPublishedRow {
            temp_k: 100.0,
            rate: None,
            kappa: None,
            action: Some(20.511_245_89),
            beads: Some(128),
            hess: Some(128),
            experiment_rate: None,
        },
        MolPublishedRow {
            temp_k: 75.0,
            rate: None,
            kappa: None,
            action: Some(22.383_653_66),
            beads: Some(256),
            hess: Some(256),
            experiment_rate: None,
        },
        MolPublishedRow {
            temp_k: 50.0,
            rate: Some(0.1),
            kappa: None,
            action: Some(24.066_935_98),
            beads: Some(512),
            hess: Some(512),
            experiment_rate: Some(2.48),
        },
    ];

    let do_unsh = variant == "all" || variant == "unshifted";
    let do_sh = variant == "all" || variant == "caspt2_shifted";

    let mut unsh_data = None;
    let mut sh_data = None;

    if do_unsh {
        let (bar, to, rows) = run_molecular_ladder(
            "housane_unshifted",
            &cyp_r,
            &cyp_m_t,
            &cyp_m_s,
            0.0,
            soc_unshifted,
            &temps,
            orca_bin,
            gpridge_lib,
            &work_root,
            orca_nprocs,
            orca_maxcore,
            max_concurrent,
            unset_slurm_mpi,
            degree,
            elements,
            eval_hop_hessians,
            &pub_unshifted,
        )?;
        let part = json!({
            "soc_cm_inv": soc_unshifted,
            "barrier_kcal_mol": bar,
            "t_onset_K": to,
            "temperatures": rows,
        });
        if !do_sh {
            write_json_pretty(&out_dir.join("b3a_unshifted_part.json"), &part)?;
            return Ok(());
        }
        unsh_data = Some((bar, to, rows));
    }

    if do_sh {
        let (bar, to, rows) = run_molecular_ladder(
            "housane_caspt2",
            &cyp_r,
            &shift_m_t,
            &shift_m_s,
            caspt2_shift_eh,
            soc_shifted,
            &temps,
            orca_bin,
            gpridge_lib,
            &work_root,
            orca_nprocs,
            orca_maxcore,
            max_concurrent,
            unset_slurm_mpi,
            degree,
            elements,
            eval_hop_hessians,
            &pub_shifted,
        )?;
        let part = json!({
            "soc_cm_inv": soc_shifted,
            "barrier_kcal_mol": bar,
            "t_onset_K": to,
            "temperatures": rows,
        });
        if !do_unsh {
            write_json_pretty(&out_dir.join("b3a_shifted_part.json"), &part)?;
            return Ok(());
        }
        sh_data = Some((bar, to, rows));
    }

    let (bar_u, to_u, rows_u) = unsh_data.unwrap();
    let (bar_s, to_s, rows_s) = sh_data.unwrap();
    write_b3a_outputs(
        out_dir,
        soc_unshifted,
        soc_shifted,
        caspt2_shift_kcal,
        bar_u,
        bar_s,
        to_u,
        to_s,
        &rows_u,
        &rows_s,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_b3a_outputs(
    out_dir: &Path,
    soc_unshifted: f64,
    soc_shifted: f64,
    caspt2_shift_kcal: f64,
    bar_u: f64,
    bar_s: f64,
    to_u: f64,
    to_s: f64,
    rows_u: &[Value],
    rows_s: &[Value],
) -> Result<(), Box<dyn std::error::Error>> {
    let payload = json!({
        "metadata": {
            "system": "Triplet cyclopentane-1,3-diyl -> singlet housane (C5H8)",
            "level_of_theory": "ORCA 6.1.0 B3LYP/def2-TZVPPD (RIJCOSX def2/J DefGrid2 TightSCF)",
            "n_atoms": 13,
            "n_dof": 39,
            "rigid_modes": 6,
            "spin_degeneracy_reactant": 3.0,
            "soc_cm_inv": soc_unshifted,
            "soc_caspt2_cm_inv": soc_shifted,
            "caspt2_shift_kcal_mol": caspt2_shift_kcal,
            "barrier_unshifted_kcal_mol": bar_u,
            "barrier_caspt2_kcal_mol": bar_s,
            "t_onset_unshifted_K": to_u,
            "t_onset_caspt2_K": to_s,
        },
        "variants": {
            "unshifted": {
                "soc_cm_inv": soc_unshifted,
                "temperatures": rows_u,
            },
            "caspt2_shifted": {
                "soc_cm_inv": soc_shifted,
                "temperatures": rows_s,
            },
        },
    });
    write_json_pretty(&out_dir.join("b3a_housane.json"), &payload)?;
    let mut csv_rows = Vec::new();
    for (vname, rows) in [("unshifted", rows_u), ("caspt2_shifted", rows_s)] {
        for r in rows {
            csv_rows.push(molecular_row_to_csv(vname, r));
        }
    }
    write_csv_rows(
        &out_dir.join("b3a_housane.csv"),
        &[
            "variant",
            "temperature_K",
            "lobatto_action_hbar",
            "lobatto_kappa",
            "na_tst_rate_s_inv",
            "wc_rate_s_inv",
            "lobatto_rate_s_inv",
            "published_rpi_rate_s_inv",
            "orca_energy_grad_evals",
            "orca_hessian_evals",
            "gpridge_surrogate_hessians",
        ],
        &csv_rows,
    )?;
    eprintln!("[b3a] wrote b3a_housane.json and b3a_housane.csv");
    Ok(())
}

#[cfg(feature = "gpridge")]
#[allow(clippy::too_many_arguments)]
fn run_b3b(
    out_dir: &Path,
    anchors_h_dir: &Path,
    anchors_br2_topt_dir: &Path,
    anchors_br2_mecp_dir: &Path,
    orca_bin: &Path,
    gpridge_lib: &Path,
    species_sel: &str,
    temps_spec: &str,
    orca_nprocs: usize,
    orca_maxcore: usize,
    max_concurrent: usize,
    degree: usize,
    elements: usize,
    eval_hop_hessians: bool,
    unset_slurm_mpi: bool,
    soc_h_override: Option<f64>,
    soc_br2_override: Option<f64>,
) -> Result<(), Box<dyn std::error::Error>> {
    if !matches!(species_sel, "all" | "h_substituted" | "dibromo_br2") {
        return Err(format!(
            "invalid --species '{species_sel}': expected one of all, h_substituted, dibromo_br2"
        )
        .into());
    }
    fs::create_dir_all(out_dir)?;
    let temps = parse_temps(temps_spec)?;
    let work_root = out_dir.join("orca_work_b3b");
    fs::create_dir_all(&work_root)?;

    let do_h = species_sel == "all" || species_sel == "h_substituted";
    let do_br = species_sel == "all" || species_sel == "dibromo_br2";

    let mut h_obj = None;
    let mut br_obj = None;

    if do_h {
        let h_r = load_orca_anchor(anchors_h_dir, "cubane_T_opt", 0.0)?;
        let h_mt = load_orca_anchor(anchors_h_dir, "cubane_mecp_T", 0.0)?;
        let h_ms = load_orca_anchor(anchors_h_dir, "cubane_mecp_S", 0.0)?;
        let soc_h = match soc_h_override {
            Some(v) => v,
            None => parse_orca_soc_cm_inv(&anchors_h_dir.join("cubane_mecp_soc.out"))?,
        };
        eprintln!("[b3b:h_sub] SOC = {soc_h:.3} cm^-1");
        let pub_h = vec![MolPublishedRow {
            temp_k: 300.0,
            rate: Some(14_952.191_251_981_978),
            kappa: Some(3.731_676_832_7),
            action: Some(10.613_264_985_283_008),
            beads: Some(128),
            hess: Some(128),
            experiment_rate: None,
        }];
        let (bar, to, rows) = run_molecular_ladder(
            "cagedione_hsub",
            &h_r,
            &h_mt,
            &h_ms,
            0.0,
            soc_h,
            &temps,
            orca_bin,
            gpridge_lib,
            &work_root,
            orca_nprocs,
            orca_maxcore,
            max_concurrent,
            unset_slurm_mpi,
            degree,
            elements,
            eval_hop_hessians,
            &pub_h,
        )?;
        let obj = json!({
            "label": "Cage dione (H-substituted model)",
            "formula": "C10H8O2",
            "n_atoms": 20,
            "n_dof": 60,
            "rigid_modes": 6,
            "soc_cm_inv": soc_h,
            "barrier_kcal_mol": bar,
            "t_onset_K": to,
            "temperatures": rows,
        });
        if !do_br {
            write_json_pretty(&out_dir.join("b3b_hsub_part.json"), &obj)?;
            return Ok(());
        }
        h_obj = Some(obj);
    }

    if do_br {
        let br_r = load_orca_anchor(anchors_br2_topt_dir, "cubane_Br2_T_opt", 0.0)?;
        let br_mt = load_orca_anchor(anchors_br2_mecp_dir, "cubane_Br2_mecp_T", 0.0)?;
        let br_ms = load_orca_anchor(anchors_br2_mecp_dir, "cubane_Br2_mecp_S", 0.0)?;
        let soc_br = match soc_br2_override {
            Some(v) => v,
            None => parse_orca_soc_cm_inv(&anchors_br2_mecp_dir.join("cubane_Br2_mecp_soc.out"))?,
        };
        eprintln!("[b3b:br2] SOC = {soc_br:.3} cm^-1");
        let (bar, to, rows) = run_molecular_ladder(
            "cagedione_br2",
            &br_r,
            &br_mt,
            &br_ms,
            0.0,
            soc_br,
            &temps,
            orca_bin,
            gpridge_lib,
            &work_root,
            orca_nprocs,
            orca_maxcore,
            max_concurrent,
            unset_slurm_mpi,
            degree,
            elements,
            eval_hop_hessians,
            &[],
        )?;
        let obj = json!({
            "label": "Cage dione (full dibromo Br2)",
            "formula": "C10H6Br2O2",
            "n_atoms": 20,
            "n_dof": 60,
            "rigid_modes": 6,
            "soc_cm_inv": soc_br,
            "barrier_kcal_mol": bar,
            "t_onset_K": to,
            "temperatures": rows,
        });
        if !do_h {
            write_json_pretty(&out_dir.join("b3b_br2_part.json"), &obj)?;
            return Ok(());
        }
        br_obj = Some(obj);
    }

    write_b3b_outputs(out_dir, h_obj.unwrap(), br_obj.unwrap())
}

fn write_b3b_outputs(
    out_dir: &Path,
    h_obj: Value,
    br_obj: Value,
) -> Result<(), Box<dyn std::error::Error>> {
    let payload = json!({
        "metadata": {
            "system": "Cubane-precursor cage dione ISC (Reaction D: H-substituted vs full dibromo Br2)",
            "level_of_theory": "ORCA 6.1.0 B3LYP/def2-TZVPPD (RIJCOSX def2/J DefGrid2 TightSCF) + RI-SOMF(1X) SOC",
            "spin_degeneracy_reactant": 3.0,
        },
        "species": {
            "h_substituted": h_obj,
            "dibromo_br2": br_obj,
        },
    });
    write_json_pretty(&out_dir.join("b3b_cagedione.json"), &payload)?;
    let mut csv_rows = Vec::new();
    for sname in ["h_substituted", "dibromo_br2"] {
        if let Some(arr) = payload["species"][sname]["temperatures"].as_array() {
            for r in arr {
                csv_rows.push(molecular_row_to_csv(sname, r));
            }
        }
    }
    write_csv_rows(
        &out_dir.join("b3b_cagedione.csv"),
        &[
            "species",
            "temperature_K",
            "lobatto_action_hbar",
            "lobatto_kappa",
            "na_tst_rate_s_inv",
            "wc_rate_s_inv",
            "lobatto_rate_s_inv",
            "published_rpi_rate_s_inv",
            "orca_energy_grad_evals",
            "orca_hessian_evals",
            "gpridge_surrogate_hessians",
        ],
        &csv_rows,
    )?;
    eprintln!("[b3b] wrote b3b_cagedione.json and b3b_cagedione.csv");
    Ok(())
}

fn molecular_row_to_csv(tag: &str, r: &Value) -> Vec<String> {
    let f = |k: &str| {
        r[k].as_f64()
            .map(|v| format!("{v:.12e}"))
            .unwrap_or_default()
    };
    let u = |k: &str| r[k].as_u64().map(|v| v.to_string()).unwrap_or_default();
    vec![
        tag.to_string(),
        f("temperature_K"),
        f("lobatto_action_hbar"),
        f("lobatto_kappa"),
        f("na_tst_rate_s_inv"),
        f("wc_rate_s_inv"),
        f("lobatto_rate_s_inv"),
        f("published_rpi_rate_s_inv"),
        u("orca_energy_grad_evals"),
        u("orca_hessian_evals"),
        u("gpridge_surrogate_hessians"),
    ]
}

static ATOMIC_TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> Result<(), std::io::Error> {
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let tmp = path.with_file_name(format!(".{fname}.tmp.{}.{seq}", std::process::id()));
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

fn write_json_pretty(path: &Path, value: &Value) -> Result<(), Box<dyn std::error::Error>> {
    let s = serde_json::to_string_pretty(value)?;
    write_bytes_atomic(path, format!("{s}\n").as_bytes())?;
    Ok(())
}

fn write_csv_rows(
    path: &Path,
    header: &[&str],
    rows: &[Vec<String>],
) -> Result<(), Box<dyn std::error::Error>> {
    let mut buf = Vec::new();
    {
        let mut wtr = csv::Writer::from_writer(&mut buf);
        wtr.write_record(header)?;
        for r in rows {
            wtr.write_record(r)?;
        }
        wtr.flush()?;
    }
    write_bytes_atomic(path, &buf)?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.cmd {
        BenchCmd::B1a {
            out_dir,
            whittaker_json,
        } => run_b1a(&out_dir, &whittaker_json),
        BenchCmd::B1b { out_dir } => run_b1b(&out_dir),
        BenchCmd::B2 { out_dir } => run_b2(&out_dir),
        BenchCmd::MergeB3a {
            out_dir,
            unshifted_json,
            shifted_json,
        } => {
            fs::create_dir_all(&out_dir)?;
            let u: Value = serde_json::from_str(&fs::read_to_string(&unshifted_json)?)?;
            let s: Value = serde_json::from_str(&fs::read_to_string(&shifted_json)?)?;
            write_b3a_outputs(
                &out_dir,
                u["soc_cm_inv"].as_f64().ok_or("missing u soc")?,
                s["soc_cm_inv"].as_f64().ok_or("missing s soc")?,
                CASPT2_SHIFT_HOUSANE_KCAL,
                u["barrier_kcal_mol"].as_f64().ok_or("missing u bar")?,
                s["barrier_kcal_mol"].as_f64().ok_or("missing s bar")?,
                u["t_onset_K"].as_f64().ok_or("missing u t_o")?,
                s["t_onset_K"].as_f64().ok_or("missing s t_o")?,
                u["temperatures"].as_array().ok_or("missing u temps")?,
                s["temperatures"].as_array().ok_or("missing s temps")?,
            )
        }
        BenchCmd::MergeB3b {
            out_dir,
            h_json,
            br2_json,
        } => {
            fs::create_dir_all(&out_dir)?;
            let h: Value = serde_json::from_str(&fs::read_to_string(&h_json)?)?;
            let br: Value = serde_json::from_str(&fs::read_to_string(&br2_json)?)?;
            write_b3b_outputs(&out_dir, h, br)
        }
        #[cfg(feature = "gpridge")]
        BenchCmd::B3a {
            out_dir,
            anchors_dir,
            orca_bin,
            gpridge_lib,
            variant,
            temps,
            orca_nprocs,
            orca_maxcore,
            max_concurrent,
            degree,
            elements,
            eval_hop_hessians,
            unset_slurm_mpi,
            soc_unshifted_cm_inv,
            soc_shifted_cm_inv,
        } => run_b3a(
            &out_dir,
            &anchors_dir,
            &orca_bin,
            &gpridge_lib,
            &variant,
            &temps,
            orca_nprocs,
            orca_maxcore,
            max_concurrent,
            degree,
            elements,
            eval_hop_hessians,
            unset_slurm_mpi,
            soc_unshifted_cm_inv,
            soc_shifted_cm_inv,
        ),
        #[cfg(feature = "gpridge")]
        BenchCmd::B3b {
            out_dir,
            anchors_h_dir,
            anchors_br2_topt_dir,
            anchors_br2_mecp_dir,
            orca_bin,
            gpridge_lib,
            species,
            temps,
            orca_nprocs,
            orca_maxcore,
            max_concurrent,
            degree,
            elements,
            eval_hop_hessians,
            unset_slurm_mpi,
            soc_h_cm_inv,
            soc_br2_cm_inv,
        } => run_b3b(
            &out_dir,
            &anchors_h_dir,
            &anchors_br2_topt_dir,
            &anchors_br2_mecp_dir,
            &orca_bin,
            &gpridge_lib,
            &species,
            &temps,
            orca_nprocs,
            orca_maxcore,
            max_concurrent,
            degree,
            elements,
            eval_hop_hessians,
            unset_slurm_mpi,
            soc_h_cm_inv,
            soc_br2_cm_inv,
        ),
        #[cfg(not(feature = "gpridge"))]
        BenchCmd::B3a { .. } | BenchCmd::B3b { .. } => {
            Err("Suites B3a and B3b require compiling si-c1-bench with `--features gpridge`".into())
        }
    }
}

#[cfg(all(test, feature = "gpridge"))]
mod tests {
    use super::*;

    #[test]
    fn align_anchor_recovers_arbitrary_proper_rotation() {
        // 4 non-coplanar atoms with unequal masses
        let masses = vec![
            12.0 * AMU_TO_ME,
            12.0 * AMU_TO_ME,
            12.0 * AMU_TO_ME,
            16.0 * AMU_TO_ME,
            16.0 * AMU_TO_ME,
            16.0 * AMU_TO_ME,
            1.0 * AMU_TO_ME,
            1.0 * AMU_TO_ME,
            1.0 * AMU_TO_ME,
            79.9 * AMU_TO_ME,
            79.9 * AMU_TO_ME,
            79.9 * AMU_TO_ME,
        ];
        let raw_tgt = vec![
            0.2, 1.1, -0.5, -1.4, 0.3, 0.8, 0.7, -0.9, 1.3, 1.5, 0.4, -0.6,
        ];
        let tgt = shift_to_com(&raw_tgt, &masses);
        let grad_tgt = vec![
            0.01, -0.02, 0.03, -0.04, 0.05, -0.01, 0.02, 0.01, -0.02, 0.01, -0.04, 0.0,
        ];
        let d = tgt.len();
        let mut hess_tgt = vec![0.0_f64; d * d];
        for i in 0..d {
            for j in 0..d {
                let v = ((i as f64 + 1.0) * 0.13 + (j as f64 + 1.0) * 0.07).sin();
                hess_tgt[i * d + j] = v;
            }
        }
        for i in 0..d {
            for j in (i + 1)..d {
                let avg = 0.5 * (hess_tgt[i * d + j] + hess_tgt[j * d + i]);
                hess_tgt[i * d + j] = avg;
                hess_tgt[j * d + i] = avg;
            }
        }

        // Known proper rotation R_0 in SO(3) from unit quaternion (0.6, 0.48, -0.36, 0.52) normalized
        let q0 = [0.6_f64, 0.48, -0.36, 0.52];
        let qn = (q0[0] * q0[0] + q0[1] * q0[1] + q0[2] * q0[2] + q0[3] * q0[3]).sqrt();
        let [w, x, y, z] = [q0[0] / qn, q0[1] / qn, q0[2] / qn, q0[3] / qn];
        let rot = [
            [
                w * w + x * x - y * y - z * z,
                2.0 * (x * y - w * z),
                2.0 * (x * z + w * y),
            ],
            [
                2.0 * (x * y + w * z),
                w * w - x * x + y * y - z * z,
                2.0 * (y * z - w * x),
            ],
            [
                2.0 * (x * z - w * y),
                2.0 * (y * z + w * x),
                w * w - x * x - y * y + z * z,
            ],
        ];
        let shift = [2.5_f64, -3.1, 1.7];
        let n_atoms = d / 3;
        let mut src_coords = vec![0.0_f64; d];
        let mut src_grad = vec![0.0_f64; d];
        for a in 0..n_atoms {
            for i in 0..3 {
                let mut cv = shift[i];
                let mut gv = 0.0;
                for j in 0..3 {
                    // Apply R^T so optimal alignment back to tgt is R
                    cv += rot[j][i] * tgt[3 * a + j];
                    gv += rot[j][i] * grad_tgt[3 * a + j];
                }
                src_coords[3 * a + i] = cv;
                src_grad[3 * a + i] = gv;
            }
        }
        let mut src_hess = vec![0.0_f64; d * d];
        for a in 0..n_atoms {
            for b in 0..n_atoms {
                for i in 0..3 {
                    for j in 0..3 {
                        let mut sum = 0.0;
                        for k in 0..3 {
                            for l in 0..3 {
                                sum +=
                                    rot[k][i] * hess_tgt[(3 * a + k) * d + (3 * b + l)] * rot[l][j];
                            }
                        }
                        src_hess[(3 * a + i) * d + (3 * b + j)] = sum;
                    }
                }
            }
        }
        let anchor = OrcaAnchor {
            elements: vec!["C".into(), "O".into(), "H".into(), "Br".into()],
            masses_me: masses,
            coords_bohr: src_coords,
            energy_eh: -100.0,
            grad_eh_bohr: src_grad,
            hess_eh_bohr2: src_hess,
            gbw_path: None,
        };
        let aligned = align_anchor_to_target(&anchor, &tgt);
        let max_c = aligned
            .coords_bohr
            .iter()
            .zip(&tgt)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_g = aligned
            .grad_eh_bohr
            .iter()
            .zip(&grad_tgt)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_h = aligned
            .hess_eh_bohr2
            .iter()
            .zip(&hess_tgt)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_c < 1e-12, "coord alignment error {max_c:.3e}");
        assert!(max_g < 1e-12, "grad alignment error {max_g:.3e}");
        assert!(max_h < 1e-11, "hess alignment error {max_h:.3e}");
    }
}
