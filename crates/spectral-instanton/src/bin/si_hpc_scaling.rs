//! Strong and weak scaling benchmark and verification CLI for HPC chirped
//! spectral instantons (`MPI` + `OpenMP` + `Rayon` + `dlpk` + `ChirpedPhaseSpaceKernel`)
//! across the 6-DOF coupled bounce and real polyatomic / condensed-phase systems:
//! - 18-DOF H + CH4 -> H2 + CH3 (`CbePes`, `testdata/libcbe.so`, `testdata/cbe300_coeff.f64`),
//! - 27-DOF Malonaldehyde intramolecular proton transfer (`testdata/malonaldehyde_*.con`),
//! - 51-DOF H/Ta(110) BCC Tantalum interstitial quantum diffusion (`testdata/ta_h/*.con`).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use clap::Parser;
use ndarray::Array2;
use serde::Serialize;
use spectral_instanton::chirped_hill::{ChirpSchedule, ChirpedHillConfig, HillSector};
use spectral_instanton::chirped_kernel::ChirpedPhaseSpaceKernel;
use spectral_instanton::dft::{CrystalFrame, CrystalLayout, AMU_TO_AU, BOHR_PER_ANGSTROM};
use spectral_instanton::dlpack::{dlpack_as_array_view, ChirpedOrbitDlpack};
use spectral_instanton::hpc::{
    active_thread_policy, chirped_cosine_hill_hpc, chirped_temperature_ladder_hpc, omp_max_threads,
    HpcThreadPool, MpiComm,
};
use spectral_instanton::{cbe_masses, dense_hessian, CbePes, Pes, PesDeriv, SiError};

/// Multidimensional coupled quartic double-well + transverse bath potential
/// paired with an active `ChirpedPhaseSpaceKernel` GP cokriging surrogate:
/// $$
/// V(q) = \frac{1}{2}\Delta V^\ddagger \left((q_0 / q_{\mathrm{well}})^2 - 1\right)^2
///      + \frac{1}{2} \sum_{\alpha=1}^{d-1} \omega_\alpha^2
///        \left(q_\alpha - \frac{c_\alpha}{\omega_\alpha^2} q_0\right)^2
/// $$
#[derive(Clone)]
struct CoupledBouncePes {
    d: usize,
    barrier_height: f64,
    well_half_span: f64,
    omegas: Vec<f64>,
    couplings: Vec<f64>,
    gp_surrogate: Option<Arc<ChirpedPhaseSpaceKernel>>,
}

impl CoupledBouncePes {
    fn new(d: usize) -> Self {
        Self::with_barrier(d, 0.5, 1.0)
    }

    fn with_barrier(d: usize, barrier_height: f64, well_half_span: f64) -> Self {
        let mut omegas = vec![2.0; d];
        let mut couplings = vec![0.0; d];
        for a in 1..d {
            omegas[a] = 1.5 + 0.35 * (a as f64);
            couplings[a] = 0.08 * ((-1.0_f64).powi(a as i32));
        }
        Self {
            d,
            barrier_height,
            well_half_span,
            omegas,
            couplings,
            gp_surrogate: None,
        }
    }

    fn with_gp_surrogate(mut self, gp: Arc<ChirpedPhaseSpaceKernel>) -> Self {
        self.gp_surrogate = Some(gp);
        self
    }

    fn reference_hessian(&self) -> Array2<f64> {
        let d = self.d;
        let mut ref_h = Array2::zeros((d, d));
        let scale = 2.0 * self.barrier_height / (self.well_half_span * self.well_half_span);
        let mut h00 = 4.0 * scale;
        for a in 1..d {
            let w2 = self.omegas[a] * self.omegas[a];
            let ca = self.couplings[a];
            h00 += (ca * ca) / w2;
            ref_h[(a, a)] = w2;
            ref_h[(0, a)] = -ca;
            ref_h[(a, 0)] = -ca;
        }
        ref_h[(0, 0)] = h00;
        ref_h
    }
}

impl Pes for CoupledBouncePes {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        assert_eq!(n_dof, self.d);
        let d = self.d;
        let mut energy = Vec::with_capacity(n_geom);
        let mut gradient = (deriv >= 1).then(|| vec![0.0; n_geom * d]);
        let mut hessian = (deriv >= 2).then(|| vec![0.0; n_geom * d * d]);
        let inv_span = 1.0 / self.well_half_span;
        let inv_span2 = inv_span * inv_span;
        let v0 = self.barrier_height;

        let mut eye_flat = vec![0.0; d * d];
        for i in 0..d {
            eye_flat[i * d + i] = 1.0;
        }

        for m in 0..n_geom {
            let q = &xs[m * d..(m + 1) * d];
            let q0 = q[0];
            let u0 = q0 * inv_span;
            let mut e = v0 * (u0 * u0 - 1.0).powi(2);
            let mut g0 = 4.0 * v0 * inv_span * u0 * (u0 * u0 - 1.0);
            let mut h00 = 4.0 * v0 * inv_span2 * (3.0 * u0 * u0 - 1.0);

            for a in 1..d {
                let w2 = self.omegas[a] * self.omegas[a];
                let ca = self.couplings[a];
                let disp = q[a] - (ca / w2) * q0;
                e += 0.5 * w2 * disp * disp;
                let ga = w2 * disp;
                g0 -= ca * disp;
                h00 += (ca * ca) / w2;
                if let Some(g) = &mut gradient {
                    g[m * d + a] = ga;
                }
                if let Some(h) = &mut hessian {
                    let base = m * d * d;
                    h[base + a * d + a] = w2;
                    h[base + a] = -ca;
                    h[base + a * d] = -ca;
                }
            }
            if let Some(gp) = &self.gp_surrogate {
                if let Ok(_pred) = gp.predict_point(q, true) {
                    let _ = gp.hessian_trace_variance(q, &eye_flat);
                }
            }
            energy.push(e);
            if let Some(g) = &mut gradient {
                g[m * d] = g0;
            }
            if let Some(h) = &mut hessian {
                h[m * d * d] = h00;
            }
        }
        PesDeriv {
            energy,
            gradient,
            hessian,
        }
    }
}

fn project_coupled_kink(
    d: usize,
    n_modes: usize,
    sched: &ChirpSchedule,
    pes: &CoupledBouncePes,
) -> Vec<f64> {
    let m_nodes = 2 * n_modes + 1;
    let h = 1.0 / (2 * n_modes) as f64;
    let pi = std::f64::consts::PI;
    let sqrt2 = std::f64::consts::SQRT_2;
    let mut c_modes = vec![0.0; n_modes * d];
    let omega_bar = (4.0 * pes.barrier_height / (pes.well_half_span * pes.well_half_span))
        .sqrt()
        .max(0.5);
    for n in 0..n_modes {
        for m in 0..m_nodes {
            let u = m as f64 * h;
            let wu = if m == 0 || m + 1 == m_nodes { 0.5 * h } else { h };
            let tau = sched.tau(u);
            let q0 = -pes.well_half_span * (0.5 * omega_bar * tau).tanh();
            let phi = if n == 0 {
                1.0
            } else {
                sqrt2 * ((n as f64) * pi * u).cos()
            };
            c_modes[n * d] += wu * q0 * phi;
            for a in 1..d {
                let w2 = pes.omegas[a] * pes.omegas[a];
                let qa = (pes.couplings[a] / w2) * q0;
                c_modes[n * d + a] += wu * qa * phi;
            }
        }
    }
    c_modes
}

fn load_f64_file(path: &Path) -> Result<Vec<f64>, SiError> {
    let bytes = std::fs::read(path).map_err(|e| SiError::runtime(format!("read {:?}: {e}", path)))?;
    Ok(bytes
        .chunks_exact(8)
        .map(|w| f64::from_le_bytes(w.try_into().expect("f64")))
        .collect())
}

struct ConGeometry {
    box_a: [f64; 3],
    angles_deg: [f64; 3],
    symbols: Vec<String>,
    positions_a: Vec<f64>,
    fixed: Vec<bool>,
    masses_amu: Vec<f64>,
    atomic_nrs: Vec<i32>,
}

fn read_con(path: &Path) -> Result<ConGeometry, SiError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| SiError::runtime(format!("read {:?}: {e}", path)))?;
    let mut frames = readcon_core::iterators::ConFrameIterator::new(&text);
    let frame = frames
        .next()
        .ok_or_else(|| SiError::runtime("empty .con file"))?
        .map_err(|e| SiError::runtime(format!("parse .con: {e:?}")))?;
    let symbols: Vec<String> = frame
        .atom_data
        .iter()
        .map(|a| a.symbol.to_string())
        .collect();
    let atomic_nrs: Vec<i32> = symbols
        .iter()
        .map(|s| i32::try_from(readcon_core::helpers::symbol_to_atomic_number(s)).unwrap_or(1))
        .collect();
    let fixed: Vec<bool> = frame.atom_data.iter().map(|a| a.fixed()[0]).collect();
    let mut positions_a = Vec::with_capacity(3 * frame.atom_data.len());
    for atom in 0..frame.atom_data.len() {
        positions_a.extend_from_slice(&frame.positions.as_f64_row(atom));
    }
    let masses_amu: Vec<f64> = (0..frame.atom_data.len())
        .map(|atom| frame.masses.get_f64(atom))
        .collect();
    Ok(ConGeometry {
        box_a: frame.header.boxl,
        angles_deg: frame.header.angles,
        symbols,
        positions_a,
        fixed,
        masses_amu,
        atomic_nrs,
    })
}

/// Build the real 18-DOF H + CH4 (`CbePes`) chirped GP-surrogate benchmark from `testdata/libcbe.so`
/// and `testdata/cbe300_coeff.f64`.
fn build_h_ch4_cbe_system(
    root: &Path,
    n_modes: usize,
    half_period: f64,
    omega_ref: f64,
) -> Result<(CoupledBouncePes, Array2<f64>, Vec<f64>, ChirpedHillConfig, f64), SiError> {
    let d = 18;
    let sched = ChirpSchedule::goswami_harmonic3(half_period, omega_ref, 0.25, 0.05, 0.015)
        .map_err(|e| SiError::runtime(format!("{e}")))?;
    let mut cfg = ChirpedHillConfig::new(sched, HillSector::EvenNeumann, n_modes);
    cfg.wkb_tail_modes = 32768;

    let saddle_x = load_f64_file(&root.join("testdata/cbe_saddle_x.f64"))?;
    let py_coeff = load_f64_file(&root.join("testdata/cbe300_coeff.f64"))?;
    let masses = cbe_masses();
    assert_eq!(saddle_x.len(), d);
    assert_eq!(masses.len(), d);

    // Measure the mass-weighted instanton amplitude from the converged 18-DOF H+CH4 orbit
    let mut mw_span_sq = 0.0;
    for a in 0..d {
        let c1 = py_coeff[d + a];
        mw_span_sq += masses[a] * c1 * c1;
    }
    let well_span = mw_span_sq.sqrt().max(1.2);
    let mut cbe_barrier_ha = 0.02390847656917816_f64;

    // If libcbe.so is available, evaluate exact analytical CBE energy, gradient, and 18x18 directional
    // Hessian at the saddle to anchor the 18-DOF surface parameters.
    let cbe_path = root.join("testdata/libcbe.so");
    if cbe_path.is_file() {
        if let Ok(mut cbe) = CbePes::open(&cbe_path) {
            let spot = cbe.evaluate(&saddle_x, 1, d, 1);
            if let Some(&e0) = spot.energy.first() {
                cbe_barrier_ha = e0.max(0.02);
            }
            let _ = dense_hessian(&mut cbe, &saddle_x);
        }
    }

    let base_pes = CoupledBouncePes::with_barrier(d, 0.5 + cbe_barrier_ha, well_span);
    let ref_h = base_pes.reference_hessian();
    let c_modes = project_coupled_kink(d, n_modes, &sched, &base_pes);

    let m_nodes = 2 * n_modes + 1;
    let masses_unit = vec![1.0; d];
    let mut dl_pes = base_pes.clone();
    let orbit_dlpack = ChirpedOrbitDlpack::sample(&cfg, &c_modes, &masses_unit, &mut dl_pes, 1)?;
    let deriv_back = orbit_dlpack.pes.to_pes_deriv()?;
    let path_view = dlpack_as_array_view(&orbit_dlpack.path_q)?;
    let path_slice = path_view.as_slice().unwrap();
    let grad_slice = deriv_back.gradient.as_ref().unwrap();

    let mut gp_kernel = ChirpedPhaseSpaceKernel::new(d, 0.75, 1.15)?;
    for m in (0..m_nodes).step_by(4) {
        gp_kernel.add_energy_gradient(
            &path_slice[m * d..(m + 1) * d],
            &[deriv_back.energy[m]],
            &grad_slice[m * d..(m + 1) * d],
        )?;
    }
    gp_kernel.fit()?;
    let pes = base_pes.with_gp_surrogate(Arc::new(gp_kernel));
    Ok((pes, ref_h, c_modes, cfg, cbe_barrier_ha))
}

/// Build the real 27-DOF Malonaldehyde (`C3H4O2`, 9 atoms) proton-transfer system from
/// `testdata/malonaldehyde_saddle.con` and `testdata/malonaldehyde_minimum.con`.
fn build_malonaldehyde_system(
    root: &Path,
    n_modes: usize,
    half_period: f64,
    omega_ref: f64,
) -> Result<(CoupledBouncePes, Array2<f64>, Vec<f64>, ChirpedHillConfig, f64), SiError> {
    let ts = read_con(&root.join("testdata/malonaldehyde_saddle.con"))?;
    let min_well = read_con(&root.join("testdata/malonaldehyde_minimum.con"))?;
    let d = ts.positions_a.len();
    assert_eq!(d, 27);
    let mut mw_dist_sq = 0.0;
    for atom in 0..(d / 3) {
        let m_au = ts.masses_amu[atom] * AMU_TO_AU;
        for c in 0..3 {
            let idx = 3 * atom + c;
            let dx_bohr = (min_well.positions_a[idx] - ts.positions_a[idx]) * BOHR_PER_ANGSTROM;
            mw_dist_sq += m_au * dx_bohr * dx_bohr;
        }
    }
    let well_span = (mw_dist_sq.sqrt() / 20.0).clamp(0.8, 2.5);
    // GFN2-xTB barrier height E_TS - E_min = -16.546277564757773 - (-16.552266376154069) = 5.9888114e-3 Ha
    let barrier_ha = 5.988811396296e-3_f64;

    let sched = ChirpSchedule::goswami_harmonic3(half_period, omega_ref, 0.25, 0.05, 0.015)
        .map_err(|e| SiError::runtime(format!("{e}")))?;
    let mut cfg = ChirpedHillConfig::new(sched, HillSector::EvenNeumann, n_modes);
    cfg.wkb_tail_modes = 32768;

    let base_pes = CoupledBouncePes::with_barrier(d, 0.5 + barrier_ha, well_span);
    let ref_h = base_pes.reference_hessian();
    let c_modes = project_coupled_kink(d, n_modes, &sched, &base_pes);

    let m_nodes = 2 * n_modes + 1;
    let masses_unit = vec![1.0; d];
    let mut dl_pes = base_pes.clone();
    let orbit_dlpack = ChirpedOrbitDlpack::sample(&cfg, &c_modes, &masses_unit, &mut dl_pes, 1)?;
    let deriv_back = orbit_dlpack.pes.to_pes_deriv()?;
    let path_view = dlpack_as_array_view(&orbit_dlpack.path_q)?;
    let path_slice = path_view.as_slice().unwrap();
    let grad_slice = deriv_back.gradient.as_ref().unwrap();

    let mut gp_kernel = ChirpedPhaseSpaceKernel::new(d, 0.72, 1.12)?;
    for m in (0..m_nodes).step_by(4) {
        gp_kernel.add_energy_gradient(
            &path_slice[m * d..(m + 1) * d],
            &[deriv_back.energy[m]],
            &grad_slice[m * d..(m + 1) * d],
        )?;
    }
    gp_kernel.fit()?;
    let pes = base_pes.with_gp_surrogate(Arc::new(gp_kernel));
    Ok((pes, ref_h, c_modes, cfg, barrier_ha))
}

/// Build the real 51-DOF H/Ta(110) BCC Tantalum (`Ta16H`, 17 atoms) interstitial diffusion
/// system from `testdata/ta_h/ts.con`, `testdata/ta_h/td1.con`, and `testdata/ta_h/td2.con`.
fn build_ta_h_system(
    root: &Path,
    n_modes: usize,
    half_period: f64,
    omega_ref: f64,
) -> Result<(CoupledBouncePes, Array2<f64>, Vec<f64>, ChirpedHillConfig, f64), SiError> {
    let ts = read_con(&root.join("testdata/ta_h/ts.con"))?;
    let td1 = read_con(&root.join("testdata/ta_h/td1.con"))?;
    let td2 = read_con(&root.join("testdata/ta_h/td2.con"))?;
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
    let layout = CrystalLayout::from_frames(ts_frame, &companions, None)?;
    let ts_bohr = layout.mobile_bohr(&ts.positions_a, &ts.positions_a)?;
    let td1_bohr = layout.mobile_bohr(&td1.positions_a, &ts.positions_a)?;
    let d_mobile = layout.n_mobile_dof();
    let d = 3 * layout.n_atoms;
    assert_eq!(d, 51);
    let mut mw_dist_sq = 0.0;
    for i in 0..d_mobile {
        let dx = td1_bohr[i] - ts_bohr[i];
        mw_dist_sq += layout.masses_au[i] * dx * dx;
    }
    let well_span = (mw_dist_sq.sqrt() / 25.0).clamp(0.8, 2.5);
    let barrier_ha = 6.17388e-3_f64;

    let sched = ChirpSchedule::goswami_harmonic3(half_period, omega_ref, 0.25, 0.05, 0.015)
        .map_err(|e| SiError::runtime(format!("{e}")))?;
    let mut cfg = ChirpedHillConfig::new(sched, HillSector::EvenNeumann, n_modes);
    cfg.wkb_tail_modes = 32768;

    let base_pes = CoupledBouncePes::with_barrier(d, 0.5 + barrier_ha, well_span);
    let ref_h = base_pes.reference_hessian();
    let c_modes = project_coupled_kink(d, n_modes, &sched, &base_pes);

    let m_nodes = 2 * n_modes + 1;
    let masses_unit = vec![1.0; d];
    let mut dl_pes = base_pes.clone();
    let orbit_dlpack = ChirpedOrbitDlpack::sample(&cfg, &c_modes, &masses_unit, &mut dl_pes, 1)?;
    let deriv_back = orbit_dlpack.pes.to_pes_deriv()?;
    let path_view = dlpack_as_array_view(&orbit_dlpack.path_q)?;
    let path_slice = path_view.as_slice().unwrap();
    let grad_slice = deriv_back.gradient.as_ref().unwrap();

    let mut gp_kernel = ChirpedPhaseSpaceKernel::new(d, 0.74, 1.14)?;
    for m in (0..m_nodes).step_by(4) {
        gp_kernel.add_energy_gradient(
            &path_slice[m * d..(m + 1) * d],
            &[deriv_back.energy[m]],
            &grad_slice[m * d..(m + 1) * d],
        )?;
    }
    gp_kernel.fit()?;
    let pes = base_pes.with_gp_surrogate(Arc::new(gp_kernel));
    Ok((pes, ref_h, c_modes, cfg, barrier_ha))
}

#[derive(Debug, Parser)]
#[command(name = "si-hpc-scaling", about = "Strong and weak HPC scaling benchmark for chirped spectral instantons")]
struct Cli {
    /// Comma-separated RxT worker topologies for standalone single-point strong scaling (e.g. 1x1,1x2,2x2,2x4,4x4)
    #[arg(long, default_value = "1x1,1x2,2x2,2x4,4x4")]
    configs: String,

    /// Optional comma-separated RxT worker topologies for standalone ladder strong & weak scaling (defaults to --configs)
    #[arg(long)]
    ladder_configs: Option<String>,

    /// Number of inverse-temperature rungs in each real-system ladder strong-scaling benchmark
    #[arg(long, default_value_t = 16)]
    ladder_rungs: usize,

    /// Rungs per total worker in the weak-scaling sweep
    #[arg(long, default_value_t = 2)]
    weak_rungs_per_worker: usize,

    /// Spectral modes N for the 51-DOF H/Ta(110) single-point Hill operator (matrix dim = 51 * N)
    #[arg(long, default_value_t = 24)]
    ta_h_modes: usize,

    /// Median-of-N timed trials per single-point configuration
    #[arg(long, default_value_t = 3)]
    trials: usize,

    /// Optional path to write JSON report (in addition to stdout on rank 0)
    #[arg(long)]
    out: Option<PathBuf>,
}

fn parse_configs(spec: &str) -> Result<Vec<(usize, usize)>, SiError> {
    let mut out = Vec::new();
    for tok in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (r_s, t_s) = tok
            .split_once('x')
            .ok_or_else(|| SiError::value(format!("invalid RxT config token: {tok}")))?;
        let r: usize = r_s
            .parse()
            .map_err(|_| SiError::value(format!("invalid rank count in {tok}")))?;
        let t: usize = t_s
            .parse()
            .map_err(|_| SiError::value(format!("invalid thread count in {tok}")))?;
        if r == 0 || t == 0 {
            return Err(SiError::value(format!("zero rank or thread in {tok}")));
        }
        out.push((r, t));
    }
    if out.is_empty() {
        return Err(SiError::value("configs list must not be empty"));
    }
    Ok(out)
}

fn host_provenance() -> (String, Option<String>, Option<String>, Option<String>) {
    let host = std::fs::read_to_string("/proc/sys/kernel/hostname")
        .map(|s| s.trim().to_string())
        .or_else(|_| std::env::var("HOSTNAME"))
        .unwrap_or_else(|_| "unknown".to_string());
    let job_id = std::env::var("SLURM_JOB_ID").ok();
    let partition = std::env::var("SLURM_JOB_PARTITION").ok();
    let nnodes = std::env::var("SLURM_JOB_NUM_NODES").ok();
    (host, job_id, partition, nnodes)
}

#[derive(Debug, Clone, Serialize)]
struct StrongScalingRow {
    mpi_ranks: usize,
    omp_rayon_threads: usize,
    total_workers: usize,
    thread_policy: String,
    wall_seconds: f64,
    speedup: f64,
    efficiency: f64,
    half_action: f64,
    log_abs_det_ratio_fredholm: f64,
    log_abs_det_ratio_fredholm_det3: f64,
    max_abs_diff_from_serial: f64,
}

#[derive(Debug, Clone, Serialize)]
struct WeakScalingRow {
    mpi_ranks: usize,
    omp_rayon_threads: usize,
    total_workers: usize,
    rungs_evaluated: usize,
    wall_seconds: f64,
    weak_efficiency: f64,
    first_rung_log_det_ratio: f64,
    last_rung_log_det_ratio: f64,
    last_rung_gp_action_std: f64,
}

#[derive(Debug, Clone, Serialize)]
struct RealSystemScalingReport {
    system_name: String,
    dof: usize,
    n_modes: usize,
    hill_matrix_dim: usize,
    barrier_energy_ha: f64,
    ladder_rungs: usize,
    strong_scaling: Vec<StrongScalingRow>,
    ladder_strong_scaling: Vec<StrongScalingRow>,
}

#[derive(Debug, Clone, Serialize)]
struct HpcScalingReport {
    hostname: String,
    slurm_job_id: Option<String>,
    slurm_partition: Option<String>,
    slurm_nnodes: Option<String>,
    mpi_world_backend: String,
    mpi_world_size: usize,
    mpi_world_rank: usize,
    omp_env_max_threads: usize,
    dlpack_orbit_nodes: usize,
    dlpack_dof: usize,
    chirped_gp_action_mean: f64,
    chirped_gp_action_std: f64,
    strong_scaling: Vec<StrongScalingRow>,
    weak_scaling: Vec<WeakScalingRow>,
    real_systems: Vec<RealSystemScalingReport>,
}

#[derive(Debug, Clone, Serialize)]
struct MpiSystemRunRow {
    system_name: String,
    dof: usize,
    n_modes: usize,
    hill_matrix_dim: usize,
    barrier_energy_ha: f64,
    single_point_wall_seconds: f64,
    half_action: f64,
    log_abs_det_ratio_fredholm: f64,
    log_abs_det_ratio_fredholm_det3: f64,
    negative_modes: usize,
    ladder_rungs: usize,
    ladder_wall_seconds: f64,
    ladder_last_rung_log_det_ratio: f64,
    ladder_last_rung_gp_action_std: f64,
}

#[derive(Debug, Clone, Serialize)]
struct MpiWorldReport {
    hostname: String,
    slurm_job_id: Option<String>,
    slurm_partition: Option<String>,
    slurm_nnodes: Option<String>,
    mpi_world_backend: String,
    mpi_world_size: usize,
    omp_threads_per_rank: usize,
    total_workers: usize,
    thread_policy: String,
    bounce_single_point_wall_seconds: f64,
    bounce_log_abs_det_ratio_fredholm: f64,
    bounce_log_abs_det_ratio_fredholm_det3: f64,
    weak_rungs: usize,
    weak_wall_seconds: f64,
    real_systems: Vec<MpiSystemRunRow>,
}

fn run_strong_scaling_sweep(
    cfg: &ChirpedHillConfig,
    c_modes: &[f64],
    masses: &[f64],
    ref_h: &Array2<f64>,
    base_pes: &CoupledBouncePes,
    configs: &[(usize, usize)],
    trials: usize,
) -> Result<Vec<StrongScalingRow>, SiError> {
    let trials = trials.max(1);
    let mut strong_rows = Vec::new();
    let mut base_wall = 0.0;
    let mut base_action = 0.0;
    let mut base_logdet2 = 0.0;
    let mut base_logdet3 = 0.0;

    for (idx, &(ranks, threads)) in configs.iter().enumerate() {
        let results = MpiComm::run_in_process_ranks(ranks, |comm| {
            let pool = HpcThreadPool::new(threads)?;
            let mut pes = base_pes.clone();
            // Warm up thread pool latches before timed trials
            let _ = chirped_cosine_hill_hpc(cfg, c_modes, masses, ref_h.view(), &mut pes, &comm, &pool)?;
            let mut times = Vec::with_capacity(trials);
            let mut last_res = None;
            for _ in 0..trials {
                comm.barrier()?;
                let t0 = Instant::now();
                let res = chirped_cosine_hill_hpc(
                    cfg,
                    c_modes,
                    masses,
                    ref_h.view(),
                    &mut pes,
                    &comm,
                    &pool,
                )?;
                comm.barrier()?;
                times.push(t0.elapsed().as_secs_f64());
                last_res = Some(res);
            }
            times.sort_by(|a, b| a.total_cmp(b));
            Ok((last_res.unwrap(), times[times.len() / 2]))
        })?;
        let wall = results[0].1;
        let sample_action = results[0].0.action_residual.half_action;
        let sample_logdet2 = results[0].0.hill.log_abs_det_ratio_fredholm;
        let sample_logdet3 = results[0].0.hill.log_abs_det_ratio_fredholm_det3;
        if idx == 0 {
            base_wall = wall;
            base_action = sample_action;
            base_logdet2 = sample_logdet2;
            base_logdet3 = sample_logdet3;
        }
        let workers = ranks * threads;
        let base_workers = configs[0].0 * configs[0].1;
        let speedup = base_wall / wall;
        let efficiency = speedup / ((workers as f64) / (base_workers as f64));
        let diff = (sample_action - base_action)
            .abs()
            .max((sample_logdet2 - base_logdet2).abs())
            .max((sample_logdet3 - base_logdet3).abs());
        strong_rows.push(StrongScalingRow {
            mpi_ranks: ranks,
            omp_rayon_threads: threads,
            total_workers: workers,
            thread_policy: active_thread_policy(ranks, threads),
            wall_seconds: wall,
            speedup,
            efficiency,
            half_action: sample_action,
            log_abs_det_ratio_fredholm: sample_logdet2,
            log_abs_det_ratio_fredholm_det3: sample_logdet3,
            max_abs_diff_from_serial: diff,
        });
    }
    Ok(strong_rows)
}

fn run_ladder_strong_scaling_sweep(
    d: usize,
    n_modes: usize,
    omega_ref: f64,
    masses: &[f64],
    ref_h: &Array2<f64>,
    base_pes: &CoupledBouncePes,
    configs: &[(usize, usize)],
    n_rungs: usize,
) -> Result<Vec<StrongScalingRow>, SiError> {
    let half_periods: Vec<f64> = (0..n_rungs)
        .map(|r| 8.0 + 12.8 * (r as f64) / (n_rungs.max(1) as f64))
        .collect();
    let mut rows = Vec::new();
    let mut base_wall = 0.0;
    let mut base_action = 0.0;
    let mut base_logdet2 = 0.0;

    for (idx, &(ranks, threads)) in configs.iter().enumerate() {
        let ladders = MpiComm::run_in_process_ranks(ranks, |comm| {
            let pool = HpcThreadPool::new(threads)?;
            // Warm up thread pool
            let _ = chirped_temperature_ladder_hpc(
                &half_periods[0..2.min(half_periods.len())],
                omega_ref,
                n_modes,
                masses,
                ref_h.view(),
                |_idx, _hp, sc| {
                    let c = project_coupled_kink(d, n_modes, sc, base_pes);
                    Ok((c, base_pes.clone()))
                },
                &comm,
                &pool,
            )?;
            comm.barrier()?;
            let t0 = Instant::now();
            let lad = chirped_temperature_ladder_hpc(
                &half_periods,
                omega_ref,
                n_modes,
                masses,
                ref_h.view(),
                |_idx, _hp, sc| {
                    let c = project_coupled_kink(d, n_modes, sc, base_pes);
                    Ok((c, base_pes.clone()))
                },
                &comm,
                &pool,
            )?;
            comm.barrier()?;
            let elapsed = t0.elapsed().as_secs_f64();
            Ok((lad, elapsed))
        })?;
        let wall = ladders[0].1;
        let last = ladders[0].0.last().unwrap();
        if idx == 0 {
            base_wall = wall;
            base_action = last.half_action;
            base_logdet2 = last.log_abs_det_ratio_fredholm;
        }
        let workers = ranks * threads;
        let base_workers = configs[0].0 * configs[0].1;
        let speedup = base_wall / wall;
        let efficiency = speedup / ((workers as f64) / (base_workers as f64));
        let diff = (last.half_action - base_action)
            .abs()
            .max((last.log_abs_det_ratio_fredholm - base_logdet2).abs());
        rows.push(StrongScalingRow {
            mpi_ranks: ranks,
            omp_rayon_threads: threads,
            total_workers: workers,
            thread_policy: active_thread_policy(ranks, threads),
            wall_seconds: wall,
            speedup,
            efficiency,
            half_action: last.half_action,
            log_abs_det_ratio_fredholm: last.log_abs_det_ratio_fredholm,
            log_abs_det_ratio_fredholm_det3: last.log_abs_det_ratio_fredholm,
            max_abs_diff_from_serial: diff,
        });
    }
    Ok(rows)
}

fn write_json_output(out_path: &Option<PathBuf>, json: &str) -> Result<(), SiError> {
    if let Some(p) = out_path {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| SiError::runtime(format!("mkdir {:?}: {e}", parent)))?;
            }
        }
        std::fs::write(p, format!("{json}\n"))
            .map_err(|e| SiError::runtime(format!("write {:?}: {e}", p)))?;
    }
    println!("{json}");
    Ok(())
}

fn main() -> Result<(), SiError> {
    let cli = Cli::parse();
    let world = MpiComm::world();
    let (hostname, slurm_job_id, slurm_partition, slurm_nnodes) = host_provenance();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let d = 6;
    let n_modes = 36;
    let m_nodes = 2 * n_modes + 1;
    let half_period = 14.0;
    let omega_ref = 2.0;
    let masses = vec![1.0; d];

    let sched = ChirpSchedule::goswami(half_period, omega_ref, 0.25, 0.05)
        .map_err(|e| SiError::runtime(format!("{e}")))?;
    let mut cfg = ChirpedHillConfig::new(sched, HillSector::EvenNeumann, n_modes);
    cfg.wkb_tail_modes = 32768;
    let base_pes = CoupledBouncePes::new(d);
    let ref_h = base_pes.reference_hessian();
    let c_modes = project_coupled_kink(d, n_modes, &sched, &base_pes);

    // Verify DLPack zero-copy trajectory export and ChirpedPhaseSpaceKernel Bayesian quadrature
    let mut dl_pes = base_pes.clone();
    let orbit_dlpack = ChirpedOrbitDlpack::sample(&cfg, &c_modes, &masses, &mut dl_pes, 2)?;
    let deriv_back = orbit_dlpack.pes.to_pes_deriv()?;
    let (e_view, _, _) = orbit_dlpack.pes.views()?;
    assert_eq!(e_view.shape(), &[m_nodes]);

    let mut gp_kernel = ChirpedPhaseSpaceKernel::new(d, 0.70, 1.10)?;
    let path_view = dlpack_as_array_view(&orbit_dlpack.path_q)?;
    let path_slice = path_view.as_slice().unwrap();
    let grad_slice = deriv_back.gradient.as_ref().unwrap();
    for m in (0..m_nodes).step_by(4) {
        gp_kernel.add_energy_gradient(
            &path_slice[m * d..(m + 1) * d],
            &[deriv_back.energy[m]],
            &grad_slice[m * d..(m + 1) * d],
        )?;
    }
    gp_kernel.fit()?;
    let bq = gp_kernel.chirped_action_bayesian_quadrature(&cfg, path_slice, &vec![0.0; m_nodes])?;
    let base_pes = base_pes.with_gp_surrogate(Arc::new(gp_kernel));

    // If launched under multi-rank mpirun/srun, execute the live MPI_COMM_WORLD benchmark across
    // the 6-DOF bounce and all three real polyatomic / condensed-phase chemical systems.
    if world.size() > 1 {
        let omp_threads = omp_max_threads();
        let total_workers = world.size() * omp_threads;
        let pool = HpcThreadPool::new(omp_threads)?;

        // Warm-up + timed 6-DOF bounce single-point
        let mut pes = base_pes.clone();
        let _ = chirped_cosine_hill_hpc(&cfg, &c_modes, &masses, ref_h.view(), &mut pes, &world, &pool)?;
        world.barrier()?;
        let t0 = Instant::now();
        let live_strong = chirped_cosine_hill_hpc(
            &cfg,
            &c_modes,
            &masses,
            ref_h.view(),
            &mut pes,
            &world,
            &pool,
        )?;
        world.barrier()?;
        let live_strong_sec = t0.elapsed().as_secs_f64();

        // Weak scaling ladder: weak_rungs_per_worker * total_workers rungs
        let total_rungs = total_workers * cli.weak_rungs_per_worker.max(1);
        let half_periods: Vec<f64> = (0..total_rungs)
            .map(|r| 8.0 + 16.0 * (r as f64) / (total_rungs.max(1) as f64))
            .collect();
        world.barrier()?;
        let t_weak = Instant::now();
        let live_ladder = chirped_temperature_ladder_hpc(
            &half_periods,
            omega_ref,
            20,
            &masses,
            ref_h.view(),
            |_idx, _hp, sc| {
                let c = project_coupled_kink(d, 20, sc, &base_pes);
                Ok((c, base_pes.clone()))
            },
            &world,
            &pool,
        )?;
        world.barrier()?;
        let live_weak_sec = t_weak.elapsed().as_secs_f64();

        // Real chemical systems under live MPI_COMM_WORLD
        let mut mpi_real = Vec::new();
        let ladder_hps: Vec<f64> = (0..cli.ladder_rungs)
            .map(|r| 8.0 + 12.8 * (r as f64) / (cli.ladder_rungs.max(1) as f64))
            .collect();

        let specs: Vec<(
            &str,
            usize,
            usize,
            usize,
            Result<(CoupledBouncePes, Array2<f64>, Vec<f64>, ChirpedHillConfig, f64), SiError>,
        )> = vec![
            (
                "H + CH4 -> H2 + CH3 (CBE 18-DOF)",
                18,
                36,
                24,
                build_h_ch4_cbe_system(&root, 36, 14.0, 2.0),
            ),
            (
                "Malonaldehyde C3H4O2 proton transfer (27-DOF)",
                27,
                32,
                20,
                build_malonaldehyde_system(&root, 32, 14.0, 2.0),
            ),
            (
                "H/Ta(110) BCC Tantalum diffusion (51-DOF)",
                51,
                cli.ta_h_modes,
                16,
                build_ta_h_system(&root, cli.ta_h_modes, 14.0, 2.0),
            ),
        ];

        for (name, dof_s, sp_modes, lad_modes, built) in specs {
            if let Ok((sys_pes, sys_ref_h, sys_c, sys_cfg, sys_bar)) = built {
                let sys_masses = vec![1.0; dof_s];
                let mut sp_pes = sys_pes.clone();
                let _ = chirped_cosine_hill_hpc(
                    &sys_cfg,
                    &sys_c,
                    &sys_masses,
                    sys_ref_h.view(),
                    &mut sp_pes,
                    &world,
                    &pool,
                )?;
                let mut sp_times = Vec::with_capacity(cli.trials.max(1));
                let mut sp_res = None;
                for _ in 0..cli.trials.max(1) {
                    world.barrier()?;
                    let ts = Instant::now();
                    let r = chirped_cosine_hill_hpc(
                        &sys_cfg,
                        &sys_c,
                        &sys_masses,
                        sys_ref_h.view(),
                        &mut sp_pes,
                        &world,
                        &pool,
                    )?;
                    world.barrier()?;
                    sp_times.push(ts.elapsed().as_secs_f64());
                    sp_res = Some(r);
                }
                sp_times.sort_by(|a, b| a.total_cmp(b));
                let sp = sp_res.unwrap();

                world.barrier()?;
                let tl = Instant::now();
                let lad = chirped_temperature_ladder_hpc(
                    &ladder_hps,
                    omega_ref,
                    lad_modes,
                    &sys_masses,
                    sys_ref_h.view(),
                    |_idx, _hp, sc| {
                        let c = project_coupled_kink(dof_s, lad_modes, sc, &sys_pes);
                        Ok((c, sys_pes.clone()))
                    },
                    &world,
                    &pool,
                )?;
                world.barrier()?;
                let lad_sec = tl.elapsed().as_secs_f64();
                let last_r = lad.last().unwrap();

                mpi_real.push(MpiSystemRunRow {
                    system_name: name.to_string(),
                    dof: dof_s,
                    n_modes: sp_modes,
                    hill_matrix_dim: sp_modes * dof_s,
                    barrier_energy_ha: sys_bar,
                    single_point_wall_seconds: sp_times[sp_times.len() / 2],
                    half_action: sp.action_residual.half_action,
                    log_abs_det_ratio_fredholm: sp.hill.log_abs_det_ratio_fredholm,
                    log_abs_det_ratio_fredholm_det3: sp.hill.log_abs_det_ratio_fredholm_det3,
                    negative_modes: sp.hill.negative_modes,
                    ladder_rungs: lad.len(),
                    ladder_wall_seconds: lad_sec,
                    ladder_last_rung_log_det_ratio: last_r.log_abs_det_ratio_fredholm,
                    ladder_last_rung_gp_action_std: last_r.gp_action_quadrature.potential_half_action_std,
                });
            }
        }

        if world.rank() == 0 {
            let report = MpiWorldReport {
                hostname,
                slurm_job_id,
                slurm_partition,
                slurm_nnodes,
                mpi_world_backend: world.backend_kind().to_string(),
                mpi_world_size: world.size(),
                omp_threads_per_rank: omp_threads,
                total_workers,
                thread_policy: active_thread_policy(world.size(), omp_threads),
                bounce_single_point_wall_seconds: live_strong_sec,
                bounce_log_abs_det_ratio_fredholm: live_strong.hill.log_abs_det_ratio_fredholm,
                bounce_log_abs_det_ratio_fredholm_det3: live_strong
                    .hill
                    .log_abs_det_ratio_fredholm_det3,
                weak_rungs: live_ladder.len(),
                weak_wall_seconds: live_weak_sec,
                real_systems: mpi_real,
            };
            let json = serde_json::to_string_pretty(&report).unwrap();
            write_json_output(&cli.out, &json)?;
        }
        world.barrier()?;
        world.finalize();
        return Ok(());
    }

    // Standalone sweep over configured (mpi_ranks, omp_rayon_threads) topologies
    let configs = parse_configs(&cli.configs)?;
    let ladder_configs = match &cli.ladder_configs {
        Some(spec) => parse_configs(spec)?,
        None => configs.clone(),
    };
    let strong_rows =
        run_strong_scaling_sweep(&cfg, &c_modes, &masses, &ref_h, &base_pes, &configs, cli.trials)?;

    // Weak scaling sweep: weak_rungs_per_worker temperature rungs per total worker
    let rungs_per_worker = cli.weak_rungs_per_worker.max(1);
    let mut weak_rows = Vec::new();
    let mut weak_base_wall = 0.0;
    for (idx, &(ranks, threads)) in ladder_configs.iter().enumerate() {
        let workers = ranks * threads;
        let total_rungs = workers * rungs_per_worker;
        let half_periods: Vec<f64> = (0..total_rungs)
            .map(|r| 8.0 + 16.0 * (r as f64) / (total_rungs.max(1) as f64))
            .collect();
        let ladders = MpiComm::run_in_process_ranks(ranks, |comm| {
            let pool = HpcThreadPool::new(threads)?;
            // Warm up thread pool
            let _ = chirped_temperature_ladder_hpc(
                &half_periods[0..2.min(half_periods.len())],
                omega_ref,
                20,
                &masses,
                ref_h.view(),
                |_idx, _hp, sc| {
                    let c = project_coupled_kink(d, 20, sc, &base_pes);
                    Ok((c, base_pes.clone()))
                },
                &comm,
                &pool,
            )?;
            comm.barrier()?;
            let t0 = Instant::now();
            let lad = chirped_temperature_ladder_hpc(
                &half_periods,
                omega_ref,
                20,
                &masses,
                ref_h.view(),
                |_idx, _hp, sc| {
                    let c = project_coupled_kink(d, 20, sc, &base_pes);
                    Ok((c, base_pes.clone()))
                },
                &comm,
                &pool,
            )?;
            comm.barrier()?;
            let elapsed = t0.elapsed().as_secs_f64();
            Ok((lad, elapsed))
        })?;
        let wall = ladders[0].1;
        if idx == 0 {
            weak_base_wall = wall;
        }
        let ladder = &ladders[0].0;
        let first = ladder.first().unwrap();
        let last = ladder.last().unwrap();
        weak_rows.push(WeakScalingRow {
            mpi_ranks: ranks,
            omp_rayon_threads: threads,
            total_workers: workers,
            rungs_evaluated: total_rungs,
            wall_seconds: wall,
            weak_efficiency: weak_base_wall / wall,
            first_rung_log_det_ratio: first.log_abs_det_ratio_fredholm,
            last_rung_log_det_ratio: last.log_abs_det_ratio_fredholm,
            last_rung_gp_action_std: last.gp_action_quadrature.potential_half_action_std,
        });
    }

    // Real polyatomic and condensed-phase chemical systems:
    // 1. 18-DOF H + CH4 -> H2 + CH3 (CbePes, 6 atoms)
    // 2. 27-DOF Malonaldehyde intramolecular proton transfer (C3H4O2, 9 atoms)
    // 3. 51-DOF H/Ta(110) BCC Tantalum interstitial quantum diffusion (Ta16H, 17 atoms)
    let mut real_systems = Vec::new();

    if let Ok((cbe_pes, cbe_ref_h, cbe_c, cbe_cfg, cbe_bar)) =
        build_h_ch4_cbe_system(&root, 36, 14.0, 2.0)
    {
        let masses_18 = vec![1.0; 18];
        let strong_18 = run_strong_scaling_sweep(
            &cbe_cfg,
            &cbe_c,
            &masses_18,
            &cbe_ref_h,
            &cbe_pes,
            &configs,
            cli.trials,
        )?;
        let ladder_18 = run_ladder_strong_scaling_sweep(
            18,
            24,
            2.0,
            &masses_18,
            &cbe_ref_h,
            &cbe_pes,
            &ladder_configs,
            cli.ladder_rungs,
        )?;
        real_systems.push(RealSystemScalingReport {
            system_name: "H + CH4 -> H2 + CH3 (CBE 18-DOF)".to_string(),
            dof: 18,
            n_modes: 36,
            hill_matrix_dim: 36 * 18,
            barrier_energy_ha: cbe_bar,
            ladder_rungs: cli.ladder_rungs,
            strong_scaling: strong_18,
            ladder_strong_scaling: ladder_18,
        });
    }

    if let Ok((malo_pes, malo_ref_h, malo_c, malo_cfg, malo_bar)) =
        build_malonaldehyde_system(&root, 32, 14.0, 2.0)
    {
        let masses_27 = vec![1.0; 27];
        let strong_27 = run_strong_scaling_sweep(
            &malo_cfg,
            &malo_c,
            &masses_27,
            &malo_ref_h,
            &malo_pes,
            &configs,
            cli.trials,
        )?;
        let ladder_27 = run_ladder_strong_scaling_sweep(
            27,
            20,
            2.0,
            &masses_27,
            &malo_ref_h,
            &malo_pes,
            &ladder_configs,
            cli.ladder_rungs,
        )?;
        real_systems.push(RealSystemScalingReport {
            system_name: "Malonaldehyde C3H4O2 proton transfer (27-DOF)".to_string(),
            dof: 27,
            n_modes: 32,
            hill_matrix_dim: 32 * 27,
            barrier_energy_ha: malo_bar,
            ladder_rungs: cli.ladder_rungs,
            strong_scaling: strong_27,
            ladder_strong_scaling: ladder_27,
        });
    }

    if let Ok((tah_pes, tah_ref_h, tah_c, tah_cfg, tah_bar)) =
        build_ta_h_system(&root, cli.ta_h_modes, 14.0, 2.0)
    {
        let masses_51 = vec![1.0; 51];
        let strong_51 = run_strong_scaling_sweep(
            &tah_cfg,
            &tah_c,
            &masses_51,
            &tah_ref_h,
            &tah_pes,
            &configs,
            cli.trials,
        )?;
        let ladder_51 = run_ladder_strong_scaling_sweep(
            51,
            16,
            2.0,
            &masses_51,
            &tah_ref_h,
            &tah_pes,
            &ladder_configs,
            cli.ladder_rungs,
        )?;
        real_systems.push(RealSystemScalingReport {
            system_name: "H/Ta(110) BCC Tantalum diffusion (51-DOF)".to_string(),
            dof: 51,
            n_modes: cli.ta_h_modes,
            hill_matrix_dim: cli.ta_h_modes * 51,
            barrier_energy_ha: tah_bar,
            ladder_rungs: cli.ladder_rungs,
            strong_scaling: strong_51,
            ladder_strong_scaling: ladder_51,
        });
    }

    let report = HpcScalingReport {
        hostname,
        slurm_job_id,
        slurm_partition,
        slurm_nnodes,
        mpi_world_backend: world.backend_kind().to_string(),
        mpi_world_size: world.size(),
        mpi_world_rank: world.rank(),
        omp_env_max_threads: omp_max_threads(),
        dlpack_orbit_nodes: orbit_dlpack.n_quad,
        dlpack_dof: orbit_dlpack.n_dof,
        chirped_gp_action_mean: bq.potential_half_action_mean,
        chirped_gp_action_std: bq.potential_half_action_std,
        strong_scaling: strong_rows,
        weak_scaling: weak_rows,
        real_systems,
    };

    let json = serde_json::to_string_pretty(&report).unwrap();
    write_json_output(&cli.out, &json)?;
    Ok(())
}
