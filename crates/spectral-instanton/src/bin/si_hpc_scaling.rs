//! Strong and weak scaling benchmark and verification CLI for HPC chirped
//! spectral instantons (`MPI` + `OpenMP` + `Rayon` + `dlpk` + `ChirpedPhaseSpaceKernel`).

use std::sync::Arc;
use std::time::Instant;

use ndarray::Array2;
use serde::Serialize;
use spectral_instanton::chirped_hill::{ChirpSchedule, ChirpedHillConfig, HillSector};
use spectral_instanton::chirped_kernel::ChirpedPhaseSpaceKernel;
use spectral_instanton::dlpack::{dlpack_as_array_view, ChirpedOrbitDlpack};
use spectral_instanton::hpc::{
    active_thread_policy, chirped_cosine_hill_hpc, chirped_temperature_ladder_hpc, omp_max_threads,
    HpcThreadPool, MpiComm,
};
use spectral_instanton::{Pes, PesDeriv, SiError};

/// Multidimensional coupled quartic double-well + transverse bath potential
/// paired with an active `ChirpedPhaseSpaceKernel` GP cokriging surrogate:
/// $$
/// V(q) = \frac{1}{2}(q_0^2 - 1)^2 + \frac{1}{2} \sum_{\alpha=1}^{d-1} \omega_\alpha^2
///        \left(q_\alpha - \frac{c_\alpha}{\omega_\alpha^2} q_0\right)^2
/// $$
#[derive(Clone)]
struct CoupledBouncePes {
    d: usize,
    omegas: Vec<f64>,
    couplings: Vec<f64>,
    gp_surrogate: Option<Arc<ChirpedPhaseSpaceKernel>>,
}

impl CoupledBouncePes {
    fn new(d: usize) -> Self {
        let mut omegas = vec![2.0; d];
        let mut couplings = vec![0.0; d];
        for a in 1..d {
            omegas[a] = 1.5 + 0.35 * (a as f64);
            couplings[a] = 0.08 * ((-1.0_f64).powi(a as i32));
        }
        Self {
            d,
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
        let mut h00 = 4.0;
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

        for m in 0..n_geom {
            let q = &xs[m * d..(m + 1) * d];
            let q0 = q[0];
            let mut e = 0.5 * (q0 * q0 - 1.0).powi(2);
            let mut g0 = 2.0 * q0 * (q0 * q0 - 1.0);
            let mut h00 = 6.0 * q0 * q0 - 2.0;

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
                // Evaluate joint GP cokriging posterior + 4th-order curvature variance at node
                let mut eye_flat = vec![0.0; d * d];
                for i in 0..d {
                    eye_flat[i * d + i] = 1.0;
                }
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
    for n in 0..n_modes {
        for m in 0..m_nodes {
            let u = m as f64 * h;
            let wu = if m == 0 || m + 1 == m_nodes { 0.5 * h } else { h };
            let tau = sched.tau(u);
            let q0 = -tau.tanh();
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
struct HpcScalingReport {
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
}

fn main() -> Result<(), SiError> {
    let world = MpiComm::world();
    let d = 6;
    let n_modes = 36;
    let m_nodes = 2 * n_modes + 1;
    let half_period = 14.0;
    let omega_ref = 2.0;
    let masses = vec![1.0; d];

    let sched = ChirpSchedule::goswami_warren(half_period, omega_ref, 0.25, 0.05)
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

    // If launched under multi-rank mpirun/srun, execute the live MPI_COMM_WORLD benchmark first
    if world.size() > 1 {
        let omp_threads = omp_max_threads();
        let pool = HpcThreadPool::new(omp_threads)?;
        world.barrier()?;
        let t0 = Instant::now();
        let mut pes = base_pes.clone();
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

        let rungs_per_rank = 4;
        let total_rungs = world.size() * rungs_per_rank;
        let half_periods: Vec<f64> = (0..total_rungs)
            .map(|r| 8.0 + 1.5 * (r as f64))
            .collect();
        world.barrier()?;
        let t_weak = Instant::now();
        let live_ladder = chirped_temperature_ladder_hpc(
            &half_periods,
            omega_ref,
            24,
            &masses,
            ref_h.view(),
            |_idx, _hp, sc| {
                let c = project_coupled_kink(d, 24, sc, &base_pes);
                Ok((c, base_pes.clone()))
            },
            &world,
            &pool,
        )?;
        world.barrier()?;
        let live_weak_sec = t_weak.elapsed().as_secs_f64();

        if world.rank() == 0 {
            println!(
                "MPI_COMM_WORLD ({}) size={} threads/rank={} policy={}: strong_sec={:.6} log_det_ratio={:.12} weak_rungs={} weak_sec={:.6}",
                world.backend_kind(),
                world.size(),
                omp_threads,
                active_thread_policy(world.size(), omp_threads),
                live_strong_sec,
                live_strong.hill.log_abs_det_ratio_fredholm,
                live_ladder.len(),
                live_weak_sec
            );
        }
        world.barrier()?;
        world.finalize();
        return Ok(());
    }

    // Standalone sweep over (mpi_ranks, omp_rayon_threads) for 1, 2, 4, 8 workers
    let configs = [(1usize, 1usize), (1, 2), (2, 2), (2, 4), (4, 2)];
    let mut strong_rows = Vec::new();
    let mut base_wall = 0.0;
    let mut base_action = 0.0;
    let mut base_logdet = 0.0;

    for &(ranks, threads) in &configs {
        let mut times = Vec::with_capacity(3);
        let mut sample_action = 0.0;
        let mut sample_logdet = 0.0;
        for _ in 0..3 {
            let results = MpiComm::run_in_process_ranks(ranks, |comm| {
                let pool = HpcThreadPool::new(threads)?;
                let mut pes = base_pes.clone();
                comm.barrier()?;
                let t0 = Instant::now();
                let res = chirped_cosine_hill_hpc(
                    &cfg,
                    &c_modes,
                    &masses,
                    ref_h.view(),
                    &mut pes,
                    &comm,
                    &pool,
                )?;
                comm.barrier()?;
                let elapsed = t0.elapsed().as_secs_f64();
                Ok((res, elapsed))
            })?;
            times.push(results[0].1);
            sample_action = results[0].0.action_residual.half_action;
            sample_logdet = results[0].0.hill.log_abs_det_ratio_fredholm;
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let wall = times[1];
        if ranks == 1 && threads == 1 {
            base_wall = wall;
            base_action = sample_action;
            base_logdet = sample_logdet;
        }
        let workers = ranks * threads;
        let speedup = base_wall / wall;
        let efficiency = speedup / (workers as f64);
        let diff = (sample_action - base_action)
            .abs()
            .max((sample_logdet - base_logdet).abs());
        strong_rows.push(StrongScalingRow {
            mpi_ranks: ranks,
            omp_rayon_threads: threads,
            total_workers: workers,
            thread_policy: active_thread_policy(ranks, threads),
            wall_seconds: wall,
            speedup,
            efficiency,
            half_action: sample_action,
            log_abs_det_ratio_fredholm: sample_logdet,
            max_abs_diff_from_serial: diff,
        });
    }

    // Weak scaling sweep: 2 temperature rungs per total worker (so 2, 4, 8, 16 rungs)
    let rungs_per_worker = 2usize;
    let mut weak_rows = Vec::new();
    let mut weak_base_wall = 0.0;
    for &(ranks, threads) in &configs {
        let workers = ranks * threads;
        let total_rungs = workers * rungs_per_worker;
        let half_periods: Vec<f64> = (0..total_rungs)
            .map(|r| 8.0 + 1.0 * (r as f64))
            .collect();
        let ladders = MpiComm::run_in_process_ranks(ranks, |comm| {
            let pool = HpcThreadPool::new(threads)?;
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
        if workers == 1 {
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

    let report = HpcScalingReport {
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
    };

    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}
