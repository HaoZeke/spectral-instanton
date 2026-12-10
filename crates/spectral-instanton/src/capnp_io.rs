//! Packed Cap'n Proto wire I/O for `SpectralRate.capnp` and `SpectralBench.capnp`.
//!
//! Uses atomic `.part` -> rename packed writes matching `sige_repro/workflow/scripts/spectral_wire.py`,
//! so Rust binaries and Python (`pycapnp`) consumers interoperate byte-for-byte.

#![allow(dead_code)]

use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use capnp::message::{Builder, ReaderOptions};
use capnp::serialize_packed;

use crate::error::SiError;
use crate::gpu::GpuDeviceInfo;

pub use crate::SpectralBench_capnp as spectral_bench_capnp;
pub use crate::SpectralRate_capnp as spectral_rate_capnp;

/// Host, Slurm, MPI, and stackhands/EasyBuild provenance fields.
#[derive(Debug, Clone, Default)]
pub struct HostProvenanceData {
    pub hostname: String,
    pub git_sha: String,
    pub slurm_job_id: String,
    pub slurm_partition: String,
    pub slurm_nodelist: String,
    pub slurm_nodes: u32,
    pub slurm_ntasks: u32,
    pub slurm_cpus_per_task: u32,
    pub slurm_gpus_per_node: u32,
    pub mpi_backend: String,
    pub mpi_world_size: u32,
    pub omp_max_threads: u32,
    pub stackhands_modules: String,
    pub timestamp_utc: String,
}

/// Reference to a readcon CON v4 trajectory file or readcon-db corpus.
#[derive(Debug, Clone, Default)]
pub struct ConOrbitRefData {
    pub system: String,
    pub temperature_k: f64,
    pub n_frames: u32,
    pub n_atoms: u32,
    pub con_spec_version: u32,
    pub con_path: String,
    pub con_sha256: String,
    pub readcon_db_path: String,
}

/// Single scaling entry written into `HpcScalingReport`.
#[derive(Debug, Clone, Default)]
pub struct HpcScalingEntryData {
    pub system: String,
    pub dof: u32,
    pub n_modes: u32,
    pub matrix_dim: u32,
    pub mpi_ranks: u32,
    pub threads: u32,
    pub workers: u32,
    pub backend: String,
    pub thread_policy: String,
    pub trials: u32,
    pub single_orbit_seconds: f64,
    pub surface_eval_seconds: f64,
    pub gram_assembly_seconds: f64,
    pub eigensolve_and_tail_seconds: f64,
    pub single_orbit_speedup: f64,
    pub max_delta: f64,
    pub ladder_rungs: u32,
    pub ladder_seconds: f64,
    pub ladder_speedup: f64,
    pub weak_rungs: u32,
    pub weak_seconds: f64,
    pub weak_efficiency: f64,
    pub half_action: f64,
    pub log_det_fredholm: f64,
    pub log_det3: f64,
    pub gpu_peak_scratch_bytes: u64,
    pub gp_condition_seconds: f64,
}

/// Complete HPC CPU/GPU scaling report.
#[derive(Debug, Clone, Default)]
pub struct HpcScalingReportData {
    pub provenance: HostProvenanceData,
    pub gpu: GpuDeviceInfo,
    pub entries: Vec<HpcScalingEntryData>,
    pub orbits: Vec<ConOrbitRefData>,
}

/// Single row of the Goswami-factor verification table.
#[derive(Debug, Clone, Default)]
pub struct GoswamiFactorRowData {
    pub system: String,
    pub alpha: f64,
    pub rho: f64,
    pub temperature_k: f64,
    pub ln_kappa_exact: f64,
    pub instanton_rel_err: f64,
    pub instanton_refused: bool,
    pub kemble_rel_err: f64,
    pub goswami_rel_err: f64,
    pub goswami_lin_voros_rel_err: f64,
    pub bell_rel_err: f64,
    pub ln_g: f64,
    pub ln_g_lin_voros: f64,
    pub ln_kappa_base: f64,
    pub goswami_dynamic_rel_err: f64,
    pub ln_g_dynamic: f64,
    pub ln_z_laplace: f64,
    pub ln_c_dynamic: f64,
    pub ln_c_psis: f64,
    pub ln_c_bridge: f64,
    pub psis_k_hat: f64,
    pub psis_ess: f64,
    pub bridge_rrmse: f64,
    pub energy_map: f64,
    pub energy_skewness: f64,
    pub dynamic_tier: String,
}

fn fill_provenance(
    mut b: spectral_bench_capnp::host_provenance::Builder<'_>,
    p: &HostProvenanceData,
) {
    b.set_hostname(&p.hostname);
    b.set_git_sha(&p.git_sha);
    b.set_slurm_job_id(&p.slurm_job_id);
    b.set_slurm_partition(&p.slurm_partition);
    b.set_slurm_nodelist(&p.slurm_nodelist);
    b.set_slurm_nodes(p.slurm_nodes);
    b.set_slurm_ntasks(p.slurm_ntasks);
    b.set_slurm_cpus_per_task(p.slurm_cpus_per_task);
    b.set_slurm_gpus_per_node(p.slurm_gpus_per_node);
    b.set_mpi_backend(&p.mpi_backend);
    b.set_mpi_world_size(p.mpi_world_size);
    b.set_omp_max_threads(p.omp_max_threads);
    b.set_stackhands_modules(&p.stackhands_modules);
    b.set_timestamp_utc(&p.timestamp_utc);
}

fn read_provenance(
    r: spectral_bench_capnp::host_provenance::Reader<'_>,
) -> Result<HostProvenanceData, SiError> {
    let map_e = |e: capnp::Error| SiError::runtime(format!("capnp provenance: {e}"));
    Ok(HostProvenanceData {
        hostname: r
            .get_hostname()
            .map_err(map_e)?
            .to_string()
            .map_err(|e| SiError::runtime(format!("{e}")))?,
        git_sha: r
            .get_git_sha()
            .map_err(map_e)?
            .to_string()
            .map_err(|e| SiError::runtime(format!("{e}")))?,
        slurm_job_id: r
            .get_slurm_job_id()
            .map_err(map_e)?
            .to_string()
            .map_err(|e| SiError::runtime(format!("{e}")))?,
        slurm_partition: r
            .get_slurm_partition()
            .map_err(map_e)?
            .to_string()
            .map_err(|e| SiError::runtime(format!("{e}")))?,
        slurm_nodelist: r
            .get_slurm_nodelist()
            .map_err(map_e)?
            .to_string()
            .map_err(|e| SiError::runtime(format!("{e}")))?,
        slurm_nodes: r.get_slurm_nodes(),
        slurm_ntasks: r.get_slurm_ntasks(),
        slurm_cpus_per_task: r.get_slurm_cpus_per_task(),
        slurm_gpus_per_node: r.get_slurm_gpus_per_node(),
        mpi_backend: r
            .get_mpi_backend()
            .map_err(map_e)?
            .to_string()
            .map_err(|e| SiError::runtime(format!("{e}")))?,
        mpi_world_size: r.get_mpi_world_size(),
        omp_max_threads: r.get_omp_max_threads(),
        stackhands_modules: r
            .get_stackhands_modules()
            .map_err(map_e)?
            .to_string()
            .map_err(|e| SiError::runtime(format!("{e}")))?,
        timestamp_utc: r
            .get_timestamp_utc()
            .map_err(map_e)?
            .to_string()
            .map_err(|e| SiError::runtime(format!("{e}")))?,
    })
}

fn fill_gpu(mut b: spectral_bench_capnp::gpu_device_info::Builder<'_>, g: &GpuDeviceInfo) {
    b.set_available(g.available);
    b.set_device_id(g.device_id);
    b.set_device_name(&g.device_name);
    b.set_compute_cap_major(g.compute_cap_major);
    b.set_compute_cap_minor(g.compute_cap_minor);
    b.set_multiprocessor_count(g.multiprocessor_count);
    b.set_total_memory_bytes(g.total_memory_bytes);
    b.set_free_memory_bytes(g.free_memory_bytes);
    b.set_peak_scratch_bytes(g.peak_scratch_bytes);
    b.set_driver_version(g.driver_version);
    b.set_runtime_version(g.runtime_version);
    b.set_cuda_soname(&g.cuda_soname);
    b.set_cusolver_soname(&g.cusolver_soname);
    b.set_cublas_soname(&g.cublas_soname);
}

fn read_gpu(
    r: spectral_bench_capnp::gpu_device_info::Reader<'_>,
) -> Result<GpuDeviceInfo, SiError> {
    let map_e = |e: capnp::Error| SiError::runtime(format!("capnp gpu: {e}"));
    Ok(GpuDeviceInfo {
        available: r.get_available(),
        device_id: r.get_device_id(),
        device_name: r
            .get_device_name()
            .map_err(map_e)?
            .to_string()
            .map_err(|e| SiError::runtime(format!("{e}")))?,
        compute_cap_major: r.get_compute_cap_major(),
        compute_cap_minor: r.get_compute_cap_minor(),
        multiprocessor_count: r.get_multiprocessor_count(),
        total_memory_bytes: r.get_total_memory_bytes(),
        free_memory_bytes: r.get_free_memory_bytes(),
        peak_scratch_bytes: r.get_peak_scratch_bytes(),
        driver_version: r.get_driver_version(),
        runtime_version: r.get_runtime_version(),
        cuda_soname: r
            .get_cuda_soname()
            .map_err(map_e)?
            .to_string()
            .map_err(|e| SiError::runtime(format!("{e}")))?,
        cusolver_soname: r
            .get_cusolver_soname()
            .map_err(map_e)?
            .to_string()
            .map_err(|e| SiError::runtime(format!("{e}")))?,
        cublas_soname: r
            .get_cublas_soname()
            .map_err(map_e)?
            .to_string()
            .map_err(|e| SiError::runtime(format!("{e}")))?,
    })
}

fn write_packed_atomic<A: capnp::message::Allocator>(
    path: &Path,
    msg: &Builder<A>,
) -> Result<(), SiError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| SiError::runtime(format!("mkdir {}: {e}", parent.display())))?;
        }
    }
    let part = path.with_extension(format!(
        "{}.part",
        path.extension().and_then(|s| s.to_str()).unwrap_or("capnp")
    ));
    {
        let file = File::create(&part)
            .map_err(|e| SiError::runtime(format!("create {}: {e}", part.display())))?;
        let mut writer = BufWriter::new(file);
        serialize_packed::write_message(&mut writer, msg)
            .map_err(|e| SiError::runtime(format!("capnp write_packed {}: {e}", part.display())))?;
    }
    std::fs::rename(&part, path).map_err(|e| {
        SiError::runtime(format!(
            "rename {} -> {}: {e}",
            part.display(),
            path.display()
        ))
    })
}

/// Write a packed `SpectralBench.capnp::HpcScalingReport` atomically.
pub fn write_hpc_scaling_report(path: &Path, report: &HpcScalingReportData) -> Result<(), SiError> {
    let mut msg = Builder::new_default();
    {
        let mut root = msg.init_root::<spectral_bench_capnp::hpc_scaling_report::Builder<'_>>();
        root.set_schema_version(1);
        fill_provenance(root.reborrow().init_provenance(), &report.provenance);
        fill_gpu(root.reborrow().init_gpu(), &report.gpu);
        {
            let mut entries = root.reborrow().init_entries(report.entries.len() as u32);
            for (i, e) in report.entries.iter().enumerate() {
                let mut eb = entries.reborrow().get(i as u32);
                eb.set_system(&e.system);
                eb.set_dof(e.dof);
                eb.set_n_modes(e.n_modes);
                eb.set_matrix_dim(e.matrix_dim);
                eb.set_mpi_ranks(e.mpi_ranks);
                eb.set_threads(e.threads);
                eb.set_workers(e.workers);
                eb.set_backend(&e.backend);
                eb.set_thread_policy(&e.thread_policy);
                eb.set_trials(e.trials);
                eb.set_single_orbit_seconds(e.single_orbit_seconds);
                eb.set_surface_eval_seconds(e.surface_eval_seconds);
                eb.set_gram_assembly_seconds(e.gram_assembly_seconds);
                eb.set_eigensolve_and_tail_seconds(e.eigensolve_and_tail_seconds);
                eb.set_single_orbit_speedup(e.single_orbit_speedup);
                eb.set_max_delta(e.max_delta);
                eb.set_ladder_rungs(e.ladder_rungs);
                eb.set_ladder_seconds(e.ladder_seconds);
                eb.set_ladder_speedup(e.ladder_speedup);
                eb.set_weak_rungs(e.weak_rungs);
                eb.set_weak_seconds(e.weak_seconds);
                eb.set_weak_efficiency(e.weak_efficiency);
                eb.set_half_action(e.half_action);
                eb.set_log_det_fredholm(e.log_det_fredholm);
                eb.set_log_det3(e.log_det3);
                eb.set_gpu_peak_scratch_bytes(e.gpu_peak_scratch_bytes);
                eb.set_gp_condition_seconds(e.gp_condition_seconds);
            }
        }
        {
            let mut orbits = root.reborrow().init_orbits(report.orbits.len() as u32);
            for (i, o) in report.orbits.iter().enumerate() {
                let mut ob = orbits.reborrow().get(i as u32);
                ob.set_system(&o.system);
                ob.set_temperature_k(o.temperature_k);
                ob.set_n_frames(o.n_frames);
                ob.set_n_atoms(o.n_atoms);
                ob.set_con_spec_version(o.con_spec_version);
                ob.set_con_path(&o.con_path);
                ob.set_con_sha256(&o.con_sha256);
                ob.set_readcon_db_path(&o.readcon_db_path);
            }
        }
    }
    write_packed_atomic(path, &msg)
}

/// Read a packed `SpectralBench.capnp::HpcScalingReport`.
pub fn read_hpc_scaling_report(path: &Path) -> Result<HpcScalingReportData, SiError> {
    let file =
        File::open(path).map_err(|e| SiError::runtime(format!("open {}: {e}", path.display())))?;
    let mut reader = BufReader::new(file);
    let mut opts = ReaderOptions::new();
    opts.traversal_limit_in_words(Some(64 * 1024 * 1024));
    let message = serialize_packed::read_message(&mut reader, opts)
        .map_err(|e| SiError::runtime(format!("capnp read_packed {}: {e}", path.display())))?;
    let map_e = |e: capnp::Error| SiError::runtime(format!("capnp decode: {e}"));
    let root = message
        .get_root::<spectral_bench_capnp::hpc_scaling_report::Reader<'_>>()
        .map_err(map_e)?;
    let provenance = read_provenance(root.get_provenance().map_err(map_e)?)?;
    let gpu = read_gpu(root.get_gpu().map_err(map_e)?)?;
    let mut entries = Vec::new();
    for er in root.get_entries().map_err(map_e)?.iter() {
        entries.push(HpcScalingEntryData {
            system: er
                .get_system()
                .map_err(map_e)?
                .to_string()
                .map_err(|e| SiError::runtime(format!("{e}")))?,
            dof: er.get_dof(),
            n_modes: er.get_n_modes(),
            matrix_dim: er.get_matrix_dim(),
            mpi_ranks: er.get_mpi_ranks(),
            threads: er.get_threads(),
            workers: er.get_workers(),
            backend: er
                .get_backend()
                .map_err(map_e)?
                .to_string()
                .map_err(|e| SiError::runtime(format!("{e}")))?,
            thread_policy: er
                .get_thread_policy()
                .map_err(map_e)?
                .to_string()
                .map_err(|e| SiError::runtime(format!("{e}")))?,
            trials: er.get_trials(),
            single_orbit_seconds: er.get_single_orbit_seconds(),
            surface_eval_seconds: er.get_surface_eval_seconds(),
            gram_assembly_seconds: er.get_gram_assembly_seconds(),
            eigensolve_and_tail_seconds: er.get_eigensolve_and_tail_seconds(),
            single_orbit_speedup: er.get_single_orbit_speedup(),
            max_delta: er.get_max_delta(),
            ladder_rungs: er.get_ladder_rungs(),
            ladder_seconds: er.get_ladder_seconds(),
            ladder_speedup: er.get_ladder_speedup(),
            weak_rungs: er.get_weak_rungs(),
            weak_seconds: er.get_weak_seconds(),
            weak_efficiency: er.get_weak_efficiency(),
            half_action: er.get_half_action(),
            log_det_fredholm: er.get_log_det_fredholm(),
            log_det3: er.get_log_det3(),
            gpu_peak_scratch_bytes: er.get_gpu_peak_scratch_bytes(),
            gp_condition_seconds: er.get_gp_condition_seconds(),
        });
    }
    let mut orbits = Vec::new();
    for or in root.get_orbits().map_err(map_e)?.iter() {
        orbits.push(ConOrbitRefData {
            system: or
                .get_system()
                .map_err(map_e)?
                .to_string()
                .map_err(|e| SiError::runtime(format!("{e}")))?,
            temperature_k: or.get_temperature_k(),
            n_frames: or.get_n_frames(),
            n_atoms: or.get_n_atoms(),
            con_spec_version: or.get_con_spec_version(),
            con_path: or
                .get_con_path()
                .map_err(map_e)?
                .to_string()
                .map_err(|e| SiError::runtime(format!("{e}")))?,
            con_sha256: or
                .get_con_sha256()
                .map_err(map_e)?
                .to_string()
                .map_err(|e| SiError::runtime(format!("{e}")))?,
            readcon_db_path: or
                .get_readcon_db_path()
                .map_err(map_e)?
                .to_string()
                .map_err(|e| SiError::runtime(format!("{e}")))?,
        });
    }
    Ok(HpcScalingReportData {
        provenance,
        gpu,
        entries,
        orbits,
    })
}

/// Write a packed `SpectralBench.capnp::GoswamiFactorReport` atomically.
pub fn write_goswami_factor_report(
    path: &Path,
    provenance: &HostProvenanceData,
    rows: &[GoswamiFactorRowData],
) -> Result<(), SiError> {
    let mut msg = Builder::new_default();
    {
        let mut root = msg.init_root::<spectral_bench_capnp::goswami_factor_report::Builder<'_>>();
        root.set_schema_version(1);
        fill_provenance(root.reborrow().init_provenance(), provenance);
        let mut rb = root.reborrow().init_rows(rows.len() as u32);
        for (i, row) in rows.iter().enumerate() {
            let mut item = rb.reborrow().get(i as u32);
            item.set_system(&row.system);
            item.set_alpha(row.alpha);
            item.set_rho(row.rho);
            item.set_temperature_k(row.temperature_k);
            item.set_ln_kappa_exact(row.ln_kappa_exact);
            item.set_instanton_rel_err(row.instanton_rel_err);
            item.set_instanton_refused(row.instanton_refused);
            item.set_kemble_rel_err(row.kemble_rel_err);
            item.set_goswami_rel_err(row.goswami_rel_err);
            item.set_goswami_lin_voros_rel_err(row.goswami_lin_voros_rel_err);
            item.set_bell_rel_err(row.bell_rel_err);
            item.set_ln_g(row.ln_g);
            item.set_ln_g_lin_voros(row.ln_g_lin_voros);
            item.set_ln_kappa_base(row.ln_kappa_base);
            item.set_goswami_dynamic_rel_err(row.goswami_dynamic_rel_err);
            item.set_ln_g_dynamic(row.ln_g_dynamic);
            item.set_ln_z_laplace(row.ln_z_laplace);
            item.set_ln_c_dynamic(row.ln_c_dynamic);
            item.set_ln_c_psis(row.ln_c_psis);
            item.set_ln_c_bridge(row.ln_c_bridge);
            item.set_psis_k_hat(row.psis_k_hat);
            item.set_psis_ess(row.psis_ess);
            item.set_bridge_rrmse(row.bridge_rrmse);
            item.set_energy_map(row.energy_map);
            item.set_energy_skewness(row.energy_skewness);
            item.set_dynamic_tier(&row.dynamic_tier);
        }
    }
    write_packed_atomic(path, &msg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hpc_scaling_report_capnp_round_trip() {
        let dir = std::env::temp_dir().join("si_capnp_rt_test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("test_scaling.capnp");
        let rep = HpcScalingReportData {
            provenance: HostProvenanceData {
                hostname: "test-node".to_string(),
                git_sha: "deadbeef".to_string(),
                slurm_job_id: "12345".to_string(),
                slurm_partition: "genoa".to_string(),
                slurm_nodes: 2,
                mpi_backend: "openmpi".to_string(),
                mpi_world_size: 4,
                omp_max_threads: 48,
                ..Default::default()
            },
            gpu: GpuDeviceInfo {
                available: true,
                device_id: 0,
                device_name: "NVIDIA H100".to_string(),
                compute_cap_major: 9,
                compute_cap_minor: 0,
                multiprocessor_count: 132,
                total_memory_bytes: 95_830 * 1024 * 1024,
                peak_scratch_bytes: 64 * 1024 * 1024,
                ..Default::default()
            },
            entries: vec![HpcScalingEntryData {
                system: "H/Ta(110) (51-DOF)".to_string(),
                dof: 51,
                n_modes: 24,
                matrix_dim: 1224,
                mpi_ranks: 1,
                threads: 16,
                workers: 16,
                backend: "gpu-cusolver".to_string(),
                single_orbit_seconds: 0.042,
                single_orbit_speedup: 43.6,
                max_delta: 1.2e-13,
                gpu_peak_scratch_bytes: 64 * 1024 * 1024,
                ..Default::default()
            }],
            orbits: vec![ConOrbitRefData {
                system: "H/Ta(110)".to_string(),
                temperature_k: 50.0,
                n_frames: 49,
                n_atoms: 17,
                con_spec_version: 4,
                con_path: "ta_h_orbit.con".to_string(),
                con_sha256: "abc123".to_string(),
                readcon_db_path: String::new(),
            }],
        };
        write_hpc_scaling_report(&path, &rep).unwrap();
        let got = read_hpc_scaling_report(&path).unwrap();
        assert_eq!(got.provenance.hostname, "test-node");
        assert_eq!(got.gpu.device_name, "NVIDIA H100");
        assert_eq!(got.entries.len(), 1);
        assert_eq!(got.entries[0].matrix_dim, 1224);
        assert!((got.entries[0].single_orbit_speedup - 43.6).abs() < 1e-12);
        assert_eq!(got.orbits.len(), 1);
        assert_eq!(got.orbits[0].con_spec_version, 4);
        let _ = std::fs::remove_file(&path);
    }
}
