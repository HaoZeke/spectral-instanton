//! Reproducible benchmark and verification record for the three spectral-instanton
//! mathematical transfers:
//!   1. Feshbach–Schur certified high-Fourier elimination (Dusson–Sigal–Stamm 2023),
//!   2. Wiener-chaos Gaussian Schur elimination tree for NLO log jets (Itô / Kubo / Kschischang),
//!   3. Soft-mode Lyapunov–Schmidt reduction, exact 2D `erfcx` integral, and
//!      nonperturbative relaxed reduced-action crossover (Berglund–Gentz / Schomerus–Sieber).

use serde_json::{json, Value};
use spectral_instanton::feshbach::eliminate_hill_samples;
use spectral_instanton::log_jet::{
    eliminate_chain_sequential, eliminate_chain_tree, naive_block_diagonal_nlo, ChainNloProblem,
    LogJet,
};
use spectral_instanton::soft_mode::{
    lyapunov_schmidt_quartic, lyapunov_schmidt_via_log_jet, CoupledSaddleSoftMode,
    EckartSoftModeModel,
};
use std::f64::consts::PI;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

fn symmetrize_tensor(t: &[f64], n: usize, k: usize) -> Vec<f64> {
    let mut perms = vec![vec![]];
    for a in 0..k {
        let mut next = Vec::new();
        for p in &perms {
            for pos in 0..=p.len() {
                let mut q = p.clone();
                q.insert(pos, a);
                next.push(q);
            }
        }
        perms = next;
    }
    let total = n.pow(k as u32);
    let mut out = vec![0.0; total];
    let mut idx = vec![0usize; k];
    for (o, x) in out.iter_mut().enumerate() {
        let mut rem = o;
        for a in (0..k).rev() {
            idx[a] = rem % n;
            rem /= n;
        }
        *x = perms
            .iter()
            .map(|p| t[p.iter().fold(0, |acc, &a| acc * n + idx[a])])
            .sum::<f64>()
            / (perms.len() as f64);
    }
    out
}

fn random_jet(rng: &mut Lcg, n: usize) -> LogJet {
    let mut jet = LogJet::zeros(n);
    for k in 0..=4 {
        let raw: Vec<f64> = (0..n.pow(k as u32)).map(|_| 0.4 * rng.next()).collect();
        let sym = symmetrize_tensor(&raw, n, k);
        if k <= 3 {
            jet.p[k] = sym.clone();
        }
        jet.q[k] = sym;
    }
    jet
}

fn random_pd(rng: &mut Lcg, d: usize, shift: f64) -> Vec<f64> {
    let b: Vec<f64> = (0..d * d).map(|_| rng.next()).collect();
    let mut h = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            h[i * d + j] = 0.4 * (0..d).map(|k| b[i * d + k] * b[j * d + k]).sum::<f64>();
        }
        h[i * d + i] += shift;
    }
    h
}

fn build_ring_problem(seed: u64, m: usize, d: usize) -> ChainNloProblem {
    let mut rng = Lcg(seed);
    let mut site_hess = Vec::with_capacity(m);
    let mut site_jets = Vec::with_capacity(m);
    for _ in 0..m {
        site_hess.push(random_pd(&mut rng, d, 2.2));
        site_jets.push(random_jet(&mut rng, d));
    }
    let mut edge_hess = Vec::with_capacity(m);
    for _ in 0..m {
        // Off-diagonal kinetic-spring-like coupling + anisotropic cross term.
        let mut e = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                e[i * d + j] = if i == j { -0.55 } else { 0.12 * rng.next() };
            }
        }
        edge_hess.push(e);
    }
    ChainNloProblem {
        d,
        site_hess,
        edge_hess,
        site_jets,
        edge_jets: None,
        periodic: true,
    }
}

fn run_feshbach_record() -> Value {
    let nq = 64usize;
    let d = 2usize;
    let beta = 9.0_f64;
    let mut w_samples = vec![0.0; nq * d * d];
    for t in 0..nq {
        let theta = 2.0 * PI * (t as f64) / (nq as f64);
        let sech2 = 1.0 / (1.8 * theta.sin()).cosh().powi(2);
        let w00 = 0.35 - 1.6 * sech2 + 0.12 * (2.0 * theta).cos();
        let w11 = 2.4 + 0.45 * (2.0 * theta).cos() + 0.15 * (4.0 * theta).cos();
        let w01 = 0.35 * theta.cos() + 0.18 * (3.0 * theta).cos();
        let base = t * d * d;
        w_samples[base] = w00;
        w_samples[base + 1] = w01;
        w_samples[base + 2] = w01;
        w_samples[base + 3] = w11;
    }
    let j_low = 4;
    let j_high = 12;
    // Reference at high order p = 24 where eta^25 < 1e-30 (exact to machine precision).
    let ref_hf = eliminate_hill_samples(&w_samples, nq, d, beta, j_low, j_high, 24, None)
        .expect("reference Feshbach");
    let r = ref_hf.n_low;

    let mut rows = Vec::new();
    for p in [1usize, 2, 4, 8] {
        let hf = eliminate_hill_samples(&w_samples, nq, d, beta, j_low, j_high, p, None)
            .expect("Feshbach run");
        // Spectral norm of S_ref - S_p via Frobenius upper-check or max abs? Use exact Frobenius/max diff:
        let diff_fro = hf
            .feshbach
            .schur
            .iter()
            .zip(&ref_hf.feshbach.schur)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        let log_det_high_err = (hf.feshbach.log_det_high - ref_hf.feshbach.log_det_high).abs();
        let log_det_schur_err =
            (hf.feshbach.log_abs_det_schur - ref_hf.feshbach.log_abs_det_schur).abs();
        rows.push(json!({
            "terms": p,
            "eta": hf.feshbach.eta,
            "k_diag_min": hf.k_diag_min,
            "coupling_norm": hf.coupling_norm,
            "resolvent_error_bound": hf.feshbach.resolvent_error,
            "schur_error_bound": hf.feshbach.schur_error,
            "schur_frobenius_error": diff_fro,
            "gap": hf.feshbach.gap,
            "certified_negative": hf.feshbach.negative,
            "inverse_error_bound": hf.feshbach.inverse_error,
            "log_det_schur_error_actual": log_det_schur_err,
            "log_det_schur_error_bound": hf.feshbach.log_det_schur_error,
            "log_det_high_error_actual": log_det_high_err,
            "log_det_high_error_bound": hf.feshbach.log_det_high_error,
            "schur_coupling_log_det_shift": hf.schur_coupling_log_det_shift,
        }));
    }
    json!({
        "d": d,
        "nq": nq,
        "beta": beta,
        "j_low": j_low,
        "j_high": j_high,
        "n_low": r,
        "n_high": ref_hf.n_high,
        "eta": ref_hf.feshbach.eta,
        "schur_coupling_log_det_shift": ref_hf.schur_coupling_log_det_shift,
        "rows": rows,
    })
}

fn run_wiener_chaos_record() -> Value {
    let mut rows = Vec::new();
    for (seed, m, d) in [
        (41u64, 4usize, 2usize),
        (42, 8, 2),
        (43, 16, 2),
        (44, 32, 2),
    ] {
        let prob = build_ring_problem(seed, m, d);
        let seq = eliminate_chain_sequential(&prob).expect("sequential elimination");
        let tree = eliminate_chain_tree(&prob).expect("tree elimination");
        let naive = naive_block_diagonal_nlo(&prob).expect("naive block diagonal");
        let dense_diff = if m * d <= 8 {
            let (h, jet) = prob.to_dense().expect("dense assembly");
            let d_nlo = jet.nlo(&h).expect("dense nlo");
            Some((tree.nlo - d_nlo).abs())
        } else {
            None
        };
        let tree_vs_seq = (tree.nlo - seq.nlo).abs();
        let det_diff = (tree.log_abs_det - seq.log_abs_det).abs();
        let partial_avg_rel_err = (naive - tree.nlo).abs() / tree.nlo.abs().max(1e-30);
        rows.push(json!({
            "sites": m,
            "site_dim": d,
            "total_vars": m * d,
            "dense_quartic_entries": (m * d).pow(4),
            "tree_local_vars": 3 * d,
            "tree_nlo": tree.nlo,
            "seq_nlo": seq.nlo,
            "tree_vs_seq_abs_diff": tree_vs_seq,
            "tree_vs_dense_abs_diff": dense_diff,
            "log_abs_det": tree.log_abs_det,
            "log_abs_det_diff": det_diff,
            "naive_partial_avg_nlo": naive,
            "partial_avg_rel_error": partial_avg_rel_err,
        }));
    }
    json!({
        "rows": rows,
    })
}

fn run_soft_mode_record() -> Value {
    let gamma = 12.0_f64;
    let beta_c = gamma;
    let ratios = [0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4];

    let mut barrier_records = Vec::new();
    for (name, asym) in [
        ("symmetric_eckart", 0.0_f64),
        ("asymmetric_eckart_0p5", 0.5_f64),
    ] {
        let mut rows = Vec::new();
        let mut max_rel_bare = 0.0_f64;
        let mut max_rel_ls = 0.0_f64;
        let mut max_rel_relaxed_lo = 0.0_f64;
        let mut max_rel_relaxed_nlo = 0.0_f64;
        for &ratio in &ratios {
            let beta = ratio * beta_c;
            let model = EckartSoftModeModel::new(asym, gamma, beta, 4).expect("Eckart model");
            let rates = model.crossover_rates(64).expect("crossover rates");
            let exact = model.exact_quantum_kappa().expect("exact quantum kappa");
            let rel_bare = (rates.kappa_erfcx_bare - exact).abs() / exact;
            let rel_ls = (rates.kappa_erfcx_ls - exact).abs() / exact;
            let rel_lo = (rates.kappa_relaxed_lo - exact).abs() / exact;
            let rel_nlo = (rates.kappa_relaxed_hard_nlo - exact).abs() / exact;
            max_rel_bare = max_rel_bare.max(rel_bare);
            max_rel_ls = max_rel_ls.max(rel_ls);
            max_rel_relaxed_lo = max_rel_relaxed_lo.max(rel_lo);
            max_rel_relaxed_nlo = max_rel_relaxed_nlo.max(rel_nlo);
            rows.push(json!({
                "beta_over_beta_c": ratio,
                "beta": beta,
                "z_ls": rates.z_ls,
                "bare_quartic": rates.reduction.bare_quartic,
                "cubic_shift": rates.reduction.cubic_shift,
                "effective_quartic": rates.reduction.effective_quartic,
                "kappa_exact": exact,
                "kappa_erfcx_bare": rates.kappa_erfcx_bare,
                "kappa_erfcx_ls": rates.kappa_erfcx_ls,
                "kappa_relaxed_lo": rates.kappa_relaxed_lo,
                "kappa_relaxed_hard_nlo": rates.kappa_relaxed_hard_nlo,
                "rel_err_bare_pct": 100.0 * rel_bare,
                "rel_err_ls_pct": 100.0 * rel_ls,
                "rel_err_relaxed_lo_pct": 100.0 * rel_lo,
                "rel_err_relaxed_nlo_pct": 100.0 * rel_nlo,
                "max_relax_residual": rates.max_relax_residual,
            }));
        }
        barrier_records.push(json!({
            "name": name,
            "asymptote": asym,
            "opacity": gamma,
            "max_rel_err_bare_pct": 100.0 * max_rel_bare,
            "max_rel_err_ls_pct": 100.0 * max_rel_ls,
            "max_rel_err_relaxed_lo_pct": 100.0 * max_rel_relaxed_lo,
            "max_rel_err_relaxed_nlo_pct": 100.0 * max_rel_relaxed_nlo,
            "rows": rows,
        }));
    }

    // Coupled multidimensional saddle at T_c (verifying perpendicular shift + LogJet identity).
    let eck = EckartSoftModeModel::new(0.25, gamma, beta_c, 3).expect("eckart");
    let uncoupled = CoupledSaddleSoftMode {
        eckart: eck.clone(),
        omega_perp: vec![1.8, 3.2],
        c3_perp: vec![0.0, 0.0],
        c4_perp: vec![0.0, 0.0],
    }
    .lyapunov_schmidt()
    .expect("uncoupled LS");
    let coupled = CoupledSaddleSoftMode {
        eckart: eck,
        omega_perp: vec![1.8, 3.2],
        c3_perp: vec![0.12, -0.08],
        c4_perp: vec![0.05, 0.02],
    }
    .lyapunov_schmidt()
    .expect("coupled LS");

    // Verify LS == LogJet elimination identity explicitly on a 4D coupled model.
    let n = 4usize;
    let hess = vec![
        0.15, 0.0, 0.0, 0.0, //
        0.0, -1.2, 0.25, -0.1, //
        0.0, 0.25, 2.8, 0.3, //
        0.0, -0.1, 0.3, 4.1, //
    ];
    let u = vec![1.0, 0.0, 0.0, 0.0];
    let hard_cols = vec![
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0],
        vec![0.0, 0.0, 0.0, 1.0],
    ];
    let c_uu = vec![0.0, 0.7, -0.45, 1.1];
    let q_uuuu = 3.6;
    let ls_check = lyapunov_schmidt_quartic(&hess, n, &u, &hard_cols, &c_uu, q_uuuu).unwrap();
    let mut cubic = vec![0.0; n * n * n];
    for h in 1..n {
        cubic[h] = c_uu[h];
        cubic[h * n] = c_uu[h];
        cubic[h * n * n] = c_uu[h];
    }
    let mut quartic = vec![0.0; n * n * n * n];
    quartic[0] = q_uuuu;
    let jet_q_eff = lyapunov_schmidt_via_log_jet(&hess, n, &cubic, &quartic).unwrap();

    json!({
        "barriers": barrier_records,
        "coupled_saddle": {
            "q_eff_uncoupled": uncoupled.effective_quartic,
            "q_eff_coupled": coupled.effective_quartic,
            "perpendicular_shift": coupled.effective_quartic - uncoupled.effective_quartic,
            "bare_quartic": coupled.bare_quartic,
            "total_cubic_shift": coupled.cubic_shift,
        },
        "ls_log_jet_identity_abs_diff": (ls_check.effective_quartic - jet_q_eff).abs(),
    })
}

fn main() {
    let record = json!({
        "schema": "spectral-instanton.disciplinary-transfers.v1",
        "feshbach_schur": run_feshbach_record(),
        "wiener_chaos_elimination": run_wiener_chaos_record(),
        "soft_mode_crossover": run_soft_mode_record(),
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&record).expect("serialize json")
    );
}
