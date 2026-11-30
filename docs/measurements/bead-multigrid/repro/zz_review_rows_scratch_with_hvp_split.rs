use spectral_instanton::*;
use std::time::Instant;

fn kelvin_beta(t: f64) -> f64 {
    1.0 / (KB_DEFAULT * pre_codata_kelvin(t))
}

fn show(tag: &str, t: f64, wall: f64, r: &Result<ColdRate, SiError>) {
    match r {
        Ok(r) => eprintln!(
            "ROW,{tag},{t},ok,lnk={:016x},{:.13},bar={:016x},{:.6e},action={:016x},logdet={:016x},kc={},rungs={},rej={},dbl={},tr={},newton={},forces={},hvps={},idx={},orbit_hvps={},det_hvps={},saddle_hvps={},theta={:016x},sigma={:016x},wall={:.4}",
            r.log_kappa.to_bits(), r.log_kappa, r.bar.to_bits(), r.bar, r.action.to_bits(), r.log_det.to_bits(),
            r.k_count, r.rungs, r.rejected, r.doublings, r.tangent_rejected, r.newton_steps, r.forces, r.hvps,
            r.index_one_count, r.orbit_hvps, r.det_hvps, r.saddle_hvps, r.theta_star.to_bits(), r.sigma.to_bits(), wall
        ),
        Err(e) => eprintln!("ROW,{tag},{t},err,{e:?},wall={wall:.4}"),
    }
}

fn proton_system() -> (CoupledWell, Vec<f64>, Vec<f64>, f64) {
    let masses = coupled_masses();
    let mut pes = CoupledWell::new(1.0);
    let x_ts = vec![0.0, 0.0];
    let e_ts = pes.evaluate(&x_ts, 1, 2, 0).energy[0];
    (pes, masses, x_ts, e_ts)
}

fn routes() -> Vec<(&'static str, ColdLadderRoute)> {
    let mut v = vec![
        ("indep", ColdLadderRoute::Independent),
        ("recycled", ColdLadderRoute::BetaRecycled),
        ("tangent", ColdLadderRoute::BetaTangent),
    ];
    if std::env::var("WITH_MG").is_ok() {
        v.push(("multigrid", ColdLadderRoute::BetaRecycledMultigrid));
    }
    v
}

#[test]
fn review_rows_proton() {
    let (mut pes, masses, x_ts, e_ts) = proton_system();
    let system = ColdSystem { masses: &masses, x_ts: &x_ts, e_ts, molecule: false };
    for t in [150.0, 50.0] {
        let s = Instant::now();
        let r = cold_ln_kappa(&mut pes, &system, kelvin_beta(t));
        show("proton-default", t, s.elapsed().as_secs_f64(), &r);
    }
    let temps = [150.0, 100.0, 50.0, 20.0, 10.0];
    let betas: Vec<f64> = temps.iter().map(|t| kelvin_beta(*t)).collect();
    for (name, route) in routes() {
        let s = Instant::now();
        let rows = cold_ladder(&mut pes, &system, &betas, route);
        let w = s.elapsed().as_secs_f64();
        for (t, r) in temps.iter().zip(rows.iter()) {
            show(&format!("proton-ladder-{name}"), *t, w, r);
        }
    }
}

#[test]
fn review_rows_hch4() {
    let _ = std::fs::metadata(concat!(env!("CARGO_MANIFEST_DIR"), "/../../build/libcbe.so")).expect("libcbe");
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut pes = CbePes::open(&root.join("../../build/libcbe.so")).unwrap();
    let bytes = std::fs::read(root.join("testdata/cbe_saddle_x.f64")).unwrap();
    let x_ts: Vec<f64> = bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    let masses = cbe_masses();
    let e_ts = pes.evaluate(&x_ts, 1, x_ts.len(), 0).energy[0];
    let system = ColdSystem { masses: &masses, x_ts: &x_ts, e_ts, molecule: true };
    for t in [150.0, 100.0] {
        let s = Instant::now();
        let r = cold_ln_kappa(&mut pes, &system, kelvin_beta(t));
        show("hch4-default", t, s.elapsed().as_secs_f64(), &r);
    }
    let temps = [300.0, 150.0, 100.0];
    let betas: Vec<f64> = temps.iter().map(|t| kelvin_beta(*t)).collect();
    for (name, route) in routes() {
        let s = Instant::now();
        let rows = cold_ladder(&mut pes, &system, &betas, route);
        let w = s.elapsed().as_secs_f64();
        for (t, r) in temps.iter().zip(rows.iter()) {
            show(&format!("hch4-ladder-{name}"), *t, w, r);
        }
    }
}
