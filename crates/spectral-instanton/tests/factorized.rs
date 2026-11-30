use std::path::PathBuf;

use spectral_instanton::{cbe_masses, CbePes, Factorization, FactorizedRing, Pes};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("testdata")
        .join(name)
}

fn cbe_library() -> PathBuf {
    spectral_instanton::locate_cbe_library().expect("libcbe")
}

fn load_f64(name: &str) -> Vec<f64> {
    let bytes = std::fs::read(fixture(name)).expect("fixture");
    bytes
        .chunks_exact(8)
        .map(|word| f64::from_le_bytes(word.try_into().expect("f64")))
        .collect()
}

#[test]
#[cfg_attr(
    not(feature = "cbe-surface"),
    ignore = "needs the H + CH4 surface: build with --features cbe-surface"
)]
fn cbe_ti_action_and_fluctuation_share_the_rgpot_products() {
    let mut pes = CbePes::open(&cbe_library()).expect("CBE");
    let saddle = load_f64("cbe_saddle_x.f64");
    let masses = cbe_masses();
    assert_eq!(saddle.len(), 18);
    let beads = 6usize;
    let mut positions = Vec::with_capacity(beads * saddle.len());
    for bead in 0..beads {
        let angle = 2.0 * std::f64::consts::PI * bead as f64 / beads as f64;
        let mut geometry = saddle.clone();
        geometry[0] += 2.0e-3 * angle.cos();
        geometry[3] -= 2.0e-3 * angle.cos();
        positions.extend_from_slice(&geometry);
    }
    let ring = FactorizedRing {
        beads,
        dof: saddle.len(),
        beta: 2000.0,
        masses,
        positions,
        factorization: Factorization::TakahashiImada,
    };
    let gradient = ring.gradient(&mut pes).expect("TI gradient");
    let mut direction = vec![0.0; gradient.len()];
    for (index, value) in direction.iter_mut().enumerate() {
        *value = ((index * 17 + 5) as f64).sin();
    }
    let product = ring
        .hessian_product(&mut pes, &direction)
        .expect("TI product");
    let step = 2.0e-7;
    let mut plus = ring.clone();
    let mut minus = ring.clone();
    for ((plus_position, minus_position), delta) in plus
        .positions
        .iter_mut()
        .zip(&mut minus.positions)
        .zip(&direction)
    {
        *plus_position += step * delta;
        *minus_position -= step * delta;
    }
    let plus_gradient = plus.gradient(&mut pes).expect("plus");
    let minus_gradient = minus.gradient(&mut pes).expect("minus");
    let mut relative = 0.0_f64;
    for index in 0..product.len() {
        let reference = (plus_gradient[index] - minus_gradient[index]) / (2.0 * step);
        let scale = 1.0 + product[index].abs() + reference.abs();
        let error = (product[index] - reference).abs() / scale;
        if error > relative {
            relative = error;
        }
    }
    assert!(relative < 3.0e-5, "{relative}");
    let evaluated = pes.evaluate(&ring.positions, ring.beads, ring.dof, 1);
    assert_eq!(evaluated.energy.len(), beads);
}
