//! The projected single-mode diagnostic on the proton and CBE cells.
//!
//! The diagnostic holds one saddle vibration constant along the cold orbit
//! and contracts the jet of the node sum along it. It is not a rate factor:
//! the all-mode `O(ħ)` correction needs the τ-dependent fluctuation Green
//! function, the cubic and quartic contractions over every mode, the
//! zero-mode Jacobian and the reactant counterpart, and nothing here is
//! added to `ln κ`.
//!
//! Neither surface has an exact jet in this crate: the coupled well's comes
//! from `rgpot_core::taylor` and CBE's from `rgpot_core::ch5_2008` once a
//! release carrying them is pinned. Until then the diagnostic must stop at
//! the first node with the typed refusal, not fall back to differences.

use std::path::PathBuf;

use maryada::Interval;
use spectral_instanton::{
    cbe_masses, coupled_masses, fluctuation_jet, saddle_vibration, CbePes, CoupledWell, JetField,
    Pes, Refusal, TaylorRefusal,
};

const ORDER: usize = 12;

fn refuses_along_the_soft_mode<P: Pes>(
    pes: &mut P,
    saddle: &[f64],
    masses: &[f64],
    motion: spectral_instanton::ExternalMotion,
    label: &str,
) {
    let (unstable, _) = saddle_vibration(pes, saddle, masses, motion, 0).expect("rank 0");
    let (soft, direction) = saddle_vibration(pes, saddle, masses, motion, 1).expect("rank 1");
    eprintln!("{label} saddle curvatures {unstable:.6e} {soft:.6e}");
    assert!(unstable < 0.0 && soft > 0.0);
    let field = JetField {
        points: saddle,
        directions: &direction,
        weights: &[1.0],
        d: saddle.len(),
    };
    match fluctuation_jet(pes, &field, Interval::ZERO, 1.0, ORDER) {
        Err(Refusal::Jet(TaylorRefusal::NoJet)) => {}
        other => panic!("{label}: a surface without an exact jet gave {other:?}"),
    }
}

#[test]
fn proton_single_mode_diagnostic_refuses_without_a_jet() {
    let masses = coupled_masses();
    refuses_along_the_soft_mode(
        &mut CoupledWell::new(1.0),
        &[0.0, 0.0],
        &masses,
        spectral_instanton::ExternalMotion::None,
        "proton",
    );
}

#[test]
#[cfg_attr(
    not(feature = "cbe-surface"),
    ignore = "needs the H + CH4 surface: build with --features cbe-surface"
)]
fn cbe_single_mode_diagnostic_refuses_without_a_jet() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut pes = CbePes::open_located().expect("libcbe");
    let bytes = std::fs::read(manifest.join("testdata/cbe_saddle_x.f64")).expect("CBE saddle");
    let saddle: Vec<f64> = bytes
        .chunks_exact(8)
        .map(|chunk| f64::from_le_bytes(chunk.try_into().expect("eight bytes")))
        .collect();
    refuses_along_the_soft_mode(
        &mut pes,
        &saddle,
        &cbe_masses(),
        spectral_instanton::ExternalMotion::Molecule { linear: false },
        "CBE",
    );
}
