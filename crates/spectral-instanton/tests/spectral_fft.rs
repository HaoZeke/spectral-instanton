//! The public splitting entry goes through the FFT cosine grid.

use spectral_instanton::spectral_splitting;

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

#[test]
fn public_double_well_still_matches_after_the_fft_grid() {
    let got = spectral_splitting(1.0).expect("splitting");
    let rp = rel(got.phi2, 0.2604166939937343);
    let rs = rel(got.splitting, 3.8614452168958465e-4);
    eprintln!(
        "public fft path phi2 {rp:.3e} splitting {rs:.3e} modes {} nq {}",
        got.modes, got.nq
    );
    assert!(rp <= 1e-10, "phi2 rel {rp}");
    assert!(rs <= 1e-10, "splitting rel {rs}");
    assert_eq!(got.modes, 95);
    assert_eq!(got.nq, 512);
}
