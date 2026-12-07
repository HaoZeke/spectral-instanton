//! Dunham–Kemble Goswami factor on a symmetric Eckart barrier (`α = 12`, `T_c = 300 K`),
//! delegating the thermal Laplace / Split-Laplace / PSIS / Slice+Bridge flux integral
//! to `rgmin::laplace_quad`.
//!
//! Run with:
//! `cargo run --release --example goswami_eckart`

use spectral_instanton::{
    dunham_family, exact_eckart_rate, ColdSystem, Eckart, KB_DEFAULT,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let alpha = 12.0;
    let tc_k = 300.0;
    let barrier = Eckart::from_opacity(alpha, tc_k)?;
    let x_ts = [0.0];
    let masses = [barrier.mass];
    let system = ColdSystem {
        masses: &masses,
        x_ts: &x_ts,
        e_ts: barrier.barrier,
        molecule: false,
        periodic: false,
    };
    let beta_c = 1.0 / (KB_DEFAULT * tc_k);
    let mut pes = barrier.clone();
    let family = dunham_family(&mut pes, &system, 6.0 * beta_c, 24)?
        .with_energy_floor(-barrier.barrier);

    println!("rho\tT_K\tln_exact\tln_kemble\tln_goswami\tln_dynamic\tk_hat\trrmse\ttier");
    for &rho in &[0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0] {
        let beta = rho * beta_c;
        let t_k = tc_k / rho;
        let exact = exact_eckart_rate(&barrier, beta)?.log_kappa;
        let f = family.factor(beta)?;
        println!(
            "{:.2}\t{:.1}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.4}\t{:.5}\t{}",
            rho,
            t_k,
            exact,
            f.log_kemble,
            f.log_flux,
            f.log_flux_dynamic,
            f.dynamic.psis_k_hat,
            f.dynamic.bridge_rrmse,
            f.dynamic.tier.as_str()
        );
    }
    Ok(())
}
