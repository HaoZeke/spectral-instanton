//! Code-owned acc1x rows: leading order, first order, cumulant, and the exact
//! rate each is compared with. One line per system. A typed refusal is a row
//! too.

use std::f64::consts::PI;
use std::io::{self, Write};

use spectral_instanton::{
    asymmetric_eckart_rate, converged_asymmetric_scattering, converged_eckart_morse,
    eckart_morse_adiabatic_ln_ratio, converged_symmetric_scattering, eckart_morse_rate,
    exact_eckart_rate, paper_eckart, paper_tst_rate, rank_absolute_errors, resolve_error_sign,
    symmetric_eckart_rate, Acc1xRate, Acc1xTerm, Eckart, ScatteringRate, SiError, KB_DEFAULT,
};

fn main() {
    spectral_instanton::flags::check_or_exit(spectral_instanton::flags::Accepted {
        valued: &["--sigma"],
        switches: &[],
        positional: false,
    });
    if let Err(error) = run() {
        eprintln!("si-acc1x: {error}");
        std::process::exit(1);
    }
}

fn argument(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|item| item == name)
        .and_then(|index| args.get(index + 1).cloned())
}

fn run() -> Result<(), SiError> {
    let out = io::stdout();
    let mut out = out.lock();
    if let Some(sigma) = argument("--sigma") {
        let exact = if sigma == "uncoupled" {
            converged_eckart_morse(None)?
        } else {
            let value: f64 = sigma
                .parse()
                .map_err(|_| SiError::value("sigma must be a positive number or uncoupled"))?;
            converged_eckart_morse(Some(value))?
        };
        write_scatter(
            &mut out,
            &format!("eckart-morse-oracle sigma={sigma}"),
            &exact,
        )?;
        out.flush().map_err(io_err)?;
        return Ok(());
    }
    symmetric_rows(&mut out)?;
    asymmetric_row(&mut out)?;
    coupled_rows(&mut out)?;
    Ok(())
}

fn symmetric_rows(out: &mut impl Write) -> Result<(), SiError> {
    let gamma = 12.0;
    let mass = 1.0;
    for &reduced in &[4.0 / 3.0, 1.2, 1.5, 2.0, 3.0, 6.0] {
        match symmetric_eckart_rate(gamma, mass, reduced) {
            Ok(rate) => {
                let beta = reduced * 2.0 * PI * PI * mass / gamma;
                let barrier = Eckart {
                    barrier: gamma * gamma / (2.0 * PI * PI * mass),
                    width: 1.0,
                    mass,
                };
                let exact = exact_eckart_rate(&barrier, 1.0 / (KB_DEFAULT * beta))?;
                let scatter = converged_symmetric_scattering(gamma, mass, 1.0, beta)?;
                let scale = paper_tst(reduced)?;
                write_rate(
                    out,
                    &format!("symmetric b={reduced}"),
                    &rate,
                    exact.log_kappa,
                    exact.bar,
                    scale,
                )?;
                write_scatter(out, &format!("symmetric-oracle b={reduced}"), &scatter)?;
            }
            Err(error) => {
                writeln!(out, "row symmetric b={reduced} refusal {error}").map_err(io_err)?;
            }
        }
        out.flush().map_err(io_err)?;
    }
    Ok(())
}

fn asymmetric_row(out: &mut impl Write) -> Result<(), SiError> {
    match asymmetric_eckart_rate() {
        Ok(rate) => {
            let exact = converged_asymmetric_scattering()?;
            let scale = exact.rate * (-exact.ln_kappa).exp();
            if !(scale > 0.0) || !scale.is_finite() {
                return Err(SiError::value("the asymmetric TST scale was not positive"));
            }
            write_rate(
                out,
                "asymmetric b=2",
                &rate,
                exact.ln_kappa,
                exact.bar,
                scale,
            )?;
            write_scatter(out, "asymmetric-oracle b=2", &exact)?;
        }
        Err(error) => {
            writeln!(out, "row asymmetric b=2 refusal {error}").map_err(io_err)?;
            let exact = converged_asymmetric_scattering()?;
            write_scatter(out, "asymmetric-oracle b=2", &exact)?;
        }
    }
    out.flush().map_err(io_err)?;
    Ok(())
}

fn coupled_rows(out: &mut impl Write) -> Result<(), SiError> {
    let scale = paper_tst_rate()?;
    let uncoupled = converged_eckart_morse(None)?;
    let longitudinal = symmetric_eckart_rate(12.0, 1.0, 2.0)?;
    write_rate(
        out,
        "eckart-morse sigma=uncoupled",
        &longitudinal,
        uncoupled.ln_kappa,
        uncoupled.bar,
        scale,
    )?;
    write_scatter(out, "eckart-morse-oracle sigma=uncoupled", &uncoupled)?;
    out.flush().map_err(io_err)?;
    let limit = eckart_morse_adiabatic_ln_ratio()?;
    writeln!(
        out,
        "eckart-morse adiabatic-limit ln_ratio={limit:.10} rate={:.6e}",
        uncoupled.rate * limit.exp()
    )
    .map_err(io_err)?;
    let sigmas = [
        0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0,
    ];
    for &sigma in &sigmas {
        let rate = eckart_morse_rate(sigma)?;
        let exact = converged_eckart_morse(Some(sigma))?;
        write_rate(
            out,
            &format!("eckart-morse sigma={sigma}"),
            &rate,
            exact.ln_kappa,
            exact.bar,
            scale,
        )?;
        write_scatter(out, &format!("eckart-morse-oracle sigma={sigma}"), &exact)?;
        out.flush().map_err(io_err)?;
    }
    Ok(())
}

fn paper_tst(reduced: f64) -> Result<f64, SiError> {
    let paper = paper_eckart();
    let barrier = paper.barrier();
    let beta = reduced * paper.gamma / barrier;
    let rate = (-beta * barrier).exp() / (2.0 * PI * beta * paper.mass).sqrt();
    if !(rate > 0.0) || !rate.is_finite() {
        return Err(SiError::value("the paper TST rate was not positive"));
    }
    Ok(rate)
}

fn write_rate(
    out: &mut impl Write,
    label: &str,
    rate: &Acc1xRate,
    exact_ln: f64,
    exact_bar: f64,
    k_scale: f64,
) -> Result<(), SiError> {
    if rate.negative_modes == 0 {
        return Err(SiError::value(
            "the periodic fluctuation operator kept no negative mode",
        ));
    }
    let k = |ln_kappa: f64| -> Result<f64, SiError> {
        let value = k_scale * ln_kappa.exp();
        if !(value > 0.0) || !value.is_finite() {
            return Err(SiError::value("a reported rate was not positive"));
        }
        Ok(value)
    };
    let err = |ln_kappa: f64| ln_kappa - exact_ln;
    let rank_lin_cum = rank_absolute_errors(
        err(rate.ln_kappa_linear),
        rate.bar_linear,
        Acc1xTerm::Linear,
        err(rate.ln_kappa_cumulant),
        rate.bar_cumulant,
        Acc1xTerm::Cumulant,
        exact_bar,
    )?;
    let sign_cum = resolve_error_sign(err(rate.ln_kappa_cumulant), rate.bar_cumulant, exact_bar)?;
    let rank_lo_lin = rank_absolute_errors(
        err(rate.ln_kappa_leading),
        rate.bar_leading,
        Acc1xTerm::Leading,
        err(rate.ln_kappa_linear),
        rate.bar_linear,
        Acc1xTerm::Linear,
        exact_bar,
    )?;
    let rank_lo_cum = rank_absolute_errors(
        err(rate.ln_kappa_leading),
        rate.bar_leading,
        Acc1xTerm::Leading,
        err(rate.ln_kappa_cumulant),
        rate.bar_cumulant,
        Acc1xTerm::Cumulant,
        exact_bar,
    )?;
    writeln!(
        out,
        "row {label} lo {} lin {} cum {} exact {} bar_lo {} bar_lin {} bar_cum {} bar_g1 {} bar_exact {} g1 {} g1_long {} g1_trans {} deficit {} reduced {} neg {} k_lo {} k_lin {} k_cum {} k_exact {} err_lo {} err_lin {} err_cum {} rank_lin_cum {} sign_cum {} rank_lo_lin {} rank_lo_cum {}",
        rate.ln_kappa_leading,
        rate.ln_kappa_linear,
        rate.ln_kappa_cumulant,
        exact_ln,
        rate.bar_leading,
        rate.bar_linear,
        rate.bar_cumulant,
        rate.bar_gamma1,
        exact_bar,
        rate.gamma1,
        rate.gamma1_longitudinal,
        rate.gamma1_transverse,
        rate.action_deficit,
        rate.reduced_beta,
        rate.negative_modes,
        k(rate.ln_kappa_leading)?,
        k(rate.ln_kappa_linear)?,
        k(rate.ln_kappa_cumulant)?,
        k(exact_ln)?,
        err(rate.ln_kappa_leading),
        err(rate.ln_kappa_linear),
        err(rate.ln_kappa_cumulant),
        rank_lin_cum,
        sign_cum,
        rank_lo_lin,
        rank_lo_cum,
    )
    .map_err(io_err)
}

fn write_scatter(out: &mut impl Write, label: &str, rate: &ScatteringRate) -> Result<(), SiError> {
    writeln!(
        out,
        "oracle {label} uncertified rate {} ln {} bar {}",
        rate.rate, rate.ln_kappa, rate.bar
    )
    .map_err(io_err)
}

fn io_err(error: io::Error) -> SiError {
    SiError::runtime(error.to_string())
}
