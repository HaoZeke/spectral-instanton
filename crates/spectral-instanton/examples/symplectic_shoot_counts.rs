//! Serial operation-count driver for the symplectic-shoot measurements.
//! It reads no clock; BLAS selection and repetition are controlled by the caller.

use std::path::{Path, PathBuf};

use spectral_instanton::{
    cbe_masses, cold_ln_kappa_with_sector_options, coupled_masses, pre_codata_kelvin, CbePes,
    ColdOptions, ColdRate, ColdSystem, CoupledWell, Pes, QuarterSymmetry, SectorOptions, SiError,
    SymplecticIntegrator, KB_DEFAULT,
};

fn read_f64(path: &Path) -> Result<Vec<f64>, SiError> {
    let bytes = std::fs::read(path).map_err(|error| SiError::runtime(error.to_string()))?;
    if bytes.len() % 8 != 0 {
        return Err(SiError::value("the saddle file is not a sequence of f64"));
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|chunk| {
            let mut word = [0_u8; 8];
            word.copy_from_slice(chunk);
            f64::from_le_bytes(word)
        })
        .collect())
}

fn beta_at(temperature: f64) -> f64 {
    1.0 / (KB_DEFAULT * pre_codata_kelvin(temperature))
}

fn integrator(name: &str) -> Result<SymplecticIntegrator, SiError> {
    match name {
        "stormer" => Ok(SymplecticIntegrator::StormerTwoStep),
        "verlet" => Ok(SymplecticIntegrator::StormerVerlet),
        "yoshida4" => Ok(SymplecticIntegrator::Yoshida4),
        "suzuki4" => Ok(SymplecticIntegrator::Suzuki4),
        "yoshida6" => Ok(SymplecticIntegrator::Yoshida6),
        "p3s4" => Ok(SymplecticIntegrator::ProcessedP3S4),
        "gl4" => Ok(SymplecticIntegrator::GaussLegendre4),
        "omf4" => Ok(SymplecticIntegrator::BlanesCasasMuruaOmf4),
        "srkn6b" => Ok(SymplecticIntegrator::BlanesCasasMuruaSrkn6b),
        _ => Err(SiError::value(format!("unknown integrator {name}"))),
    }
}

fn print_row(
    surface: &str,
    temperature: f64,
    integrator: SymplecticIntegrator,
    symmetry: QuarterSymmetry,
    referee: f64,
    row: Result<ColdRate, SiError>,
) {
    match row {
        Ok(rate) => println!(
            "MEASURE surface={surface} T={temperature} integrator={integrator:?} \
             symmetry={symmetry:?} status=ok ln_kappa={:.15} referee={referee:.15} \
             gap={:.9e} bar={:.9e} forces={} det_hvps={} total_hvps={} levels={} panels={}",
            rate.log_kappa,
            (rate.log_kappa - referee).abs(),
            rate.bar,
            rate.forces,
            rate.det_hvps,
            rate.hvps,
            rate.det_levels,
            rate.det_panels,
        ),
        Err(error) => println!(
            "MEASURE surface={surface} T={temperature} integrator={integrator:?} \
             symmetry={symmetry:?} status=refused error={}",
            error.to_string().replace(' ', "_")
        ),
    }
}

fn proton(integrator: SymplecticIntegrator, symmetry: QuarterSymmetry) -> Result<(), SiError> {
    let masses = coupled_masses();
    let x_ts = [0.0, 0.0];
    let mut pes = CoupledWell::new(1.0);
    let e_ts = pes.evaluate(&x_ts, 1, x_ts.len(), 0).energy[0];
    let system = ColdSystem {
        masses: &masses,
        x_ts: &x_ts,
        e_ts,
        molecule: false,
        periodic: false,
    };
    for (temperature, referee) in [
        (150.0, 1114.397094521986),
        (100.0, 2150.6218435445658),
        (50.0, 5274.948415490536),
    ] {
        let row = cold_ln_kappa_with_sector_options(
            &mut pes,
            &system,
            beta_at(temperature),
            ColdOptions::default(),
            SectorOptions {
                integrator,
                ..SectorOptions::default()
            },
            symmetry,
        );
        print_row("proton", temperature, integrator, symmetry, referee, row);
    }
    Ok(())
}

fn cbe(integrator: SymplecticIntegrator, symmetry: QuarterSymmetry) -> Result<(), SiError> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut pes = CbePes::open_located()?;
    let x_ts = read_f64(&root.join("testdata/cbe_saddle_x.f64"))?;
    let masses = cbe_masses();
    let e_ts = pes.evaluate(&x_ts, 1, x_ts.len(), 0).energy[0];
    let system = ColdSystem {
        masses: &masses,
        x_ts: &x_ts,
        e_ts,
        molecule: true,
        periodic: false,
    };
    for (temperature, referee) in [(300.0, 2.27340607912810677), (150.0, 11.45022621209)] {
        let row = cold_ln_kappa_with_sector_options(
            &mut pes,
            &system,
            beta_at(temperature),
            ColdOptions::default(),
            SectorOptions {
                integrator,
                ..SectorOptions::default()
            },
            symmetry,
        );
        print_row("h+ch4", temperature, integrator, symmetry, referee, row);
    }
    Ok(())
}

fn main() -> Result<(), SiError> {
    let mut args = std::env::args().skip(1);
    let surface = args.next().ok_or_else(|| {
        SiError::value("usage: symplectic_shoot_counts proton|cbe INTEGRATOR half|auto")
    })?;
    let method = integrator(
        &args
            .next()
            .ok_or_else(|| SiError::value("missing integrator"))?,
    )?;
    let symmetry = match args
        .next()
        .ok_or_else(|| SiError::value("missing symmetry"))?
        .as_str()
    {
        "half" => QuarterSymmetry::HalfPeriod,
        "auto" => QuarterSymmetry::Auto,
        other => return Err(SiError::value(format!("unknown symmetry {other}"))),
    };
    if args.next().is_some() {
        return Err(SiError::value("unexpected argument"));
    }
    match surface.as_str() {
        "proton" => proton(method, symmetry),
        "cbe" => cbe(method, symmetry),
        other => Err(SiError::value(format!("unknown surface {other}"))),
    }
}
