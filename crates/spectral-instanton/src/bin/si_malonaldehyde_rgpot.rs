//! Malonaldehyde validation driver for rgpot's generic XTB engine.

#[path = "common/cpmd.rs"]
mod cpmd;

use std::env;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use cpmd::{atomic_number, load_f64, read_con, Con, AMU_TO_AU};
use rgpot_core::engine::{EnginePotential, EngineRequest};
use spectral_instanton::units::{ANGSTROM_TO_BOHR, EV_TO_HARTREE};
use spectral_instanton::{
    cold_ln_kappa_with_preconditioner, cold_ln_kappa_with_symmetry, ColdOptions,
    ColdPreconditioner, ColdSystem, QuarterSymmetry, RgpotGate, SiError, KB_DEFAULT,
};

const ARCHIVE_KAPPA_100K: f64 = 726.298_992_530_546;
const ARCHIVE_LN_KAPPA_100K: f64 = 6.587_961_766_090_75;
const ARCHIVE_TEMPERATURE_K: f64 = 100.0;
const RICHARDSON_STEP_BOHR: f64 = 5.0e-3;
const GENERIC_ROTATION: [[f64; 3]; 3] = [
    [-2.0 / 3.0, 2.0 / 15.0, 11.0 / 15.0],
    [2.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0],
    [1.0 / 3.0, 14.0 / 15.0, 2.0 / 15.0],
];

struct Station {
    coordinates: Vec<f64>,
    atomic_numbers: Vec<i32>,
    masses: Vec<f64>,
}

struct EngineHost {
    engine: EnginePotential,
    atomic_numbers: Vec<i32>,
    cell: [f64; 9],
    force_calls: u64,
    hvps: u64,
}

impl EngineHost {
    fn one(&mut self, coordinates: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        require_finite_slice(coordinates, "malonaldehyde geometry")?;
        let mut positions = vec![0.0; coordinates.len()];
        for (source, target) in coordinates
            .chunks_exact(3)
            .zip(positions.chunks_exact_mut(3))
        {
            for row in 0..3 {
                let rotated = finite_sum(
                    (0..3).map(|column| GENERIC_ROTATION[row][column] * source[column]),
                    "malonaldehyde rotated geometry",
                )?;
                target[row] = require_finite(rotated / ANGSTROM_TO_BOHR, "malonaldehyde position")?;
            }
        }
        let request = EngineRequest {
            positions: &positions,
            atomic_numbers: &self.atomic_numbers,
            box_matrix: &self.cell,
        };
        let result = self
            .engine
            .force(&request)
            .map_err(|error| SiError::runtime(format!("rgpot engine force: {error}")))?;
        self.force_calls += 1;
        require_finite(result.energy, "rgpot energy")?;
        require_finite_slice(&result.forces, "rgpot force")?;
        let mut gradient = vec![0.0; coordinates.len()];
        for (source, target) in result
            .forces
            .chunks_exact(3)
            .zip(gradient.chunks_exact_mut(3))
        {
            for column in 0..3 {
                let force = finite_sum(
                    (0..3).map(|row| GENERIC_ROTATION[row][column] * source[row]),
                    "malonaldehyde rotated force",
                )?;
                target[column] = require_finite(
                    -force * EV_TO_HARTREE / ANGSTROM_TO_BOHR,
                    "malonaldehyde gradient",
                )?;
            }
        }
        let energy = require_finite(result.energy * EV_TO_HARTREE, "malonaldehyde energy")?;
        Ok((energy, gradient))
    }

    fn product(&mut self, x: &[f64], direction: &[f64]) -> Result<Vec<f64>, SiError> {
        let Some((plus, minus, scale)) = normalized_stencil(x, direction, RICHARDSON_STEP_BOHR)?
        else {
            return Ok(vec![0.0; x.len()]);
        };
        let Some((wide_plus, wide_minus, wide_scale)) =
            normalized_stencil(x, direction, 2.0 * RICHARDSON_STEP_BOHR)?
        else {
            return Ok(vec![0.0; x.len()]);
        };
        let (_, plus_gradient) = self.one(&plus)?;
        let (_, minus_gradient) = self.one(&minus)?;
        let (_, wide_plus_gradient) = self.one(&wide_plus)?;
        let (_, wide_minus_gradient) = self.one(&wide_minus)?;
        self.hvps += 1;
        let mut product = Vec::with_capacity(plus_gradient.len());
        for ((plus_value, minus_value), (wide_plus_value, wide_minus_value)) in plus_gradient
            .iter()
            .zip(minus_gradient)
            .zip(wide_plus_gradient.iter().zip(wide_minus_gradient))
        {
            let narrow = require_finite(
                (plus_value - minus_value) * scale,
                "malonaldehyde narrow difference",
            )?;
            let wide = require_finite(
                (wide_plus_value - wide_minus_value) * wide_scale,
                "malonaldehyde wide difference",
            )?;
            product.push(require_finite(
                (4.0 * narrow - wide) / 3.0,
                "malonaldehyde HVP",
            )?);
        }
        Ok(product)
    }
}

fn require_finite(value: f64, what: &'static str) -> Result<f64, SiError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(SiError::value(format!("{what} is not finite")))
    }
}

fn require_finite_slice(values: &[f64], what: &'static str) -> Result<(), SiError> {
    for value in values {
        require_finite(*value, what)?;
    }
    Ok(())
}

fn finite_sum(terms: impl IntoIterator<Item = f64>, what: &'static str) -> Result<f64, SiError> {
    let mut sum = 0.0;
    for term in terms {
        sum += require_finite(term, what)?;
        require_finite(sum, what)?;
    }
    Ok(sum)
}

fn normalized_stencil(
    x: &[f64],
    direction: &[f64],
    step: f64,
) -> Result<Option<(Vec<f64>, Vec<f64>, f64)>, SiError> {
    if x.len() != direction.len() {
        return Err(SiError::value("malonaldehyde HVP dimensions disagree"));
    }
    require_finite(step, "malonaldehyde HVP step")?;
    if !(step > 0.0) {
        return Err(SiError::value("malonaldehyde HVP step is not positive"));
    }
    require_finite_slice(x, "malonaldehyde HVP geometry")?;
    require_finite_slice(direction, "malonaldehyde HVP direction")?;
    let mut length = 0.0_f64;
    for component in direction {
        length = length.hypot(*component);
        require_finite(length, "malonaldehyde HVP direction norm")?;
    }
    if length <= f64::EPSILON {
        return Ok(None);
    }
    let mut plus = Vec::with_capacity(x.len());
    let mut minus = Vec::with_capacity(x.len());
    for (value, vector) in x.iter().zip(direction) {
        plus.push(require_finite(
            value + step * vector / length,
            "malonaldehyde HVP stencil",
        )?);
        minus.push(require_finite(
            value - step * vector / length,
            "malonaldehyde HVP stencil",
        )?);
    }
    let scale = require_finite(length / (2.0 * step), "malonaldehyde HVP scale")?;
    Ok(Some((plus, minus, scale)))
}

fn station(frame: &Con) -> Station {
    let coordinates = frame
        .positions_a
        .iter()
        .map(|value| value * ANGSTROM_TO_BOHR)
        .collect();
    let atomic_numbers = frame
        .symbols
        .iter()
        .map(|symbol| atomic_number(symbol))
        .collect();
    let mut masses = Vec::with_capacity(3 * frame.symbols.len());
    for value in &frame.masses_amu {
        let mass = value * AMU_TO_AU;
        masses.extend_from_slice(&[mass, mass, mass]);
    }
    Station {
        coordinates,
        atomic_numbers,
        masses,
    }
}

fn dense_hessian(
    gate: &mut RgpotGate<impl FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError>>,
    coordinates: &[f64],
) -> Result<Vec<f64>, SiError> {
    let dimensions = coordinates.len();
    let mut hessian = vec![0.0; dimensions * dimensions];
    for column in 0..dimensions {
        let mut direction = vec![0.0; dimensions];
        direction[column] = 1.0;
        let product = gate.hvp(coordinates, &direction)?;
        for row in 0..dimensions {
            hessian[row * dimensions + column] = product[row];
        }
    }
    Ok(hessian)
}

fn max_abs_difference(left: &[f64], right: &[f64]) -> Result<f64, SiError> {
    if left.len() != right.len() {
        return Err(SiError::value("reference and calculated arrays disagree"));
    }
    finite_max_abs(
        left.iter().zip(right).map(|(a, b)| a - b),
        "Hessian difference",
    )
}

fn finite_max_abs(
    values: impl IntoIterator<Item = f64>,
    what: &'static str,
) -> Result<f64, SiError> {
    let mut maximum = 0.0_f64;
    for value in values {
        if !value.is_finite() {
            return Err(SiError::runtime(format!("{what} is not finite")));
        }
        let magnitude = value.abs();
        if magnitude > maximum {
            maximum = magnitude;
        }
    }
    Ok(maximum)
}

fn parse_temperature_as(
    text: &str,
    not_a_number: &'static str,
    out_of_range: &'static str,
) -> Result<f64, SiError> {
    let temperature = text
        .parse::<f64>()
        .map_err(|_| SiError::value(not_a_number))?;
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(SiError::value(out_of_range));
    }
    Ok(temperature)
}

fn parse_temperature(text: &str) -> Result<f64, SiError> {
    parse_temperature_as(
        text,
        "--temperature is a number of kelvin",
        "--temperature is a finite positive number of kelvin",
    )
}

fn parse_positional_temperature(text: &str) -> Result<f64, SiError> {
    parse_temperature_as(
        text,
        "temperature must be a number",
        "temperature must be positive and finite",
    )
}

fn at_archive_temperature(temperature: f64) -> bool {
    temperature == ARCHIVE_TEMPERATURE_K
}

/// The comparison with the archived 100 K result, as the trailing fields of a
/// result line. Empty at any other temperature, where the archive has no
/// result to compare with.
fn referee_fields(temperature: f64, log_kappa: f64) -> String {
    if !at_archive_temperature(temperature) {
        return String::new();
    }
    format!(
        " referee_ln_kappa={ARCHIVE_LN_KAPPA_100K:.15} referee_gap={:.9e}",
        (log_kappa - ARCHIVE_LN_KAPPA_100K).abs()
    )
}

/// The Morse index of the orbit, as a field of a result line. Printed away
/// from the archived temperature only, where the archive has no index to
/// compare with.
fn morse_index_field(temperature: f64, index: usize) -> String {
    if at_archive_temperature(temperature) {
        return String::new();
    }
    format!(" morse_index={index}")
}

/// The Newton step count of the orbit solve, as a trailing field of a result
/// line printed away from the archived temperature only.
fn newton_steps_field(temperature: f64, steps: usize) -> String {
    if at_archive_temperature(temperature) {
        return String::new();
    }
    format!(" newton_steps={steps}")
}

#[derive(Debug)]
struct Arguments {
    engine: PathBuf,
    config: PathBuf,
    archive: Option<PathBuf>,
    route: String,
    temperature: f64,
    preconditioner: ColdPreconditioner,
}

fn parse_arguments() -> Result<Arguments, SiError> {
    parse_arguments_from(env::args().skip(1))
}

fn parse_arguments_from(mut args: impl Iterator<Item = String>) -> Result<Arguments, SiError> {
    const USAGE: &str = "usage: si-malonaldehyde-rgpot ENGINE CONFIG [ARCHIVE_ROOT|-] \
         [half|auto|both] [TEMPERATURE_K] [--temperature KELVIN] \
         [--preconditioner saddle|nodal]";
    let mut positional = Vec::new();
    let mut temperature = ARCHIVE_TEMPERATURE_K;
    let mut temperature_flag = false;
    let mut preconditioner = ColdPreconditioner::Saddle;
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--temperature" => {
                let value = args.next().ok_or_else(|| SiError::value(USAGE))?;
                temperature = parse_temperature(&value)?;
                temperature_flag = true;
            }
            "--preconditioner" => {
                let value = args.next().ok_or_else(|| SiError::value(USAGE))?;
                preconditioner = match value.as_str() {
                    "saddle" => ColdPreconditioner::Saddle,
                    "nodal" => ColdPreconditioner::NodalHessian,
                    _ => return Err(SiError::value("--preconditioner is saddle or nodal")),
                };
            }
            _ => positional.push(argument),
        }
    }
    let mut positional = positional.into_iter();
    let engine = positional.next().ok_or_else(|| SiError::value(USAGE))?;
    let config = positional
        .next()
        .ok_or_else(|| SiError::value("missing rgpot engine config"))?;
    let archive = positional.next().filter(|argument| argument != "-");
    let route = match positional.next() {
        Some(route) => route,
        None => "both".to_owned(),
    };
    if !matches!(route.as_str(), "half" | "auto" | "both") {
        return Err(SiError::value("route must be half, auto, or both"));
    }
    if preconditioner != ColdPreconditioner::Saddle && route != "half" {
        return Err(SiError::value(
            "a preconditioner other than saddle applies to the half route only",
        ));
    }
    if let Some(value) = positional.next() {
        if temperature_flag {
            return Err(SiError::value(
                "the temperature is given by --temperature or as the fifth argument, not both",
            ));
        }
        temperature = parse_positional_temperature(&value)?;
    }
    if positional.next().is_some() {
        return Err(SiError::value("unexpected argument"));
    }
    Ok(Arguments {
        engine: PathBuf::from(engine),
        config: PathBuf::from(config),
        archive: archive.map(PathBuf::from),
        route,
        temperature,
        preconditioner,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    spectral_instanton::flags::check_or_exit(spectral_instanton::flags::Accepted {
        valued: &["--preconditioner", "--temperature"],
        switches: &[],
        positional: true,
    });
    let Arguments {
        engine: engine_path,
        config: config_path,
        archive,
        route,
        temperature,
        preconditioner,
    } = parse_arguments()?;
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let minimum = station(&read_con(
        &manifest.join("testdata/malonaldehyde_minimum.con"),
    )?);
    let saddle = station(&read_con(
        &manifest.join("testdata/malonaldehyde_saddle.con"),
    )?);
    if minimum.atomic_numbers != saddle.atomic_numbers {
        return Err("minimum and saddle species disagree".into());
    }
    let config = std::fs::read(config_path)?;
    let engine = unsafe { EnginePotential::load(&engine_path, &config) }?;
    let host = Arc::new(Mutex::new(EngineHost {
        engine,
        atomic_numbers: saddle.atomic_numbers.clone(),
        cell: [0.0; 9],
        force_calls: 0,
        hvps: 0,
    }));
    let force_host = Arc::clone(&host);
    let mut gate = RgpotGate::new(move |coordinates: &[f64]| {
        force_host
            .lock()
            .map_err(|_| SiError::runtime("rgpot force lock poisoned"))?
            .one(coordinates)
    });
    let product_host = Arc::clone(&host);
    gate.set_product(move |coordinates: &[f64], direction: &[f64]| {
        product_host
            .lock()
            .map_err(|_| SiError::runtime("rgpot HVP lock poisoned"))?
            .product(coordinates, direction)
    });

    let (minimum_energy, minimum_gradient) = gate.one(&minimum.coordinates)?;
    let (saddle_energy, saddle_gradient) = gate.one(&saddle.coordinates)?;
    println!("minimum_energy_ha={minimum_energy:.15}");
    println!("saddle_energy_ha={saddle_energy:.15}");
    println!(
        "minimum_gradient_max_ha_bohr={:.9e}",
        finite_max_abs(minimum_gradient.iter().copied(), "minimum gradient")?
    );
    println!(
        "saddle_gradient_max_ha_bohr={:.9e}",
        finite_max_abs(saddle_gradient.iter().copied(), "saddle gradient")?
    );
    if let Some(archive) = archive {
        let minimum_hessian = dense_hessian(&mut gate, &minimum.coordinates)?;
        let saddle_hessian = dense_hessian(&mut gate, &saddle.coordinates)?;
        let minimum_reference = load_f64(&archive.join("data/minimum_hessian_ha_bohr2.f64"));
        let saddle_reference = load_f64(&archive.join("data/saddle_hessian_ha_bohr2.f64"));
        println!(
            "minimum_hessian_max_error={:.9e}",
            max_abs_difference(&minimum_hessian, &minimum_reference)?
        );
        println!(
            "saddle_hessian_max_error={:.9e}",
            max_abs_difference(&saddle_hessian, &saddle_reference)?
        );
    } else {
        println!("archive_hessian_comparison=skipped");
    }
    let system = ColdSystem {
        masses: &saddle.masses,
        x_ts: &saddle.coordinates,
        e_ts: saddle_energy,
        molecule: true,
        periodic: false,
    };
    let beta = 1.0 / (KB_DEFAULT * temperature);
    if matches!(route.as_str(), "half" | "both") {
        let before = {
            let guard = host
                .lock()
                .map_err(|_| SiError::runtime("rgpot count lock poisoned"))?;
            (guard.force_calls, guard.hvps)
        };
        let rate = cold_ln_kappa_with_preconditioner(
            &mut gate,
            &system,
            beta,
            ColdOptions::default(),
            preconditioner,
        );
        let after = host
            .lock()
            .map_err(|_| SiError::runtime("rgpot count lock poisoned"))?;
        println!(
            "cold_force_calls={} cold_hvps={}",
            after.force_calls - before.0,
            after.hvps - before.1
        );
        match rate {
            Ok(rate) => {
                println!(
                    "temperature_k={temperature} preconditioner={preconditioner:?} symmetry=half \
                     status=ok{} ln_kappa={:.15} log_kappa_bits={:016x} bar={:.9e} det_hvps={} \
                     newton_steps={} orbit_hvps={} hvps={} forces={} k_count={} rungs={} rejected={}",
                    morse_index_field(temperature, rate.index_one_count),
                    rate.log_kappa,
                    rate.log_kappa.to_bits(),
                    rate.bar,
                    rate.det_hvps,
                    rate.newton_steps,
                    rate.orbit_hvps,
                    rate.hvps,
                    rate.forces,
                    rate.k_count,
                    rate.rungs,
                    rate.rejected
                );
                if at_archive_temperature(temperature) {
                    let kappa = rate.log_kappa.exp();
                    println!(
                        "kappa={kappa:.12} archive={ARCHIVE_KAPPA_100K:.12} \
                         absolute_error={:.9e} referee_ln_kappa={ARCHIVE_LN_KAPPA_100K:.15} \
                         referee_gap={:.9e}",
                        (kappa - ARCHIVE_KAPPA_100K).abs(),
                        (rate.log_kappa - ARCHIVE_LN_KAPPA_100K).abs()
                    );
                }
            }
            Err(error) => println!(
                "temperature_k={temperature} preconditioner={preconditioner:?} symmetry=half \
                 status=refused error={}",
                error.to_string().replace(' ', "_")
            ),
        }
    }
    if matches!(route.as_str(), "auto" | "both") {
        let before_auto = {
            let guard = host
                .lock()
                .map_err(|_| SiError::runtime("rgpot count lock poisoned"))?;
            (guard.force_calls, guard.hvps)
        };
        let reflected = cold_ln_kappa_with_symmetry(
            &mut gate,
            &system,
            beta,
            ColdOptions::default(),
            QuarterSymmetry::Auto,
        );
        let after_auto = host
            .lock()
            .map_err(|_| SiError::runtime("rgpot count lock poisoned"))?;
        println!(
            "auto_force_calls={} auto_hvps={}",
            after_auto.force_calls - before_auto.0,
            after_auto.hvps - before_auto.1
        );
        match reflected {
            Ok(rate) => println!(
                "temperature_k={temperature} symmetry=auto status=ok{} ln_kappa={:.15} \
                 bar={:.9e} det_hvps={}{}{}",
                morse_index_field(temperature, rate.index_one_count),
                rate.log_kappa,
                rate.bar,
                rate.det_hvps,
                newton_steps_field(temperature, rate.newton_steps),
                referee_fields(temperature, rate.log_kappa)
            ),
            Err(error) => println!(
                "temperature_k={temperature} symmetry=auto status=refused error={}",
                error.to_string().replace(' ', "_")
            ),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        at_archive_temperature, morse_index_field, newton_steps_field, normalized_stencil,
        parse_arguments_from, parse_positional_temperature, parse_temperature, referee_fields,
        ARCHIVE_LN_KAPPA_100K, ARCHIVE_TEMPERATURE_K, GENERIC_ROTATION,
    };
    use spectral_instanton::ColdPreconditioner;

    fn parsed(line: &str) -> Result<super::Arguments, SiError> {
        parse_arguments_from(line.split_whitespace().map(str::to_owned))
    }
    use spectral_instanton::SiError;

    #[test]
    fn a_temperature_that_is_not_finite_and_positive_is_refused() {
        for text in [
            "NaN", "nan", "-NaN", "inf", "-inf", "infinity", "0", "-0", "0.0", "-1", "-300.5",
            "hot", "", "1e999",
        ] {
            assert!(
                matches!(parse_temperature(text), Err(SiError::Value(_))),
                "{text:?} was not refused"
            );
        }
        for (text, expected) in [("100", 100.0), ("2.5e2", 250.0), ("5e-324", 5e-324)] {
            assert!(
                matches!(parse_temperature(text), Ok(value) if value == expected),
                "{text:?}"
            );
        }
    }

    #[test]
    fn the_archive_comparison_is_printed_at_the_archive_temperature_only() {
        assert_eq!(
            referee_fields(ARCHIVE_TEMPERATURE_K, ARCHIVE_LN_KAPPA_100K),
            " referee_ln_kappa=6.587961766090750 referee_gap=0.000000000e0"
        );
        let off = referee_fields(ARCHIVE_TEMPERATURE_K, ARCHIVE_LN_KAPPA_100K + 0.25);
        assert_eq!(
            off,
            format!(
                " referee_ln_kappa=6.587961766090750 referee_gap={:.9e}",
                (ARCHIVE_LN_KAPPA_100K + 0.25 - ARCHIVE_LN_KAPPA_100K).abs()
            )
        );
        for temperature in [
            250.0,
            200.0,
            150.0,
            99.999_999_999,
            100.000_000_001,
            f64::NAN,
        ] {
            assert!(!at_archive_temperature(temperature), "{temperature}");
            assert_eq!(referee_fields(temperature, ARCHIVE_LN_KAPPA_100K), "");
        }
        assert!(at_archive_temperature(ARCHIVE_TEMPERATURE_K));
    }

    #[test]
    fn the_positional_temperature_is_refused_unless_finite_and_positive() {
        for text in [
            "NaN", "nan", "-NaN", "inf", "-inf", "infinity", "0", "-0", "0.0", "-1", "-300.5",
            "hot", "", "1e999",
        ] {
            assert!(
                matches!(parse_positional_temperature(text), Err(SiError::Value(_))),
                "{text:?} was not refused"
            );
        }
        for (text, expected) in [("100", 100.0), ("150", 150.0), ("5e-324", 5e-324)] {
            assert!(
                matches!(parse_positional_temperature(text), Ok(value) if value == expected),
                "{text:?}"
            );
        }
    }

    #[test]
    fn the_morse_index_and_newton_steps_are_printed_off_the_archive_temperature_only() {
        assert_eq!(morse_index_field(ARCHIVE_TEMPERATURE_K, 1), "");
        assert_eq!(newton_steps_field(ARCHIVE_TEMPERATURE_K, 7), "");
        for temperature in [250.0, 200.0, 150.0, 99.999_999_999, f64::NAN] {
            assert_eq!(morse_index_field(temperature, 1), " morse_index=1");
            assert_eq!(newton_steps_field(temperature, 7), " newton_steps=7");
        }
    }

    #[test]
    fn the_temperature_is_read_from_the_fifth_argument_or_the_flag_and_not_both() {
        let default = parsed("engine config").unwrap();
        assert_eq!(default.temperature, ARCHIVE_TEMPERATURE_K);
        assert_eq!(default.route, "both");
        let positional = parsed("engine config - half 150").unwrap();
        assert_eq!(positional.temperature, 150.0);
        assert_eq!(positional.route, "half");
        assert!(positional.archive.is_none());
        let flagged = parsed("engine config - half --temperature 250").unwrap();
        assert_eq!(flagged.temperature, 250.0);
        let flag_first = parsed("--temperature 200 engine config - auto").unwrap();
        assert_eq!(flag_first.temperature, 200.0);
        assert_eq!(flag_first.route, "auto");
        for line in [
            "engine config - half 150 --temperature 150",
            "engine config - half --temperature 150 150",
        ] {
            assert!(matches!(parsed(line), Err(SiError::Value(_))), "{line}");
        }
    }

    #[test]
    fn a_bad_positional_temperature_or_a_sixth_argument_is_refused() {
        for text in ["NaN", "inf", "0", "-100", "hot"] {
            let line = format!("engine config - half {text}");
            assert!(matches!(parsed(&line), Err(SiError::Value(_))), "{line}");
        }
        for line in [
            "engine config - half 150 extra",
            "engine config - sideways",
            "engine",
            "",
        ] {
            assert!(matches!(parsed(line), Err(SiError::Value(_))), "{line:?}");
        }
    }

    #[test]
    fn the_nodal_preconditioner_is_accepted_with_the_half_route_only() {
        let nodal = parsed("engine config - half --preconditioner nodal").unwrap();
        assert_eq!(nodal.preconditioner, ColdPreconditioner::NodalHessian);
        let saddle = parsed("engine config - auto --preconditioner saddle").unwrap();
        assert_eq!(saddle.preconditioner, ColdPreconditioner::Saddle);
        for line in [
            "engine config - auto --preconditioner nodal",
            "engine config - both --preconditioner nodal",
            "engine config - half --preconditioner jacobi",
            "engine config - half --preconditioner",
        ] {
            assert!(matches!(parsed(line), Err(SiError::Value(_))), "{line}");
        }
    }

    #[test]
    fn stencil_normalizes_direction_and_restores_linearity_scale() {
        let x = [1.0, -2.0];
        let (plus, minus, scale) = normalized_stencil(&x, &[3.0, 4.0], 0.01)
            .expect("valid stencil")
            .expect("nonzero direction");
        let (scaled_plus, scaled_minus, scaled_scale) = normalized_stencil(&x, &[6.0, 8.0], 0.01)
            .expect("valid scaled stencil")
            .expect("nonzero scaled direction");
        assert_eq!(plus, scaled_plus);
        assert_eq!(minus, scaled_minus);
        assert_eq!(scaled_scale, 2.0 * scale);
        let mut displacement = 0.0_f64;
        for (value, centre) in plus.iter().zip(x) {
            let gap = value - centre;
            assert!(gap.is_finite());
            displacement = displacement.hypot(gap);
            assert!(displacement.is_finite());
        }
        assert!((displacement - 0.01).abs() <= 8.0 * f64::EPSILON);
    }

    #[test]
    fn stencil_skips_twofloat_low_word_scale() {
        let x = [1.0, -2.0];
        let direction = [0.25 * f64::EPSILON, 0.0];
        assert!(normalized_stencil(&x, &direction, 0.01)
            .expect("valid low-word stencil")
            .is_none());
    }

    #[test]
    fn stencil_refuses_a_non_finite_direction() {
        let x = [1.0, -2.0];
        let direction = [f64::NAN, 0.0];
        assert!(matches!(
            normalized_stencil(&x, &direction, 0.01),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            normalized_stencil(&x, &[1.0, f64::INFINITY], 0.01),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            normalized_stencil(&[f64::NAN, 0.0], &[1.0, 0.0], 0.01),
            Err(SiError::Value(_))
        ));
    }

    #[test]
    fn generic_frame_is_a_proper_rotation() {
        for left in 0..3 {
            for right in 0..3 {
                let mut dot = 0.0_f64;
                for column in 0..3 {
                    let term = GENERIC_ROTATION[left][column] * GENERIC_ROTATION[right][column];
                    assert!(term.is_finite());
                    dot += term;
                    assert!(dot.is_finite());
                }
                let expected = if left == right { 1.0 } else { 0.0 };
                assert!((dot - expected).abs() <= 8.0 * f64::EPSILON);
            }
        }
        let determinant = GENERIC_ROTATION[0][0]
            * (GENERIC_ROTATION[1][1] * GENERIC_ROTATION[2][2]
                - GENERIC_ROTATION[1][2] * GENERIC_ROTATION[2][1])
            - GENERIC_ROTATION[0][1]
                * (GENERIC_ROTATION[1][0] * GENERIC_ROTATION[2][2]
                    - GENERIC_ROTATION[1][2] * GENERIC_ROTATION[2][0])
            + GENERIC_ROTATION[0][2]
                * (GENERIC_ROTATION[1][0] * GENERIC_ROTATION[2][1]
                    - GENERIC_ROTATION[1][1] * GENERIC_ROTATION[2][0]);
        assert!(determinant.is_finite());
        assert!((determinant - 1.0).abs() <= 8.0 * f64::EPSILON);
    }
}
