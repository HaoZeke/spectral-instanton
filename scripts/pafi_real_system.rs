use std::env;
use std::fs;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Mutex;

use ndarray::{Array1, Array2, ArrayView1};
use rgflux::engine::native::{NativeConfig, NativeEngine};
use rgflux::engine::{DynamicsEngine, ForceSurface, ThermostatConfig};
use rgflux::pafi::{pafi_profile, PafiConfig};
use rgflux::FluxError;
use rgpot_core::engine::{EnginePotential, EngineRequest};

const KB_HARTREE_PER_KELVIN: f64 = 3.166_811_563_455_607e-6;
const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;
const HARTREE_TO_EV: f64 = 27.211_386_245_988;
const POTLIBC_CONFIG_MAGIC: u32 = 0x504f_544c;
const POTLIBC_CONFIG_VERSION: u32 = 1;
const POTLIBC_SURFACE_ID_CAPACITY: usize = 128;

struct ServerProcess {
    _child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
}

struct ServerSurface {
    process: Mutex<ServerProcess>,
    dof: usize,
}

impl ServerSurface {
    fn launch(command: &str, args: &[String], dof: usize) -> Result<Self, FluxError> {
        let mut child = Command::new(command)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|error| FluxError::Surface(format!("start force server: {error}")))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| FluxError::Surface("force server has no stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| FluxError::Surface("force server has no stdout".into()))?;
        Ok(Self {
            process: Mutex::new(ServerProcess {
                _child: child,
                stdin: BufWriter::new(stdin),
                stdout: BufReader::new(stdout),
            }),
            dof,
        })
    }
}

impl ForceSurface for ServerSurface {
    fn energy_and_forces(
        &self,
        positions: ArrayView1<'_, f64>,
        cell: Option<&[f64; 9]>,
    ) -> Result<(f64, Array1<f64>), FluxError> {
        if cell.is_some() {
            return Err(FluxError::Surface(
                "the force-server surface is non-periodic".into(),
            ));
        }
        if positions.len() != self.dof {
            return Err(FluxError::Shape {
                expected: self.dof,
                got: positions.len(),
                context: "force-server positions",
            });
        }
        let mut process = self
            .process
            .lock()
            .map_err(|_| FluxError::Surface("force-server lock poisoned".into()))?;
        for (index, value) in positions.iter().enumerate() {
            if index > 0 {
                write!(process.stdin, " ")
                    .map_err(|error| FluxError::Surface(format!("write force server: {error}")))?;
            }
            write!(process.stdin, "{value:.17e}")
                .map_err(|error| FluxError::Surface(format!("write force server: {error}")))?;
        }
        writeln!(process.stdin)
            .and_then(|_| process.stdin.flush())
            .map_err(|error| FluxError::Surface(format!("flush force server: {error}")))?;

        let mut line = String::new();
        process
            .stdout
            .read_line(&mut line)
            .map_err(|error| FluxError::Surface(format!("read force server: {error}")))?;
        let values: Result<Vec<f64>, _> = line.split_whitespace().map(str::parse).collect();
        let values =
            values.map_err(|_| FluxError::Surface("force server returned a non-number".into()))?;
        if values.len() != self.dof + 1 {
            return Err(FluxError::Shape {
                expected: self.dof + 1,
                got: values.len(),
                context: "force-server result",
            });
        }
        Ok((values[0], Array1::from_vec(values[1..].to_vec())))
    }
}

#[repr(C)]
struct PotlibcConfig {
    magic: u32,
    version: u32,
    atom_count: u64,
    surface_id: [u8; POTLIBC_SURFACE_ID_CAPACITY],
}

struct EngineSurface {
    engine: Mutex<EnginePotential>,
    atomic_numbers: Vec<i32>,
}

impl EngineSurface {
    fn load(library: &str, surface_id: &str, atomic_numbers: Vec<i32>) -> Result<Self, FluxError> {
        if surface_id.len() >= POTLIBC_SURFACE_ID_CAPACITY {
            return Err(FluxError::Surface("POTLIB surface id is too long".into()));
        }
        let mut id = [0_u8; POTLIBC_SURFACE_ID_CAPACITY];
        id[..surface_id.len()].copy_from_slice(surface_id.as_bytes());
        let config = PotlibcConfig {
            magic: POTLIBC_CONFIG_MAGIC,
            version: POTLIBC_CONFIG_VERSION,
            atom_count: 0,
            surface_id: id,
        };
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&config as *const PotlibcConfig).cast::<u8>(),
                std::mem::size_of::<PotlibcConfig>(),
            )
        };
        let engine = unsafe { EnginePotential::load(Path::new(library), bytes) }
            .map_err(|error| FluxError::Surface(format!("load POTLIB engine: {error}")))?;
        Ok(Self {
            engine: Mutex::new(engine),
            atomic_numbers,
        })
    }
}

impl ForceSurface for EngineSurface {
    fn energy_and_forces(
        &self,
        positions: ArrayView1<'_, f64>,
        cell: Option<&[f64; 9]>,
    ) -> Result<(f64, Array1<f64>), FluxError> {
        let expected = 3 * self.atomic_numbers.len();
        if positions.len() != expected {
            return Err(FluxError::Shape {
                expected,
                got: positions.len(),
                context: "POTLIB engine positions",
            });
        }
        let positions: Vec<f64> = positions
            .iter()
            .map(|value| value * BOHR_TO_ANGSTROM)
            .collect();
        let default_cell = [100.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 100.0];
        let converted_cell;
        let box_matrix = match cell {
            Some(source) => {
                converted_cell = source.map(|value| value * BOHR_TO_ANGSTROM);
                &converted_cell
            }
            None => &default_cell,
        };
        let request = EngineRequest {
            positions: &positions,
            atomic_numbers: &self.atomic_numbers,
            box_matrix,
        };
        let result = self
            .engine
            .lock()
            .map_err(|_| FluxError::Surface("POTLIB engine lock poisoned".into()))?
            .force(&request)
            .map_err(|error| FluxError::Surface(format!("POTLIB engine force: {error}")))?;
        let forces = result
            .forces
            .into_iter()
            .map(|value| value * BOHR_TO_ANGSTROM / HARTREE_TO_EV)
            .collect();
        Ok((result.energy / HARTREE_TO_EV, Array1::from_vec(forces)))
    }
}

enum SurfaceBackend {
    Server(ServerSurface),
    Engine(EngineSurface),
}

impl ForceSurface for SurfaceBackend {
    fn energy_and_forces(
        &self,
        positions: ArrayView1<'_, f64>,
        cell: Option<&[f64; 9]>,
    ) -> Result<(f64, Array1<f64>), FluxError> {
        match self {
            Self::Server(surface) => surface.energy_and_forces(positions, cell),
            Self::Engine(surface) => surface.energy_and_forces(positions, cell),
        }
    }
}

fn required(name: &str) -> Result<String, FluxError> {
    let args: Vec<String> = env::args().collect();
    args.iter()
        .position(|arg| arg == name)
        .and_then(|index| args.get(index + 1))
        .cloned()
        .ok_or_else(|| FluxError::Surface(format!("{name} is required")))
}

fn optional(name: &str) -> Option<String> {
    let args: Vec<String> = env::args().collect();
    args.iter()
        .position(|arg| arg == name)
        .and_then(|index| args.get(index + 1))
        .cloned()
}

fn optional_usize(name: &str, default: usize) -> Result<usize, FluxError> {
    let args: Vec<String> = env::args().collect();
    match args
        .iter()
        .position(|arg| arg == name)
        .and_then(|index| args.get(index + 1))
    {
        Some(value) => value
            .parse()
            .map_err(|_| FluxError::Surface(format!("{name} is not an integer"))),
        None => Ok(default),
    }
}

fn optional_u64(name: &str, default: u64) -> Result<u64, FluxError> {
    let args: Vec<String> = env::args().collect();
    match args
        .iter()
        .position(|arg| arg == name)
        .and_then(|index| args.get(index + 1))
    {
        Some(value) => value
            .parse()
            .map_err(|_| FluxError::Surface(format!("{name} is not an integer"))),
        None => Ok(default),
    }
}

fn read_path(path: &str) -> Result<(Array1<f64>, Array2<f64>), FluxError> {
    let text = fs::read_to_string(path)
        .map_err(|error| FluxError::Surface(format!("read path input: {error}")))?;
    let mut lines = text.lines();
    let masses: Vec<f64> = lines
        .next()
        .ok_or(FluxError::EmptyInput("path input masses"))?
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<_, _>>()
        .map_err(|_| FluxError::Surface("path input has a non-numeric mass".into()))?;
    let mut coordinates = Vec::new();
    let mut rows = 0;
    for line in lines {
        let row: Vec<f64> = line
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<_, _>>()
            .map_err(|_| FluxError::Surface("path input has a non-numeric coordinate".into()))?;
        if row.len() != masses.len() {
            return Err(FluxError::Shape {
                expected: masses.len(),
                got: row.len(),
                context: "path input image",
            });
        }
        coordinates.extend(row);
        rows += 1;
    }
    if rows < 2 {
        return Err(FluxError::EmptyInput("path input images"));
    }
    let images = Array2::from_shape_vec((rows, masses.len()), coordinates)
        .map_err(|_| FluxError::Surface("path input shape failed".into()))?;
    Ok((Array1::from_vec(masses), images))
}

fn run() -> Result<(), FluxError> {
    let temperature: f64 = required("--temperature")?
        .parse()
        .map_err(|_| FluxError::Surface("--temperature is not numeric".into()))?;
    let path_file = required("--path")?;
    let burn_in = optional_usize("--burn-in", 20_000)?;
    let samples = optional_usize("--samples", 80_000)?;
    let seed = optional_u64("--seed", 0x5041_4649)?;
    let (masses, images) = read_path(&path_file)?;

    let surface = match optional("--engine-library") {
        Some(library) => {
            let surface_id = required("--surface-id")?;
            let atomic_numbers = required("--atomic-numbers")?
                .split(',')
                .map(str::parse)
                .collect::<Result<Vec<i32>, _>>()
                .map_err(|_| FluxError::Surface("--atomic-numbers is invalid".into()))?;
            SurfaceBackend::Engine(EngineSurface::load(&library, &surface_id, atomic_numbers)?)
        }
        None => {
            let command = required("--server-command")?;
            let server_args = required("--server-args")?
                .split('\u{1f}')
                .map(str::to_owned)
                .collect::<Vec<_>>();
            SurfaceBackend::Server(ServerSurface::launch(&command, &server_args, masses.len())?)
        }
    };
    let thermostat = ThermostatConfig::default()
        .with_gamma(0.02)
        .with_temperature(temperature)
        .with_boltzmann(KB_HARTREE_PER_KELVIN);
    let native = NativeConfig::default()
        .with_masses(masses)
        .with_thermostat(thermostat)
        .with_seed(seed);
    let mut engine = NativeEngine::new(surface, native)?;
    let config = PafiConfig::default()
        .with_planes(images.nrows())
        .with_burn_in_steps(burn_in)
        .with_sample_steps(samples)
        .with_time_step(0.5)
        .with_seed(seed);
    let profile = pafi_profile(&mut engine, images.view(), &config)?;

    let mut potential = Vec::with_capacity(images.nrows());
    for image in images.rows() {
        engine.set_positions(image)?;
        potential.push(engine.energy_and_forces()?.0);
    }
    let beta = 1.0 / (KB_HARTREE_PER_KELVIN * temperature);
    let potential_zero = potential[0];
    let delta_transverse: Vec<f64> = profile
        .free_energy
        .iter()
        .zip(&potential)
        .map(|(free, energy)| free - (energy - potential_zero))
        .collect();
    let reference = delta_transverse[0];
    let amplitudes: Vec<f64> = delta_transverse
        .iter()
        .map(|delta| (-0.5 * beta * (delta - reference)).exp())
        .collect();
    let envelope_min = amplitudes.iter().copied().fold(f64::INFINITY, f64::min);
    let envelope_max = amplitudes.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let dividing = profile.dividing_index;
    let prefactor_log_correction = -beta * delta_transverse[dividing];

    println!(
        "summary\t{temperature:.8}\t{}\t{burn_in}\t{samples}\t{seed}\t{:.17e}\t{:.17e}\t{dividing}\t{prefactor_log_correction:.17e}\t{envelope_min:.17e}\t{envelope_max:.17e}",
        images.nrows(),
        profile.barrier,
        profile.barrier_error,
    );
    for index in 0..images.nrows() {
        println!(
            "plane\t{temperature:.8}\t{index}\t{:.17e}\t{:.17e}\t{:.17e}\t{:.17e}\t{:.17e}",
            profile.arc_lengths[index],
            potential[index] - potential_zero,
            profile.free_energy[index],
            profile.standard_error[index],
            delta_transverse[index],
        );
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("real-system PAFI: {error}");
        std::process::exit(1);
    }
}
