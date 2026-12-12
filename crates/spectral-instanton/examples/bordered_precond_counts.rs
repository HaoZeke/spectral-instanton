//! Hessian-product counts of the cold orbit with and without the anchor
//! block preconditioner on the bordered corrector.
//!
//! Anchors are the saddle and the minima reached by L-BFGS from the saddle
//! displaced along its unstable mode by the rgsaddle escape step, each with
//! a central-difference Hessian. Every variant solves the same orbit to the
//! same Newton targets. One CSV row per run goes to stdout; the first repeat
//! of each run writes its per-iteration telemetry to `<dir>/<row>.tsv`.
//!
//! `bordered_precond_counts <proton|cbe> <kelvin,...> <repeats> <step> <dir> [variant,...]`

use std::cell::RefCell;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use spectral_instanton::{
    cbe_masses, central_difference_hessian, cold_ln_kappa_with_solver, coupled_masses, lowest_mode,
    relax_minimum, Anchor, AnchorBlockPreconditioner, AnchorRule, BorderedIteration,
    BorderedSolver, CbePes, ColdOptions, ColdRate, ColdSystem, CoupledWell, EisenstatWalker,
    ExternalMotion, Forcing, Pes, Restart, RgpotGate, SiError, KB_DEFAULT,
};

fn read_f64(path: &Path) -> Result<Vec<f64>, SiError> {
    let bytes = std::fs::read(path).map_err(|e| SiError::runtime(e.to_string()))?;
    if bytes.len() % 8 != 0 {
        return Err(SiError::value("the saddle file is not a sequence of f64"));
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|chunk| {
            let mut a = [0u8; 8];
            a.copy_from_slice(chunk);
            f64::from_le_bytes(a)
        })
        .collect())
}

trait Surface: Pes + Send + Sized + 'static {
    fn open() -> Result<Self, SiError>;
}

impl Surface for CoupledWell {
    fn open() -> Result<Self, SiError> {
        Ok(CoupledWell::new(1.0))
    }
}

impl Surface for CbePes {
    fn open() -> Result<Self, SiError> {
        CbePes::open_located()
    }
}

struct Setup {
    masses: Vec<f64>,
    x_ts: Vec<f64>,
    molecule: bool,
}

fn energy_gradient<P: Pes>(pes: &mut P, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
    let out = pes.evaluate(x, 1, x.len(), 1);
    let gradient = out
        .gradient
        .ok_or_else(|| SiError::runtime("no gradient"))?;
    Ok((out.energy[0], gradient))
}

fn locked<S>(surface: &Mutex<S>) -> Result<std::sync::MutexGuard<'_, S>, SiError> {
    surface
        .lock()
        .map_err(|_| SiError::runtime("the surface lock is poisoned"))
}

/// Saddle and minima anchors, with what they cost in gradients.
///
/// The gate's gradient and product share one surface handle: libcbe refuses
/// a second live handle.
fn anchors<S: Surface>(setup: &Setup, step: f64) -> Result<(Vec<Anchor>, u64), SiError> {
    let gradients = Arc::new(AtomicU64::new(0));
    let counter = gradients.clone();
    let shared = Arc::new(Mutex::new(S::open()?));
    let surface = Arc::clone(&shared);
    let mut gate = RgpotGate::new(move |x: &[f64]| {
        counter.fetch_add(1, Ordering::Relaxed);
        energy_gradient(&mut *locked(&surface)?, x)
    });
    let curvature = Arc::clone(&shared);
    gate.set_product(move |x: &[f64], v: &[f64]| locked(&curvature)?.product(x, v));
    let (mut gate, mode, curvature) = lowest_mode(gate, &setup.x_ts)?;
    eprintln!(
        "saddle lowest curvature {curvature:.6e}, {} Hessian products to find it",
        gate.product_calls()
    );
    let escape = rgsaddle_escape();
    let motion = if setup.molecule {
        ExternalMotion::Molecule { linear: false }
    } else {
        ExternalMotion::None
    };
    let mut geometries = vec![setup.x_ts.clone()];
    for sign in [1.0, -1.0] {
        let start: Vec<f64> = setup
            .x_ts
            .iter()
            .zip(&mode)
            .map(|(x, m)| x + sign * escape * m)
            .collect();
        let (returned, x, report, _) = relax_minimum(gate, &start, motion)?;
        gate = returned;
        let distance: f64 = x
            .iter()
            .zip(&setup.x_ts)
            .zip(&setup.masses)
            .map(|((a, b), m)| m * (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        eprintln!(
            "minimum {sign:+}: energy {:.10e} grad {:.3e} steps {} mass-weighted distance from saddle {distance:.6e}",
            report.value, report.grad_norm, report.steps
        );
        geometries.push(x);
    }
    drop(gate);
    let relax = gradients.load(Ordering::Relaxed);
    let mut pes = locked(&shared)?;
    let mut out = Vec::new();
    for x in geometries {
        let hessian = central_difference_hessian(&mut *pes, &x, step)?;
        out.push(Anchor {
            geometry: x,
            hessian,
        });
    }
    let fd = 2 * setup.x_ts.len() as u64 * out.len() as u64;
    eprintln!("anchor gradients: relaxation {relax}, differences {fd}");
    Ok((out, relax + fd))
}

fn rgsaddle_escape() -> f64 {
    rgsaddle::IndexCheck::first_order().escape
}

#[derive(Default, Clone)]
struct Tally {
    events: Vec<BorderedIteration>,
}

impl Tally {
    /// `(bordered runs, Arnoldi steps, Hessian products inside the runs)`.
    fn summary(&self) -> (usize, usize, u64) {
        let mut runs = 0usize;
        let mut steps = 0usize;
        let mut products = 0u64;
        let mut start: Option<&BorderedIteration> = None;
        for (i, e) in self.events.iter().enumerate() {
            if e.iteration == 0 {
                start = Some(e);
                runs += 1;
            }
            let last = self.events.get(i + 1).is_none_or(|n| n.iteration == 0);
            if last {
                steps += e.iteration;
                if let Some(s) = start {
                    products += e.hvps - s.hvps;
                }
            }
        }
        (runs, steps, products)
    }
}

fn run<S: Surface>(
    setup: &Setup,
    kelvin: f64,
    variant: &str,
    anchors: &[Anchor],
) -> Result<(Result<ColdRate, SiError>, Tally, f64), SiError> {
    let mut pes = S::open()?;
    let e_ts = pes.evaluate(&setup.x_ts, 1, setup.x_ts.len(), 0).energy[0];
    let system = ColdSystem {
        masses: &setup.masses,
        x_ts: &setup.x_ts,
        e_ts,
        molecule: setup.molecule,
        periodic: false,
    };
    let beta = 1.0 / (KB_DEFAULT * kelvin);
    let tally = Rc::new(RefCell::new(Tally::default()));
    let sink = tally.clone();
    let observer: Box<dyn FnMut(&BorderedIteration)> =
        Box::new(move |e| sink.borrow_mut().events.push(*e));
    let mut solver = BorderedSolver {
        observer: Some(observer),
        ..BorderedSolver::default()
    };
    match variant {
        "default" => {}
        "block-nearest" => {
            solver.preconditioner = Some(Box::new(AnchorBlockPreconditioner::new(
                anchors.to_vec(),
                AnchorRule::Nearest,
            )?));
        }
        "block-interpolated" => {
            solver.preconditioner = Some(Box::new(AnchorBlockPreconditioner::new(
                anchors.to_vec(),
                AnchorRule::Interpolated,
            )?));
        }
        "block-saddle" => {
            solver.preconditioner = Some(Box::new(AnchorBlockPreconditioner::new(
                anchors[..1].to_vec(),
                AnchorRule::Nearest,
            )?));
        }
        "block-nearest-restart20" => {
            solver.preconditioner = Some(Box::new(AnchorBlockPreconditioner::new(
                anchors.to_vec(),
                AnchorRule::Nearest,
            )?));
            solver.restart = Some(Restart {
                length: 20,
                products: 2000,
                stagnation: None,
            });
        }
        "restart20" => {
            solver.restart = Some(Restart {
                length: 20,
                products: 2000,
                stagnation: None,
            })
        }
        "ew" => solver.forcing = Forcing::EisenstatWalker(EisenstatWalker::new(0.9, 2.0)?),
        other => return Err(SiError::value(format!("unknown variant {other}"))),
    }
    let started = Instant::now();
    let rate = cold_ln_kappa_with_solver(&mut pes, &system, beta, ColdOptions::default(), solver);
    let wall = started.elapsed().as_secs_f64();
    let tally = tally.borrow().clone();
    Ok((rate, tally, wall))
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}

fn write_events(path: &Path, events: &[BorderedIteration]) -> Result<(), SiError> {
    let mut file = std::fs::File::create(path).map_err(|e| SiError::runtime(e.to_string()))?;
    let mut text = String::from(
        "solve\tcorrector\tnewton_step\titeration\texact\tresidual\trelative\ttolerance\thvps\n",
    );
    for e in events {
        text.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t{:.6e}\t{:.6e}\t{:.6e}\t{}\n",
            e.solve,
            e.corrector,
            e.newton_step,
            e.iteration,
            u8::from(e.exact),
            e.residual,
            e.relative,
            e.tolerance,
            e.hvps
        ));
    }
    file.write_all(text.as_bytes())
        .map_err(|e| SiError::runtime(e.to_string()))
}

fn measure<S: Surface>(
    name: &str,
    setup: &Setup,
    kelvins: &[f64],
    repeats: usize,
    step: f64,
    dir: &Path,
    variants: &[String],
) -> Result<(), SiError> {
    let (anchors, anchor_gradients) = anchors::<S>(setup, step)?;
    println!(
        "# {name}: {} anchors, {anchor_gradients} gradients to build them, FD step {step}",
        anchors.len()
    );
    for &kelvin in kelvins {
        let mut reference: Option<f64> = None;
        for variant in variants {
            let mut walls = Vec::with_capacity(repeats);
            let mut first: Option<(Result<ColdRate, SiError>, Tally)> = None;
            for repeat in 0..repeats {
                let (rate, tally, wall) = run::<S>(setup, kelvin, variant, &anchors)?;
                walls.push(wall);
                if repeat == 0 {
                    write_events(
                        &dir.join(format!("{name}-{kelvin}K-{variant}.tsv")),
                        &tally.events,
                    )?;
                    first = Some((rate, tally));
                } else if let (Some((Ok(a), _)), Ok(b)) = (&first, &rate) {
                    if a.log_kappa.to_bits() != b.log_kappa.to_bits() || a.hvps != b.hvps {
                        return Err(SiError::runtime("a repeat changed the result"));
                    }
                }
            }
            let wall = median(&mut walls);
            let (rate, tally) = first.ok_or_else(|| SiError::runtime("no repeat ran"))?;
            let (runs, steps, products) = tally.summary();
            match rate {
                Ok(rate) => {
                    if variant == "default" {
                        reference = Some(rate.log_kappa);
                    }
                    let gap = reference.map_or(String::from("none"), |r| {
                        format!("{:.3e}", (rate.log_kappa - r).abs())
                    });
                    println!(
                        "{name},{kelvin},{variant},ok,{:.15e},{gap},{:.3e},{},{},{},{},{},{},{},{:.3e},{wall:.4},{repeats}",
                        rate.log_kappa,
                        rate.bar,
                        rate.orbit_hvps,
                        products,
                        runs,
                        steps,
                        rate.forces,
                        rate.newton_steps,
                        rate.k_count,
                        rate.residual_norm,
                    );
                }
                Err(error) => {
                    let message = error.to_string().replace(',', ";");
                    println!("{name},{kelvin},{variant},error,{message},,,,{products},{runs},{steps},,,,,{wall:.4},{repeats}");
                }
            }
        }
    }
    Ok(())
}

fn main() -> Result<(), SiError> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 6 {
        return Err(SiError::value("usage: bordered_precond_counts <proton|cbe> <kelvin,...> <repeats> <step> <dir> [variant,...]"));
    }
    let kelvins: Vec<f64> = args[2]
        .split(',')
        .map(|k| k.parse().expect("kelvin"))
        .collect();
    let repeats: usize = args[3].parse().expect("repeats");
    let step: f64 = args[4].parse().expect("step");
    let dir = PathBuf::from(&args[5]);
    std::fs::create_dir_all(&dir).map_err(|e| SiError::runtime(e.to_string()))?;
    let variants: Vec<String> = args
        .get(6)
        .map(|v| v.split(',').map(String::from).collect())
        .unwrap_or_else(|| {
            vec![
                "default".into(),
                "block-nearest".into(),
                "block-interpolated".into(),
            ]
        });
    if variants.first().map(String::as_str) != Some("default") {
        return Err(SiError::value("the first variant is the default reference"));
    }
    println!(
        "surface,kelvin,variant,status,ln_kappa,gap_to_default,bar,orbit_hvps,bordered_hvps,bordered_runs,arnoldi_steps,forces,newton_steps,k_count,residual,wall_median_s,repeats"
    );
    match args[1].as_str() {
        "proton" => {
            let setup = Setup {
                masses: coupled_masses(),
                x_ts: vec![0.0, 0.0],
                molecule: false,
            };
            measure::<CoupledWell>("proton", &setup, &kelvins, repeats, step, &dir, &variants)
        }
        "cbe" => {
            let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            let x_ts = read_f64(&root.join("testdata/cbe_saddle_x.f64"))?;
            let setup = Setup {
                masses: cbe_masses(),
                x_ts,
                molecule: true,
            };
            measure::<CbePes>("cbe", &setup, &kelvins, repeats, step, &dir, &variants)
        }
        other => Err(SiError::value(format!("unknown surface {other}"))),
    }
}
