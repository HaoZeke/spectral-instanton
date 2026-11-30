//! Count-only comparison of `cold_ln_kappa` and `cold_asymptotic_ladder`.

use spectral_instanton::{
    cold_asymptotic_ladder, cold_ln_kappa, coupled_masses, pre_codata_kelvin, CbePes, ColdRate,
    ColdSystem, CoupledWell, DirectionalProduct, Pes, PesDeriv, Phase, TaylorRefusal, KB_DEFAULT,
};

const TEMPERATURES: [f64; 6] = [150.0, 100.0, 50.0, 20.0, 10.0, 5.0];

fn beta(temperature: f64) -> f64 {
    1.0 / (KB_DEFAULT * pre_codata_kelvin(temperature))
}

struct Counted<P> {
    inner: P,
    forces: u64,
    hvps: u64,
    starts: Vec<(u64, u64)>,
    phase: Option<Phase>,
}

impl<P> Counted<P> {
    fn new(inner: P) -> Self {
        Self {
            inner,
            forces: 0,
            hvps: 0,
            starts: Vec::new(),
            phase: None,
        }
    }

    /// Force and product counts for one cold row, from the saddle phase
    /// that opened it to the next saddle phase, or to the end of the call
    /// for the last row.
    fn rungs(&self) -> Vec<(u64, u64)> {
        let mut marks = self.starts.clone();
        marks.push((self.forces, self.hvps));
        marks
            .windows(2)
            .map(|pair| {
                let (force_start, hvp_start) = pair[0];
                let (force_end, hvp_end) = pair[1];
                (force_end - force_start, hvp_end - hvp_start)
            })
            .collect()
    }
}

impl<P: Pes> Pes for Counted<P> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        if deriv >= 1 {
            self.forces += n_geom as u64;
        }
        if deriv >= 2 {
            self.hvps += (n_geom * n_dof) as u64;
        }
        self.inner.evaluate(xs, n_geom, n_dof, deriv)
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, spectral_instanton::SiError> {
        self.hvps += 1;
        self.inner.product(x, v)
    }

    fn directional(
        &mut self,
        x: &[f64],
        v: &[f64],
    ) -> Result<DirectionalProduct, spectral_instanton::SiError> {
        self.hvps += 1;
        self.inner.directional(x, v)
    }

    fn has_directional_second_derivative(&self) -> bool {
        self.inner.has_directional_second_derivative()
    }

    fn taylor_jet(
        &mut self,
        x: &[f64],
        v: &[f64],
        order: usize,
    ) -> Result<Vec<maryada::Interval>, TaylorRefusal> {
        self.inner.taylor_jet(x, v, order)
    }

    fn set_phase(&mut self, phase: Phase) {
        if phase == Phase::Saddle && self.phase != Some(Phase::Saddle) {
            self.starts.push((self.forces, self.hvps));
        }
        self.phase = Some(phase);
        self.inner.set_phase(phase);
    }
}

fn energy(deriv: &PesDeriv) -> Result<f64, String> {
    deriv
        .energy
        .first()
        .copied()
        .ok_or_else(|| "the saddle evaluation returned no energy".to_string())
}

fn row(route: &str, temperature: f64, rate: &ColdRate, forces: u64, hvps: u64) {
    println!(
        "{route},{temperature:.0},{:.17e},{:.8e},{},{},{},{},{},{},{}",
        rate.log_kappa,
        rate.bar,
        forces,
        hvps,
        rate.orbit_hvps,
        rate.det_hvps,
        rate.k_count,
        rate.newton_steps,
        rate.index_one_count,
    );
    let _ = std::io::Write::flush(&mut std::io::stdout());
}

fn refused(route: &str, temperature: f64, error: &str) {
    println!("{route},{temperature:.0},REFUSED,{error}");
    let _ = std::io::Write::flush(&mut std::io::stdout());
}

fn proton_system<'a>(masses: &'a [f64], x_ts: &'a [f64], e_ts: f64) -> ColdSystem<'a> {
    ColdSystem {
        masses,
        x_ts,
        e_ts,
        molecule: false,
        periodic: false,
    }
}

fn read_le_f64(path: &std::path::Path) -> Result<Vec<f64>, String> {
    let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
    if bytes.len() % 8 != 0 {
        return Err("the saddle file is not a sequence of f64 values".to_string());
    }
    let mut values = Vec::with_capacity(bytes.len() / 8);
    for chunk in bytes.chunks_exact(8) {
        let mut word = [0u8; 8];
        word.copy_from_slice(chunk);
        values.push(f64::from_le_bytes(word));
    }
    Ok(values)
}

fn cbe_rows() -> Result<(), String> {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let library = spectral_instanton::locate_cbe_library().map_err(|error| error.to_string())?;
    let x_ts = read_le_f64(&root.join("testdata/cbe_saddle_x.f64"))?;
    let masses = spectral_instanton::cbe_masses();
    let temperatures = [150.0, 100.0];
    for temperature in temperatures {
        let mut pes = Counted::new(CbePes::open(&library).map_err(|error| format!("{error:?}"))?);
        let e_ts = energy(&pes.evaluate(&x_ts, 1, x_ts.len(), 0))?;
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: true,
            periodic: false,
        };
        match cold_ln_kappa(&mut pes, &system, beta(temperature)) {
            Ok(rate) => row("cbe-cold", temperature, &rate, pes.forces, pes.hvps),
            Err(error) => refused("cbe-cold", temperature, &format!("{error:?}")),
        }
    }

    let betas: Vec<f64> = temperatures.iter().copied().map(beta).collect();
    // Each prefix is a fresh ladder. A later refusal does not drop the rows
    // that already certified.
    for n in 1..=temperatures.len() {
        let mut pes = Counted::new(CbePes::open(&library).map_err(|error| format!("{error:?}"))?);
        let e_ts = energy(&pes.evaluate(&x_ts, 1, x_ts.len(), 0))?;
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: true,
            periodic: false,
        };
        match cold_asymptotic_ladder(&mut pes, &system, &betas[..n]) {
            Ok(rates) => {
                let counts = pes.rungs();
                let Some((forces, hvps)) = counts.get(n - 1).copied() else {
                    return Err("the CBE ladder lost a rung boundary".to_string());
                };
                let Some(rate) = rates.get(n - 1) else {
                    return Err("the CBE ladder lost a rate".to_string());
                };
                row("cbe-asymptotic", temperatures[n - 1], rate, forces, hvps);
            }
            Err(error) => {
                refused("cbe-asymptotic", temperatures[n - 1], &format!("{error:?}"));
                break;
            }
        }
    }
    Ok(())
}

fn proton_rows() -> Result<(), String> {
    let masses = coupled_masses();
    let x_ts = [0.0, 0.0];
    for temperature in TEMPERATURES {
        let mut pes = Counted::new(CoupledWell::new(1.0));
        let e_ts = energy(&pes.evaluate(&x_ts, 1, 2, 0))?;
        match cold_ln_kappa(
            &mut pes,
            &proton_system(&masses, &x_ts, e_ts),
            beta(temperature),
        ) {
            Ok(rate) => row("cold", temperature, &rate, pes.forces, pes.hvps),
            Err(error) => refused("cold", temperature, &format!("{error:?}")),
        }
    }

    let betas: Vec<f64> = TEMPERATURES.iter().copied().map(beta).collect();
    for n in 1..=TEMPERATURES.len() {
        let mut pes = Counted::new(CoupledWell::new(1.0));
        let e_ts = energy(&pes.evaluate(&x_ts, 1, 2, 0))?;
        match cold_asymptotic_ladder(&mut pes, &proton_system(&masses, &x_ts, e_ts), &betas[..n]) {
            Ok(rates) => {
                let counts = pes.rungs();
                let Some((forces, hvps)) = counts.get(n - 1).copied() else {
                    return Err("the proton ladder lost a rung boundary".to_string());
                };
                let Some(rate) = rates.get(n - 1) else {
                    return Err("the proton ladder lost a rate".to_string());
                };
                row("asymptotic", TEMPERATURES[n - 1], rate, forces, hvps);
            }
            Err(error) => {
                refused("asymptotic", TEMPERATURES[n - 1], &format!("{error:?}"));
                break;
            }
        }
    }
    Ok(())
}

fn main() -> Result<(), String> {
    println!(
        "route,temperature_K,ln_kappa,bar,forces,hvps,orbit_hvps,det_hvps,cosines,newton,index"
    );
    match std::env::args().nth(1).as_deref() {
        Some("cbe") => cbe_rows(),
        Some("proton") | None => proton_rows(),
        Some(other) => Err(format!("unknown selection {other}")),
    }
}
