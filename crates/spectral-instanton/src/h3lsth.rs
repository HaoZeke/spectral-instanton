//! Collinear H + H2 cold rate on the LSTH surface, through rgpot only.
//!
//! The surface is the potlibc catalog id `h3lsth`, loaded by
//! `rgpot_core::engine::PotlibcConfig` and `EnginePotential`. The engine
//! speaks angstrom and eV and returns an analytic Hessian-vector product.
//! This module converts those calls into the hartree and bohr units the
//! cold rate already uses.
//!
//! Truhlar and Horowitz, J. Chem. Phys. 68, 2466 (1978), fit the
//! Liu-Siegbahn ab initio points (Siegbahn and Liu, J. Chem. Phys. 68,
//! 2457 (1978)). Their collinear saddle is symmetric, with each bond about
//! 1.757 bohr and a classical barrier about 9.80 kcal/mol above H + H2.

use crate::error::SiError;
use crate::pes::{DirectionalProduct, Pes, PesDeriv};
use crate::spectral::{self, KB_DEFAULT};
use crate::units::{BOHR_TO_ANGSTROM, EV_TO_HARTREE};

use rgpot_core::engine::{EnginePotential, EngineRequest, PotlibcConfig};

const N_DOF: usize = 9;
const ATOMS: [i32; 3] = [1, 1, 1];
const CELL: [f64; 9] = [80.0, 0.0, 0.0, 0.0, 80.0, 0.0, 0.0, 0.0, 80.0];
/// NIST conversion, 1 hartree = 627.509474 kcal/mol.
const KCAL_PER_HARTREE: f64 = 627.509474;
/// Symmetric LSTH saddle bond from Truhlar and Horowitz (1978).
const LITERATURE_BOND_BOHR: f64 = 1.757;
/// Classical LSTH barrier from Truhlar and Horowitz (1978).
const LITERATURE_BARRIER_KCAL: f64 = 9.80;

struct LsthH3 {
    engine: EnginePotential,
}

impl LsthH3 {
    fn open(library: &std::path::Path) -> Result<Self, SiError> {
        let config = PotlibcConfig::new("h3lsth", 0)
            .map_err(|error| SiError::value(format!("potlibc config for h3lsth: {error}")))?;
        // SAFETY: `library` is the rgpot potlibc engine named by
        // `RGPOT_POTLIBC_ENGINE`. One test thread owns the handle, and
        // dropping it unloads the image.
        let engine = unsafe { EnginePotential::load(library, config.as_bytes()) }
            .map_err(|error| SiError::runtime(format!("load h3lsth engine: {error}")))?;
        Ok(Self { engine })
    }

    fn energy_gradient(&mut self, bohr: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let positions = to_angstrom(bohr);
        let request = EngineRequest {
            positions: &positions,
            atomic_numbers: &ATOMS,
            box_matrix: &CELL,
        };
        let evaluation = self
            .engine
            .force(&request)
            .map_err(|error| SiError::runtime(format!("h3lsth force: {error}")))?;
        let energy = evaluation.energy * EV_TO_HARTREE;
        let gradient = evaluation
            .forces
            .iter()
            .map(|force| -force * BOHR_TO_ANGSTROM * EV_TO_HARTREE)
            .collect();
        Ok((energy, gradient))
    }

    fn product_bohr(&mut self, bohr: &[f64], direction: &[f64]) -> Result<Vec<f64>, SiError> {
        let positions = to_angstrom(bohr);
        let step = to_angstrom(direction);
        let request = EngineRequest {
            positions: &positions,
            atomic_numbers: &ATOMS,
            box_matrix: &CELL,
        };
        let product = self
            .engine
            .hvp(&request, &step)
            .map_err(|error| SiError::runtime(format!("h3lsth hvp: {error}")))?;
        Ok(product
            .iter()
            .map(|component| component * BOHR_TO_ANGSTROM * EV_TO_HARTREE)
            .collect())
    }

    fn hessian(&mut self, bohr: &[f64]) -> Result<Vec<f64>, SiError> {
        let mut hessian = vec![0.0; N_DOF * N_DOF];
        for column in 0..N_DOF {
            let mut direction = [0.0; N_DOF];
            direction[column] = 1.0;
            let product = self.product_bohr(bohr, &direction)?;
            for row in 0..N_DOF {
                hessian[row * N_DOF + column] = product[row];
            }
        }
        for row in 0..N_DOF {
            for column in row + 1..N_DOF {
                let upper = hessian[row * N_DOF + column];
                let lower = hessian[column * N_DOF + row];
                let mean = 0.5 * (upper + lower);
                hessian[row * N_DOF + column] = mean;
                hessian[column * N_DOF + row] = mean;
            }
        }
        Ok(hessian)
    }
}

impl Pes for LsthH3 {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let mut energy = Vec::with_capacity(n_geom);
        let mut gradient = if deriv >= 1 {
            Some(Vec::with_capacity(n_geom * n_dof))
        } else {
            None
        };
        let mut hessian = if deriv >= 2 {
            Some(Vec::with_capacity(n_geom * n_dof * n_dof))
        } else {
            None
        };
        for geometry in 0..n_geom {
            let point = &xs[geometry * n_dof..(geometry + 1) * n_dof];
            let (value, slope) = self
                .energy_gradient(point)
                .expect("h3lsth energy and gradient");
            energy.push(value);
            if let Some(slot) = gradient.as_mut() {
                slot.extend_from_slice(&slope);
            }
            if let Some(slot) = hessian.as_mut() {
                let second = self.hessian(point).expect("h3lsth hessian");
                slot.extend_from_slice(&second);
            }
        }
        PesDeriv {
            energy,
            gradient,
            hessian,
        }
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        let value = self.product_bohr(x, v)?;
        let mut scale = 1.0;
        for component in &value {
            if component.abs() > scale {
                scale = component.abs();
            }
        }
        Ok(DirectionalProduct::quadratic(value, 9, scale))
    }
}

fn to_angstrom(bohr: &[f64]) -> Vec<f64> {
    bohr.iter().map(|value| value * BOHR_TO_ANGSTROM).collect()
}

fn bisect_root(
    mut lo: f64,
    mut hi: f64,
    mut slope: impl FnMut(f64) -> Result<f64, SiError>,
) -> Result<f64, SiError> {
    let mut f_lo = slope(lo)?;
    let f_hi = slope(hi)?;
    if f_lo * f_hi >= 0.0 {
        return Err(SiError::value(format!(
            "LSTH bracket {lo}..{hi} did not change sign ({f_lo}, {f_hi})"
        )));
    }
    for _ in 0..70 {
        let mid = 0.5 * (lo + hi);
        let f_mid = slope(mid)?;
        if f_mid * f_lo > 0.0 {
            lo = mid;
            f_lo = f_mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

fn collinear(bond: f64) -> [f64; N_DOF] {
    let mut geometry = [0.0; N_DOF];
    geometry[0] = -bond;
    geometry[6] = bond;
    geometry
}

fn lsth_saddle(pes: &mut LsthH3) -> Result<(Vec<f64>, f64, f64), SiError> {
    let bond = bisect_root(1.40, 2.20, |bond| {
        let geometry = collinear(bond);
        let (_energy, gradient) = pes.energy_gradient(&geometry)?;
        Ok(-gradient[0] + gradient[6])
    })?;
    let geometry = collinear(bond);
    let (energy, _gradient) = pes.energy_gradient(&geometry)?;
    Ok((geometry.to_vec(), energy, bond))
}

fn reactant_energy(pes: &mut LsthH3) -> Result<f64, SiError> {
    let bond = bisect_root(1.20, 1.70, |bond| {
        let mut geometry = [0.0; N_DOF];
        geometry[3] = bond;
        geometry[6] = 60.0;
        let (_energy, gradient) = pes.energy_gradient(&geometry)?;
        Ok(gradient[3])
    })?;
    let mut geometry = [0.0; N_DOF];
    geometry[3] = bond;
    geometry[6] = 60.0;
    let (energy, _gradient) = pes.energy_gradient(&geometry)?;
    Ok(energy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cbe::AMU;

    const H_MASS: f64 = 1.00794 * AMU;
    // OpenBLAS and Netlib printed the same Tc and the same log kappa values.
    // The certification bars sit near 5.2e-5. A relative window of 1e-8 is
    // wider than that printed-digit gap and tighter than those bars.
    // Deuterium (2.01410177811 u) on atom 0 moves Tc by about 18 K.
    const PIN_RELATIVE: f64 = 1e-8;
    const PINNED_TC_K: f64 = 344.753332;
    const PINNED_LOG_KAPPA: [f64; 3] = [2.343265471650, 2.493522425004, 2.739147950215];

    fn assert_protium_masses(masses: &[f64]) {
        let deuterium = 2.01410177811 * AMU;
        assert_eq!(masses.len(), N_DOF);
        for (index, mass) in masses.iter().copied().enumerate() {
            let atom = index / 3;
            assert!(
                (mass - H_MASS).abs() <= 1e-12 * H_MASS,
                "atom {atom} mass {mass} misses protium {H_MASS}; deuterium is {deuterium}"
            );
        }
    }

    // Cartesian masses for the Hessian and the cold rate. The guard runs on
    // this argument, before either consumer is built.
    fn cold_rate_masses(atom_mass: [f64; 3]) -> Vec<f64> {
        let masses: Vec<f64> = atom_mass
            .into_iter()
            .flat_map(|mass| [mass, mass, mass])
            .collect();
        assert_protium_masses(&masses);
        masses
    }

    #[test]
    #[should_panic(expected = "misses protium")]
    fn deuterium_on_atom_zero_fails_the_protium_mass_check() {
        let deuterium = 2.01410177811 * AMU;
        let _masses = cold_rate_masses([deuterium, H_MASS, H_MASS]);
    }

    #[test]
    #[ignore = "needs RGPOT_POTLIBC_ENGINE and POTLIBC_PLUGIN_DIR for surface h3lsth"]
    fn collinear_h3_lsth_cold_rate_keeps_five_rigid_modes_and_a_finite_log_kappa() {
        let library = std::env::var("RGPOT_POTLIBC_ENGINE").expect(
            "RGPOT_POTLIBC_ENGINE must name libpotlibc_engine.so, and POTLIBC_PLUGIN_DIR must hold libpotlibc-h3lsth.so",
        );
        let mut pes = LsthH3::open(std::path::Path::new(&library)).expect("h3lsth");
        let (x_ts, e_ts, bond) = lsth_saddle(&mut pes).expect("saddle");
        let reactant = reactant_energy(&mut pes).expect("H + H2");
        let barrier_kcal = (e_ts - reactant) * KCAL_PER_HARTREE;
        eprintln!("collinear LSTH saddle R {bond:.6} bohr barrier {barrier_kcal:.4} kcal/mol");
        assert!(
            (bond - LITERATURE_BOND_BOHR).abs() < 5.0e-3,
            "saddle bond {bond} bohr, literature {LITERATURE_BOND_BOHR}"
        );
        assert!(
            (barrier_kcal - LITERATURE_BARRIER_KCAL).abs() < 5.0e-2,
            "barrier {barrier_kcal} kcal/mol, literature {LITERATURE_BARRIER_KCAL}"
        );

        let (_energy, gradient) = pes.energy_gradient(&x_ts).expect("saddle gradient");
        let slope = gradient
            .iter()
            .fold(0.0_f64, |peak, component| peak.max(component.abs()));
        assert!(slope < 1.0e-6, "saddle gradient {slope}");

        let masses = cold_rate_masses([H_MASS, H_MASS, H_MASS]);
        let hessian = pes.hessian(&x_ts).expect("saddle hessian");
        let mut weighted = hessian;
        for row in 0..N_DOF {
            for column in 0..N_DOF {
                weighted[row * N_DOF + column] /= masses[row].sqrt() * masses[column].sqrt();
            }
        }
        let (values, _vectors) = crate::linalg::eigh(&weighted, N_DOF).expect("saddle spectrum");
        let negative = values.iter().filter(|value| **value < -1.0e-8).count();
        let kernel = values.iter().filter(|value| value.abs() <= 1.0e-8).count();
        eprintln!("collinear LSTH mass-weighted curvatures {values:?}");
        assert_eq!(negative, 1, "saddle eigenvalues {values:?}");
        assert_eq!(kernel, 5, "saddle eigenvalues {values:?}");

        let system = crate::ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: true,
            periodic: false,
        };
        let motion = crate::cold::system_motion(&system).expect("frame");
        let modes = crate::cold::system_rigid_modes(&system).expect("rigid modes");
        assert_eq!(
            (modes.translations, modes.rotations, modes.count()),
            (3, 2, 5)
        );
        assert!(matches!(
            motion,
            spectral::ExternalMotion::Molecule { linear: true }
        ));
        let (eckart, _log_i, _moments) = spectral::eckart_basis(&x_ts, &masses).expect("eckart");
        assert_eq!(eckart.len() / x_ts.len(), 5);

        let mut direction = [0.0; N_DOF];
        direction[0] = 1.0;
        let step = 1.0e-4;
        let mut plus = x_ts.clone();
        let mut minus = x_ts.clone();
        plus[0] += step;
        minus[0] -= step;
        let (_energy, gradient_plus) = pes.energy_gradient(&plus).expect("gradient plus");
        let (_energy, gradient_minus) = pes.energy_gradient(&minus).expect("gradient minus");
        let product = pes.product_bohr(&x_ts, &direction).expect("hvp");
        let mut discrepancy = 0.0_f64;
        for component in 0..N_DOF {
            let finite = (gradient_plus[component] - gradient_minus[component]) / (2.0 * step);
            discrepancy = discrepancy.max((product[component] - finite).abs());
        }
        eprintln!("collinear LSTH HVP minus finite-difference gradient {discrepancy:.3e}");
        assert!(
            discrepancy < 1.0e-4,
            "analytic HVP disagrees with the force, discrepancy {discrepancy}"
        );

        let lowest = values.iter().copied().fold(f64::INFINITY, f64::min);
        let omega_b = (-lowest).sqrt();
        let beta_c = 2.0 * spectral::PI / omega_b;
        let crossover = 1.0 / (KB_DEFAULT * beta_c);
        eprintln!("collinear LSTH H3 Tc {crossover:.6} K");
        assert!(
            (crossover - PINNED_TC_K).abs() <= PIN_RELATIVE * PINNED_TC_K,
            "Tc {crossover} pin {PINNED_TC_K}"
        );
        // The chirp log-domain determinant settles on LSTH. The uniform
        // Störmer gap on the same orbit grows past the certification bar.
        for (index, ratio) in [0.80, 0.75, 0.70].into_iter().enumerate() {
            let temperature = ratio * crossover;
            let beta = 1.0 / (KB_DEFAULT * temperature);
            let options = crate::ColdOptions {
                determinant: crate::ColdDeterminant::ChirpLogDomain,
                ..crate::ColdOptions::default()
            };
            let rate = crate::cold_ln_kappa_with_options(&mut pes, &system, beta, options)
                .unwrap_or_else(|error| panic!("cold rate at T/Tc {ratio}: {error}"));
            assert!(rate.log_kappa.is_finite(), "log_kappa {}", rate.log_kappa);
            assert!(
                (rate.log_kappa - PINNED_LOG_KAPPA[index]).abs()
                    <= PIN_RELATIVE * PINNED_LOG_KAPPA[index],
                "log_kappa {} pin {}",
                rate.log_kappa,
                PINNED_LOG_KAPPA[index]
            );
            crate::cold::tests::assert_certified(&rate, 1);
            eprintln!(
                "collinear LSTH H3 Tc {crossover:.6} K T {temperature:.6} K T/Tc {ratio:.2} log_kappa {:.12} bar {:.3e}",
                rate.log_kappa, rate.bar
            );
        }

        let beta = 1.0 / (KB_DEFAULT * 0.75 * crossover);
        let forced = crate::galerkin::rigid_generators(
            &x_ts,
            1,
            beta,
            &masses,
            crate::galerkin::dealias_m(1),
            spectral::ExternalMotion::Molecule { linear: false },
        );
        assert!(
            matches!(
                forced,
                Err(SiError::RotationalRankMismatch {
                    orbit_rot_rank: 3,
                    ts_rot_rank: 2,
                })
            ),
            "a forced nonlinear frame must refuse, got {forced:?}"
        );
    }
}
