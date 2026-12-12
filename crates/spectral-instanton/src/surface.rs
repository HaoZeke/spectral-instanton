//! Surface adapters that stay off the cosine Newton loop.
//!
//! rgpot, pin `d4c56814`, stores the eindir gradient as minus the force
//! (`rgpot_eval_cb` in `rgpot-core/src/eindir.rs`). deriv 0 is the energy.
//! deriv 1 is that gradient. deriv 2 is not an rgpot result: the Hessian
//! is analytic, a CBE central difference, or [`rgsaddle::sparse_hessian`]
//! on a pair list.
//!
//! [`PesBand`] implements [`rgsaddle::BandSurface::eval`] so a host can
//! hand images to a band. It does not build a climbing image or a
//! minimum-mode session. Those stationarise `V`, not the instanton action.

use std::sync::{Mutex, MutexGuard};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rgsaddle::{BandSurface, PointSurface, SaddleError, SparsityPattern};

use crate::error::SiError;
use crate::pes::{Pes, PesDeriv};

fn lock_surface<T>(mutex: &Mutex<T>) -> Result<MutexGuard<'_, T>, SiError> {
    mutex
        .lock()
        .map_err(|_| SiError::runtime("a shared surface lock was poisoned"))
}

/// rgpot-shaped force callback: `(energy, forces)` for one geometry.
///
/// Each geometry is one [`crate::RgpotGate`] callback. The gradient the
/// [`Pes`] contract returns is minus that force. A Hessian is not formed.
pub struct RgpotForcePes {
    gate: crate::forcegate::RgpotGate<
        Box<dyn FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send>,
    >,
}

impl RgpotForcePes {
    pub fn new<F>(mut forces: F) -> Self
    where
        F: FnMut(&[f64], usize, usize) -> (Vec<f64>, Vec<f64>) + Send + 'static,
    {
        Self {
            gate: crate::forcegate::RgpotGate::new(Box::new(move |x: &[f64]| {
                let (energy, force) = forces(x, 1, x.len());
                let gradient: Vec<f64> = force.into_iter().map(|component| -component).collect();
                let energy = match energy.first() {
                    Some(value) => *value,
                    None => return Err(SiError::runtime("the force callback returned no energy")),
                };
                Ok((energy, gradient))
            })),
        }
    }

    pub fn calls(&self) -> u64 {
        self.gate.calls()
    }

    pub fn with_layout(mut self, spatial_dimension: Option<usize>, periodic: bool) -> Self {
        self.gate = self.gate.with_layout(spatial_dimension, periodic);
        self
    }
}

impl Pes for RgpotForcePes {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.gate.evaluate(xs, n_geom, n_dof, deriv)
    }

    fn spatial_dimension(&self) -> Option<usize> {
        self.gate.spatial_dimension()
    }

    fn periodic(&self) -> bool {
        self.gate.periodic()
    }

    fn certified_bernstein_hessian_bound(
        &mut self,
        orbit: &crate::pes::BernsteinOrbit<'_>,
    ) -> Result<f64, SiError> {
        self.gate.certified_bernstein_hessian_bound(orbit)
    }

    fn certified_real_hessian_bound(
        &mut self,
        orbit: &crate::pes::BernsteinOrbit<'_>,
    ) -> Result<f64, SiError> {
        self.gate.certified_real_hessian_bound(orbit)
    }

    fn rigid_symmetry(
        &self,
        x: &[f64],
        masses: &[f64],
    ) -> Result<crate::rigid::RigidSymmetry, SiError> {
        self.gate.rigid_symmetry(x, masses)
    }
}

/// Batch of images. Each row is one geometry. Gradients are `dV`, not forces.
pub struct PesBand<P> {
    pes: Mutex<P>,
    n_dof: usize,
}

impl<P> PesBand<P> {
    pub fn new(pes: P, n_dof: usize) -> Self {
        Self {
            pes: Mutex::new(pes),
            n_dof,
        }
    }
}

impl<P: Pes + Send> BandSurface for PesBand<P> {
    fn eval(
        &self,
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        let n = positions.nrows();
        if energies.len() != n || gradients.nrows() != n || gradients.ncols() != self.n_dof {
            return Err(SaddleError::Invalid(
                "band buffers do not match the image count".into(),
            ));
        }
        let mut pes =
            lock_surface(&self.pes).map_err(|err| SaddleError::Invalid(err.to_string()))?;
        for i in 0..n {
            let row = positions.row(i);
            let xs = row
                .as_slice()
                .ok_or_else(|| SaddleError::Invalid("band row is not contiguous".into()))?;
            let got = pes.evaluate(xs, 1, self.n_dof, 1);
            let energy =
                got.energy.first().copied().ok_or_else(|| {
                    SaddleError::Invalid("band evaluation returned no energy".into())
                })?;
            energies[i] = energy;
            let g = got.gradient.ok_or_else(|| {
                SaddleError::Invalid("band evaluation returned no gradient".into())
            })?;
            for a in 0..self.n_dof {
                gradients[(i, a)] = g[a];
            }
        }
        Ok(())
    }
}

/// Point evaluation for an `rgsaddle` sparse Hessian call. Gradient is `dV`.
pub struct PesPoint<P> {
    pes: Mutex<P>,
}

impl<P> PesPoint<P> {
    pub fn new(pes: P) -> Self {
        Self {
            pes: Mutex::new(pes),
        }
    }

    /// Return the surface. A poisoned lock is an error, not a recovered value.
    pub fn into_pes(self) -> Result<P, SiError> {
        self.pes
            .into_inner()
            .map_err(|_| SiError::runtime("the surface lock was poisoned"))
    }
}

impl<P: Pes + Send> PointSurface for PesPoint<P> {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let xs = x
            .as_slice()
            .ok_or_else(|| SaddleError::Invalid("point is not contiguous".into()))?;
        let mut pes =
            lock_surface(&self.pes).map_err(|err| SaddleError::Invalid(err.to_string()))?;
        let got = pes.evaluate(xs, 1, xs.len(), 1);
        let energy =
            got.energy.first().copied().ok_or_else(|| {
                SaddleError::Invalid("point evaluation returned no energy".into())
            })?;
        let g = got
            .gradient
            .ok_or_else(|| SaddleError::Invalid("point evaluation returned no gradient".into()))?;
        Ok((energy, Array1::from_vec(g)))
    }

    fn hessian_vector(
        &self,
        x: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        let xs = x
            .as_slice()
            .ok_or_else(|| SaddleError::Invalid("point is not contiguous".into()))?;
        let dir = v
            .as_slice()
            .ok_or_else(|| SaddleError::Invalid("direction is not contiguous".into()))?;
        let mut pes =
            lock_surface(&self.pes).map_err(|err| SaddleError::Invalid(err.to_string()))?;
        let product = pes
            .product(xs, dir)
            .map_err(|err| SaddleError::Invalid(err.to_string()))?;
        Ok(Some(Array1::from_vec(product)))
    }
}

/// Atom pairs from a linkcell stencil, one undirected edge, images dropped.
pub fn adjacency_from_shifts(
    n_atoms: usize,
    pairs: &[(usize, usize)],
) -> Result<SparsityPattern, SiError> {
    SparsityPattern::from_adjacency(n_atoms, pairs)
        .map_err(|e| SiError::runtime(format!("sparsity: {e}")))
}

/// Pair blocks of the curvature, each the three products of the atom's
/// Cartesian axes, restricted to the neighbour. Not a finite-difference matrix.
pub fn hessian_on_pairs<P: Pes + Send>(
    pes: &mut P,
    x: &[f64],
    pairs: &[(usize, usize)],
) -> Result<Vec<[f64; 9]>, SiError> {
    if x.len() % 3 != 0 {
        return Err(SiError::value("hessian points are Cartesian triples"));
    }
    let n_atoms = x.len() / 3;
    let _ = adjacency_from_shifts(n_atoms, pairs)?;
    let mut blocks = Vec::with_capacity(pairs.len());
    for &(i, j) in pairs {
        if i >= n_atoms || j >= n_atoms {
            return Err(SiError::value("pair atom is outside the geometry"));
        }
        let mut block = [0.0; 9];
        for axis in 0..3 {
            let mut direction = vec![0.0; x.len()];
            direction[i * 3 + axis] = 1.0;
            let image = pes.product(x, &direction)?;
            for component in 0..3 {
                block[axis * 3 + component] = image[j * 3 + component];
            }
        }
        blocks.push(block);
    }
    Ok(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array2};

    struct Flat;

    impl Pes for Flat {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let _ = xs;
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: if deriv >= 1 {
                    Some(vec![0.0; n_geom * n_dof])
                } else {
                    None
                },
                hessian: None,
            }
        }
    }

    #[test]
    fn the_force_wrapper_forwards_the_gate_layout() {
        let pes =
            RgpotForcePes::new(|_xs: &[f64], n: usize, d: usize| (vec![0.0; n], vec![0.0; n * d]))
                .with_layout(Some(3), false);
        assert_eq!(Pes::spatial_dimension(&pes), Some(3));
        let symmetry = pes
            .rigid_symmetry(&[-1.0, 0.0, 0.0, 1.0, 0.0, 0.0], &[1.0; 6])
            .expect("line");
        assert_eq!(symmetry.translations, 3);
        assert_eq!(symmetry.rotations, 2);
        assert!(!pes.periodic());
    }

    #[test]
    fn a_point_accepts_generalized_coordinates() {
        let point = PesPoint::new(Flat);
        let coordinates = array![0.0, 0.0];
        let (energy, gradient) = point
            .eval(coordinates.view())
            .expect("a point surface is not restricted to Cartesian triples");
        assert_eq!(energy, 0.0);
        assert_eq!(gradient, coordinates);
    }

    struct EmptyEnergy;

    impl Pes for EmptyEnergy {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let _ = (xs, n_geom);
            PesDeriv {
                energy: Vec::new(),
                gradient: if deriv >= 1 {
                    Some(vec![0.0; n_dof])
                } else {
                    None
                },
                hessian: None,
            }
        }
    }

    #[test]
    fn an_empty_point_energy_is_an_error() {
        let point = PesPoint::new(EmptyEnergy);
        let err = point.eval(array![0.0].view()).expect_err("empty energy");
        assert_eq!(
            err.to_string(),
            "invalid parameter: point evaluation returned no energy"
        );
    }

    #[test]
    fn an_empty_band_energy_is_an_error() {
        let band = PesBand::new(EmptyEnergy, 1);
        let positions = array![[0.0]];
        let mut energies = array![0.0];
        let mut gradients = Array2::<f64>::zeros((1, 1));
        let err = band
            .eval(positions.view(), &mut energies, &mut gradients)
            .expect_err("empty energy");
        assert_eq!(
            err.to_string(),
            "invalid parameter: band evaluation returned no energy"
        );
    }

    #[test]
    fn a_poisoned_band_lock_is_an_error() {
        let band = PesBand::new(Flat, 3);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = band.pes.lock().expect("lock");
            panic!("poison the surface lock");
        }));
        let positions = array![[0.0, 0.0, 0.0]];
        let mut energies = array![0.0];
        let mut gradients = Array2::<f64>::zeros((1, 3));
        let err = band
            .eval(positions.view(), &mut energies, &mut gradients)
            .expect_err("poisoned lock");
        assert!(matches!(err, SaddleError::Invalid(_)));
    }
}
