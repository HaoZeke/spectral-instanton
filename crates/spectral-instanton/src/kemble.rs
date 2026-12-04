//! Kemble thermal transmission with a second-order anharmonic barrier action.
//!
//! `kappa` is the Boltzmann average of `P(E) = 1/(1+exp(2 theta(E)))`.
//! `theta` is the one-dimensional barrier action from vibrational perturbation
//! theory at second order, continued to an imaginary barrier frequency.
//! The thermal integral is enclosed by a composite two-point Gauss-Legendre
//! rule and a Bernstein ellipse remainder.

use std::fmt;

use maryada::{EnclosureOps, Interval, IntervalOps};
use ndarray::ArrayView1;
use rgsaddle::{index_at, IndexCheck};

use crate::error::SiError;
use crate::linalg;
use crate::pes::{DirectionalProduct, Pes};
use crate::surface::PesPoint;

const TAIL_NATS: f64 = 48.0;
const NEGATIVE_CUTOFF: f64 = -1.0e-4;

/// Why a Kemble rate was refused.
#[derive(Clone, Copy, Debug)]
pub enum KembleRefusal {
    /// Temperature must be finite and positive.
    Temperature { value: f64 },
    /// Boltzmann constant must be finite and positive.
    Boltzmann { value: f64 },
    /// Reduced Planck constant must be finite and positive.
    Hbar { value: f64 },
    /// Each mass must be a positive normal float.
    Mass { index: usize, value: f64 },
    /// Each coordinate must be finite.
    Coordinate { index: usize, value: f64 },
    /// Coordinate and mass vectors had different lengths, or the point was empty.
    Dimension { coordinates: usize, masses: usize },
    /// Barrier height `V_ts - E_low` must be strictly positive.
    Barrier { height: f64 },
    /// Reactant energy sat strictly above the barrier top.
    ReactantAbove { energy: f64, barrier: f64 },
    /// The action radicand was negative at this energy.
    Radicand { energy: f64 },
    /// The imaginary barrier frequency must be strictly positive.
    Omega { value: f64 },
    /// The proved enclosure of `ln kappa` was wider than `1e-6`.
    Enclosure { width: f64 },
    /// A computed quantity must be a finite real.
    NonFinite { what: &'static str },
}

impl fmt::Display for KembleRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Temperature { value } => write!(f, "kemble_refusal:temperature:{value}"),
            Self::Boltzmann { value } => write!(f, "kemble_refusal:boltzmann:{value}"),
            Self::Hbar { value } => write!(f, "kemble_refusal:hbar:{value}"),
            Self::Mass { index, value } => {
                write!(f, "kemble_refusal:mass:index={index}:value={value}")
            }
            Self::Coordinate { index, value } => {
                write!(f, "kemble_refusal:coordinate:index={index}:value={value}")
            }
            Self::Dimension {
                coordinates,
                masses,
            } => write!(f, "kemble_refusal:dimension:{coordinates}:{masses}"),
            Self::Barrier { height } => write!(f, "kemble_refusal:barrier:{height}"),
            Self::ReactantAbove { energy, barrier } => {
                write!(
                    f,
                    "kemble_refusal:reactant_above:energy={energy}:barrier={barrier}"
                )
            }
            Self::Radicand { energy } => write!(f, "kemble_refusal:radicand:{energy}"),
            Self::Omega { value } => write!(f, "kemble_refusal:omega:{value}"),
            Self::Enclosure { width } => write!(f, "kemble_refusal:enclosure:{width}"),
            Self::NonFinite { what } => write!(f, "kemble_refusal:non_finite:{what}"),
        }
    }
}

impl From<KembleRefusal> for SiError {
    fn from(refusal: KembleRefusal) -> Self {
        SiError::value(refusal.to_string())
    }
}

/// Point at which the thermal rate is requested.
#[derive(Clone, Copy, Debug)]
pub struct KembleQuery<'a> {
    /// Cartesian saddle coordinate.
    pub coordinate: &'a [f64],
    /// Positive masses, one per coordinate.
    pub masses: &'a [f64],
    /// Temperature in the same units as `boltzmann`.
    pub temperature: f64,
    /// Boltzmann constant.
    pub boltzmann: f64,
    /// Reduced Planck constant.
    pub hbar: f64,
    /// Reactant energy on the same zero as the potential.
    pub reactant_energy: f64,
}

/// Barrier data for the thermal integral when the curvature is already known.
#[derive(Clone, Copy, Debug)]
pub struct KembleCurvature {
    /// Barrier top `V_ts`.
    pub barrier: f64,
    /// Nonnegative half-width of the barrier-top enclosure.
    pub barrier_radius: f64,
    /// Imaginary barrier frequency `Omega`.
    pub omega: f64,
    /// Nonnegative half-width of the frequency enclosure.
    pub omega_radius: f64,
    /// Second-order anharmonic constant `x_FF`.
    pub x_ff: f64,
    /// Nonnegative half-width of the `x_FF` enclosure.
    pub x_ff_radius: f64,
    /// Reduced Planck constant.
    pub hbar: f64,
    /// Inverse temperature.
    pub beta: f64,
    /// Reactant energy.
    pub reactant_energy: f64,
}

/// Enclosed `ln kappa`.
#[derive(Clone, Copy, Debug)]
pub struct KembleRate {
    /// A point of the enclosure.
    pub ln_kappa: f64,
    /// Lower endpoint.
    pub lo: f64,
    /// Upper endpoint.
    pub hi: f64,
    /// `hi - lo` rounded up.
    pub bar: f64,
}

#[derive(Clone, Copy, Debug)]
struct Model {
    barrier: Interval,
    omega: Interval,
    x_ff: Interval,
    hbar: Interval,
    beta: Interval,
}

#[derive(Clone, Copy, Debug)]
struct Nominal {
    barrier: f64,
    omega: f64,
    x_ff: f64,
    hbar: f64,
    beta: f64,
}

#[derive(Clone, Copy, Debug)]
enum Rad {
    Negative,
    Straddle,
    Certified,
}

pub fn kemble_ln_kappa<P: Pes + Send>(
    pes: P,
    query: KembleQuery<'_>,
) -> Result<KembleRate, SiError> {
    let model = model_from_surface(pes, &query)?;
    enclose_rate(&model, query.reactant_energy)
}

/// Thermal `ln kappa` from an enclosed barrier curvature.
pub fn kemble_barrier_ln_kappa(curvature: KembleCurvature) -> Result<KembleRate, SiError> {
    let model = model_from_curvature(&curvature)?;
    check_height(model.barrier, curvature.barrier, curvature.reactant_energy)?;
    enclose_rate(&model, curvature.reactant_energy)
}

fn model_from_curvature(curvature: &KembleCurvature) -> Result<Model, SiError> {
    if !curvature.hbar.is_finite() || !greater(curvature.hbar, 0.0) {
        return Err(KembleRefusal::Hbar {
            value: curvature.hbar,
        }
        .into());
    }
    if !curvature.beta.is_finite() || !greater(curvature.beta, 0.0) {
        return Err(KembleRefusal::NonFinite { what: "beta" }.into());
    }
    if !curvature.reactant_energy.is_finite() {
        return Err(KembleRefusal::NonFinite { what: "reactant" }.into());
    }
    let omega = widen(curvature.omega, curvature.omega_radius)?;
    if !greater(omega.inf(), 0.0) {
        return Err(KembleRefusal::Omega {
            value: curvature.omega,
        }
        .into());
    }
    let barrier = widen(curvature.barrier, curvature.barrier_radius)?;
    let x_ff = widen(curvature.x_ff, curvature.x_ff_radius)?;
    Ok(Model {
        barrier,
        omega,
        x_ff,
        hbar: Interval::from(curvature.hbar),
        beta: Interval::from(curvature.beta),
    })
}

fn model_from_surface<P: Pes + Send>(pes: P, query: &KembleQuery<'_>) -> Result<Model, SiError> {
    let beta = beta_of(query.temperature, query.boltzmann)?;
    if !query.hbar.is_finite() || !greater(query.hbar, 0.0) {
        return Err(KembleRefusal::Hbar { value: query.hbar }.into());
    }
    if !query.reactant_energy.is_finite() {
        return Err(KembleRefusal::NonFinite { what: "reactant" }.into());
    }
    let n = query.coordinate.len();
    if n == 0 || n != query.masses.len() {
        return Err(KembleRefusal::Dimension {
            coordinates: n,
            masses: query.masses.len(),
        }
        .into());
    }
    for (index, &coordinate) in query.coordinate.iter().enumerate() {
        if !coordinate.is_finite() {
            return Err(KembleRefusal::Coordinate {
                index,
                value: coordinate,
            }
            .into());
        }
    }
    let (inv_sqrt_point, inv_sqrt) = inv_sqrts(query.masses)?;
    let point = PesPoint::new(pes);
    let check = IndexCheck::first_order().with_lowest(n);
    let report = index_at(&point, ArrayView1::from(query.coordinate), check)
        .map_err(|err| SiError::runtime(format!("rgsaddle index: {err}")))?;
    if report.negative != 1 {
        return Err(SiError::Index {
            expected: 1,
            found: report.negative,
            flow: None,
            projected_hvps: None,
            flow_hvps: None,
        });
    }
    let mut pes = point.into_pes()?;
    let energy = barrier_energy(&mut pes, query.coordinate)?;
    check_height(energy.0, energy.1, query.reactant_energy)?;
    let (omega, x_ff) = anharmonic_constant(
        &mut pes,
        query.coordinate,
        &inv_sqrt_point,
        &inv_sqrt,
        Interval::from(query.hbar),
    )?;
    Ok(Model {
        barrier: energy.0,
        omega,
        x_ff,
        hbar: Interval::from(query.hbar),
        beta,
    })
}

fn greater(left: f64, right: f64) -> bool {
    matches!(left.partial_cmp(&right), Some(std::cmp::Ordering::Greater))
}

fn less(left: f64, right: f64) -> bool {
    matches!(left.partial_cmp(&right), Some(std::cmp::Ordering::Less))
}

fn greater_eq(left: f64, right: f64) -> bool {
    matches!(
        left.partial_cmp(&right),
        Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
    )
}

fn less_eq(left: f64, right: f64) -> bool {
    matches!(
        left.partial_cmp(&right),
        Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
    )
}

fn beta_of(temperature: f64, boltzmann: f64) -> Result<Interval, SiError> {
    if !temperature.is_finite() || !greater(temperature, 0.0) {
        return Err(KembleRefusal::Temperature { value: temperature }.into());
    }
    if !boltzmann.is_finite() || !greater(boltzmann, 0.0) {
        return Err(KembleRefusal::Boltzmann { value: boltzmann }.into());
    }
    let beta = Interval::from(1.0) / (Interval::from(boltzmann) * Interval::from(temperature));
    if !beta.is_bounded() || !greater(beta.inf(), 0.0) {
        return Err(KembleRefusal::NonFinite { what: "beta" }.into());
    }
    Ok(beta)
}

fn barrier_energy<P: Pes>(pes: &mut P, coordinate: &[f64]) -> Result<(Interval, f64), SiError> {
    let got = pes.evaluate(coordinate, 1, coordinate.len(), 0);
    let Some(&energy) = got.energy.first() else {
        return Err(KembleRefusal::NonFinite { what: "energy" }.into());
    };
    if !energy.is_finite() {
        return Err(KembleRefusal::NonFinite { what: "energy" }.into());
    }
    let enclosed = Interval::new(energy.next_down(), energy.next_up());
    if !enclosed.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "energy" }.into());
    }
    Ok((enclosed, energy))
}

fn check_height(barrier: Interval, nominal: f64, reactant: f64) -> Result<(), SiError> {
    if greater(reactant, nominal) {
        return Err(KembleRefusal::ReactantAbove {
            energy: reactant,
            barrier: nominal,
        }
        .into());
    }
    if !greater(barrier.inf(), reactant) {
        return Err(KembleRefusal::Barrier {
            height: nominal - reactant,
        }
        .into());
    }
    Ok(())
}

fn inv_sqrts(masses: &[f64]) -> Result<(Vec<f64>, Vec<Interval>), SiError> {
    let mut point = Vec::with_capacity(masses.len());
    let mut enclosed = Vec::with_capacity(masses.len());
    for (index, &mass) in masses.iter().enumerate() {
        if !mass.is_normal() || !greater(mass, 0.0) {
            return Err(KembleRefusal::Mass { index, value: mass }.into());
        }
        let inv = Interval::from(1.0) / Interval::from(mass).sqrt();
        if !inv.is_bounded() || !greater(inv.inf(), 0.0) {
            return Err(KembleRefusal::Mass { index, value: mass }.into());
        }
        point.push(1.0 / mass.sqrt());
        enclosed.push(inv);
    }
    Ok((point, enclosed))
}

fn anharmonic_constant<P: Pes>(
    pes: &mut P,
    coordinate: &[f64],
    inv_sqrt_point: &[f64],
    inv_sqrt: &[Interval],
    hbar: Interval,
) -> Result<(Interval, Interval), SiError> {
    let n = coordinate.len();
    let mut hessian = vec![Interval::from(0.0); n * n];
    for column in 0..n {
        let mut direction = vec![0.0; n];
        direction[column] = inv_sqrt_point[column];
        let product = pes.directional(coordinate, &direction)?;
        let radius = jet_radius(&product)?;
        if product.value.len() != n {
            return Err(KembleRefusal::NonFinite { what: "hessian" }.into());
        }
        for row in 0..n {
            let sample = widened_component(product.value[row], radius)?;
            hessian[row * n + column] = sample * inv_sqrt[row];
        }
    }
    for row in 0..n {
        for column in (row + 1)..n {
            let hull = hessian[row * n + column].convex_hull(hessian[column * n + row]);
            hessian[row * n + column] = hull;
            hessian[column * n + row] = hull;
        }
    }
    let mut midpoint = vec![0.0; n * n];
    for (slot, entry) in midpoint.iter_mut().enumerate() {
        let value = hessian[slot].mid();
        if !value.is_finite() {
            return Err(KembleRefusal::NonFinite { what: "hessian" }.into());
        }
        *entry = value;
    }
    let (values, vectors) = linalg::eigh(&midpoint, n)?;
    let mode = negative_mode(&values, &vectors, n)?;
    let lambda = rayleigh_enclosure(&hessian, &mode)?;
    if !less(lambda.sup(), 0.0) {
        return Err(KembleRefusal::Omega {
            value: lambda.mid(),
        }
        .into());
    }
    let omega = (-lambda).sqrt();
    if !omega.is_bounded() || !greater(omega.inf(), 0.0) {
        return Err(KembleRefusal::Omega {
            value: lambda.mid(),
        }
        .into());
    }
    let mut direction = vec![0.0; n];
    for row in 0..n {
        direction[row] = mode[row] * inv_sqrt_point[row];
    }
    let product = pes.directional(coordinate, &direction)?;
    let radius = jet_radius(&product)?;
    if product.cubic.len() != n || product.quartic.len() != n {
        return Err(KembleRefusal::NonFinite { what: "jet" }.into());
    }
    let f3 = widened_dot(&direction, &product.cubic, radius)?;
    let f4 = widened_dot(&direction, &product.quartic, radius)?;
    let x_ff = x_ff_of(f3, f4, omega, hbar)?;
    Ok((omega, x_ff))
}

fn jet_radius(product: &DirectionalProduct) -> Result<f64, SiError> {
    let radius = product.roundoff();
    if !radius.is_finite() || !greater_eq(radius, 0.0) {
        return Err(KembleRefusal::NonFinite { what: "roundoff" }.into());
    }
    Ok(radius)
}

fn widened_component(sample: f64, radius: f64) -> Result<Interval, SiError> {
    if !sample.is_finite() {
        return Err(KembleRefusal::NonFinite { what: "hessian" }.into());
    }
    let enclosed = Interval::from(sample) + Interval::new(-radius, radius);
    if !enclosed.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "hessian" }.into());
    }
    Ok(enclosed)
}

fn widened_dot(direction: &[f64], values: &[f64], radius: f64) -> Result<Interval, SiError> {
    if direction.len() != values.len() {
        return Err(KembleRefusal::NonFinite { what: "jet" }.into());
    }
    let slop = Interval::new(-radius, radius);
    let mut acc = Interval::from(0.0);
    for (&component, &sample) in direction.iter().zip(values.iter()) {
        if !component.is_finite() || !sample.is_finite() {
            return Err(KembleRefusal::NonFinite { what: "jet" }.into());
        }
        acc += Interval::from(component) * (Interval::from(sample) + slop);
    }
    if !acc.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "jet" }.into());
    }
    Ok(acc)
}

fn negative_mode(values: &[f64], vectors: &[f64], n: usize) -> Result<Vec<f64>, SiError> {
    if values.len() != n || vectors.len() != n * n {
        return Err(KembleRefusal::NonFinite { what: "eigenvalue" }.into());
    }
    let mut negative = 0usize;
    for &value in values {
        if !value.is_finite() {
            return Err(KembleRefusal::NonFinite { what: "eigenvalue" }.into());
        }
        if less(value, NEGATIVE_CUTOFF) {
            negative += 1;
        }
    }
    if negative != 1 || !less(values[0], NEGATIVE_CUTOFF) {
        return Err(SiError::Index {
            expected: 1,
            found: negative,
            flow: None,
            projected_hvps: None,
            flow_hvps: None,
        });
    }
    let mut mode = vec![0.0; n];
    let mut norm_sq = 0.0;
    for row in 0..n {
        let component = vectors[row * n];
        if !component.is_finite() {
            return Err(KembleRefusal::NonFinite { what: "eigenvalue" }.into());
        }
        mode[row] = component;
        norm_sq += component * component;
    }
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || !greater(norm, 0.0) {
        return Err(KembleRefusal::Omega { value: values[0] }.into());
    }
    for component in &mut mode {
        *component /= norm;
    }
    Ok(mode)
}

fn rayleigh_enclosure(hessian: &[Interval], mode: &[f64]) -> Result<Interval, SiError> {
    let n = mode.len();
    let mut image = vec![Interval::from(0.0); n];
    for row in 0..n {
        let mut acc = Interval::from(0.0);
        for column in 0..n {
            acc += hessian[row * n + column] * mode[column];
        }
        image[row] = acc;
    }
    let mut rayleigh = Interval::from(0.0);
    for row in 0..n {
        rayleigh += image[row] * mode[row];
    }
    let mut norm_sq = Interval::from(0.0);
    for row in 0..n {
        let residual = image[row] - rayleigh * mode[row];
        norm_sq += residual.sqr();
    }
    let norm = norm_sq.sqrt();
    if !rayleigh.is_bounded() || !norm.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "eigenvalue" }.into());
    }
    let radius = norm.sup();
    if !radius.is_finite() || less(radius, 0.0) {
        return Err(KembleRefusal::NonFinite { what: "eigenvalue" }.into());
    }
    let enclosed = rayleigh + Interval::new(-radius, radius);
    if !enclosed.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "eigenvalue" }.into());
    }
    Ok(enclosed)
}

fn x_ff_of(
    f3: Interval,
    f4: Interval,
    omega: Interval,
    hbar: Interval,
) -> Result<Interval, SiError> {
    let h2 = hbar.sqr();
    let w2 = omega.sqr();
    let w4 = w2.sqr();
    let quartic = (-f4) * h2 / (Interval::from(16.0) * w2);
    let cubic = (-Interval::from(5.0)) * f3.sqr() * h2 / (Interval::from(48.0) * w4);
    let x_ff = quartic + cubic;
    if !x_ff.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "x_ff" }.into());
    }
    Ok(x_ff)
}

fn widen(mid: f64, radius: f64) -> Result<Interval, SiError> {
    if !mid.is_finite() || !radius.is_finite() || less(radius, 0.0) {
        return Err(KembleRefusal::NonFinite { what: "curvature" }.into());
    }
    let enclosed = Interval::from(mid) + Interval::new(-radius, radius);
    if !enclosed.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "curvature" }.into());
    }
    Ok(enclosed)
}

fn nominal_of(model: &Model) -> Result<Nominal, SiError> {
    let nominal = Nominal {
        barrier: model.barrier.mid(),
        omega: model.omega.mid(),
        x_ff: model.x_ff.mid(),
        hbar: model.hbar.mid(),
        beta: model.beta.mid(),
    };
    if !nominal.barrier.is_finite()
        || !greater(nominal.omega, 0.0)
        || !greater(nominal.hbar, 0.0)
        || !greater(nominal.beta, 0.0)
        || !nominal.x_ff.is_finite()
    {
        return Err(KembleRefusal::NonFinite { what: "nominal" }.into());
    }
    Ok(nominal)
}

fn radicand_at(model: &Model, energy: Interval) -> Interval {
    let delta = model.barrier - energy;
    let weight = (model.hbar * model.omega).sqr();
    Interval::from(1.0) + (Interval::from(4.0) * model.x_ff * delta) / weight
}

/// Scalar radicand at a corner of the curvature box.
///
/// Outward interval rounding can put a negative lower bound on a radicand
/// that is zero at every finite corner. The sign used for classification is
/// the ordinary evaluation at those corners.
fn corner_radicand_is_negative(model: &Model, energy: f64) -> bool {
    let xs = [model.x_ff.inf(), model.x_ff.sup()];
    let barriers = [model.barrier.inf(), model.barrier.sup()];
    let hbars = [model.hbar.inf(), model.hbar.sup()];
    let omegas = [model.omega.inf(), model.omega.sup()];
    for &x_ff in &xs {
        for &barrier in &barriers {
            let delta = barrier - energy;
            for &hbar in &hbars {
                for &omega in &omegas {
                    let weight = (hbar * omega) * (hbar * omega);
                    if !weight.is_finite() || !greater(weight, 0.0) {
                        continue;
                    }
                    let radicand = 1.0 + 4.0 * x_ff * delta / weight;
                    if radicand.is_finite() && less(radicand, 0.0) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn classify(model: &Model, energy: f64) -> Result<Rad, SiError> {
    if !energy.is_finite() {
        return Err(KembleRefusal::NonFinite { what: "energy" }.into());
    }
    let radicand = radicand_at(model, Interval::from(energy));
    if !radicand.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "radicand" }.into());
    }
    if radicand.sup() < 0.0 || corner_radicand_is_negative(model, energy) {
        Ok(Rad::Negative)
    } else if radicand.inf() > 0.0 {
        Ok(Rad::Certified)
    } else {
        Ok(Rad::Straddle)
    }
}

fn positive_branch(model: &Model) -> Result<f64, SiError> {
    let x_ff = if model.x_ff.mid() > 0.0 {
        model.x_ff.mid()
    } else {
        model.x_ff.sup()
    };
    if !greater(x_ff, 0.0) {
        return Err(KembleRefusal::NonFinite { what: "branch" }.into());
    }
    let weight = (model.hbar * model.omega).sqr();
    let branch = model.barrier + weight / (Interval::from(4.0) * Interval::from(x_ff));
    if !branch.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "branch" }.into());
    }
    Ok(branch.mid())
}

fn thermal_end(model: &Model) -> Result<f64, SiError> {
    let end = model.barrier + Interval::from(TAIL_NATS) / model.beta;
    if !end.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "tail" }.into());
    }
    let upper = end.sup();
    if !upper.is_finite() {
        return Err(KembleRefusal::NonFinite { what: "tail" }.into());
    }
    Ok(upper)
}

fn certified_start(model: &Model, left: f64, right: f64) -> Result<f64, SiError> {
    match classify(model, left)? {
        Rad::Negative => Err(KembleRefusal::Radicand { energy: left }.into()),
        Rad::Certified => Ok(left),
        Rad::Straddle => search_certified(model, left, right),
    }
}

fn search_certified(model: &Model, left: f64, right: f64) -> Result<f64, SiError> {
    let mut step = (right - left) * 1.0e-12;
    if !greater(step, 0.0) {
        return Err(KembleRefusal::Radicand { energy: left }.into());
    }
    let mut cursor = left;
    for _ in 0..80 {
        let next = cursor + step;
        if !less(next, right) {
            return Err(KembleRefusal::Radicand { energy: left }.into());
        }
        match classify(model, next)? {
            Rad::Negative => return Err(KembleRefusal::Radicand { energy: next }.into()),
            Rad::Certified => return bisect_certified(model, cursor, next),
            Rad::Straddle => {
                cursor = next;
                step *= 2.0;
            }
        }
    }
    Err(KembleRefusal::Radicand { energy: left }.into())
}

fn bisect_certified(model: &Model, mut low: f64, mut high: f64) -> Result<f64, SiError> {
    for _ in 0..60 {
        let Some(mid) = separated(low, high) else {
            return Ok(high);
        };
        match classify(model, mid)? {
            Rad::Negative => return Err(KembleRefusal::Radicand { energy: mid }.into()),
            Rad::Certified => high = mid,
            Rad::Straddle => low = mid,
        }
    }
    Ok(high)
}

fn separated(a: f64, b: f64) -> Option<f64> {
    let mid = a + (b - a) * 0.5;
    if mid > a && mid < b {
        Some(mid)
    } else {
        None
    }
}

fn enclose_rate(model: &Model, reactant: f64) -> Result<KembleRate, SiError> {
    if model.x_ff.sup() > 0.0 {
        let energy = positive_branch(model)?;
        return Err(KembleRefusal::Radicand { energy }.into());
    }
    let nominal = nominal_of(model)?;
    let end = thermal_end(model)?;
    if !less(reactant, end) {
        return Err(KembleRefusal::Barrier {
            height: nominal.barrier - reactant,
        }
        .into());
    }
    let _ = certified_start(model, reactant, end)?;
    match classify(model, reactant)? {
        Rad::Negative => return Err(KembleRefusal::Radicand { energy: reactant }.into()),
        Rad::Certified | Rad::Straddle => {}
    }
    match classify(model, end)? {
        Rad::Certified => {}
        Rad::Negative | Rad::Straddle => {
            return Err(KembleRefusal::Radicand { energy: end }.into());
        }
    }
    Err(KembleRefusal::NonFinite { what: "integral" }.into())
}

#[cfg(test)]
mod x_ff_power {
    use super::x_ff_of;
    use maryada::{EnclosureOps, Interval, IntervalOps};

    /// `hbar = 2`, `f3 = 0.3`, `omega = 1`, `f4 = 0`.
    /// The `delta^2` coefficient of the barrier action has magnitude `0.014726`.
    #[test]
    fn cubic_coefficient_matches_the_wkb_magnitude() {
        let hbar = 2.0_f64;
        let f3 = 0.3_f64;
        let omega = 1.0_f64;
        let x_ff = x_ff_of(
            Interval::from(f3),
            Interval::from(0.0),
            Interval::from(omega),
            Interval::from(hbar),
        )
        .expect("x_ff");
        let expected = -5.0 * hbar * hbar * f3 * f3 / (48.0 * omega.powi(4));
        assert!(
            x_ff.inf() <= expected && expected <= x_ff.sup(),
            "expected {expected} outside [{}, {}]",
            x_ff.inf(),
            x_ff.sup()
        );
        let cubic_power = hbar * hbar * hbar;
        let wrong = -5.0 * cubic_power * f3 * f3 / (48.0 * omega.powi(4));
        assert!(
            wrong < x_ff.inf() || wrong > x_ff.sup(),
            "cubic hbar power {wrong} fell inside [{}, {}]",
            x_ff.inf(),
            x_ff.sup()
        );
        let magnitude = std::f64::consts::PI * (-x_ff.mid()) / (hbar.powi(3) * omega.powi(3));
        assert!(
            (magnitude - 0.014726).abs() < 5.0e-7,
            "cubic coefficient magnitude {magnitude}"
        );
    }
}
