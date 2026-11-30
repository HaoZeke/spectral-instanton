//! One instanton rate for a caller-supplied potential.
//!
//! The cosine orbit, the certified tail stop, and the tangent Jacobian are
//! the same rules as the Python entry point. The basis used here is the
//! uniform cosine grid with the 3/2 dealiasing count. A sinh map that does
//! not contract falls back to this grid there as well.

use ndarray::{ArrayView1, ArrayView2};
use rgsaddle::eigensolve::{relative_zero_tolerance, solve_dense as rgsaddle_solve_dense};
use rgsaddle::SaddleError;

use crate::bead_rate::{beta_from_kelvin, KB_HARTREE};
use crate::bounds::{tail_bound, truncation_allows_stop, ShapeBounds};
use crate::logdet::jacobi_sym;
use crate::pes::{Pes, PesOut};
use crate::ring::{
    frame_atoms, global_translations, rigid_mode_count, rigid_translations, RigidFrame, Ring,
};
use crate::GenericPesError;

const TAIL_TOL: f64 = 1.0e-7;
const NEWTON_TOL: f64 = 5.0e-8;

/// Failure while constructing or scoring a cosine instanton.
pub type RateError = GenericPesError;

pub(crate) fn require_morse_index(expected: usize, found: usize) -> Result<(), RateError> {
    if found != expected {
        return Err(RateError::Index { expected, found });
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct Station {
    pub x: Vec<f64>,
    pub masses: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct RatePoint {
    pub temperature_k: f64,
    pub beta: f64,
    pub regime: &'static str,
    pub log_kappa: Option<f64>,
    pub uncertainty: Option<f64>,
    pub cosines: usize,
    pub certified: bool,
    pub error: Option<RateError>,
}

/// `rate(pes, saddle, minima, temperatures)` in the crate.
///
/// Temperatures are kelvin. The saddle must be index 1 and each minimum
/// index 0 after rigid modes of a many-atom frame are removed. That projection
/// is the Hessian index and the stable-frequency list. The Fourier Hill
/// product drops only the eigenvalue nearest zero, the instanton
/// time-translation mode, and does not project rigid translations or
/// rotations. A second exact zero stays in the product and is refused.
/// Skipping it would change the `(d - 1)` free-particle normalisation.
pub fn rate<P: Pes>(
    pes: &mut P,
    saddle: &Station,
    minima: &[Station],
    temperatures: &[f64],
    frame: RigidFrame,
) -> Result<Vec<RatePoint>, RateError> {
    if minima.is_empty() {
        return Err(GenericPesError::InvalidInput(
            "at least one reactant minimum is required".into(),
        ));
    }
    let d = saddle.x.len();
    if saddle.masses.len() != d {
        return Err(GenericPesError::InvalidInput(
            "saddle masses do not match the coordinates".into(),
        ));
    }
    // A zero, negative, infinite or NaN temperature has no period. Without
    // this refusal a zero would be scored on the orbit of the previous row
    // and labelled 0 K, and a NaN would match neither regime and vanish.
    if let Some(bad) = temperatures
        .iter()
        .copied()
        .find(|t| !(t.is_finite() && *t > 0.0))
    {
        return Err(GenericPesError::InvalidInput(format!(
            "temperature {bad} K is not finite and positive"
        )));
    }
    let (omega, barrier) = certify(pes, saddle, minima, frame)?;
    // Stable saddle frequencies. The unstable mode stays in the instanton
    // fluctuation, so it is not in this list. κ above the crossover is the
    // one-dimensional parabolic transmission and does not add them: they
    // cancel between the reactant and the saddle in that transmission
    // coefficient when the transverse springs are the same, and the uniform
    // integral is already that coefficient.
    let hs = hessian_one(pes, &saddle.x)?;
    let transverse = stable_saddle_frequencies(&hs, &saddle.masses, &saddle.x, frame)?;
    let beta_c = 2.0 * std::f64::consts::PI / omega;
    let t_c = 1.0 / (KB_HARTREE * beta_c);
    let mut points = Vec::new();
    let mut below: Vec<f64> = temperatures
        .iter()
        .copied()
        .filter(|t| *t < t_c * (1.0 - 1.0e-9))
        .collect();
    below.sort_by(|a, b| b.total_cmp(a));
    for &temperature in temperatures {
        if temperature >= t_c * (1.0 - 1.0e-9) {
            let beta = beta_from_kelvin(temperature);
            match uniform_kappa(omega, barrier, beta)
                .and_then(|(kappa, unc)| publish_log(kappa.ln(), unc))
            {
                Ok((log_kappa, uncertainty)) => points.push(RatePoint {
                    temperature_k: temperature,
                    beta,
                    regime: "above",
                    log_kappa: Some(log_kappa),
                    uncertainty: Some(uncertainty),
                    cosines: 0,
                    certified: true,
                    error: None,
                }),
                Err(err) => points.push(RatePoint {
                    temperature_k: temperature,
                    beta,
                    regime: "above",
                    log_kappa: None,
                    uncertainty: None,
                    cosines: 0,
                    certified: false,
                    error: Some(err),
                }),
            }
        }
    }
    if !below.is_empty() {
        // Start on the warmest requested temperature below the crossover,
        // not colder than that, so each point is the orbit at its own period.
        let warmest = below.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let beta_start = beta_from_kelvin(warmest).max(beta_c * (1.0 + 1.0e-3));
        match grow(pes, &saddle.x, &saddle.masses, omega, beta_start, barrier) {
            Ok(mut orbit) => {
                for &temperature in &below {
                    let beta = beta_from_kelvin(temperature);
                    if (beta - orbit.beta).abs() > 1.0e-8 * beta {
                        match regrow(pes, &mut orbit, &saddle.masses, beta, barrier) {
                            Ok(()) => {}
                            Err(err) => {
                                points.push(fail_point(temperature, beta, err));
                                continue;
                            }
                        }
                    }
                    match score(pes, &orbit, &saddle.masses, barrier, &transverse) {
                        Ok((log_kappa, unc, certified)) => points.push(RatePoint {
                            temperature_k: temperature,
                            beta: orbit.beta,
                            regime: "below",
                            log_kappa: Some(log_kappa),
                            uncertainty: Some(unc),
                            cosines: orbit.k,
                            certified,
                            error: None,
                        }),
                        Err(error @ RateError::Index { .. }) => return Err(error),
                        Err(error) => points.push(fail_point(temperature, beta, error)),
                    }
                }
            }
            Err(err) => {
                for &temperature in &below {
                    points.push(fail_point(
                        temperature,
                        beta_from_kelvin(temperature),
                        err.clone(),
                    ));
                }
            }
        }
    }
    points.sort_by(|a, b| b.temperature_k.total_cmp(&a.temperature_k));
    Ok(points)
}

fn finite_value(value: f64, what: &str) -> Result<f64, RateError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(GenericPesError::Numerical(format!("{what} is not finite")))
    }
}

/// A published log rate and its uncertainty, both finite.
fn publish_log(log_kappa: f64, uncertainty: f64) -> Result<(f64, f64), RateError> {
    Ok((
        finite_value(log_kappa, "the instanton log rate")?,
        finite_value(uncertainty, "the instanton log-rate uncertainty")?,
    ))
}

fn fail_point(temperature: f64, beta: f64, err: RateError) -> RatePoint {
    RatePoint {
        temperature_k: temperature,
        beta,
        regime: "below",
        log_kappa: None,
        uncertainty: None,
        cosines: 0,
        certified: false,
        error: Some(err),
    }
}

fn certify<P: Pes>(
    pes: &mut P,
    saddle: &Station,
    minima: &[Station],
    frame: RigidFrame,
) -> Result<(f64, f64), RateError> {
    let hs = hessian_one(pes, &saddle.x)?;
    let (n_neg, _) = inertia(&hs, &saddle.masses, &saddle.x, frame)?;
    require_morse_index(1, n_neg)?;
    let mut reactant_energy = f64::INFINITY;
    for geo in minima {
        if geo.x.len() != saddle.x.len() {
            return Err(GenericPesError::InvalidInput(
                "a minimum does not match the saddle dimension".into(),
            ));
        }
        let hm = hessian_one(pes, &geo.x)?;
        let masses = if geo.masses.len() == geo.x.len() {
            &geo.masses
        } else {
            &saddle.masses
        };
        let (neg, _) = inertia(&hm, masses, &geo.x, frame)?;
        require_morse_index(0, neg)?;
        let e = energy_one(pes, &geo.x)?;
        reactant_energy = reactant_energy.min(e);
    }
    let e_s = energy_one(pes, &saddle.x)?;
    let omega = unstable_omega(&hs, &saddle.masses)?;
    let barrier = finite_value(e_s - reactant_energy, "the barrier")?;
    Ok((omega, barrier))
}

fn energy_one<P: Pes>(pes: &mut P, x: &[f64]) -> Result<f64, RateError> {
    let out = pes.evaluate(x, 1, x.len(), 0);
    match out.energy.first().copied() {
        Some(energy) => finite_value(energy, "the potential energy"),
        None => Err(GenericPesError::InvalidInput(
            "the potential returned no energy".into(),
        )),
    }
}

fn hessian_one<P: Pes>(pes: &mut P, x: &[f64]) -> Result<Vec<f64>, RateError> {
    let out = pes.evaluate(x, 1, x.len(), 2);
    if out.hessian.len() != x.len() * x.len() {
        return Err(GenericPesError::InvalidInput(
            "the potential did not return a Hessian".into(),
        ));
    }
    Ok(out.hessian)
}

/// Orthonormal mass-weighted translation basis for a many-atom Cartesian frame.
///
/// Single-particle or non-3D model coordinates return an empty basis; frames
/// with at least two 3D atoms (`d >= 6 && d % 3 == 0`) return the orthonormal
/// translation generators constructed by [`global_translations`].
fn rigid_translation_basis(
    masses: &[f64],
    x: &[f64],
    frame: RigidFrame,
) -> Result<Vec<Vec<f64>>, RateError> {
    let d = x.len();
    global_translations(
        &Ring {
            beads: 1,
            dof: d,
            beta: 1.0,
            masses: masses.to_vec(),
            x: x.to_vec(),
        },
        frame,
    )
}

/// Project an orthonormal basis `V` out of a symmetric matrix `hw` via `(I - V V^T) hw (I - V V^T)`.
fn project_out_basis(hw: &mut [f64], d: usize, basis: &[Vec<f64>]) {
    for v in basis {
        let mut next = hw.to_vec();
        for a in 0..d {
            for b in 0..d {
                let row: f64 = (0..d).map(|k| v[k] * hw[k * d + b]).sum();
                let col: f64 = (0..d).map(|k| hw[a * d + k] * v[k]).sum();
                let both: f64 = (0..d)
                    .map(|k| v[k] * (0..d).map(|j| hw[k * d + j] * v[j]).sum::<f64>())
                    .sum();
                next[a * d + b] = hw[a * d + b] - v[a] * row - col * v[b] + v[a] * v[b] * both;
            }
        }
        hw.copy_from_slice(&next);
    }
}

fn ensure_finite_eigenvalues(eigenvalues: &[f64], context: &str) -> Result<(), RateError> {
    if !eigenvalues.iter().all(|v| v.is_finite()) {
        return Err(GenericPesError::InvalidInput(format!(
            "non-finite eigenvalue in {context}"
        )));
    }
    Ok(())
}

fn checked_max_abs(values: &[f64], context: &str) -> Result<f64, RateError> {
    let mut max_abs = 0.0_f64;
    for &v in values {
        if !v.is_finite() {
            return Err(GenericPesError::InvalidInput(format!(
                "non-finite value in {context}"
            )));
        }
        let av = v.abs();
        if av > max_abs {
            max_abs = av;
        }
    }
    Ok(max_abs)
}

fn checked_min_positive_mass(masses: &[f64]) -> Result<f64, RateError> {
    if masses.is_empty() {
        return Err(GenericPesError::InvalidInput("empty mass slice".into()));
    }
    let mut min_mass = f64::INFINITY;
    for &m in masses {
        if !(m.is_finite() && m > 0.0) {
            return Err(GenericPesError::InvalidInput(
                "masses must be finite and strictly positive".into(),
            ));
        }
        if m < min_mass {
            min_mass = m;
        }
    }
    Ok(min_mass)
}

/// Orthonormal mass-weighted infinitesimal rotation basis in the complement of
/// `trans_basis` for a 3D multi-atom Cartesian frame (`d >= 6 && d % 3 == 0`).
///
/// Linear configurations return 2 vectors; non-linear configurations return 3.
/// A degenerate or mismatched geometry whose rotational rank does not match
/// `rigid_mode_count(frame, atoms) - rigid_translations(frame, atoms)` is
/// refused with [`GenericPesError::DegenerateRotationBasis`].
fn rigid_rotation_basis(
    masses: &[f64],
    x: &[f64],
    trans_basis: &[Vec<f64>],
    frame: RigidFrame,
) -> Result<Vec<Vec<f64>>, RateError> {
    let d = x.len();
    if masses.len() != d {
        return Err(GenericPesError::InvalidInput(
            "mass/coordinate length mismatch in rigid_rotation_basis".into(),
        ));
    }
    for &m in masses {
        if !(m.is_finite() && m > 0.0) {
            return Err(GenericPesError::InvalidInput(
                "non-finite or non-positive mass in rigid_rotation_basis".into(),
            ));
        }
    }
    for &coord in x {
        if !coord.is_finite() {
            return Err(GenericPesError::InvalidInput(
                "non-finite coordinate in rigid_rotation_basis".into(),
            ));
        }
    }
    let atoms = frame_atoms(frame, d)?;
    let expected_rot =
        rigid_mode_count(frame, atoms).saturating_sub(rigid_translations(frame, atoms));
    if expected_rot == 0 {
        return Ok(Vec::new());
    }
    let n_atoms = atoms;
    let total_mass: f64 = (0..n_atoms).map(|a| masses[3 * a]).sum();
    if !(total_mass > 0.0 && total_mass.is_finite()) {
        return Err(GenericPesError::InvalidInput(
            "non-finite total mass in rigid_rotation_basis".into(),
        ));
    }
    let mut com = [0.0_f64; 3];
    for a in 0..n_atoms {
        let m = masses[3 * a];
        for c in 0..3 {
            com[c] += m * x[3 * a + c];
        }
    }
    for c in &mut com {
        *c /= total_mass;
    }
    let mut raw = vec![vec![0.0_f64; d]; 3];
    for a in 0..n_atoms {
        let w = masses[3 * a].sqrt();
        let dx = x[3 * a] - com[0];
        let dy = x[3 * a + 1] - com[1];
        let dz = x[3 * a + 2] - com[2];
        raw[0][3 * a + 1] = -w * dz;
        raw[0][3 * a + 2] = w * dy;
        raw[1][3 * a] = w * dz;
        raw[1][3 * a + 2] = -w * dx;
        raw[2][3 * a] = -w * dy;
        raw[2][3 * a + 1] = w * dx;
    }
    let mut max_raw_norm = 0.0_f64;
    for v in &raw {
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !norm.is_finite() {
            return Err(GenericPesError::InvalidInput(
                "non-finite rotation generator norm".into(),
            ));
        }
        if norm > max_raw_norm {
            max_raw_norm = norm;
        }
    }
    if max_raw_norm == 0.0 {
        return Err(GenericPesError::DegenerateRotationBasis(format!(
            "rotation generators vanish: retained 0 rotational modes, expected {expected_rot} for {frame:?}"
        )));
    }
    let mut rot_basis: Vec<Vec<f64>> = Vec::with_capacity(3);
    for mut cand in raw {
        for _pass in 0..2 {
            for u in trans_basis.iter().chain(rot_basis.iter()) {
                let dot: f64 = cand.iter().zip(u.iter()).map(|(a, b)| a * b).sum();
                for (c, &u_val) in cand.iter_mut().zip(u.iter()) {
                    *c -= dot * u_val;
                }
            }
        }
        let norm = cand.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !norm.is_finite() {
            return Err(GenericPesError::InvalidInput(
                "non-finite orthogonalized rotation generator norm".into(),
            ));
        }
        if norm > relative_zero_tolerance(max_raw_norm, d) {
            for c in &mut cand {
                *c /= norm;
            }
            rot_basis.push(cand);
        }
    }
    if rot_basis.len() != expected_rot {
        return Err(GenericPesError::DegenerateRotationBasis(format!(
            "rotational basis rank {} does not match expected {expected_rot} for {frame:?} ({atoms} atoms)",
            rot_basis.len()
        )));
    }
    Ok(rot_basis)
}

/// Choose a derived zero-mode cutoff separating exact or quadratically coupled
/// rotational zero modes from internal vibrational modes, or refuse with
/// [`GenericPesError::SpectralExclusion`] when a soft mode in the rotational
/// subspace exceeds the derived perturbation bound.
///
/// For a `d x d` mass-weighted Hessian of spectral scale `scale`, eigensolve
/// roundoff is bounded by `roundoff = relative_zero_tolerance(scale, d)`.
/// When the rigid-rotation basis `U_rot` has vanishing first-order Rayleigh
/// curvature (`|u^T H_mw u| <= roundoff`) and off-diagonal residual
/// `rot_residual = max_u ||H_mw u||_2 < internal_ev`, the Schur-complement /
/// Temple-Kato bound limits the induced rotational eigenvalue shift to
/// `eigen_error = k_rot * rot_residual^2 / (internal_ev - rot_residual)`.
/// Any rotational-subspace mode with `rot_ev > floor` while below `internal_ev`
/// is refused with [`GenericPesError::SpectralExclusion`] rather than silently
/// projected out as a zero mode.
fn certified_zero_floor(
    hw: &[f64],
    eigenvalues: &[f64],
    order: &[usize],
    external: usize,
    rot_basis: &[Vec<f64>],
) -> Result<f64, RateError> {
    let d = eigenvalues.len();
    let scale = checked_max_abs(eigenvalues, "Hessian eigenvalues")?;
    let roundoff = relative_zero_tolerance(scale, d);
    let k_rot = rot_basis.len();
    if k_rot > 0 {
        if external + k_rot >= d {
            return Err(GenericPesError::SpectralExclusion(format!(
                "rotational subspace leaves no internal vibrational mode: external {external} + rotational {k_rot} >= dimension {d}"
            )));
        }
        let mut rot_residual = 0.0_f64;
        let mut rot_rayleigh = 0.0_f64;
        for u in rot_basis {
            let mut col_norm_sq = 0.0_f64;
            let mut rq = 0.0_f64;
            for a in 0..d {
                let mut sum = 0.0_f64;
                for b in 0..d {
                    sum += hw[a * d + b] * u[b];
                }
                col_norm_sq += sum * sum;
                rq += u[a] * sum;
            }
            let col_norm = col_norm_sq.sqrt();
            if col_norm > rot_residual {
                rot_residual = col_norm;
            }
            if rq.abs() > rot_rayleigh {
                rot_rayleigh = rq.abs();
            }
        }
        let rot_ev = eigenvalues[order[external + k_rot - 1]].abs();
        let internal_ev = eigenvalues[order[external + k_rot]].abs();
        if !(rot_residual < internal_ev && rot_ev < internal_ev) {
            return Err(GenericPesError::SpectralExclusion(format!(
                "rotational Schur separation precondition failed: rotational eigenvalue {rot_ev:.3e} or residual {rot_residual:.3e} is not strictly below internal curvature {internal_ev:.3e}"
            )));
        }
        let eigen_error = if rot_rayleigh <= roundoff {
            (k_rot as f64) * rot_residual * rot_residual / (internal_ev - rot_residual)
        } else {
            0.0
        };
        let floor = roundoff + eigen_error;
        if rot_ev > floor || floor >= internal_ev {
            return Err(GenericPesError::SpectralExclusion(format!(
                "rotational zero-mode gap is unresolved: rotational eigenvalue {rot_ev:.3e} (residual {rot_residual:.3e}, Rayleigh {rot_rayleigh:.3e}) exceeds derived zero-mode bound {floor:.3e} below internal curvature {internal_ev:.3e}"
            )));
        }
        return Ok(floor);
    }
    Ok(roundoff)
}

fn inertia(
    hess: &[f64],
    masses: &[f64],
    x: &[f64],
    frame: RigidFrame,
) -> Result<(usize, usize), RateError> {
    let d = x.len();
    let mut hw = vec![0.0; d * d];
    for a in 0..d {
        for b in 0..d {
            hw[a * d + b] = hess[a * d + b] / (masses[a] * masses[b]).sqrt();
        }
    }
    let rigid_basis = rigid_translation_basis(masses, x, frame)?;
    project_out_basis(&mut hw, d, &rigid_basis);
    let external = rigid_basis.len();
    let rot_basis = rigid_rotation_basis(masses, x, &rigid_basis, frame)?;
    let spec = jacobi_sym(&hw, d)?;
    ensure_finite_eigenvalues(&spec.eigenvalues, "Hessian inertia")?;
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&i, &j| {
        spec.eigenvalues[i]
            .abs()
            .total_cmp(&spec.eigenvalues[j].abs())
    });
    let floor = certified_zero_floor(&hw, &spec.eigenvalues, &order, external, &rot_basis)?;
    let mut n_neg = 0usize;
    let mut n_zero = 0usize;
    for (rank, &i) in order.iter().enumerate() {
        if rank < external {
            continue;
        }
        let ev = spec.eigenvalues[i];
        if ev.abs() <= floor {
            n_zero += 1;
        } else if ev < 0.0 {
            n_neg += 1;
        }
    }
    Ok((n_neg, n_zero))
}

/// Positive mass-weighted saddle frequencies, rigid zeros removed.
///
/// The most negative curvature is the unstable mode and is left in the
/// instanton fluctuation. A numerical zero of a translation or free rotation is
/// not a vibration.
fn stable_saddle_frequencies(
    hess: &[f64],
    masses: &[f64],
    x: &[f64],
    frame: RigidFrame,
) -> Result<Vec<f64>, RateError> {
    let d = x.len();
    let mut hw = vec![0.0; d * d];
    for a in 0..d {
        for b in 0..d {
            hw[a * d + b] =
                0.5 * (hess[a * d + b] + hess[b * d + a]) / (masses[a] * masses[b]).sqrt();
        }
    }
    let rigid_basis = rigid_translation_basis(masses, x, frame)?;
    project_out_basis(&mut hw, d, &rigid_basis);
    let external = rigid_basis.len();
    let rot_basis = rigid_rotation_basis(masses, x, &rigid_basis, frame)?;
    let spec = jacobi_sym(&hw, d)?;
    ensure_finite_eigenvalues(&spec.eigenvalues, "saddle frequencies")?;
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&i, &j| {
        spec.eigenvalues[i]
            .abs()
            .total_cmp(&spec.eigenvalues[j].abs())
    });
    let floor = certified_zero_floor(&hw, &spec.eigenvalues, &order, external, &rot_basis)?;
    let mut omega = Vec::new();
    for &ev in &spec.eigenvalues {
        if ev > floor {
            omega.push(ev.sqrt());
        }
    }
    Ok(omega)
}

/// `ln(2 sinh x) = x + ln(1 − e^{−2x})`, finite for every positive finite `x`.
///
/// `(2 sinh x).ln()` overflows to infinity past `x ≈ 710`, which a stiff
/// mode reaches at low temperature.
pub(crate) fn log_two_sinh(x: f64) -> f64 {
    x + (-(-2.0 * x).exp_m1()).ln()
}

fn transverse_log_sinh(omega: &[f64], beta: f64) -> f64 {
    let mut sum = 0.0;
    for &w in omega {
        sum += log_two_sinh(0.5 * beta * w);
    }
    sum
}

fn unstable_omega(hess: &[f64], masses: &[f64]) -> Result<f64, RateError> {
    let d = masses.len();
    let mut hw = vec![0.0; d * d];
    for a in 0..d {
        for b in 0..d {
            hw[a * d + b] =
                0.5 * (hess[a * d + b] + hess[b * d + a]) / (masses[a] * masses[b]).sqrt();
        }
    }
    let spec = jacobi_sym(&hw, d)?;
    ensure_finite_eigenvalues(&spec.eigenvalues, "unstable saddle frequency")?;
    let scale = checked_max_abs(&spec.eigenvalues, "unstable saddle frequency")?;
    let zero_tol = relative_zero_tolerance(scale, d);
    let mut lam = spec.eigenvalues[0];
    for &ev in &spec.eigenvalues {
        if ev < lam {
            lam = ev;
        }
    }
    if lam >= -zero_tol {
        return Err(GenericPesError::InvalidInput(
            "the saddle has no unstable mode".into(),
        ));
    }
    Ok((-lam).sqrt())
}

fn wigner_bell(beta: f64, omega: f64) -> (f64, f64) {
    let u = beta * omega;
    let wigner = 1.0 + u * u / 24.0;
    let bell = if u < 2.0 * std::f64::consts::PI * (1.0 - 1.0e-8) {
        (0.5 * u) / (0.5 * u).sin()
    } else {
        f64::INFINITY
    };
    (wigner, bell)
}

/// One-dimensional parabolic transmission, `β e^{βV} ∫ P(E) e^{-βE} dE`.
///
/// Transverse saddle and reactant vibrations are not part of this integral.
/// They cancel in the transmission coefficient when the springs match, and
/// the instanton side adds the stable-saddle factor separately so the two
/// regimes use one convention.
fn uniform_kappa(omega: f64, barrier: f64, beta: f64) -> Result<(f64, f64), RateError> {
    let _ = wigner_bell(beta, omega);
    if !(barrier > 0.0 && barrier.is_finite()) {
        return Err(GenericPesError::InvalidInput(format!(
            "the barrier must be finite and positive, got {barrier:.6e}"
        )));
    }
    let lo = -beta * barrier;
    let hi = 40.0;
    let log_integrand = |x: f64| {
        let drop = -x / beta;
        let expo = (2.0 * std::f64::consts::PI / omega) * drop;
        let log_p = if expo > 60.0 {
            -expo
        } else if expo < -60.0 {
            0.0
        } else {
            -((1.0 + expo.exp()).ln())
        };
        log_p - x
    };
    let mut lo = lo;
    if log_integrand(lo) < -40.0 {
        let mut left = lo;
        let mut right = 0.0;
        for _ in 0..50 {
            let mid = 0.5 * (left + right);
            if log_integrand(mid) < -40.0 {
                left = mid;
            } else {
                right = mid;
            }
        }
        lo = left;
    }
    let integrate =
        |n: usize, lo: f64| gauss_jacobi_quad::log_stable_trapezoid(lo, hi, n, log_integrand);
    let coarse = integrate(80, lo)?;
    let fine = integrate(160, lo)?;
    if coarse <= 0.0 || fine <= 0.0 {
        return Err(GenericPesError::Solver(
            "the uniform integral vanished".into(),
        ));
    }
    let unc = (fine.ln() - coarse.ln()).abs();
    if unc > 1.0e-3 {
        let finer = integrate(320, lo)?;
        return Ok((finer, (finer.ln() - fine.ln()).abs()));
    }
    Ok((fine, unc))
}

struct Orbit {
    coeff: Vec<f64>,
    k: usize,
    beta: f64,
    shape: ShapeBounds,
    certified: bool,
}

fn dealias_m(k: usize) -> usize {
    if k <= 1 {
        return 2;
    }
    ((3 * k - 1) / 2).max(2)
}

fn residual<P: Pes>(
    pes: &mut P,
    coeff: &[f64],
    k: usize,
    d: usize,
    beta: f64,
    masses: &[f64],
) -> Result<Vec<f64>, RateError> {
    let m = dealias_m(k);
    let x = gauss_jacobi_quad::direct_cosine_synthesize(coeff, k, d, m)?;
    let out: PesOut = pes.evaluate(&x, m + 1, d, 1);
    if out.gradient.len() != x.len() {
        return Err(GenericPesError::InvalidInput(
            "the potential did not return a gradient".into(),
        ));
    }
    let mut force = gauss_jacobi_quad::direct_project(&out.gradient, m, k, d, beta)?;
    let omega = 2.0 * std::f64::consts::PI / beta;
    for mode in 1..k {
        let spring = (omega * mode as f64).powi(2) * (beta / 2.0);
        for a in 0..d {
            force[mode * d + a] += masses[a] * spring * coeff[mode * d + a];
        }
    }
    Ok(force)
}

fn grow<P: Pes>(
    pes: &mut P,
    x_ts: &[f64],
    masses: &[f64],
    omega: f64,
    beta: f64,
    barrier: f64,
) -> Result<Orbit, RateError> {
    let d = x_ts.len();
    let mode = unstable_mode(pes, x_ts, masses)?;
    let amp = bracket(pes, x_ts, &mode, masses, beta)?;
    let mass_min = checked_min_positive_mass(masses)?;
    let shape = ShapeBounds {
        hess: omega * omega * mass_min,
        hess_lip: omega * omega * omega,
        gap: omega * omega * 1.0e-3,
    };
    let _ = barrier;
    let mut k = 4usize;
    let cap = matsubara_cap(beta, shape.hess, mass_min);
    let mut coeff = vec![0.0; k * d];
    for a in 0..d {
        coeff[a] = x_ts[a];
        coeff[d + a] = amp * mode[a];
    }
    loop {
        coeff = newton(pes, &coeff, k, masses, beta)?;
        let bound = tail_bound(&coeff, k, beta, masses, shape);
        if truncation_allows_stop(&bound, TAIL_TOL) || k >= cap {
            return Ok(Orbit {
                coeff,
                k,
                beta,
                shape,
                certified: truncation_allows_stop(&bound, TAIL_TOL),
            });
        }
        let next = (k * 2).min(cap);
        let mut grown = vec![0.0; next * d];
        grown[..k * d].copy_from_slice(&coeff[..k * d]);
        coeff = grown;
        k = next;
    }
}

fn regrow<P: Pes>(
    pes: &mut P,
    orbit: &mut Orbit,
    masses: &[f64],
    beta: f64,
    barrier: f64,
) -> Result<(), RateError> {
    let _ = barrier;
    let d = masses.len();
    let mass_min = checked_min_positive_mass(masses)?;
    // One dense factorization, one unknown per coordinate.
    let cap = matsubara_cap(beta, orbit.shape.hess, mass_min).min(256 / d.max(1));
    while (orbit.beta - beta).abs() > 1.0e-8 * beta.max(orbit.beta) {
        let next_beta = if beta > orbit.beta {
            (orbit.beta * 1.15).min(beta)
        } else {
            (orbit.beta / 1.15).max(beta)
        };
        orbit.coeff = newton(pes, &orbit.coeff, orbit.k, masses, next_beta)?;
        orbit.beta = next_beta;
        let bound = tail_bound(&orbit.coeff, orbit.k, orbit.beta, masses, orbit.shape);
        orbit.certified = truncation_allows_stop(&bound, TAIL_TOL);
        if orbit.certified || orbit.k >= cap {
            continue;
        }
        let next = (orbit.k * 2).min(cap);
        if next == orbit.k {
            continue;
        }
        let mut grown = vec![0.0; next * d];
        grown[..orbit.k * d].copy_from_slice(&orbit.coeff);
        match newton(pes, &grown, next, masses, orbit.beta) {
            Ok(coeff) => {
                orbit.coeff = coeff;
                orbit.k = next;
                let bound = tail_bound(&orbit.coeff, orbit.k, orbit.beta, masses, orbit.shape);
                orbit.certified = truncation_allows_stop(&bound, TAIL_TOL);
            }
            Err(_) => {
                // The coarser orbit still satisfies its own residual.
            }
        }
    }
    Ok(())
}

fn newton<P: Pes>(
    pes: &mut P,
    coeff: &[f64],
    k: usize,
    masses: &[f64],
    beta: f64,
) -> Result<Vec<f64>, RateError> {
    let d = masses.len();
    let n = k * d;
    if n > 256 {
        return Err(GenericPesError::Solver(format!(
            "dense Newton stops at {n} unknowns; the cosine count is past that"
        )));
    }
    let mut coeff = coeff.to_vec();
    for _ in 0..25 {
        let r = residual(pes, &coeff, k, d, beta, masses)?;
        let norm = checked_max_abs(&r, "Newton residual")?;
        if norm < NEWTON_TOL {
            return Ok(coeff);
        }
        let mut jac = vec![0.0; n * n];
        let step = 1.0e-6 * (1.0 + coeff.iter().map(|v| v * v).sum::<f64>().sqrt());
        for col in 0..n {
            coeff[col] += step;
            let moved = residual(pes, &coeff, k, d, beta, masses)?;
            coeff[col] -= step;
            for row in 0..n {
                jac[row * n + col] = (moved[row] - r[row]) / step;
            }
        }
        let mut rhs: Vec<f64> = r.iter().map(|v| -v).collect();
        solve_dense(&jac, &mut rhs)?;
        let mut length = 1.0;
        let mut accepted = false;
        for _half in 0..8 {
            let mut trial = coeff.clone();
            for i in 0..n {
                trial[i] += length * rhs[i];
            }
            let tr = residual(pes, &trial, k, d, beta, masses)?;
            let tnorm = checked_max_abs(&tr, "Newton trial residual")?;
            if tnorm < norm {
                coeff = trial;
                accepted = true;
                break;
            }
            length *= 0.5;
        }
        if !accepted {
            return Err(GenericPesError::Solver(format!(
                "Newton rejected at residual {norm:.3e} with {k} cosines"
            )));
        }
    }
    Err(GenericPesError::Solver(format!(
        "Newton stopped before the residual tolerance with {k} cosines"
    )))
}

fn solve_dense(a: &[f64], rhs: &mut [f64]) -> Result<(), RateError> {
    let n = rhs.len();
    let Some(cells) = n.checked_mul(n) else {
        return Err(GenericPesError::Saddle(SaddleError::Shape(format!(
            "dense system size {n} overflows"
        ))));
    };
    let a_view = ArrayView2::from_shape((n, n), a).map_err(|_| {
        GenericPesError::Saddle(SaddleError::Shape(format!(
            "expected {cells} entries for {n}x{n} matrix, got {}",
            a.len()
        )))
    })?;
    let b_view = ArrayView1::from_shape(n, rhs).map_err(|_| {
        GenericPesError::Saddle(SaddleError::Shape(format!(
            "expected {n} entries in rhs, got {}",
            rhs.len()
        )))
    })?;
    let sol = rgsaddle_solve_dense(a_view, b_view)?;
    rhs.copy_from_slice(sol.as_slice().ok_or_else(|| {
        GenericPesError::Saddle(SaddleError::Solver("non-contiguous solution".into()))
    })?);
    Ok(())
}

fn unstable_mode<P: Pes>(pes: &mut P, x: &[f64], masses: &[f64]) -> Result<Vec<f64>, RateError> {
    let hess = hessian_one(pes, x)?;
    let d = x.len();
    let mut hw = vec![0.0; d * d];
    for a in 0..d {
        for b in 0..d {
            hw[a * d + b] =
                0.5 * (hess[a * d + b] + hess[b * d + a]) / (masses[a] * masses[b]).sqrt();
        }
    }
    let spec = jacobi_sym(&hw, d)?;
    ensure_finite_eigenvalues(&spec.eigenvalues, "unstable mode")?;
    let scale = checked_max_abs(&spec.eigenvalues, "unstable mode")?;
    let zero_tol = relative_zero_tolerance(scale, d);
    let mut k = 0usize;
    for i in 1..d {
        if spec.eigenvalues[i] < spec.eigenvalues[k] {
            k = i;
        }
    }
    if spec.eigenvalues[k] >= -zero_tol {
        return Err(GenericPesError::InvalidInput(
            "the saddle has no unstable mode".into(),
        ));
    }
    let mut mode = vec![0.0; d];
    for a in 0..d {
        mode[a] = spec.vectors[a * d + k] / masses[a].sqrt();
    }
    let norm = mode.iter().map(|v| v * v).sum::<f64>().sqrt();
    for v in &mut mode {
        *v /= norm;
    }
    Ok(mode)
}

fn bracket<P: Pes>(
    pes: &mut P,
    x: &[f64],
    mode: &[f64],
    masses: &[f64],
    beta: f64,
) -> Result<f64, RateError> {
    let d = x.len();
    let slope = |amp: f64, pes: &mut P| -> Result<f64, RateError> {
        let mut coeff = vec![0.0; 2 * d];
        for a in 0..d {
            coeff[a] = x[a];
            coeff[d + a] = amp * mode[a];
        }
        let r = residual(pes, &coeff, 2, d, beta, masses)?;
        Ok((0..d).map(|a| r[d + a] * mode[a]).sum())
    };
    let mut lo = 1.0e-3;
    let mut hi = lo;
    let mut guard = 0;
    while slope(hi, pes)? < 0.0 {
        lo = hi;
        hi *= 2.0;
        guard += 1;
        if guard > 40 {
            return Err(GenericPesError::Solver(
                "the unstable cosine did not turn the action up".into(),
            ));
        }
    }
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if slope(mid, pes)? < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

fn matsubara_cap(beta: f64, hess: f64, mass_min: f64) -> usize {
    let curv = hess.abs() / mass_min.max(1.0e-30);
    let j0 = ((beta * curv.max(0.0).sqrt()) / (2.0 * std::f64::consts::PI))
        .ceil()
        .max(1.0) as usize;
    (j0 * 32).clamp(16, 256)
}

fn checked_log_abs(value: f64, context: &str) -> Result<f64, RateError> {
    let magnitude = value.abs();
    if !magnitude.is_normal() {
        return Err(RateError::Numerical(format!(
            "{context} is zero, subnormal, or non-finite"
        )));
    }
    Ok(magnitude.ln())
}

fn checked_log_positive(value: f64, context: &str) -> Result<f64, RateError> {
    if !value.is_normal() || value.is_sign_negative() {
        return Err(RateError::Numerical(format!(
            "{context} is not a positive normal value: {value}"
        )));
    }
    Ok(value.ln())
}

/// Primed log-determinant of the Fourier Hill matrix, and the number of
/// negative eigenvalues kept in that product.
///
/// The product skips one eigenvalue, the one nearest zero. That is the
/// instanton time-translation mode. Rigid translations and rotations of a
/// many-atom frame are not removed here; they are removed only when the
/// saddle and minimum indices are counted. The matching free-particle term
/// in the caller subtracts `d - 1` coordinates.
fn fourier_fluctuation<P: Pes>(
    pes: &mut P,
    coeff: &[f64],
    k: usize,
    beta: f64,
    masses: &[f64],
) -> Result<(f64, usize), RateError> {
    let d = masses.len();
    let nq = if d == 1 {
        512.max(8 * k)
    } else {
        256.max(8 * k)
    };
    let mut x = vec![0.0; nq * d];
    for j in 0..nq {
        let theta = 2.0 * std::f64::consts::PI * j as f64 / nq as f64;
        let fold = if theta <= std::f64::consts::PI {
            theta
        } else {
            2.0 * std::f64::consts::PI - theta
        };
        for a in 0..d {
            let mut s = 0.0;
            for mode in 0..k {
                s += coeff[mode * d + a] * (mode as f64 * fold).cos();
            }
            x[j * d + a] = s;
        }
    }
    let out = pes.evaluate(&x, nq, d, 2);
    if out.hessian.len() != nq * d * d {
        return Err(GenericPesError::InvalidInput("hessian missing".into()));
    }
    // The transverse oscillator's Matsubara product only closes against
    // ln(2 sinh(βω/2)) once the window reaches the curvature scale.
    let modes = if d == 1 {
        128usize.min(nq / 4).max(8)
    } else {
        let curvature_modes =
            ((16.0 * beta / (2.0 * std::f64::consts::PI)).ceil() as usize).max(16);
        curvature_modes.min(nq / 4).min(80)
    };
    if d * (2 * modes + 1) > 400 {
        return Err(GenericPesError::InvalidInput(
            "fluctuation matrix is larger than the dense Hill window".into(),
        ));
    }
    let n_mode = 2 * modes + 1;
    let n = d * n_mode;
    let mut matrix = vec![0.0; n * n];
    let mut spectrum = vec![0.0; nq * d * d];
    for j in 0..nq {
        for a in 0..d {
            for b in 0..d {
                let mut acc = 0.0;
                for t in 0..nq {
                    let ang = -2.0 * std::f64::consts::PI * (t * j) as f64 / nq as f64;
                    let h = out.hessian[(t * d + a) * d + b] / (masses[a] * masses[b]).sqrt();
                    acc += h * ang.cos();
                }
                spectrum[(j * d + a) * d + b] = acc / nq as f64;
            }
        }
    }
    for j in 0..n_mode {
        let j_mode = j as isize - modes as isize;
        let nu2 = (2.0 * std::f64::consts::PI * j_mode as f64 / beta).powi(2);
        for a in 0..d {
            matrix[(j * d + a) * n + (j * d + a)] += nu2;
        }
        for i in 0..n_mode {
            let i_mode = i as isize - modes as isize;
            let mut lag = j_mode - i_mode;
            lag = ((lag % nq as isize) + nq as isize) % nq as isize;
            for a in 0..d {
                for b in 0..d {
                    matrix[(j * d + a) * n + (i * d + b)] +=
                        spectrum[(lag as usize * d + a) * d + b];
                }
            }
        }
    }
    let spec = jacobi_sym(&matrix, n)?;
    ensure_finite_eigenvalues(&spec.eigenvalues, "Fourier Hill fluctuation")?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        spec.eigenvalues[i]
            .abs()
            .total_cmp(&spec.eigenvalues[j].abs())
    });
    let mut logdet = 0.0;
    let mut n_negative_kept = 0usize;
    for &idx in order.iter().skip(1) {
        logdet += checked_log_abs(spec.eigenvalues[idx], "retained Hill eigenvalue")?;
        if spec.eigenvalues[idx] < 0.0 {
            n_negative_kept += 1;
        }
    }
    let mut free = 0.0;
    for mode in 1..=modes {
        let nu = 2.0 * std::f64::consts::PI * mode as f64 / beta;
        free += d as f64 * 2.0 * (nu * nu).ln();
    }
    // The finite Hill window omits Matsubara indices past `modes`. Their
    // product against the mean curvature is the closed sinh (or sin) tail.
    // Without it a cold but still smooth instanton is high by the omitted
    // half-ratio, which on sech² at b=2 is 0.028.
    let mut mean = vec![0.0; d * d];
    for a in 0..d {
        for b in 0..d {
            mean[a * d + b] = spectrum[a * d + b];
        }
    }
    let mean_ev = jacobi_sym(&mean, d)?;
    ensure_finite_eigenvalues(&mean_ev.eigenvalues, "mean Hill curvature")?;
    let mean_scale = checked_max_abs(&mean_ev.eigenvalues, "mean Hill curvature")?;
    let mean_zero = relative_zero_tolerance(mean_scale, d);
    let mut tail = 0.0;
    for &omega2 in &mean_ev.eigenvalues {
        let mut partial = 0.0;
        for mode in 1..=modes {
            let nu = 2.0 * std::f64::consts::PI * mode as f64 / beta;
            partial += checked_log_abs(nu * nu + omega2, "retained Matsubara tail eigenvalue")?
                - (nu * nu).ln();
        }
        let full = if omega2 > mean_zero {
            let arg = 0.5 * beta * omega2.sqrt();
            let sinh = arg.sinh();
            if sinh.is_finite() {
                checked_log_positive(sinh / arg, "stable closed Hill tail")?
            } else {
                log_two_sinh(arg) - std::f64::consts::LN_2 - arg.ln()
            }
        } else if omega2 < -mean_zero {
            let arg = 0.5 * beta * (-omega2).sqrt();
            checked_log_abs(arg.sin() / arg, "unstable closed Hill tail")?
        } else {
            0.0
        };
        tail += 2.0 * (full - partial);
    }
    Ok((logdet - free + tail, n_negative_kept))
}

fn score<P: Pes>(
    pes: &mut P,
    orbit: &Orbit,
    masses: &[f64],
    v_barrier: f64,
    transverse: &[f64],
) -> Result<(f64, f64, bool), RateError> {
    let d = masses.len();
    let k = orbit.k;
    let beta = orbit.beta;
    // Kinetic B from the cosine series, the uniform-grid identity.
    let omega = 2.0 * std::f64::consts::PI / beta;
    let mut b_int = 0.0;
    for mode in 1..k {
        for a in 0..d {
            let c = orbit.coeff[mode * d + a];
            b_int += masses[a] * (omega * mode as f64).powi(2) * (beta / 2.0) * c * c;
        }
    }
    let m = dealias_m(k);
    let (_, _, weight) = gauss_jacobi_quad::half_period_grid(m, beta)?;
    let mut pot = 0.0;
    let x = gauss_jacobi_quad::direct_cosine_synthesize(&orbit.coeff, k, d, m)?;
    let out = pes.evaluate(&x, m + 1, d, 0);
    if out.energy.len() != m + 1 {
        return Err(GenericPesError::InvalidInput(
            "the potential did not return an energy".into(),
        ));
    }
    for energy in &out.energy {
        finite_value(*energy, "the potential energy")?;
    }
    for j in 0..=m {
        pot += weight[j] * (out.energy[j] - v_barrier);
    }
    let action = pot + 0.5 * b_int;
    let bound = tail_bound(&orbit.coeff, k, beta, masses, orbit.shape);
    // Gel'fand–Yaglom on a short Fourier Hill matrix of the mass-weighted
    // curvature. The zero mode is the single eigenvalue nearest zero. Rigid
    // translations and rotations are not projected out of this matrix.
    let (fluct, n_negative_kept) = fourier_fluctuation(pes, &orbit.coeff, k, beta, masses)?;
    require_morse_index(1, n_negative_kept)?;
    let phase =
        0.5 * checked_log_positive(2.0 * std::f64::consts::PI * b_int, "instanton phase norm")?;
    let raw = -0.5 * fluct - ((d as f64) - 1.0) * beta.ln();
    // `raw` compares the fluctuation with a free particle in every coordinate.
    // The unstable mode stays in that determinant. Each stable saddle
    // frequency contributes ln(2 sinh(βω/2)) once, which is the transverse
    // factor of the classical-TST transmission coefficient. In one dimension
    // the sum is empty.
    let log_kappa = raw + phase - action + transverse_log_sinh(transverse, beta);
    let unc = if bound.stable {
        bound.ln_kappa
    } else {
        TAIL_TOL
    };
    let (log_kappa, unc) = publish_log(log_kappa, unc)?;
    Ok((log_kappa, unc, orbit.certified && bound.stable))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Eckart;

    impl Pes for Eckart {
        fn evaluate(&mut self, x: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesOut {
            let mut energy = vec![0.0; n_geom];
            let mut gradient = vec![0.0; n_geom * n_dof];
            let mut hessian = vec![0.0; n_geom * n_dof * n_dof];
            for g in 0..n_geom {
                let q = x[g * n_dof];
                let c = 1.0 / q.cosh();
                let t = q.tanh();
                energy[g] = c * c;
                if deriv >= 1 {
                    gradient[g * n_dof] = -2.0 * c * c * t;
                }
                if deriv >= 2 {
                    hessian[(g * n_dof) * n_dof] = 2.0 * c * c * (2.0 * t * t - c * c);
                }
            }
            PesOut {
                energy,
                gradient,
                hessian,
            }
        }
    }

    #[test]
    fn transverse_log_sinh_stays_finite_for_a_stiff_mode_at_low_temperature() {
        // beta * omega / 2 = 1000, where (2 sinh x).ln() is infinite.
        let value = transverse_log_sinh(&[1.0], 2000.0);
        assert!(value.is_finite(), "{value}");
        assert!((value - 1000.0).abs() <= 1.0e-12 * 1000.0, "{value}");
        let small = transverse_log_sinh(&[1.0], 1.0);
        assert!((small - (2.0 * 0.5_f64.sinh()).ln()).abs() <= 4.0 * f64::EPSILON);
    }

    #[test]
    fn a_temperature_without_a_period_is_refused() {
        let saddle = Station {
            x: vec![0.0],
            masses: vec![1.0],
        };
        let minima = [Station {
            x: vec![-12.0],
            masses: vec![1.0],
        }];
        let omega = 2.0_f64.sqrt();
        let t_c = omega / (2.0 * std::f64::consts::PI * KB_HARTREE);
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let got = rate(
                &mut Eckart,
                &saddle,
                &minima,
                &[t_c * 0.5, bad],
                RigidFrame::Internal,
            );
            match got {
                Err(GenericPesError::InvalidInput(message)) => {
                    assert!(message.contains("not finite and positive"), "{message}")
                }
                other => panic!("temperature {bad}: {other:?}"),
            }
        }
    }

    /// Energy is the Eckart value at one geometry and NaN on a path sample.
    struct PathNan;

    impl Pes for PathNan {
        fn evaluate(&mut self, x: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesOut {
            let mut out = Eckart.evaluate(x, n_geom, n_dof, deriv);
            if n_geom > 1 {
                for value in &mut out.energy {
                    *value = f64::NAN;
                }
            }
            out
        }
    }

    struct NanEnergy;

    impl Pes for NanEnergy {
        fn evaluate(&mut self, x: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesOut {
            let mut out = Eckart.evaluate(x, n_geom, n_dof, deriv);
            for value in &mut out.energy {
                *value = f64::NAN;
            }
            out
        }
    }

    #[test]
    fn a_non_finite_potential_is_not_a_certified_rate() {
        let omega = 2.0_f64.sqrt();
        let t_c = omega / (2.0 * std::f64::consts::PI * KB_HARTREE);
        let saddle = Station {
            x: vec![0.0],
            masses: vec![1.0],
        };
        let minima = [Station {
            x: vec![-12.0],
            masses: vec![1.0],
        }];
        for (label, temperature) in [("above", t_c * 1.5), ("below", t_c * 0.5)] {
            let err = rate(
                &mut NanEnergy,
                &saddle,
                &minima,
                &[temperature],
                RigidFrame::Internal,
            )
            .expect_err(label);
            match err {
                GenericPesError::Numerical(message) => {
                    assert_eq!(message, "the potential energy is not finite", "{label}")
                }
                other => panic!("{label}: {other:?}"),
            }
        }
        let points = rate(
            &mut PathNan,
            &saddle,
            &minima,
            &[t_c * 0.5],
            RigidFrame::Internal,
        )
        .expect("path");
        assert_eq!(points.len(), 1);
        let point = &points[0];
        assert!(point.log_kappa.is_none(), "{point:?}");
        assert!(!point.certified);
        match &point.error {
            Some(GenericPesError::Numerical(message)) => {
                assert_eq!(message, "the potential energy is not finite")
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn above_crossover_is_finite_and_the_saddle_is_index_one() {
        let saddle = Station {
            x: vec![0.0],
            masses: vec![1.0],
        };
        let far = 12.0_f64;
        let minima = [
            Station {
                x: vec![-far],
                masses: vec![1.0],
            },
            Station {
                x: vec![far],
                masses: vec![1.0],
            },
        ];
        let mut pes = Eckart;
        // ω = √2, β_c = 2π/ω, crossover in kelvin is 1/(k_B β_c).
        let omega = 2.0_f64.sqrt();
        let t_c = omega / (2.0 * std::f64::consts::PI * KB_HARTREE);
        let points = rate(
            &mut pes,
            &saddle,
            &minima,
            &[t_c * 1.5, t_c * 0.5],
            RigidFrame::Internal,
        )
        .expect("rate");
        assert_eq!(points.len(), 2);
        let above = points.iter().find(|p| p.regime == "above").expect("above");
        let log_kappa = above.log_kappa.expect("kappa");
        // Same uniform transmission as the Python entry on this sech^2 barrier.
        assert!(
            (log_kappa - 0.6751043683475159).abs() < 1.0e-9,
            "{log_kappa}"
        );
        assert!(above.error.is_none());
        let below = points.iter().find(|p| p.regime == "below").expect("below");
        // sech² is the symmetric Eckart barrier with α = π√2. At b=2 the
        // closed form is ln(2 sqrt(πα/b)) + α(b−1)²/b.
        let below_log = below.log_kappa.expect("below kappa");
        let closed = 3.886031740348542_f64;
        assert!((below_log - closed).abs() < 1.0e-6, "{below_log}");
        assert!(below.error.is_none());

        let invalid_saddle = Station {
            x: vec![far],
            masses: vec![1.0],
        };
        assert!(matches!(
            rate(
                &mut pes,
                &invalid_saddle,
                &minima,
                &[t_c],
                RigidFrame::Internal,
            )
            .expect_err("index-zero saddle"),
            RateError::Index {
                expected: 1,
                found: 0,
            }
        ));
    }

    /// Separable Eckart: `sech²(x) + ½ y²`. The transmission coefficient is the
    /// one-dimensional closed form. The transverse `ln(2 sinh(βω/2))` is what
    /// makes the free-particle Hill ratio agree with it.
    struct SeparableEckart;

    impl Pes for SeparableEckart {
        fn evaluate(&mut self, x: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesOut {
            let mut energy = vec![0.0; n_geom];
            let mut gradient = vec![0.0; n_geom * n_dof];
            let mut hessian = vec![0.0; n_geom * n_dof * n_dof];
            for g in 0..n_geom {
                let q = x[g * n_dof];
                let y = x[g * n_dof + 1];
                let c = 1.0 / q.cosh();
                let t = q.tanh();
                energy[g] = c * c + 0.5 * y * y;
                if deriv >= 1 {
                    gradient[g * n_dof] = -2.0 * c * c * t;
                    gradient[g * n_dof + 1] = y;
                }
                if deriv >= 2 {
                    let base = g * n_dof * n_dof;
                    hessian[base] = 2.0 * c * c * (2.0 * t * t - c * c);
                    hessian[base + n_dof + 1] = 1.0;
                }
            }
            PesOut {
                energy,
                gradient,
                hessian,
            }
        }
    }

    struct BifurcatingEckart;

    impl Pes for BifurcatingEckart {
        fn evaluate(&mut self, x: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesOut {
            let mut energy = vec![0.0; n_geom];
            let mut gradient = vec![0.0; n_geom * n_dof];
            let mut hessian = vec![0.0; n_geom * n_dof * n_dof];
            for (geometry, coordinates) in x.chunks_exact(n_dof).take(n_geom).enumerate() {
                let q = coordinates[0];
                let y = coordinates[1];
                let sech = 1.0 / q.cosh();
                let tanh = q.tanh();
                let gaussian = (-q * q).exp();
                let q2 = q * q;
                let transverse = 1.0 - 20.0 * q2 * gaussian;
                let transverse_prime = -40.0 * q * (1.0 - q2) * gaussian;
                let transverse_second = -40.0 * (1.0 - 5.0 * q2 + 2.0 * q2 * q2) * gaussian;
                energy[geometry] = sech * sech + 0.5 * transverse * y * y;
                if deriv >= 1 {
                    let base = geometry * n_dof;
                    gradient[base] = -2.0 * sech * sech * tanh + 0.5 * transverse_prime * y * y;
                    gradient[base + 1] = transverse * y;
                }
                if deriv >= 2 {
                    let base = geometry * n_dof * n_dof;
                    hessian[base] = 2.0 * sech * sech * (2.0 * tanh * tanh - sech * sech)
                        + 0.5 * transverse_second * y * y;
                    hessian[base + 1] = transverse_prime * y;
                    hessian[base + n_dof] = transverse_prime * y;
                    hessian[base + n_dof + 1] = transverse;
                }
            }
            PesOut {
                energy,
                gradient,
                hessian,
            }
        }
    }

    fn closed_eckart(alpha: f64, b: f64) -> f64 {
        (2.0 * (std::f64::consts::PI * alpha / b).sqrt()).ln() + alpha * (b - 1.0).powi(2) / b
    }

    #[test]
    fn gi_rate_matches_the_separable_eckart_transmission() {
        let saddle = Station {
            x: vec![0.0, 0.0],
            masses: vec![1.0, 1.0],
        };
        let far = 12.0_f64;
        let minima = [
            Station {
                x: vec![-far, 0.0],
                masses: vec![1.0, 1.0],
            },
            Station {
                x: vec![far, 0.0],
                masses: vec![1.0, 1.0],
            },
        ];
        let omega = 2.0_f64.sqrt();
        let t_c = omega / (2.0 * std::f64::consts::PI * KB_HARTREE);
        let alpha = std::f64::consts::PI * omega;
        let mut pes = SeparableEckart;
        let ratios = [0.9_f64, 0.5, 0.2];
        let points = rate(
            &mut pes,
            &saddle,
            &minima,
            &ratios.iter().map(|r| t_c * r).collect::<Vec<_>>(),
            RigidFrame::Internal,
        )
        .expect("rate");
        let above = rate(
            &mut pes,
            &saddle,
            &minima,
            &[t_c * 1.5],
            RigidFrame::Internal,
        )
        .expect("above");
        let above_log = above[0].log_kappa.expect("uniform");
        // Same uniform number as the one-dimensional sech² barrier.
        assert!(
            (above_log - 0.6751043683475159).abs() < 1.0e-9,
            "{above_log}"
        );
        for (point, ratio) in points.iter().zip(ratios.iter()) {
            let b = 1.0 / ratio;
            let closed = closed_eckart(alpha, b);
            let log_kappa = point.log_kappa.expect("kappa");
            assert!(
                (log_kappa - closed).abs() < 1.0e-4,
                "b={b} rate {log_kappa} closed {closed}"
            );
            assert!(point.error.is_none(), "{:?}", point.error);
        }
    }

    #[test]
    fn rate_sweep_aborts_on_a_bifurcated_morse_sector() {
        let saddle = Station {
            x: vec![0.0, 0.0],
            masses: vec![1.0, 1.0],
        };
        let far = 12.0;
        let minima = [
            Station {
                x: vec![-far, 0.0],
                masses: vec![1.0, 1.0],
            },
            Station {
                x: vec![far, 0.0],
                masses: vec![1.0, 1.0],
            },
        ];
        let crossover = 2.0_f64.sqrt() / (2.0 * std::f64::consts::PI * KB_HARTREE);
        let mut pes = BifurcatingEckart;
        assert!(matches!(
            rate(
                &mut pes,
                &saddle,
                &minima,
                &[0.5 * crossover],
                RigidFrame::Internal,
            ),
            Err(GenericPesError::Index {
                expected: 1,
                found,
            }) if found != 1
        ));
    }

    #[test]
    fn inertia_refuses_nan_and_derives_rigid_translation_rank() {
        let nan_hess = [f64::NAN, 0.0, 0.0, 1.0];
        let err = inertia(&nan_hess, &[1.0, 1.0], &[0.0, 0.0], RigidFrame::Internal)
            .expect_err("NaN Hessian must fail");
        assert!(matches!(
            err,
            GenericPesError::Saddle(rgsaddle::SaddleError::NonFinite(_))
        ));
        let non_finite_ev =
            ensure_finite_eigenvalues(&[1.0, f64::NAN], "test").expect_err("NaN eigenvalue");
        assert!(matches!(non_finite_ev, GenericPesError::InvalidInput(_)));
        assert!(matches!(
            checked_min_positive_mass(&[1.0, f64::NAN, 2.0]),
            Err(GenericPesError::InvalidInput(_))
        ));
        assert!(matches!(
            checked_min_positive_mass(&[1.0, f64::INFINITY, 2.0]),
            Err(GenericPesError::InvalidInput(_))
        ));
        assert!(matches!(
            checked_min_positive_mass(&[1.0, 0.0, 2.0]),
            Err(GenericPesError::InvalidInput(_))
        ));
        assert!(matches!(
            rigid_rotation_basis(
                &[1.0; 6],
                &[0.0, 0.0, 0.0, f64::NAN, 0.0, 0.0],
                &[],
                RigidFrame::Molecule { linear: true }
            ),
            Err(GenericPesError::InvalidInput(_))
        ));
        assert!(matches!(
            rigid_rotation_basis(
                &[1.0, 1.0, 1.0, f64::NAN, 1.0, 1.0],
                &[0.0; 6],
                &[],
                RigidFrame::Molecule { linear: true }
            ),
            Err(GenericPesError::InvalidInput(_))
        ));
        assert!(matches!(
            rigid_rotation_basis(
                &[1.0, f64::INFINITY],
                &[0.0, 0.0],
                &[],
                RigidFrame::Internal
            ),
            Err(GenericPesError::InvalidInput(_))
        ));
        assert!(matches!(
            rigid_rotation_basis(
                &[1.0, f64::INFINITY, 1.0, 1.0, 1.0, 1.0],
                &[0.0; 6],
                &[],
                RigidFrame::Molecule { linear: true }
            ),
            Err(GenericPesError::InvalidInput(_))
        ));
        assert!(matches!(
            rigid_rotation_basis(
                &[1.0e200; 6],
                &[-1.0e200, 0.0, 0.0, 1.0e200, 0.0, 0.0],
                &[],
                RigidFrame::Molecule { linear: true }
            ),
            Err(GenericPesError::InvalidInput(_))
        ));

        // Two 3D atoms (d = 6) in a periodic cell: rigid_translation_basis derives 3 translational modes,
        // leaving 1 negative and 2 positive relative modes.
        let d = 6usize;
        let masses = [1.0_f64; 6];
        let x = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let mut hess = vec![0.0; d * d];
        let rates = [-2.0_f64, 3.0, 4.0];
        for (axis, &k_rel) in rates.iter().enumerate() {
            let i0 = axis;
            let i1 = 3 + axis;
            hess[i0 * d + i0] = k_rel;
            hess[i1 * d + i1] = k_rel;
            hess[i0 * d + i1] = -k_rel;
            hess[i1 * d + i0] = -k_rel;
        }
        let (n_neg, n_zero) =
            inertia(&hess, &masses, &x, RigidFrame::Periodic).expect("2-atom 3D periodic inertia");
        assert_eq!(n_neg, 1);
        assert_eq!(n_zero, 0);
        // For a molecule, non-zero curvature in the rotational subspace violates Schur separation.
        let mol_err = inertia(&hess, &masses, &x, RigidFrame::Molecule { linear: true })
            .expect_err("rotational modes above internal curvature must be refused");
        assert!(matches!(mol_err, GenericPesError::SpectralExclusion(_)));
    }

    #[test]
    fn degenerate_or_mismatched_molecular_rotation_basis_is_refused() {
        let masses = [1.0_f64; 9];
        let hess = vec![0.0; 9 * 9];

        // Collinear geometry declared nonlinear (keeps 2 rotations, expected 3).
        let collinear = [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let trans =
            rigid_translation_basis(&masses, &collinear, RigidFrame::Molecule { linear: false })
                .expect("translations");
        let err = rigid_rotation_basis(
            &masses,
            &collinear,
            &trans,
            RigidFrame::Molecule { linear: false },
        )
        .expect_err("collinear declared nonlinear must fail");
        assert!(matches!(err, GenericPesError::DegenerateRotationBasis(_)));
        assert!(matches!(
            inertia(
                &hess,
                &masses,
                &collinear,
                RigidFrame::Molecule { linear: false }
            ),
            Err(GenericPesError::DegenerateRotationBasis(_))
        ));
        assert!(matches!(
            stable_saddle_frequencies(
                &hess,
                &masses,
                &collinear,
                RigidFrame::Molecule { linear: false }
            ),
            Err(GenericPesError::DegenerateRotationBasis(_))
        ));

        // Bent geometry declared linear (keeps 3 rotations, expected 2).
        let bent = [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0];
        let trans_bent =
            rigid_translation_basis(&masses, &bent, RigidFrame::Molecule { linear: true })
                .expect("translations");
        let err_bent = rigid_rotation_basis(
            &masses,
            &bent,
            &trans_bent,
            RigidFrame::Molecule { linear: true },
        )
        .expect_err("bent declared linear must fail");
        assert!(matches!(
            err_bent,
            GenericPesError::DegenerateRotationBasis(_)
        ));
        assert!(matches!(
            inertia(&hess, &masses, &bent, RigidFrame::Molecule { linear: true }),
            Err(GenericPesError::DegenerateRotationBasis(_))
        ));
        assert!(matches!(
            stable_saddle_frequencies(&hess, &masses, &bent, RigidFrame::Molecule { linear: true }),
            Err(GenericPesError::DegenerateRotationBasis(_))
        ));

        // Coincident atoms (keeps 0 rotations, expected 2 or 3).
        let coincident = [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0];
        for linear in [true, false] {
            let frame = RigidFrame::Molecule { linear };
            let trans_coinc =
                rigid_translation_basis(&masses, &coincident, frame).expect("translations");
            let err_coinc = rigid_rotation_basis(&masses, &coincident, &trans_coinc, frame)
                .expect_err("coincident atoms must fail");
            assert!(matches!(
                err_coinc,
                GenericPesError::DegenerateRotationBasis(_)
            ));
            assert!(matches!(
                inertia(&hess, &masses, &coincident, frame),
                Err(GenericPesError::DegenerateRotationBasis(_))
            ));
            assert!(matches!(
                stable_saddle_frequencies(&hess, &masses, &coincident, frame),
                Err(GenericPesError::DegenerateRotationBasis(_))
            ));
        }
    }

    #[test]
    fn checked_positive_log_refuses_zero_and_negative_values() {
        assert!(matches!(
            checked_log_positive(0.0, "zero test"),
            Err(RateError::Numerical(_))
        ));
        assert!(matches!(
            checked_log_positive(-1.0, "negative test"),
            Err(RateError::Numerical(_))
        ));
        assert_eq!(
            checked_log_positive(1.0, "positive test").expect("positive logarithm"),
            0.0
        );
    }

    #[test]
    fn rotational_noise_in_three_d_inertia_uses_certified_gap_or_refuses() {
        let d = 6usize;
        let masses = [1.0_f64; 6];
        let x = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let frame = RigidFrame::Molecule { linear: true };
        let build_hess = |rot1: f64, rot2: f64| -> Vec<f64> {
            let mut hess = vec![0.0; d * d];
            for (axis, k_rel) in [(-2.0_f64), rot1, rot2].into_iter().enumerate() {
                let i0 = axis;
                let i1 = 3 + axis;
                hess[i0 * d + i0] = k_rel;
                hess[i1 * d + i1] = k_rel;
                hess[i0 * d + i1] = -k_rel;
                hess[i1 * d + i0] = -k_rel;
            }
            hess
        };
        let build_offdiag_hess = |c1: f64, c2: f64| -> Vec<f64> {
            let mut hess = build_hess(0.0, 0.0);
            for (axis, coup) in [(1usize, c1), (2usize, c2)] {
                let ix0 = 0usize;
                let ix1 = 3usize;
                let ia0 = axis;
                let ia1 = 3 + axis;
                for (r, s, sign) in [
                    (ix0, ia0, 1.0),
                    (ix1, ia1, 1.0),
                    (ix0, ia1, -1.0),
                    (ix1, ia0, -1.0),
                ] {
                    hess[r * d + s] = sign * coup;
                    hess[s * d + r] = sign * coup;
                }
            }
            hess
        };
        // Exact or roundoff-scale rotational zeros and quadratically coupled
        // off-diagonal rotational residuals are certified by `roundoff + eigen_error`.
        for hess in [
            build_hess(0.0, 0.0),
            build_hess(1.0e-16, -1.0e-16),
            build_offdiag_hess(1.0e-9, 1.0e-9),
            build_offdiag_hess(-1.0e-9, 1.0e-9),
            build_offdiag_hess(1.0e-6, -1.0e-6),
        ] {
            let (n_neg, n_zero) = inertia(&hess, &masses, &x, frame)
                .unwrap_or_else(|e| panic!("certified rotational zero mode failed: {e}"));
            assert_eq!((n_neg, n_zero), (1, 2));
            let freqs = stable_saddle_frequencies(&hess, &masses, &x, frame)
                .expect("stable saddle frequencies with certified rotational zero modes");
            assert!(freqs.is_empty(), "unexpected frequencies: {freqs:?}");
        }
        // Genuine soft curvatures in the rotational subspace exceed the derived
        // zero-mode bound and must refuse with SpectralExclusion rather than be
        // silently projected out as zero modes.
        for (r1, r2) in [
            (1.0e-9, 1.0e-9),
            (1.0e-6, -1.0e-6),
            (1.0e-4, -1.0e-4),
            (0.01, 0.01),
            (0.02, 0.02),
            (0.03, 0.03),
            (0.05, 0.05),
            (0.06, -0.06),
            (0.1, -0.1),
            (0.01, 0.0),
            (1.0, 0.0),
            (1.9, 1.9),
            (4.0, 4.0),
            (5.0, -5.0),
        ] {
            let unresolved = build_hess(r1, r2);
            let err = inertia(&unresolved, &masses, &x, frame)
                .expect_err("soft rotational curvature must be refused without silent zeroing");
            assert!(matches!(err, GenericPesError::SpectralExclusion(_)));
            let freq_err = stable_saddle_frequencies(&unresolved, &masses, &x, frame)
                .expect_err("soft rotational curvature must be refused in saddle frequencies");
            assert!(matches!(freq_err, GenericPesError::SpectralExclusion(_)));
        }
        // Off-diagonal coupling exceeding internal curvature violates Schur separation
        // and must also refuse with SpectralExclusion rather than falling through to roundoff.
        for (c1, c2) in [(3.0, 0.0), (5.0, 5.0)] {
            let unseparated = build_offdiag_hess(c1, c2);
            let err = inertia(&unseparated, &masses, &x, frame)
                .expect_err("unseparated rotational coupling must be refused");
            assert!(matches!(err, GenericPesError::SpectralExclusion(_)));
            let freq_err = stable_saddle_frequencies(&unseparated, &masses, &x, frame).expect_err(
                "unseparated rotational coupling must be refused in saddle frequencies",
            );
            assert!(matches!(freq_err, GenericPesError::SpectralExclusion(_)));
        }
        // Direct certified_zero_floor tests for exact Schur Temple-Kato formula and boundary conditions.
        let u0 = vec![1.0, 0.0, 0.0];
        let u1 = vec![0.0, 1.0, 0.0];
        let rot_basis_2 = vec![u0.clone(), u1];
        let mut hw3 = vec![0.0_f64; 9];
        // Off-diagonal coupling between u0 (col 0) and internal mode (col 2) with residual 0.1
        hw3[6] = 0.1;
        hw3[2] = 0.1;
        hw3[8] = 2.0;
        let evs3 = [0.004, 0.005, 2.0];
        let order3 = [0usize, 1, 2];
        let roundoff3 = relative_zero_tolerance(2.0, 3);
        let expected_error = 2.0 * 0.1 * 0.1 / (2.0 - 0.1);
        let floor3 = certified_zero_floor(&hw3, &evs3, &order3, 0, &rot_basis_2)
            .expect("certified Temple-Kato floor");
        assert!(
            (floor3 - (roundoff3 + expected_error)).abs() <= 1.0e-15,
            "floor {floor3} vs expected {}",
            roundoff3 + expected_error
        );
        // Equality boundaries: rot_ev == floor must succeed; rot_residual == internal_ev or rot_ev == internal_ev must refuse.
        let evs_eq_floor = [0.0, floor3, 2.0];
        assert_eq!(
            certified_zero_floor(&hw3, &evs_eq_floor, &order3, 0, &rot_basis_2)
                .expect("rot_ev == floor is certified"),
            floor3
        );
        let evs_eq_internal = [0.0, 2.0, 2.0];
        assert!(matches!(
            certified_zero_floor(&hw3, &evs_eq_internal, &order3, 0, &rot_basis_2),
            Err(GenericPesError::SpectralExclusion(_))
        ));
        let mut hw3_eq_res = vec![0.0_f64; 9];
        hw3_eq_res[6] = 2.0;
        hw3_eq_res[2] = 2.0;
        hw3_eq_res[8] = 2.0;
        assert!(matches!(
            certified_zero_floor(&hw3_eq_res, &[0.0, 0.0, 2.0], &order3, 0, &rot_basis_2),
            Err(GenericPesError::SpectralExclusion(_))
        ));
        // A residual at or above the internal curvature with the rotational eigenvalue
        // below it: the Rayleigh quotient is resolved, so only the separation
        // guard stands between this spectrum and a zero floor of `roundoff`.
        let mut hw3_wide_res = vec![0.0_f64; 9];
        hw3_wide_res[8] = 3.0;
        for internal in [2.0, 3.0] {
            assert!(matches!(
                certified_zero_floor(
                    &hw3_wide_res,
                    &[0.0, internal, 3.0],
                    &order3,
                    0,
                    &[vec![0.0, 0.0, 1.0]]
                ),
                Err(GenericPesError::SpectralExclusion(_))
            ));
        }
        // No internal modes remaining (external + k_rot >= d) must refuse.
        assert!(matches!(
            certified_zero_floor(&hw3, &evs3, &order3, 1, &rot_basis_2),
            Err(GenericPesError::SpectralExclusion(_))
        ));
    }

    struct Bifurcated;

    impl Pes for Bifurcated {
        fn evaluate(&mut self, x: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesOut {
            let mut energy = vec![0.0; n_geom];
            let gradient = vec![0.0; n_geom * n_dof];
            let mut hessian = vec![0.0; n_geom * n_dof * n_dof];
            for geometry in 0..n_geom {
                let q = x[geometry * n_dof];
                energy[geometry] = -50.0 * q * q;
                if deriv >= 2 {
                    hessian[geometry * n_dof * n_dof] = -100.0;
                }
            }
            PesOut {
                energy,
                gradient,
                hessian,
            }
        }
    }

    #[test]
    fn below_crossover_score_refuses_a_bifurcated_hill_matrix() {
        let orbit = Orbit {
            coeff: vec![0.0, 0.0],
            k: 2,
            beta: 4.0,
            shape: ShapeBounds {
                hess: 100.0,
                hess_lip: 0.0,
                gap: 1.0,
            },
            certified: true,
        };
        let mut pes = Bifurcated;
        let result = score(&mut pes, &orbit, &[1.0], 0.0, &[]);
        match result {
            Err(RateError::Index { expected: 1, found }) if found != 1 => {}
            Err(error) => panic!("bifurcated score returned {error}"),
            Ok(_) => panic!("bifurcated score was certified"),
        }
    }

    #[test]
    fn determinant_log_refuses_zero_and_subnormal_factors() {
        for value in [0.0, f64::MIN_POSITIVE / 2.0] {
            let error = checked_log_abs(value, "test eigenvalue").expect_err("singular factor");
            assert!(matches!(
                error,
                RateError::Numerical(message)
                    if message == "test eigenvalue is zero, subnormal, or non-finite"
            ));
        }
    }

    /// The Hill product drops one zero. A second spatial zero stays in the
    /// product: the free-particle term is `d - 1`, so dropping another zero
    /// would move every one-dimensional rate.
    #[test]
    fn fourier_fluctuation_skips_one_zero_and_keeps_the_next() {
        struct Diagonal {
            curvature: [f64; 3],
        }

        impl Pes for Diagonal {
            fn evaluate(&mut self, _x: &[f64], n_geom: usize, n_dof: usize, _deriv: u8) -> PesOut {
                let mut hessian = vec![0.0; n_geom * n_dof * n_dof];
                for geometry in 0..n_geom {
                    for axis in 0..self.curvature.len() {
                        hessian[(geometry * n_dof + axis) * n_dof + axis] = self.curvature[axis];
                    }
                }
                PesOut {
                    energy: vec![0.0; n_geom],
                    gradient: vec![0.0; n_geom * n_dof],
                    hessian,
                }
            }
        }

        let coeff = vec![0.0; 6];
        let masses = [1.0; 3];
        let mut one_zero = Diagonal {
            curvature: [0.0, 1.0, 4.0],
        };
        let (one_logdet, one_negative) =
            fourier_fluctuation(&mut one_zero, &coeff, 2, 1.0, &masses).expect("one skipped zero");
        assert!(one_logdet.is_finite());
        assert_eq!(one_negative, 0);

        let mut two_zeros = Diagonal {
            curvature: [0.0, 0.0, 4.0],
        };
        let (two_logdet, two_negative) =
            fourier_fluctuation(&mut two_zeros, &coeff, 2, 1.0, &masses)
                .expect("the second near-zero is a retained finite factor");
        assert_eq!(two_negative, 0);
        let gap = one_logdet - two_logdet;
        assert!(
            gap > 10.0,
            "second zero was not retained: one {one_logdet} two {two_logdet}"
        );
    }
}
