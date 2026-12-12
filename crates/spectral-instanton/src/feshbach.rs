//! Feshbach–Schur elimination of a high block with deterministic bounds.
//!
//! Split a symmetric operator into retained and high modes,
//! `H = [A C; Cᵀ D]`, with the high block `D = K + V`, `K` diagonal and
//! positive (the Fourier symbol `π²k² + ω²` of a Hill operator) and `V` the
//! coupling that `K` leaves out. With `E = K^{−1/2} V K^{−1/2}` and
//! `η = ‖E‖₂ < 1`, the resolvent is the Neumann series
//!
//! ```text
//! D⁻¹ = K^{−1/2} Σ_j (−E)^j K^{−1/2},
//! ‖D⁻¹ − R_p‖ ≤ η^{p+1} / (λ_min(K) (1 − η))
//! ```
//!
//! for `R_p` the first `p + 1` terms. The retained Schur complement
//! `S = A − C D⁻¹ Cᵀ` is then approximated by `S̃ = A − C R_p Cᵀ` with
//! `‖S − S̃‖ ≤ δ = ‖C‖² ‖D⁻¹ − R_p‖`. If the smallest absolute eigenvalue
//! `g` of `S̃` exceeds `δ`, Weyl's inequality fixes the inertia of `S` to that
//! of `S̃`, and
//!
//! ```text
//! ‖S⁻¹ − S̃⁻¹‖ ≤ δ / (g (g − δ)),
//! |ln|det S| − ln|det S̃|| ≤ r ln(g / (g − δ)).
//! ```
//!
//! The high determinant is `ln det K + ln det(I + E)`, and the trace series
//! of `ln det(I + E)` stopped after `p ≥ 1` terms errs by at most
//! `‖E‖²_F η^{p−1} / ((p + 1)(1 − η))`. These bounds take the coupling
//! between high and low modes into account, which a per-node symbol sum
//! does not. The norms here are computed in floating point from the dense
//! blocks, so the bounds are exact-arithmetic statements about the computed
//! operator, not interval enclosures.
//!
//! Reference: G. Dusson, I. M. Sigal and B. Stamm, Math. Comp. 92, 217
//! (2023), arXiv:2008.10871.

use crate::{linalg, SiError};

/// The approximate elimination and its bounds.
#[derive(Debug, Clone)]
pub struct Feshbach {
    /// `S̃ = A − C R_p Cᵀ`, row-major over the retained modes.
    pub schur: Vec<f64>,
    /// `ln det K + Σ_{j≤p} (−1)^{j+1} tr(E^j)/j`.
    pub log_det_high: f64,
    /// `‖E‖₂`.
    pub eta: f64,
    /// Bound on `‖D⁻¹ − R_p‖₂`.
    pub resolvent_error: f64,
    /// Bound on `‖S − S̃‖₂`.
    pub schur_error: f64,
    /// Smallest absolute eigenvalue of `S̃`.
    pub gap: f64,
    /// Negative eigenvalues of `S̃`, equal to those of `S` when certified.
    pub negative: usize,
    /// `ln|det S̃|`.
    pub log_abs_det_schur: f64,
    /// Bounds on `‖S⁻¹ − S̃⁻¹‖₂` and on the two log-determinant errors;
    /// `None` when `g ≤ δ`, where neither the inertia nor the inverse is
    /// certified.
    pub inverse_error: Option<f64>,
    pub log_det_schur_error: Option<f64>,
    pub log_det_high_error: f64,
}

fn sym_norm2(a: &[f64], n: usize) -> Result<f64, SiError> {
    if n == 0 {
        return Ok(0.);
    }
    Ok(linalg::eigvalsh(a, n)?
        .iter()
        .fold(0_f64, |m, x| m.max(x.abs())))
}

fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.; m * n];
    for i in 0..m {
        for l in 0..k {
            let x = a[i * k + l];
            if x == 0. {
                continue;
            }
            for j in 0..n {
                out[i * n + j] += x * b[l * n + j];
            }
        }
    }
    out
}

/// Eliminate the modes not in `low` from the symmetric `h` (`n × n`),
/// with `k_diag` the diagonal reference of the high block in the order of
/// the eliminated indices, and `terms = p ≥ 1` Neumann terms beyond the
/// first. Refused unless `K` is positive and `η < 1`.
pub fn eliminate(
    h: &[f64],
    n: usize,
    low: &[usize],
    k_diag: &[f64],
    terms: usize,
) -> Result<Feshbach, SiError> {
    if h.len() != n * n || h.iter().any(|x| !x.is_finite()) || terms == 0 {
        return Err(SiError::value("invalid Feshbach input"));
    }
    let mut keep = vec![false; n];
    for &i in low {
        if i >= n || keep[i] {
            return Err(SiError::value(
                "retained indices repeat or are out of range",
            ));
        }
        keep[i] = true;
    }
    let high: Vec<usize> = (0..n).filter(|&i| !keep[i]).collect();
    let (r, m) = (low.len(), high.len());
    if k_diag.len() != m || k_diag.iter().any(|x| !(*x > 0.) || !x.is_finite()) {
        return Err(SiError::value(
            "the high reference must be positive, one per high mode",
        ));
    }
    let at = |i: usize, j: usize| h[i * n + j];
    let a: Vec<f64> = (0..r * r).map(|x| at(low[x / r], low[x % r])).collect();
    let c: Vec<f64> = (0..r * m).map(|x| at(low[x / m], high[x % m])).collect();
    // E = K^{-1/2} (D − K) K^{-1/2}.
    let s: Vec<f64> = k_diag.iter().map(|x| x.sqrt().recip()).collect();
    let e: Vec<f64> = (0..m * m)
        .map(|x| {
            let (i, j) = (x / m, x % m);
            let v = at(high[i], high[j]) - if i == j { k_diag[i] } else { 0. };
            s[i] * v * s[j]
        })
        .collect();
    let eta = sym_norm2(&e, m)?;
    if !(eta < 1.) {
        return Err(SiError::runtime(format!(
            "the high block is not dominated by its reference, eta = {eta}"
        )));
    }
    let lam_min = k_diag.iter().cloned().fold(f64::INFINITY, f64::min);
    // Σ_{j=0}^{p} (−E)^j and the trace series, by repeated products.
    let mut sum = linalg::eye(m);
    let mut power = linalg::eye(m);
    let mut log_det_high: f64 = k_diag.iter().map(|x| x.ln()).sum();
    for j in 1..=terms {
        power = matmul(&power, &e, m, m, m);
        let sign = if j % 2 == 1 { -1. } else { 1. };
        for (x, y) in sum.iter_mut().zip(&power) {
            *x += sign * y;
        }
        let tr: f64 = (0..m).map(|i| power[i * m + i]).sum();
        log_det_high -= sign * tr / j as f64;
    }
    // R_p = K^{-1/2} sum K^{-1/2}.
    let rp: Vec<f64> = (0..m * m).map(|x| s[x / m] * sum[x] * s[x % m]).collect();
    let resolvent_error = eta.powi(terms as i32 + 1) / (lam_min * (1. - eta));
    let crc = matmul(&matmul(&c, &rp, r, m, m), &transpose(&c, r, m), r, m, r);
    let mut schur: Vec<f64> = a.iter().zip(&crc).map(|(x, y)| x - y).collect();
    let st = transpose(&schur, r, r);
    for (x, y) in schur.iter_mut().zip(st) {
        *x = 0.5 * (*x + y);
    }
    // ‖C‖₂² = ‖C Cᵀ‖₂.
    let cct = matmul(&c, &transpose(&c, r, m), r, m, r);
    let c_norm_sq = sym_norm2(&cct, r)?;
    let schur_error = c_norm_sq * resolvent_error;
    let ev = if r > 0 {
        linalg::eigvalsh(&schur, r)?
    } else {
        vec![]
    };
    let gap = ev.iter().fold(f64::INFINITY, |g, x| g.min(x.abs()));
    let negative = ev.iter().filter(|x| **x < 0.).count();
    let log_abs_det_schur = ev.iter().map(|x| x.abs().ln()).sum();
    let (inverse_error, log_det_schur_error) = if gap > schur_error {
        (
            Some(schur_error / (gap * (gap - schur_error))),
            Some(r as f64 * (gap / (gap - schur_error)).ln()),
        )
    } else {
        (None, None)
    };
    let e_fro_sq: f64 = e.iter().map(|x| x * x).sum();
    let log_det_high_error =
        e_fro_sq * eta.powi(terms as i32 - 1) / ((terms as f64 + 1.) * (1. - eta));
    Ok(Feshbach {
        schur,
        log_det_high,
        eta,
        resolvent_error,
        schur_error,
        gap,
        negative,
        log_abs_det_schur,
        inverse_error,
        log_det_schur_error,
        log_det_high_error,
    })
}

fn transpose(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.; m * n];
    for i in 0..m {
        for j in 0..n {
            out[j * m + i] = a[i * n + j];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.
        }
    }

    /// A Hill-like operator: retained modes with a signed spectrum, high
    /// modes with a growing positive symbol, random symmetric coupling.
    fn operator(rng: &mut Lcg, r: usize, m: usize, coupling: f64) -> (Vec<f64>, Vec<f64>) {
        let n = r + m;
        let mut h = vec![0.; n * n];
        for i in 0..n {
            for j in 0..=i {
                let v = coupling * rng.next();
                h[i * n + j] = v;
                h[j * n + i] = v;
            }
        }
        for i in 0..r {
            h[i * n + i] += if i == 0 { -1.5 } else { 1. + i as f64 };
        }
        let mut k = vec![0.; m];
        for (a, kk) in k.iter_mut().enumerate() {
            let sym = (std::f64::consts::PI * (r + a + 1) as f64).powi(2);
            *kk = sym;
            h[(r + a) * n + r + a] += sym;
        }
        (h, k)
    }

    fn exact(h: &[f64], n: usize, r: usize) -> (Vec<f64>, Vec<f64>, f64) {
        let m = n - r;
        let d: Vec<f64> = (0..m * m).map(|x| h[(r + x / m) * n + r + x % m]).collect();
        let c: Vec<f64> = (0..r * m).map(|x| h[(x / m) * n + r + x % m]).collect();
        let a: Vec<f64> = (0..r * r).map(|x| h[(x / r) * n + x % r]).collect();
        let dinv_ct = linalg::solve_columns(&d, m, &transpose(&c, r, m), r).unwrap();
        let s: Vec<f64> = a
            .iter()
            .zip(matmul(&c, &dinv_ct, r, m, r))
            .map(|(x, y)| x - y)
            .collect();
        let ld = linalg::eigvalsh(&d, m)
            .unwrap()
            .iter()
            .map(|x| x.ln())
            .sum();
        (s, d, ld)
    }

    #[test]
    fn bounds_hold_against_the_dense_elimination() {
        let mut rng = Lcg(3);
        let (r, m) = (4, 12);
        let n = r + m;
        for coupling in [0.5, 3.0, 12.0] {
            let (h, k) = operator(&mut rng, r, m, coupling);
            let (s, _, ld_exact) = exact(&h, n, r);
            let low: Vec<usize> = (0..r).collect();
            for p in [1, 2, 4, 8] {
                let f = eliminate(&h, n, &low, &k, p).unwrap();
                let diff: Vec<f64> = s.iter().zip(&f.schur).map(|(x, y)| x - y).collect();
                let err = sym_norm2(&diff, r).unwrap();
                assert!(
                    err <= f.schur_error * (1. + 1e-10) + 1e-13,
                    "{coupling} {p}: {err} > {}",
                    f.schur_error
                );
                assert!((f.log_det_high - ld_exact).abs() <= f.log_det_high_error + 1e-11);
                let ev = linalg::eigvalsh(&s, r).unwrap();
                let ld_s: f64 = ev.iter().map(|x| x.abs().ln()).sum();
                if let Some(b) = f.log_det_schur_error {
                    assert_eq!(f.negative, ev.iter().filter(|x| **x < 0.).count());
                    assert!((f.log_abs_det_schur - ld_s).abs() <= b + 1e-12);
                    let inv_exact = linalg::solve_columns(&s, r, &linalg::eye(r), r).unwrap();
                    let inv_approx =
                        linalg::solve_columns(&f.schur, r, &linalg::eye(r), r).unwrap();
                    let d: Vec<f64> = inv_exact
                        .iter()
                        .zip(&inv_approx)
                        .map(|(x, y)| x - y)
                        .collect();
                    assert!(
                        sym_norm2(&d, r).unwrap()
                            <= f.inverse_error.unwrap() * (1. + 1e-10) + 1e-13
                    );
                }
            }
        }
    }

    #[test]
    fn more_terms_tighten_the_bound_geometrically() {
        let mut rng = Lcg(9);
        let (h, k) = operator(&mut rng, 3, 10, 5.0);
        let low = [0, 1, 2];
        let b: Vec<f64> = [1, 2, 3, 4]
            .iter()
            .map(|&p| eliminate(&h, 13, &low, &k, p).unwrap().schur_error)
            .collect();
        let eta = eliminate(&h, 13, &low, &k, 1).unwrap().eta;
        for w in b.windows(2) {
            assert!((w[1] / w[0] - eta).abs() < 1e-12);
        }
        // At four terms the bound is far below the gap, so the inertia of
        // the exact Schur complement is certified.
        let f = eliminate(&h, 13, &low, &k, 4).unwrap();
        assert!(f.inverse_error.is_some());
        let (s, _, _) = exact(&h, 13, 3);
        let neg = linalg::eigvalsh(&s, 3)
            .unwrap()
            .iter()
            .filter(|x| **x < 0.)
            .count();
        assert_eq!(f.negative, neg);
    }

    #[test]
    fn a_reference_that_does_not_dominate_is_refused() {
        let mut rng = Lcg(1);
        let (h, _) = operator(&mut rng, 2, 4, 1.0);
        assert!(eliminate(&h, 6, &[0, 1], &[1e-3; 4], 2).is_err());
        assert!(eliminate(&h, 6, &[0, 1], &[-1.; 4], 2).is_err());
    }
}
