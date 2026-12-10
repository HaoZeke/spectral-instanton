//! The pseudodifferential symbol tail of a Hill determinant, exact and
//! without a peel, a cutoff or a difference step.
//!
//! Above the retained modes the Hill operator `−d²/du² + J²W(u)` contributes,
//! per collocation node, the symbol sum over `k ≥ K` of
//!
//! ```text
//! ln det(I + (π²k² + B)⁻¹ A) − tr((π²k² + B)⁻¹ A)                 (order 2)
//! … + ½ tr([(π²k² + B)⁻¹ A]²)                                      (order 3)
//! ```
//!
//! with `B = J² diag(ω²_α)` the reference in its eigenbasis and `A = J² ΔW`
//! the full projected perturbation in that basis. `A` and `B` do not commute:
//! the off-diagonal entries of `A` enter at second order through
//! `−½ Σ_k tr[(π²k² + B)⁻¹ A (π²k² + B)⁻¹ A]`, so a tail built from the
//! diagonal `A_αα` alone is wrong at the order it claims.
//!
//! With `c_i` the eigenvalues of `B + A`, `d_k = π²k²`, and the scalar sums
//!
//! ```text
//! R(x)       = Σ_{k≥K} [ln(1 + x/d_k) − x/d_k],
//! E₁(b)      = Σ_{k≥K} b / (d_k (d_k + b)),
//! E₂(b, b′)  = Σ_{k≥K} 1 / ((d_k + b)(d_k + b′)),
//! ```
//!
//! the trace identity `Σ c_i = Σ b_i + tr A` gives, exactly,
//!
//! ```text
//! order 2 = Σ_i [R(c_i) − R(b_i)] + Σ_i A_ii E₁(b_i),
//! order 3 = order 2 + ½ Σ_ij A_ij² E₂(b_i, b_j).
//! ```
//!
//! `E₂(b_i, b_j)` is the divided difference `(s(b_i) − s(b_j))/(b_j − b_i)`
//! of `s(b) = Σ 1/(d_k + b)`, written as a product so that equal or nearly
//! equal eigenvalues need no limit. Each scalar sum is summed directly from
//! `K` to `L − 1` and in closed form from `L`: with
//! `ρ = max|x| / (π²L²) ≤ ½`, every summand is a power series in `1/d_k`,
//! and `Σ_{k≥L} k^{−2t}` is the Hurwitz zeta function `ζ(2t, L)`, here from
//! the Euler–Maclaurin formula with the Bernoulli coefficients
//! `B_{2q}/(2q)! = (−1)^{q+1} 2ζ(2q)/(2π)^{2q}`. `L` is the least integer
//! with `3ρ ≤ ½`, so the series in `t` decreases at least geometrically and is
//! summed until its terms fall below the rounding of the partial sum. The
//! only condition is that every shifted symbol `d_K + b_i`, `d_K + c_i` is
//! positive; otherwise the call is refused.

use crate::SiError;
use std::f64::consts::PI;

/// Second- and third-order tails at one node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SymbolTail {
    pub order2: f64,
    pub order3: f64,
}

/// `Σ_{k≥L} k^{−s}` scaled by `L^s`, for even `s ≥ 2` and `L ≥ 1`.
fn hurwitz_scaled(s: u32, l: u64) -> f64 {
    let sf = f64::from(s);
    let lf = l as f64;
    // Euler–Maclaurin at M ≥ s and 2πM − s ≥ 64. The corrections are
    // asymptotic: their ratio is about ((s + 2q)/(2πM))², so they shrink
    // until q ≈ (2πM − s)/2; with a margin of 64 the smallest, near
    // e^{−(2πM − s)} times a power of M, is below the rounding of the sum.
    let m = l
        .max(u64::from(s))
        .max(((f64::from(s) + 64.0) / (2.0 * PI)).ceil() as u64);
    let mut direct = 0.0;
    for k in l..m {
        direct += (lf / k as f64).powf(sf);
    }
    let mf = m as f64;
    let scale = (lf / mf).powf(sf);
    let mut tail = mf / (sf - 1.0) + 0.5;
    // Correction q: c_q (s)_{2q−1} M^{1−2q}, c_q = (−1)^{q+1} 2ζ(2q)/(2π)^{2q}.
    let mut rising = sf; // (s)_{1}
    let mut power = 1.0 / mf; // M^{−1}
    let table = bernoulli_table();
    for q in 1..=table.len() as u32 {
        let term = table[q as usize - 1] * rising * power;
        let signed = if q % 2 == 1 { term } else { -term };
        tail += signed;
        if term.abs() <= f64::EPSILON * tail.abs() {
            break;
        }
        let a = sf + f64::from(2 * q - 1);
        rising *= a * (a + 1.0);
        power /= mf * mf;
    }
    direct + scale * tail
}

/// `|B_{2q}|/(2q)! = 2ζ(2q)/(2π)^{2q}` for `q = 1, …, 120`.
fn bernoulli_table() -> &'static [f64] {
    static TABLE: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        (1..=120u32)
            .map(|q| 2.0 * zeta_even(2 * q) / (2.0 * PI).powi(2 * q as i32))
            .collect()
    })
}

/// `ζ(n)` for even `n ≥ 2`, summed until the next term is below rounding.
fn zeta_even(n: u32) -> f64 {
    if n == 2 {
        return PI * PI / 6.0;
    }
    let mut sum = 1.0;
    let mut k = 2.0_f64;
    loop {
        let term = k.powi(-(n as i32));
        sum += term;
        if term <= f64::EPSILON * sum {
            return sum;
        }
        k += 1.0;
    }
}

/// Sum `Σ_{t≥t0} coeff(t) ρ_L^t ζ̃(2t, L)` until the terms drop below the
/// rounding of the partial sum, where `coeff` is already scaled so that the
/// series is geometric with ratio at most one half.
fn series(t0: u32, l: u64, mut coeff: impl FnMut(u32) -> f64) -> f64 {
    let mut sum = 0.0;
    let mut t = t0;
    loop {
        let c = coeff(t);
        let term = c * hurwitz_scaled(2 * t, l);
        sum += term;
        if term == 0.0 || term.abs() <= 0.25 * f64::EPSILON * sum.abs() || t > 2000 {
            return sum;
        }
        t += 1;
    }
}

struct Tail {
    k: u64,
    l: u64,
    /// `π² L²`.
    dl: f64,
}

impl Tail {
    fn new(k_start: usize, extent: f64) -> Result<Self, SiError> {
        if k_start == 0 {
            return Err(SiError::value("the symbol tail starts at k ≥ 1"));
        }
        if !extent.is_finite() {
            return Err(SiError::value("the symbol tail needs finite symbols"));
        }
        let k = k_start as u64;
        let need = (2.0 * extent / (PI * PI)).sqrt().ceil() as u64;
        let l = k.max(need).max(1);
        Ok(Self {
            k,
            l,
            dl: PI * PI * (l as f64) * (l as f64),
        })
    }

    fn d(k: u64) -> f64 {
        PI * PI * (k as f64) * (k as f64)
    }

    /// `R(x)`.
    fn r(&self, x: f64) -> f64 {
        let mut direct = 0.0;
        for k in self.k..self.l {
            let y = x / Self::d(k);
            direct += y.ln_1p() - y;
        }
        let rho = x / self.dl;
        // ln(1+y) − y = Σ_{t≥2} (−1)^{t+1} y^t / t.
        let tail = series(2, self.l, |t| {
            let sign = if t % 2 == 1 { 1.0 } else { -1.0 };
            sign * rho.powi(t as i32) / f64::from(t)
        });
        direct + tail
    }

    /// `E₁(b) = Σ b / (d (d + b))`.
    fn e1(&self, b: f64) -> f64 {
        let mut direct = 0.0;
        for k in self.k..self.l {
            let d = Self::d(k);
            direct += b / (d * (d + b));
        }
        // b/(d(d+b)) = Σ_{t≥2} (−1)^t b^{t−1} d^{−t}.
        let rho = b / self.dl;
        let tail = series(2, self.l, |t| {
            let sign = if t % 2 == 0 { 1.0 } else { -1.0 };
            sign * rho.powi(t as i32 - 1) / self.dl
        });
        direct + tail
    }

    /// `E₂(b, b′) = Σ 1 / ((d + b)(d + b′))`.
    fn e2(&self, b: f64, bp: f64) -> f64 {
        let mut direct = 0.0;
        for k in self.k..self.l {
            let d = Self::d(k);
            direct += 1.0 / ((d + b) * (d + bp));
        }
        // 1/((d+b)(d+b′)) = Σ_{t≥2} (−1)^t h_{t−2}(b, b′) d^{−t}, h_q the
        // complete homogeneous polynomial, carried in units of d_L.
        let (x, y) = (b / self.dl, bp / self.dl);
        let mut h = 1.0; // h_0
        let mut xp = 1.0; // x^q
        let tail = series(2, self.l, |t| {
            let q = t - 2;
            if q > 0 {
                xp *= x;
                h = y * h + xp;
            }
            let sign = if t % 2 == 0 { 1.0 } else { -1.0 };
            sign * h / (self.dl * self.dl)
        });
        direct + tail
    }
}

/// `ln(1 + σ) − Σ_{n<n₀} (−1)^{n+1} σⁿ/n` for `n₀ = 2, 3`, by its series
/// below `|σ| = 0.1`, so no digits are lost to the subtracted terms.
fn log1p_from(sigma: f64, n0: u32) -> f64 {
    if sigma.abs() >= 0.1 {
        let base = sigma.ln_1p() - sigma;
        return if n0 == 3 {
            base + 0.5 * sigma * sigma
        } else {
            base
        };
    }
    let mut sum = 0.0;
    let mut power = sigma.powi(n0 as i32);
    let mut n = n0;
    loop {
        let sign = if n % 2 == 1 { 1.0 } else { -1.0 };
        let term = sign * power / f64::from(n);
        sum += term;
        if term.abs() <= f64::EPSILON * sum.abs() || n > 400 {
            return sum;
        }
        power *= sigma;
        n += 1;
    }
}

impl Tail {
    /// `Σ_k [ln(1 + σ_k) − Σ_{n<n₀} (−1)^{n+1} σ_kⁿ/n]`, `σ_k = δ/(d_k + b)`,
    /// `n₀ = 2` or `3`, with every term of its series carrying `δ^{n₀}`, so a
    /// perturbation small against the reference loses no digits.
    fn scalar(&self, delta: f64, b: f64, n0: u32) -> f64 {
        let mut direct = 0.0;
        for k in self.k..self.l {
            direct += log1p_from(delta / (Self::d(k) + b), n0);
        }
        // Σ_{n≥n₀} (−1)^{n+1} δⁿ/n Σ_k (d+b)^{−n}, regrouped by t = n + j:
        // c_t = Σ_{n=n₀}^{t} (−1)^{n+1}/n · (−1)^{t−n} C(t−1, n−1) xⁿ y^{t−n}.
        let (x, y) = (delta / self.dl, b / self.dl);
        let tail = series(n0, self.l, |t| {
            let mut c = 0.0;
            // C(t−1, n₀−1).
            let mut binom = 1.0;
            for i in 0..n0 - 1 {
                binom *= f64::from(t - 1 - i) / f64::from(i + 1);
            }
            let sign = if (t + 1) % 2 == 0 { 1.0 } else { -1.0 }; // (−1)^{n+1}(−1)^{t−n}
            for n in n0..=t {
                c += sign * binom / f64::from(n) * x.powi(n as i32) * y.powi((t - n) as i32);
                binom *= f64::from(t - n) / f64::from(n);
            }
            c
        });
        direct + tail
    }
}

/// The exact second- and third-order symbol tails at one node, for `B`
/// diagonal (`reference`, length `n`) and `A` symmetric (`perturbation`,
/// `n × n` row-major), summed over modes `k ≥ k_start`.
pub fn symbol_tail(
    k_start: usize,
    reference: &[f64],
    perturbation: &[f64],
) -> Result<SymbolTail, SiError> {
    let n = reference.len();
    if n == 0 || perturbation.len() != n * n {
        return Err(SiError::value(
            "the symbol tail needs an n × n perturbation",
        ));
    }
    let mut shifted = perturbation.to_vec();
    for i in 0..n {
        for j in 0..i {
            let s = 0.5 * (shifted[i * n + j] + shifted[j * n + i]);
            shifted[i * n + j] = s;
            shifted[j * n + i] = s;
        }
        shifted[i * n + i] += reference[i];
    }
    let shifted_values = if n == 1 {
        vec![shifted[0]]
    } else {
        crate::linalg::eigvalsh(&shifted, n)?
    };
    let extent = reference
        .iter()
        .chain(&shifted_values)
        .fold(0.0_f64, |m, v| m.max(v.abs()))
        // |δ| + |b| ≤ 3 max(|b|, |c|): every series below has ratio ≤ ½.
        * 3.0;
    let tail = Tail::new(k_start, extent)?;
    let first = Tail::d(tail.k);
    for v in reference.iter().chain(&shifted_values) {
        if !(first + v > 0.0) {
            return Err(SiError::value(format!(
                "a shifted symbol π²K² + {v:.6e} is not positive at K = {}",
                tail.k
            )));
        }
    }
    if n == 1 {
        let (a, b) = (perturbation[0], reference[0]);
        let order2 = tail.scalar(a, b, 2);
        let order3 = tail.scalar(a, b, 3);
        return Ok(SymbolTail { order2, order3 });
    }
    // The matrix form cancels R(c_i) − R(b_i) against A_ii E₁(b_i) when A is
    // small against B; the loss is absolute, a few ulps of max|R|, far
    // below the other parts of the regularised determinant.
    let mut order2 = 0.0;
    for (c, b) in shifted_values.iter().zip(reference) {
        order2 += tail.r(*c) - tail.r(*b);
    }
    for (i, b) in reference.iter().enumerate() {
        order2 += perturbation[i * n + i] * tail.e1(*b);
    }
    let mut quadratic = 0.0;
    for i in 0..n {
        for j in 0..n {
            let a = 0.5 * (perturbation[i * n + j] + perturbation[j * n + i]);
            if a != 0.0 {
                quadratic += a * a * tail.e2(reference[i], reference[j]);
            }
        }
    }
    let order3 = order2 + 0.5 * quadratic;
    if !(order2.is_finite() && order3.is_finite()) {
        return Err(SiError::value("the symbol tail was not finite"));
    }
    Ok(SymbolTail { order2, order3 })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Direct summation to `k_end` plus the integral of the leading
    /// remainder, as an independent reference.
    fn brute(k_start: usize, b: &[f64], a: &[f64], k_end: usize) -> (f64, f64) {
        let n = b.len();
        let (mut parts2, mut parts3) = (Vec::new(), Vec::new());
        for k in k_start..k_end {
            let d = PI * PI * (k as f64) * (k as f64);
            // M = (d + B)^{−1/2} A (d + B)^{−1/2}; ln det(I + M) − tr M.
            let mut m = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    m[i * n + j] = a[i * n + j] / ((d + b[i]) * (d + b[j])).sqrt();
                }
            }
            // ln det(I + M) − tr M = Σ_j [ln(1 + μ_j) − μ_j] over the
            // eigenvalues of M, each summed by its series when μ_j is small.
            let mu = if n == 1 {
                vec![m[0]]
            } else {
                crate::linalg::eigvalsh(&m, n).unwrap()
            };
            parts2.push(mu.iter().map(|v| log1p_from(*v, 2)).sum::<f64>());
            parts3.push(mu.iter().map(|v| log1p_from(*v, 3)).sum::<f64>());
        }
        // Smallest terms first, so the sum's own rounding stays near one ulp.
        let mut o2: f64 = parts2.iter().rev().sum();
        let mut o3: f64 = parts3.iter().rev().sum();
        // Remainder beyond k_end: −½ tr(A²)/d² and +⅓ tr(A³)/d³ to leading order.
        let tr2: f64 = a.iter().map(|x| x * x).sum();
        let mut a3 = 0.0;
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    a3 += a[i * n + j] * a[j * n + k] * a[k * n + i];
                }
            }
        }
        let ke = k_end as f64 - 0.5;
        o2 += -0.5 * tr2 / (PI.powi(4) * 3.0 * ke.powi(3));
        o3 += a3 / 3.0 / (PI.powi(6) * 5.0 * ke.powi(5));
        (o2, o3)
    }

    #[test]
    fn the_hurwitz_sum_matches_its_definition() {
        // ζ(2) and ζ(4) in closed form, and the rest against a sum taken
        // from the smallest term up, so its own rounding stays below 1e-15.
        let exact = [(2u32, 1u64, PI * PI / 6.0), (4, 1, PI.powi(4) / 90.0)];
        for (s, l, value) in exact {
            let fast = hurwitz_scaled(s, l);
            assert!(
                (fast - value).abs() <= 4.0 * f64::EPSILON * value,
                "s {s} L {l}: {fast} vs {value}"
            );
        }
        for (s, l) in [(4u32, 7u64), (10, 3), (40, 2), (120, 50)] {
            let terms: Vec<f64> = (l..l + 200_000)
                .map(|k| (l as f64 / k as f64).powf(f64::from(s)))
                .collect();
            let direct: f64 = terms.iter().rev().sum();
            // Σ_{k ≥ l + 200000} (l/k)^s ≤ l^s / ((s − 1)(l + 199999)^{s−1}).
            let lf = l as f64;
            let rest = lf.powf(f64::from(s))
                / (f64::from(s - 1) * (lf + 199_999.0).powf(f64::from(s - 1)));
            let fast = hurwitz_scaled(s, l);
            assert!(
                (fast - direct).abs() <= 1e-14 * fast + rest,
                "s {s} L {l}: {fast} vs {direct}"
            );
        }
    }

    #[test]
    fn the_scalar_tail_matches_direct_summation() {
        for (k, a, b) in [
            (16usize, -18.5, 12.0),
            (4, 30.0, -100.0),
            (12, 1e-6, -150.0),
            (1, 2.0, 0.0),
            (4, -0.9999 * PI * PI * 16.0, 0.0),
        ] {
            let t = symbol_tail(k, &[b], &[a]).unwrap();
            let (o2, o3) = brute(k, &[b], &[a], 400_000);
            assert!(
                (t.order2 - o2).abs() <= 1e-13 * o2.abs().max(1e-12),
                "o2 {k} {a} {b}: {} vs {o2}",
                t.order2
            );
            assert!(
                (t.order3 - o3).abs() <= 1e-12 * o3.abs().max(1e-14),
                "o3 {k} {a} {b}: {} vs {o3}",
                t.order3
            );
        }
    }

    #[test]
    fn noncommuting_symbols_keep_their_off_diagonal_part() {
        let b = [3.0, 40.0, -20.0];
        let a = [-5.0, 7.0, 2.0, 7.0, 12.0, -9.0, 2.0, -9.0, 4.0];
        let t = symbol_tail(6, &b, &a).unwrap();
        let (o2, o3) = brute(6, &b, &a, 200_000);
        assert!(
            (t.order2 - o2).abs() <= 1e-11 * o2.abs(),
            "o2 {} vs {o2}",
            t.order2
        );
        assert!(
            (t.order3 - o3).abs() <= 1e-10 * o3.abs(),
            "o3 {} vs {o3}",
            t.order3
        );
        // The diagonal-only sum misses the coupling at second order.
        let mut diagonal = 0.0;
        for i in 0..3 {
            diagonal += symbol_tail(6, &[b[i]], &[a[i * 3 + i]]).unwrap().order2;
        }
        assert!(
            (diagonal - o2).abs() > 1e-3 * o2.abs(),
            "diagonal {diagonal} vs {o2}"
        );
    }

    #[test]
    fn a_nonpositive_symbol_is_refused() {
        assert!(symbol_tail(1, &[-PI * PI * 1.01], &[0.0]).is_err());
        assert!(symbol_tail(2, &[0.0], &[-4.0 * PI * PI]).is_err());
    }
}
