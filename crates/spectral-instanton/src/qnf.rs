//! Mixed-jet quantum normal form of a saddle with one unstable mode.
//!
//! In mass-weighted normal coordinates the saddle Hamiltonian is
//! `H₂ = p_x²/2 − λ²x²/2 + Σ_k (p_k² + ω_k²y_k²)/2`. Canonical coordinates
//! `u = (λx + p_x)/√(2λ)`, `v = (p_x − λx)/√(2λ)` with `{u, v} = 1` and
//! `a_k = (ω_k y_k + i p_k)/√(2ω_k)` with `{a_k, ā_k} = −i` give
//! `H₂ = λI + Σ ω_k J_k`, `I = uv`, `J_k = a_kā_k`. A monomial
//! `u^i v^j a^k ā^l` has homological eigenvalue `λ(i − j) − iω·(k − l)`.
//!
//! The cubic generator `G₃` with `{G₃, H₂} = −H₃` removes every cubic term,
//! none of which can be resonant. At weighted degree four, `ħ` counting
//! twice, the transformed Weyl symbol is `H₄ + ½{G₃, H₃}_M`, whose Moyal
//! bracket carries `−(ħ²/24) G₃Λ³H₃`. Its resonant part is
//!
//! ```text
//! A I² + Σ_k B_k I J_k + Σ_{k≤l} C_kl J_k J_l + ħ² D_W,
//! ```
//!
//! and Weyl ordering (`I⋆I = I² + ħ²/4`, `J⋆J = J² − ħ²/4`) turns the
//! constant into `D = D_W − A/4 + Σ_k C_kk/4`. With `I = ħ i` and
//! `J_k = ħ(n_k + ½)` each transverse channel is a scalar block of
//! [`crate::ResonantBlock`]: `e = ω·j + λ i + ħ(A i² + B·j i + jᵀCj + D)`.
//! Every coefficient comes from the third and fourth derivatives of the
//! surface at the saddle; nothing is fitted.

use crate::resonant_blocks::ResonantBlock;
use crate::scattering_composition::Complex;
use std::collections::BTreeMap;

/// Why the normal form was not formed.
#[derive(Debug, Clone, PartialEq)]
pub enum QnfRefusal {
    /// A frequency is not positive and finite.
    Frequency,
    /// A derivative tensor has the wrong length or a non-finite entry.
    Shape(&'static str),
    /// A cubic or quartic monomial is resonant or nearly so.
    Resonance { exponents: Vec<u8>, eigenvalue: f64 },
}

impl std::fmt::Display for QnfRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Frequency => write!(f, "normal form needs positive finite frequencies"),
            Self::Shape(what) => write!(f, "normal form shape: {what}"),
            Self::Resonance {
                exponents,
                eigenvalue,
            } => write!(
                f,
                "normal form monomial {exponents:?} is near resonance ({eigenvalue:.3e})"
            ),
        }
    }
}

impl std::error::Error for QnfRefusal {}

/// Coefficients of the resonant quartic normal form.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalForm {
    pub lambda: f64,
    pub omegas: Vec<f64>,
    /// Coefficient of `I²`.
    pub a: f64,
    /// Coefficients of `I J_k`.
    pub b: Vec<f64>,
    /// Coefficients of `J_k J_l` (`k ≤ l`, row-major upper triangle; the
    /// lower entries are zero).
    pub c: Vec<f64>,
    /// Moyal constant before Weyl ordering.
    pub d_weyl: f64,
    /// Operator constant after Weyl ordering.
    pub d: f64,
    /// Largest coefficient of a resonant quartic monomial that moves quanta
    /// inside a degenerate block. It is traceless on every block.
    pub block_coupling: f64,
}

impl NormalForm {
    /// The scalar block of the transverse channel with quanta `n`.
    pub fn channel(&self, quanta: &[u32]) -> ResonantBlock {
        let m = self.omegas.len();
        let j: Vec<f64> = quanta.iter().map(|&n| n as f64 + 0.5).collect();
        let energy = (0..m).map(|k| self.omegas[k] * j[k]).sum();
        let linear = (0..m).map(|k| self.b[k] * j[k]).sum();
        let mut constant = self.d;
        for k in 0..m {
            for l in k..m {
                constant += self.c[k * m + l] * j[k] * j[l];
            }
        }
        ResonantBlock {
            energy,
            degeneracy: 1,
            trace_a: self.a,
            trace_b: linear,
            trace_d: constant,
        }
    }

    /// Transverse blocks with at most `max_quanta` quanta in all, each the
    /// set of channels sharing one harmonic energy, in increasing energy.
    /// The block traces are sums of the channel values because every
    /// monomial that couples channels inside a block is off-diagonal.
    pub fn blocks(&self, max_quanta: u32) -> Vec<ResonantBlock> {
        let m = self.omegas.len();
        let scale = self.omegas.iter().cloned().fold(self.lambda, f64::max);
        let mut out: Vec<ResonantBlock> = Vec::new();
        let mut quanta = vec![0u32; m];
        loop {
            let ch = self.channel(&quanta);
            match out
                .iter_mut()
                .find(|b| (b.energy - ch.energy).abs() <= 1e-9 * scale)
            {
                Some(b) => {
                    b.degeneracy += 1;
                    b.trace_a += ch.trace_a;
                    b.trace_b += ch.trace_b;
                    b.trace_d += ch.trace_d;
                }
                None => out.push(ch),
            }
            // Next multi-index with total at most max_quanta.
            let mut k = 0;
            loop {
                if k == m {
                    out.sort_by(|a, b| a.energy.total_cmp(&b.energy));
                    return out;
                }
                quanta[k] += 1;
                if quanta.iter().sum::<u32>() <= max_quanta {
                    break;
                }
                quanta[k] = 0;
                k += 1;
            }
        }
    }
}

type Poly = BTreeMap<Vec<u8>, Complex>;

fn add_term(p: &mut Poly, e: Vec<u8>, c: Complex) {
    let entry = p.entry(e).or_insert(Complex::ZERO);
    *entry = *entry + c;
}

fn mul(a: &Poly, b: &Poly) -> Poly {
    let mut out = Poly::new();
    for (ea, ca) in a {
        for (eb, cb) in b {
            let e: Vec<u8> = ea.iter().zip(eb).map(|(x, y)| x + y).collect();
            add_term(&mut out, e, *ca * *cb);
        }
    }
    out
}

fn derivative(p: &Poly, var: usize) -> Poly {
    let mut out = Poly::new();
    for (e, c) in p {
        if e[var] == 0 {
            continue;
        }
        let mut e2 = e.clone();
        e2[var] -= 1;
        add_term(&mut out, e2, *c * Complex::new(e[var] as f64, 0.0));
    }
    out
}

/// Poisson tensor entry `J^{αβ}` on `(u, v, a₁, ā₁, …)`.
fn poisson(alpha: usize, beta: usize) -> Complex {
    match (alpha, beta) {
        (0, 1) => Complex::ONE,
        (1, 0) => Complex::new(-1.0, 0.0),
        _ if alpha >= 2 && beta >= 2 && alpha / 2 == beta / 2 && alpha != beta => {
            if alpha.is_multiple_of(2) {
                Complex::new(0.0, -1.0)
            } else {
                Complex::new(0.0, 1.0)
            }
        }
        _ => Complex::ZERO,
    }
}

fn bracket(f: &Poly, g: &Poly, nvar: usize) -> Poly {
    let df: Vec<Poly> = (0..nvar).map(|a| derivative(f, a)).collect();
    let dg: Vec<Poly> = (0..nvar).map(|a| derivative(g, a)).collect();
    let mut out = Poly::new();
    for (alpha, dfa) in df.iter().enumerate() {
        for (beta, dgb) in dg.iter().enumerate() {
            let j = poisson(alpha, beta);
            if j == Complex::ZERO {
                continue;
            }
            for (e, c) in mul(dfa, dgb) {
                add_term(&mut out, e, c * j);
            }
        }
    }
    out
}

fn eigenvalue(e: &[u8], lambda: f64, omegas: &[f64]) -> Complex {
    let re = lambda * (e[0] as f64 - e[1] as f64);
    let im = -omegas
        .iter()
        .enumerate()
        .map(|(k, w)| w * (e[2 + 2 * k] as f64 - e[3 + 2 * k] as f64))
        .sum::<f64>();
    Complex::new(re, im)
}

fn third_derivatives(p: &Poly, nvar: usize) -> Vec<Complex> {
    let mut out = vec![Complex::ZERO; nvar * nvar * nvar];
    for a in 0..nvar {
        let pa = derivative(p, a);
        for b in 0..nvar {
            let pb = derivative(&pa, b);
            for c in 0..nvar {
                let pc = derivative(&pb, c);
                out[(a * nvar + b) * nvar + c] =
                    pc.get(&vec![0u8; nvar]).copied().unwrap_or(Complex::ZERO);
            }
        }
    }
    out
}

/// Resonant quartic normal form from the saddle's third and fourth
/// derivative tensors in mass-weighted normal coordinates `(x, y₁, …, y_m)`,
/// `x` unstable. `cubic` is `n³`, `quartic` `n⁴`, both row-major.
pub fn saddle_normal_form(
    lambda: f64,
    omegas: &[f64],
    cubic: &[f64],
    quartic: &[f64],
) -> Result<NormalForm, QnfRefusal> {
    if !(lambda > 0.0 && lambda.is_finite()) || omegas.iter().any(|w| !(*w > 0.0 && w.is_finite()))
    {
        return Err(QnfRefusal::Frequency);
    }
    let m = omegas.len();
    let n = m + 1;
    let nvar = 2 + 2 * m;
    if cubic.len() != n * n * n || cubic.iter().any(|x| !x.is_finite()) {
        return Err(QnfRefusal::Shape("cubic tensor"));
    }
    if quartic.len() != n * n * n * n || quartic.iter().any(|x| !x.is_finite()) {
        return Err(QnfRefusal::Shape("quartic tensor"));
    }
    // Coordinates as linear forms in z = (u, v, a₁, ā₁, …).
    let unit = |var: usize, c: f64| -> Poly {
        let mut e = vec![0u8; nvar];
        e[var] = 1;
        Poly::from([(e, Complex::new(c, 0.0))])
    };
    let mut q: Vec<Poly> = Vec::with_capacity(n);
    let sx = 1.0 / (2.0 * lambda).sqrt();
    let mut x = unit(0, sx);
    for (e, c) in unit(1, -sx) {
        add_term(&mut x, e, c);
    }
    q.push(x);
    for (k, w) in omegas.iter().enumerate() {
        let s = 1.0 / (2.0 * w).sqrt();
        let mut y = unit(2 + 2 * k, s);
        for (e, c) in unit(3 + 2 * k, s) {
            add_term(&mut y, e, c);
        }
        q.push(y);
    }
    let mut h3 = Poly::new();
    for i in 0..n {
        for j in 0..n {
            let qij = mul(&q[i], &q[j]);
            for k in 0..n {
                let t = cubic[(i * n + j) * n + k];
                if t == 0.0 {
                    continue;
                }
                for (e, c) in mul(&qij, &q[k]) {
                    add_term(&mut h3, e, c * Complex::new(t / 6.0, 0.0));
                }
            }
        }
    }
    let mut h4 = Poly::new();
    for i in 0..n {
        for j in 0..n {
            let qij = mul(&q[i], &q[j]);
            for k in 0..n {
                let qijk = mul(&qij, &q[k]);
                for l in 0..n {
                    let t = quartic[((i * n + j) * n + k) * n + l];
                    if t == 0.0 {
                        continue;
                    }
                    for (e, c) in mul(&qijk, &q[l]) {
                        add_term(&mut h4, e, c * Complex::new(t / 24.0, 0.0));
                    }
                }
            }
        }
    }
    let scale = lambda.max(omegas.iter().cloned().fold(0.0, f64::max));
    let mut g3 = Poly::new();
    for (e, c) in &h3 {
        if c.norm_sqr() == 0.0 {
            continue;
        }
        let mu = eigenvalue(e, lambda, omegas);
        if mu.norm_sqr().sqrt() < 1e-8 * scale {
            return Err(QnfRefusal::Resonance {
                exponents: e.clone(),
                eigenvalue: mu.norm_sqr().sqrt(),
            });
        }
        add_term(&mut g3, e.clone(), Complex::ZERO - *c / mu);
    }
    let mut k4 = h4.clone();
    for (e, c) in bracket(&g3, &h3, nvar) {
        add_term(&mut k4, e, c * Complex::new(0.5, 0.0));
    }
    let resonant = |e: &[u8]| e[0] == e[1] && (0..m).all(|k| e[2 + 2 * k] == e[3 + 2 * k]);
    let coef = |e: &[u8]| k4.get(e).copied().unwrap_or(Complex::ZERO).re;
    // A quartic monomial that is resonant without conserving every quantum
    // number couples states of one degenerate transverse block. Such a
    // monomial has no diagonal element in the number basis, so it leaves the
    // block traces at this order unchanged; it is kept as a diagnostic.
    let mut block_coupling = 0.0_f64;
    for (e, c) in &k4 {
        if resonant(e) {
            continue;
        }
        let mu = eigenvalue(e, lambda, omegas).norm_sqr().sqrt();
        if mu < 1e-8 * scale {
            block_coupling = block_coupling.max(c.norm_sqr().sqrt());
        }
    }
    let exps = |iu: u8, js: &[(usize, u8)]| -> Vec<u8> {
        let mut e = vec![0u8; nvar];
        e[0] = iu;
        e[1] = iu;
        for &(k, p) in js {
            e[2 + 2 * k] += p;
            e[3 + 2 * k] += p;
        }
        e
    };
    let a = coef(&exps(2, &[]));
    let b: Vec<f64> = (0..m).map(|k| coef(&exps(1, &[(k, 1)]))).collect();
    let mut c = vec![0.0; m * m];
    for k in 0..m {
        for l in k..m {
            c[k * m + l] = if k == l {
                coef(&exps(0, &[(k, 2)]))
            } else {
                coef(&exps(0, &[(k, 1), (l, 1)]))
            };
        }
    }
    // Λ³ contraction of the two cubics: Σ J J J ∂³G₃ ∂³H₃.
    let dg = third_derivatives(&g3, nvar);
    let dh = third_derivatives(&h3, nvar);
    let mut lambda3 = Complex::ZERO;
    for a1 in 0..nvar {
        for a2 in 0..nvar {
            let j1 = poisson(a1, a2);
            if j1 == Complex::ZERO {
                continue;
            }
            for b1 in 0..nvar {
                for b2 in 0..nvar {
                    let j2 = poisson(b1, b2);
                    if j2 == Complex::ZERO {
                        continue;
                    }
                    for c1 in 0..nvar {
                        for c2 in 0..nvar {
                            let j3 = poisson(c1, c2);
                            if j3 == Complex::ZERO {
                                continue;
                            }
                            lambda3 = lambda3
                                + j1 * j2
                                    * j3
                                    * dg[(a1 * nvar + b1) * nvar + c1]
                                    * dh[(a2 * nvar + b2) * nvar + c2];
                        }
                    }
                }
            }
        }
    }
    let d_weyl = -lambda3.re / 48.0;
    let d = d_weyl - a / 4.0 + (0..m).map(|k| c[k * m + k] / 4.0).sum::<f64>();
    Ok(NormalForm {
        lambda,
        omegas: omegas.to_vec(),
        a,
        b,
        c,
        d_weyl,
        d,
        block_coupling,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `V = exp(−x²) + ω²y²/2 + (g x + k x²) exp(−x²) y²` at the saddle.
    fn benchmark(g: f64, k: f64) -> (Vec<f64>, Vec<f64>) {
        let n = 2;
        let mut t = vec![0.0; 8];
        let mut q = vec![0.0; 16];
        // Cubic: g x y² → T_xyy = 2g (all permutations).
        for (i, j, l) in [(0, 1, 1), (1, 0, 1), (1, 1, 0)] {
            t[(i * n + j) * n + l] = 2.0 * g;
        }
        // Quartic: x⁴/2 from exp(−x²) → Q_xxxx = 12; k x² y² → Q_xxyy = 4k.
        q[0] = 12.0;
        for i in 0..2 {
            for j in 0..2 {
                for a in 0..2 {
                    for b in 0..2 {
                        let idx = [i, j, a, b];
                        if idx.iter().filter(|&&v| v == 0).count() == 2 {
                            q[((i * n + j) * n + a) * n + b] = 4.0 * k;
                        }
                    }
                }
            }
        }
        (t, q)
    }

    #[test]
    fn the_benchmark_saddle_has_the_exact_rational_coefficients() {
        let (omega, g, k) = (0.9, 0.12, 0.08);
        let (t, q) = benchmark(g, k);
        let nf = saddle_normal_form(2.0_f64.sqrt(), &[omega], &t, &q).unwrap();
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-13, "{a:.17e} vs {b:.17e}");
        close(nf.a, 3.0 / 8.0);
        close(nf.b[0], -244.0 * 2.0_f64.sqrt() / 5895.0);
        close(nf.c[0], 52.0 / 9825.0);
        close(nf.d_weyl, -9.0 / 13100.0);
        close(nf.d, -1171.0 / 12576.0);
    }

    #[test]
    fn a_one_to_two_transverse_resonance_is_refused() {
        // ω₁ = 2ω₂ makes a₁ ā₂² resonant at cubic order.
        let n = 3;
        let mut t = vec![0.0; n * n * n];
        for (i, j, l) in [(1, 2, 2), (2, 1, 2), (2, 2, 1)] {
            t[(i * n + j) * n + l] = 0.3;
        }
        let q = vec![0.0; n * n * n * n];
        assert!(matches!(
            saddle_normal_form(1.0, &[1.0, 0.5], &t, &q),
            Err(QnfRefusal::Resonance { .. })
        ));
    }

    #[test]
    fn a_one_to_one_block_keeps_its_coupling_out_of_the_trace() {
        // V = exp(−x²) + ω²(y² + w²)/2 + exp(−x²)(k x² y w + q y⁴).
        let (omega, k, q) = (0.9_f64, 0.08, 0.04);
        let n = 3;
        let mut t4 = vec![0.0; n * n * n * n];
        t4[0] = 12.0;
        t4[((n + 1) * n + 1) * n + 1] = 24.0 * q;
        for i in 0..n {
            for j in 0..n {
                for a in 0..n {
                    for b in 0..n {
                        let idx = [i, j, a, b];
                        let cnt = |v: usize| idx.iter().filter(|&&x| x == v).count();
                        if cnt(0) == 2 && cnt(1) == 1 && cnt(2) == 1 {
                            t4[((i * n + j) * n + a) * n + b] = 2.0 * k;
                        }
                    }
                }
            }
        }
        let nf = saddle_normal_form(2.0_f64.sqrt(), &[omega, omega], &vec![0.0; 27], &t4).unwrap();
        assert!(nf.block_coupling > 1e-3);
        let blocks = nf.blocks(6);
        for (total, block) in blocks.iter().enumerate().take(6) {
            let d = total as f64 + 1.0;
            assert_eq!(block.degeneracy, total + 1);
            assert!((block.energy - omega * d).abs() < 1e-12);
            assert!((block.trace_a - 0.375 * d).abs() < 1e-12);
            assert!(block.trace_b.abs() < 1e-12);
            let y4: f64 = (0..=total)
                .map(|m| {
                    3.0 * (2.0 * (m * m) as f64 + 2.0 * m as f64 + 1.0) / (4.0 * omega * omega)
                })
                .sum();
            let want = -3.0 / 32.0 * d + q * y4;
            assert!(
                (block.trace_d - want).abs() < 1e-12,
                "{} vs {want}",
                block.trace_d
            );
        }
    }

    /// Exact transmission of `V₀ sech²(x/a)` for unit mass.
    fn eckart(e_abs: f64, v0: f64, a: f64, hbar: f64) -> f64 {
        let k = (2.0 * e_abs).sqrt() / hbar;
        let c = std::f64::consts::PI * k * a;
        let b = 0.5 * std::f64::consts::PI * (8.0 * v0 * a * a / (hbar * hbar) - 1.0).sqrt();
        let ratio =
            (2.0 * (b - c)).exp() * ((1.0 + (-2.0 * b).exp()) / (1.0 - (-2.0 * c).exp())).powi(2);
        1.0 / (1.0 + ratio)
    }

    #[test]
    fn the_one_dimensional_form_converges_at_second_order_on_eckart() {
        let (v0, a) = (1.0_f64, 1.0_f64);
        let lambda = (2.0 * v0).sqrt() / a;
        // V₀ sech²(x/a) = V₀ (1 − x²/a² + ⅔ x⁴/a⁴ − …): Q_xxxx = 16 V₀/a⁴.
        let nf = saddle_normal_form(lambda, &[], &[0.0], &[16.0 * v0 / a.powi(4)]).unwrap();
        let block = nf.channel(&[]);
        let mut errors = Vec::new();
        for hbar in [0.08, 0.04, 0.02, 0.01] {
            let mut worst = 0.0_f64;
            for e in [-0.6, -0.2, 0.0, 0.3, 0.7] {
                let exact = eckart(v0 + hbar * e, v0, a, hbar);
                let nlo = block.transmission(e, lambda, hbar);
                worst = worst.max((nlo / exact - 1.0).abs());
            }
            errors.push(worst);
        }
        for pair in errors.windows(2) {
            let ratio = pair[0] / pair[1];
            assert!(ratio > 3.3 && ratio < 4.8, "{errors:?}");
        }
    }
}
