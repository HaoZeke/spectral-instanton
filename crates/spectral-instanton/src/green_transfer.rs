//! Nonexpansive Green transfer for the next-order Wick contraction of a
//! block-tridiagonal Hill operator.
//!
//! A discretised periodic path action has a block cyclic tridiagonal Hessian
//! `H` with `d × d` diagonal blocks `A_i` and couplings `K_i` from node `i`
//! to node `i + 1` (`K_{N−1}` closes the cycle). With site-local cubic and
//! quartic vertices `T_i`, `Q_i`, the first correction of a normalised
//! Laplace integral `∫ e^{−S}` is
//!
//! ```text
//! Γ₁ = −Q/8 + U/8 + T/12,
//! Q  = Σ_i Q_i[abcd] G_ii[ab] G_ii[cd],
//! U  = Σ_ij v_iᵀ G_ij v_j,             v_i = T_i[abc] G_ii[bc],
//! T  = Σ_ij T_i[abc] T_j[def] G_ij[ad] G_ij[be] G_ij[cf],
//! ```
//!
//! with `G = H⁻¹`. The double sums are formed without `G`.
//!
//! **Covariance gauge.** Remove node 0 and factor the open chain by forward
//! block elimination: `D_1 = A_1`, `D_{i+1} = A_{i+1} − K_iᵀ D_i⁻¹ K_i`,
//! `R_i = −D_i⁻¹ K_i`. The open inverse has diagonal blocks
//! `g_i = D_i⁻¹ + R_i g_{i+1} R_iᵀ` and, for `i < j`,
//! `G°_ij = R_i ⋯ R_{j−1} g_j`. With `g_i = L_i L_iᵀ` the transfer
//! `P_i = L_i⁻¹ R_i L_{i+1}` satisfies
//!
//! ```text
//! P_i P_iᵀ = I − L_i⁻¹ D_i⁻¹ L_i⁻ᵀ ⪯ I,
//! ```
//!
//! so every transfer is a contraction, from the Schur pivots themselves. The
//! anchor returns as a rank-`d` border: with `B` its couplings,
//! `S = A_0 − Bᵀ H°⁻¹ B` and `W = [I; −H°⁻¹ B]`,
//! `G = diag(0, H°⁻¹) + W S⁻¹ Wᵀ`. A caller's signed low-rank term
//! `V J Vᵀ` (collective coordinates eliminated jointly) joins as further
//! border columns. Each node carries a factor `F_i` (`d × r`) and
//!
//! ```text
//! G_ij = F_i 𝒫_i ⋯ 𝒫_{j−1} Σ F_jᵀ   (i < j),     G_ii = F_i Σ F_iᵀ,
//! 𝒫_i = diag(P_i, I),  Σ = diag(1, …, 1, J).
//! ```
//!
//! With `Z_i = T_i ×₁ F_i ×₂ F_i ×₃ F_i` the sunset is one chronological
//! prefix, `B_{i+1} = (𝒫_iᵀ)^{⊗3} (B_i + Z_i)`,
//! `T = Σ_j [⟨Z_j, Σ^{⊗3} Z_j⟩ + 2 ⟨B_j, Σ^{⊗3} Z_j⟩]`, and the tadpole
//! likewise with `z_i = F_iᵀ v_i`. The cost is `O(N r⁴)` time and `O(r³)`
//! state for `N` nodes, against `O(N² d³)` for the pairwise sum. Because
//! `‖𝒫_i‖ ≤ 1` the prefix never grows: a perturbation of one feature
//! reaches every later node attenuated, so the rounding of the prefix is
//! bounded by the sum of the per-step roundings, at any `N`. The
//! semiseparable split `G(t, s) = L(t) R(s)ᵀ` of [`crate::semiseparable`]
//! has factors that grow and decay as `e^{±ω t}` along a stiff arc; here no
//! factor is larger than `‖G_ii‖^{1/2}`.
//!
//! [`forced_orbit_laplacian`] checks the identity that ties the contraction
//! to the Hill determinant: along the forced orbits `S'(x(j)) = j`,
//! `Δ_H ln det H(x(j)) = Q − U − T`, so `Γ₁ = −Δ_H ln det H / 8 − T/24`
//! when the amplitude is constant.

use crate::SiError;

/// One node of the chain: diagonal block, coupling to the next node, and
/// the symmetric site vertices `S⁽³⁾` (`d³`) and `S⁽⁴⁾` (`d⁴`), row-major.
#[derive(Debug, Clone)]
pub struct ChainNode {
    pub diagonal: Vec<f64>,
    pub coupling: Vec<f64>,
    pub cubic: Vec<f64>,
    pub quartic: Vec<f64>,
}

/// A signed low-rank addition `Σ_c J_c V_c V_cᵀ` to the chain's inverse,
/// `V` given per node as `d × rank` row-major blocks.
#[derive(Debug, Clone)]
pub struct SignedBorder {
    pub rows: Vec<Vec<f64>>,
    pub signs: Vec<f64>,
}

/// The contracted terms and the transfer's certificate.
#[derive(Debug, Clone, Copy)]
pub struct ChainNlo {
    pub quartic: f64,
    pub tadpole: f64,
    pub sunset: f64,
    /// `−Q/8 + U/8 + T/12`.
    pub gamma: f64,
    /// Largest `‖P_i‖₂²` met, at most one up to rounding.
    pub transfer_norm_sq: f64,
    /// Smallest eigenvalue of the anchor Schur complement over its largest.
    pub anchor_conditioning: f64,
}

/// The node factors and transfers of the covariance gauge.
#[derive(Debug, Clone)]
pub struct GreenTransfer {
    pub d: usize,
    /// Columns of each factor: `d` open, `d` anchor border, then the signed
    /// border.
    pub r: usize,
    pub factors: Vec<Vec<f64>>,
    /// `P_i` for `i = 0..N−1`; the anchor's and the last node's are unused
    /// on the open block and stored as zero.
    pub transfers: Vec<Vec<f64>>,
    pub signs: Vec<f64>,
    pub transfer_norm_sq: f64,
    pub anchor_conditioning: f64,
}

fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            let x = a[i * k + p];
            if x == 0.0 {
                continue;
            }
            for j in 0..n {
                c[i * n + j] += x * b[p * n + j];
            }
        }
    }
    c
}

fn transpose(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut t = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            t[j * m + i] = a[i * n + j];
        }
    }
    t
}

/// Lower Cholesky factor of a symmetric positive definite `n × n` block.
fn cholesky(a: &[f64], n: usize, what: &str) -> Result<Vec<f64>, SiError> {
    let mut l = vec![0.0; n * n];
    for j in 0..n {
        let mut s = a[j * n + j];
        for k in 0..j {
            s -= l[j * n + k] * l[j * n + k];
        }
        if !(s > 0.0 && s.is_finite()) {
            return Err(SiError::runtime(format!(
                "{what} is not positive definite (pivot {s:.3e} in column {j})"
            )));
        }
        let ljj = s.sqrt();
        l[j * n + j] = ljj;
        for i in j + 1..n {
            let mut s = 0.5 * (a[i * n + j] + a[j * n + i]);
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = s / ljj;
        }
    }
    Ok(l)
}

/// `L⁻¹ B` for lower-triangular `L` (`n × n`) and `B` (`n × m`).
fn lower_solve(l: &[f64], b: &[f64], n: usize, m: usize) -> Vec<f64> {
    let mut x = b.to_vec();
    for i in 0..n {
        for c in 0..m {
            let mut s = x[i * m + c];
            for k in 0..i {
                s -= l[i * n + k] * x[k * m + c];
            }
            x[i * m + c] = s / l[i * n + i];
        }
    }
    x
}

/// `L⁻ᵀ B`.
fn upper_solve(l: &[f64], b: &[f64], n: usize, m: usize) -> Vec<f64> {
    let mut x = b.to_vec();
    for i in (0..n).rev() {
        for c in 0..m {
            let mut s = x[i * m + c];
            for k in i + 1..n {
                s -= l[k * n + i] * x[k * m + c];
            }
            x[i * m + c] = s / l[i * n + i];
        }
    }
    x
}

/// `A⁻¹ B` through a Cholesky factor.
fn spd_solve(l: &[f64], b: &[f64], n: usize, m: usize) -> Vec<f64> {
    upper_solve(l, &lower_solve(l, b, n, m), n, m)
}

fn symmetric_eig_extremes(a: &[f64], n: usize) -> Result<(f64, f64), SiError> {
    let values = crate::linalg::eigvalsh(a, n)?;
    let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Ok((lo, hi))
}

impl GreenTransfer {
    /// Factor a positive definite block cyclic tridiagonal Hessian. With
    /// `cyclic = false` the coupling of the last node is ignored and node 0
    /// is the first node of an open chain.
    pub fn new(
        d: usize,
        nodes: &[ChainNode],
        cyclic: bool,
        border: Option<&SignedBorder>,
    ) -> Result<Self, SiError> {
        let n = nodes.len();
        if d == 0 || n < 3 {
            return Err(SiError::value(
                "the Green transfer needs d ≥ 1 and three nodes",
            ));
        }
        for (i, node) in nodes.iter().enumerate() {
            if node.diagonal.len() != d * d || node.coupling.len() != d * d {
                return Err(SiError::value(format!(
                    "node {i} has blocks of the wrong size"
                )));
            }
        }
        let extra = match border {
            Some(b) => {
                if b.rows.len() != n || b.rows.iter().any(|r| r.len() != d * b.signs.len()) {
                    return Err(SiError::value("the signed border does not match the chain"));
                }
                if b.signs.iter().any(|s| s.abs() != 1.0) {
                    return Err(SiError::value("border signs must be ±1"));
                }
                b.signs.len()
            }
            None => 0,
        };
        // The open chain runs over nodes 1..N when cyclic, 0..N otherwise.
        let start = usize::from(cyclic);
        let open: Vec<usize> = (start..n).collect();
        let m = open.len();
        // Forward pivots.
        let mut pivot_chol: Vec<Vec<f64>> = Vec::with_capacity(m);
        let mut reach: Vec<Vec<f64>> = Vec::with_capacity(m);
        for (p, &i) in open.iter().enumerate() {
            let mut dp = nodes[i].diagonal.clone();
            if p > 0 {
                // D_p = A_p − K_{p−1}ᵀ D_{p−1}⁻¹ K_{p−1} = A_p + K_{p−1}ᵀ R_{p−1}.
                let k = &nodes[open[p - 1]].coupling;
                let corr = matmul(&transpose(k, d, d), &reach[p - 1], d, d, d);
                for (x, c) in dp.iter_mut().zip(&corr) {
                    *x += c;
                }
            }
            let l = cholesky(&dp, d, "a Schur pivot of the open chain")?;
            if p + 1 < m {
                let k = &nodes[i].coupling;
                let r: Vec<f64> = spd_solve(&l, k, d, d).iter().map(|x| -x).collect();
                reach.push(r);
            } else {
                reach.push(vec![0.0; d * d]);
            }
            pivot_chol.push(l);
        }
        // Backward covariance g_p and its Cholesky factor.
        let mut g = vec![Vec::new(); m];
        let mut g_chol = vec![Vec::new(); m];
        for p in (0..m).rev() {
            let inv = spd_solve(&pivot_chol[p], &crate::linalg::eye(d), d, d);
            let mut gp = inv;
            if p + 1 < m {
                let rg = matmul(&reach[p], &g[p + 1], d, d, d);
                let rgr = matmul(&rg, &transpose(&reach[p], d, d), d, d, d);
                for (x, y) in gp.iter_mut().zip(&rgr) {
                    *x += y;
                }
            }
            g_chol[p] = cholesky(&gp, d, "an open-chain covariance block")?;
            g[p] = gp;
        }
        // P_p = L_p⁻¹ R_p L_{p+1}.
        let mut open_transfer = vec![vec![0.0; d * d]; m];
        let mut transfer_norm_sq = 0.0_f64;
        for p in 0..m.saturating_sub(1) {
            let rl = matmul(&reach[p], &g_chol[p + 1], d, d, d);
            let pp = lower_solve(&g_chol[p], &rl, d, d);
            let ppt = matmul(&pp, &transpose(&pp, d, d), d, d, d);
            let (_, hi) = symmetric_eig_extremes(&ppt, d)?;
            transfer_norm_sq = transfer_norm_sq.max(hi);
            open_transfer[p] = pp;
        }
        // Anchor border.
        let mut anchor_conditioning = 1.0;
        let mut border_rows: Vec<Vec<f64>> = vec![Vec::new(); n];
        if cyclic {
            // B: node 1 row block K_0ᵀ, node N−1 row block K_{N−1}.
            let mut rhs: Vec<Vec<f64>> = vec![vec![0.0; d * d]; m];
            rhs[0] = transpose(&nodes[0].coupling, d, d);
            for (x, y) in rhs[m - 1].iter_mut().zip(&nodes[n - 1].coupling) {
                *x += y;
            }
            // Solve H° X = B by the same elimination: forward then backward.
            let mut y = rhs.clone();
            for p in 1..m {
                // y_p −= K_{p−1}ᵀ D_{p−1}⁻¹ y_{p−1} = y_p + R_{p−1}ᵀ y_{p−1}.
                let add = matmul(&transpose(&reach[p - 1], d, d), &y[p - 1], d, d, d);
                for (a, b) in y[p].iter_mut().zip(&add) {
                    *a += b;
                }
            }
            let mut x = vec![vec![0.0; d * d]; m];
            for p in (0..m).rev() {
                let mut xp = spd_solve(&pivot_chol[p], &y[p], d, d);
                if p + 1 < m {
                    let add = matmul(&reach[p], &x[p + 1], d, d, d);
                    for (a, b) in xp.iter_mut().zip(&add) {
                        *a += b;
                    }
                }
                x[p] = xp;
            }
            // S = A_0 − Bᵀ X.
            let mut s = nodes[0].diagonal.clone();
            let bt_x0 = matmul(&nodes[0].coupling, &x[0], d, d, d);
            let bt_xl = matmul(&transpose(&nodes[n - 1].coupling, d, d), &x[m - 1], d, d, d);
            for i in 0..d * d {
                s[i] -= bt_x0[i] + bt_xl[i];
            }
            let s = {
                let st = transpose(&s, d, d);
                s.iter()
                    .zip(&st)
                    .map(|(a, b)| 0.5 * (a + b))
                    .collect::<Vec<_>>()
            };
            let (lo, hi) = symmetric_eig_extremes(&s, d)?;
            anchor_conditioning = lo / hi;
            let cs = cholesky(&s, d, "the anchor Schur complement")?;
            // W S^{−1/2}: anchor row C⁻ᵀ, open rows −X C⁻ᵀ.
            let inv_t = transpose(&lower_solve(&cs, &crate::linalg::eye(d), d, d), d, d);
            border_rows[0] = inv_t.clone();
            for p in 0..m {
                border_rows[open[p]] = matmul(&x[p], &inv_t, d, d, d).iter().map(|v| -v).collect();
            }
        }
        let anchor_cols = if cyclic { d } else { 0 };
        let r = d + anchor_cols + extra;
        let mut factors = vec![vec![0.0; d * r]; n];
        let mut transfers = vec![vec![0.0; r * r]; n];
        for i in 0..n {
            let f = &mut factors[i];
            if let Some(p) = open.iter().position(|&q| q == i) {
                for a in 0..d {
                    for b in 0..d {
                        f[a * r + b] = g_chol[p][a * d + b];
                    }
                }
                for a in 0..d {
                    for b in 0..d {
                        transfers[i][a * r + b] = open_transfer[p][a * d + b];
                    }
                }
            }
            for c in d..r {
                transfers[i][c * r + c] = 1.0;
            }
            if cyclic {
                for a in 0..d {
                    for b in 0..d {
                        f[a * r + d + b] = border_rows[i][a * d + b];
                    }
                }
            }
            if let Some(bd) = border {
                for a in 0..d {
                    for c in 0..extra {
                        f[a * r + d + anchor_cols + c] = bd.rows[i][a * extra + c];
                    }
                }
            }
        }
        // The anchor sits before node 1 in the chronological order; its
        // open block is zero, so its transfer is irrelevant on that block.
        let mut signs = vec![1.0; r];
        if let Some(bd) = border {
            signs[d + anchor_cols..].copy_from_slice(&bd.signs);
        }
        Ok(Self {
            d,
            r,
            factors,
            transfers,
            signs,
            transfer_norm_sq,
            anchor_conditioning,
        })
    }

    /// `G_ij` from the factors, for checks.
    pub fn block(&self, i: usize, j: usize) -> Vec<f64> {
        let (d, r) = (self.d, self.r);
        let (lo, hi) = if i <= j { (i, j) } else { (j, i) };
        let mut left = self.factors[lo].clone();
        for k in lo..hi {
            left = matmul(&left, &self.transfers[k], d, r, r);
        }
        let mut right = self.factors[hi].clone();
        for a in 0..d {
            for c in 0..r {
                right[a * r + c] *= self.signs[c];
            }
        }
        let blk = matmul(&left, &transpose(&right, d, r), d, r, d);
        if i <= j {
            blk
        } else {
            transpose(&blk, d, d)
        }
    }

    /// The quartic, tadpole and sunset sums of the chain, in one pass.
    pub fn contract(&self, nodes: &[ChainNode]) -> Result<ChainNlo, SiError> {
        self.contract_chunked(nodes, 1)
    }

    /// The same sums with the chain cut into `chunks` contiguous pieces
    /// contracted in parallel.
    ///
    /// A piece `[s, e)` returns its own sums with an empty incoming prefix,
    /// its outgoing prefix, the composed transfer `𝒯 = 𝒫_s ⋯ 𝒫_{e−1}` and
    /// the suffix tensor `Y = Σ_j (𝒫_s ⋯ 𝒫_{j−1})^{⊗3} Σ^{⊗3} Z_j`. With `B_s` the true prefix at `s`, the piece's missing
    /// cross terms are `2⟨B_s, Y⟩` and `B_e = (𝒯ᵀ)^{⊗3} B_s + B_e^{local}`,
    /// so a sequential pass over the pieces, `O(P r⁴)`, restores the
    /// one-pass sums exactly. A piece forms each node's features once and
    /// carries the suffix forward through its composed transfer, so it does
    /// one more `r⁴` mode product per node than the one-pass sweep.
    pub fn contract_chunked(
        &self,
        nodes: &[ChainNode],
        chunks: usize,
    ) -> Result<ChainNlo, SiError> {
        use rayon::prelude::*;
        let n = nodes.len();
        if n != self.factors.len() {
            return Err(SiError::value("the chain does not match its factorisation"));
        }
        let (d, r) = (self.d, self.r);
        for (i, node) in nodes.iter().enumerate() {
            if node.cubic.len() != d * d * d || node.quartic.len() != d * d * d * d {
                return Err(SiError::value(format!(
                    "node {i} has vertices of the wrong size"
                )));
            }
        }
        let p = chunks.clamp(1, n);
        let bounds: Vec<(usize, usize)> = (0..p).map(|c| (c * n / p, (c + 1) * n / p)).collect();
        let pieces: Vec<Piece> = if p == 1 {
            vec![self.piece(nodes, 0, n, false)]
        } else {
            bounds
                .par_iter()
                .map(|&(s, e)| self.piece(nodes, s, e, true))
                .collect()
        };
        let r3 = r * r * r;
        let (mut quartic, mut tadpole, mut sunset) = (0.0, 0.0, 0.0);
        let mut b3 = vec![0.0; r3];
        let mut b1 = vec![0.0; r];
        for piece in &pieces {
            quartic += piece.quartic;
            tadpole += piece.tadpole + 2.0 * dot(&b1, &piece.suffix1);
            sunset += piece.sunset + 2.0 * dot(&b3, &piece.suffix3);
            let tt = transpose(&piece.transfer, r, r);
            b1 = matmul(&b1, &piece.transfer, 1, r, r);
            b3 = apply_cube(&b3, &tt, r);
            for (x, y) in b1.iter_mut().zip(&piece.prefix1) {
                *x += y;
            }
            for (x, y) in b3.iter_mut().zip(&piece.prefix3) {
                *x += y;
            }
        }
        Ok(ChainNlo {
            quartic,
            tadpole,
            sunset,
            gamma: -quartic / 8.0 + tadpole / 8.0 + sunset / 12.0,
            transfer_norm_sq: self.transfer_norm_sq,
            anchor_conditioning: self.anchor_conditioning,
        })
    }

    /// Node `i`'s quartic sum, rank-one feature `z = Fᵀv` and cubic feature.
    fn features(&self, i: usize, node: &ChainNode) -> (f64, Vec<f64>, Vec<f64>) {
        let (d, r) = (self.d, self.r);
        let f = &self.factors[i];
        let gii = self.block(i, i);
        let mut quartic = 0.0;
        for a in 0..d {
            for b in 0..d {
                let gab = gii[a * d + b];
                for c in 0..d {
                    for e in 0..d {
                        quartic +=
                            node.quartic[((a * d + b) * d + c) * d + e] * gab * gii[c * d + e];
                    }
                }
            }
        }
        let mut v = vec![0.0; d];
        for a in 0..d {
            for b in 0..d {
                for c in 0..d {
                    v[a] += node.cubic[(a * d + b) * d + c] * gii[b * d + c];
                }
            }
        }
        let z1: Vec<f64> = (0..r)
            .map(|c| (0..d).map(|a| f[a * r + c] * v[a]).sum())
            .collect();
        (quartic, z1, cube_features(&node.cubic, f, d, r))
    }

    fn signed(&self, z1: &mut [f64], z3: &mut [f64]) {
        let r = self.r;
        for (c, x) in z1.iter_mut().enumerate() {
            *x *= self.signs[c];
        }
        for (idx, x) in z3.iter_mut().enumerate() {
            *x *= self.signs[idx / (r * r)] * self.signs[(idx / r) % r] * self.signs[idx % r];
        }
    }

    fn piece(&self, nodes: &[ChainNode], s: usize, e: usize, suffix: bool) -> Piece {
        let r = self.r;
        let r3 = r * r * r;
        let mut scratch = CubeScratch::new(r);
        let unsigned = self.signs.iter().all(|&x| x == 1.0);
        let mut prefix3 = vec![0.0; r3];
        let mut prefix1 = vec![0.0; r];
        let mut next3 = vec![0.0; r3];
        let mut moved3 = vec![0.0; r3];
        let (mut quartic, mut tadpole, mut sunset) = (0.0, 0.0, 0.0);
        let mut transfer = crate::linalg::eye(r);
        let (mut suffix1, mut suffix3) = (vec![0.0; r], vec![0.0; r3]);
        for i in s..e {
            let (q, z1, z3) = self.features(i, &nodes[i]);
            // Σ-signed copies, needed only when the border has a minus sign.
            let signed_copy;
            let (w1, w3): (&[f64], &[f64]) = if unsigned {
                (&z1, &z3)
            } else {
                let (mut a1, mut a3) = (z1.clone(), z3.clone());
                self.signed(&mut a1, &mut a3);
                signed_copy = (a1, a3);
                (&signed_copy.0, &signed_copy.1)
            };
            quartic += q;
            tadpole += dot(&z1, w1) + 2.0 * dot(&prefix1, w1);
            sunset += dot(&z3, w3) + 2.0 * dot(&prefix3, w3);
            if suffix {
                // Y = Σ_j (𝒫_s ⋯ 𝒫_{j−1})^{⊗3} Σ^{⊗3} Z_j, accumulated
                // forward through the composed transfer, so the features
                // of each node are formed once.
                apply_cube_into(w3, &transfer, r, false, &mut scratch, &mut moved3);
                for (y, x) in suffix3.iter_mut().zip(&moved3) {
                    *y += x;
                }
                for (a, y) in suffix1.iter_mut().enumerate() {
                    *y += (0..r).map(|c| transfer[a * r + c] * w1[c]).sum::<f64>();
                }
                transfer = matmul(&transfer, &self.transfers[i], r, r, r);
            }
            for (p, x) in prefix1.iter_mut().zip(&z1) {
                *p += x;
            }
            for (p, x) in prefix3.iter_mut().zip(&z3) {
                *p += x;
            }
            prefix1 = matmul(&prefix1, &self.transfers[i], 1, r, r);
            apply_cube_into(
                &prefix3,
                &self.transfers[i],
                r,
                true,
                &mut scratch,
                &mut next3,
            );
            std::mem::swap(&mut prefix3, &mut next3);
        }
        Piece {
            quartic,
            tadpole,
            sunset,
            prefix1,
            prefix3,
            suffix1,
            suffix3,
            transfer,
        }
    }
}

/// Two `r³` buffers for the mode products of [`apply_cube_into`].
struct CubeScratch {
    y1: Vec<f64>,
    y2: Vec<f64>,
}

impl CubeScratch {
    fn new(r: usize) -> Self {
        Self {
            y1: vec![0.0; r * r * r],
            y2: vec![0.0; r * r * r],
        }
    }
}

/// `out[abc] = M[aa'] M[bb'] M[cc'] X[a'b'c']`, or with `Mᵀ` when
/// `transposed`: three mode products, each one GEMM (the middle one `r`
/// GEMMs of `r × r`) on views of the caller's buffers, with no allocation.
fn apply_cube_into(
    x: &[f64],
    m: &[f64],
    r: usize,
    transposed: bool,
    scratch: &mut CubeScratch,
    out: &mut [f64],
) {
    use ndarray::linalg::general_mat_mul;
    use ndarray::{ArrayView2, ArrayViewMut2};
    let rr = r * r;
    let mv = ArrayView2::from_shape((r, r), m).expect("r × r");
    let op = if transposed { mv.t() } else { mv };
    // y1 (r × r²) = op · X (r × r²).
    let xv = ArrayView2::from_shape((r, rr), x).expect("r × r²");
    let mut y1 = ArrayViewMut2::from_shape((r, rr), &mut scratch.y1[..]).expect("r × r²");
    general_mat_mul(1.0, &op, &xv, 0.0, &mut y1);
    // y2_a (r × r) = op · y1_a (r × r) for every first index a.
    for a in 0..r {
        let src = ArrayView2::from_shape((r, r), &scratch.y1[a * rr..(a + 1) * rr]).expect("r × r");
        let mut dst = ArrayViewMut2::from_shape((r, r), &mut scratch.y2[a * rr..(a + 1) * rr])
            .expect("r × r");
        general_mat_mul(1.0, &op, &src, 0.0, &mut dst);
    }
    // out (r² × r) = y2 (r² × r) · opᵀ.
    let y2 = ArrayView2::from_shape((rr, r), &scratch.y2[..]).expect("r² × r");
    let mut ov = ArrayViewMut2::from_shape((rr, r), out).expect("r² × r");
    general_mat_mul(1.0, &y2, &op.t(), 0.0, &mut ov);
}

struct Piece {
    quartic: f64,
    tadpole: f64,
    sunset: f64,
    prefix1: Vec<f64>,
    prefix3: Vec<f64>,
    suffix1: Vec<f64>,
    suffix3: Vec<f64>,
    transfer: Vec<f64>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `Z[abc] = T[ijk] F[ia] F[jb] F[kc]`, one index at a time, each step a
/// GEMM.
fn cube_features(t: &[f64], f: &[f64], d: usize, r: usize) -> Vec<f64> {
    use ndarray::linalg::general_mat_mul;
    use ndarray::{Array2, ArrayView2, ArrayViewMut2};
    let fv = ArrayView2::from_shape((d, r), f).expect("d × r");
    // s1 (d² × r) = T (d² × d) · F.
    let tv = ArrayView2::from_shape((d * d, d), t).expect("d² × d");
    let mut s1 = Array2::<f64>::zeros((d * d, r));
    general_mat_mul(1.0, &tv, &fv, 0.0, &mut s1);
    // s2_i (r × r) = Fᵀ · s1_i (d × r) for every first index i.
    let mut s2 = vec![0.0; d * r * r];
    let s1 = s1.as_slice().expect("standard layout");
    for i in 0..d {
        let src = ArrayView2::from_shape((d, r), &s1[i * d * r..(i + 1) * d * r]).expect("d × r");
        let mut dst =
            ArrayViewMut2::from_shape((r, r), &mut s2[i * r * r..(i + 1) * r * r]).expect("r × r");
        general_mat_mul(1.0, &fv.t(), &src, 0.0, &mut dst);
    }
    // Z (r × r²) = Fᵀ · s2 (d × r²).
    let s2v = ArrayView2::from_shape((d, r * r), &s2[..]).expect("d × r²");
    let mut out = vec![0.0; r * r * r];
    let mut ov = ArrayViewMut2::from_shape((r, r * r), &mut out[..]).expect("r × r²");
    general_mat_mul(1.0, &fv.t(), &s2v, 0.0, &mut ov);
    out
}

/// `X[abc] ← M[aa'] M[bb'] M[cc'] X[a'b'c']`.
fn apply_cube(x: &[f64], m: &[f64], r: usize) -> Vec<f64> {
    let mut out = vec![0.0; r * r * r];
    apply_cube_into(x, m, r, false, &mut CubeScratch::new(r), &mut out);
    out
}

/// The Hill identity on a dense action with site-local vertices: the
/// Laplacian `Δ_H = H_ab ∂_{j_a} ∂_{j_b}` of `ln det H(x(j))` along forced
/// orbits `S'(x(j)) = j`, at `j = 0`, equals `Q − U − T`. Here it is formed
/// from the implicit orbit jets `x_{,a} = G e_a`, `x_{,ab} = −G S⁽³⁾[x_{,a},
/// x_{,b}]` and Jacobi's formula, without any Wick pairing; the sums run over
/// a dense `G`, so this is a check for small chains, not a solver.
pub fn forced_orbit_laplacian(d: usize, nodes: &[ChainNode], cyclic: bool) -> Result<f64, SiError> {
    let n = nodes.len();
    let dim = n * d;
    let mut h = vec![0.0; dim * dim];
    for i in 0..n {
        for a in 0..d {
            for b in 0..d {
                h[(i * d + a) * dim + i * d + b] = nodes[i].diagonal[a * d + b];
            }
        }
        let next = (i + 1) % n;
        if next == 0 && !cyclic {
            continue;
        }
        for a in 0..d {
            for b in 0..d {
                let k = nodes[i].coupling[a * d + b];
                h[(i * d + a) * dim + next * d + b] += k;
                h[(next * d + b) * dim + i * d + a] += k;
            }
        }
    }
    let lh = cholesky(&h, dim, "the dense Hessian")?;
    let g = spd_solve(&lh, &crate::linalg::eye(dim), dim, dim);
    let cubic = |i: usize, a: usize, b: usize, c: usize| nodes[i].cubic[(a * d + b) * d + c];
    // H_{,a} = S3[x_{,a}] is node-diagonal: (H_{,a})_i[bc] = Σ_e S3_i[bce] G[(i,e), a].
    // H_{,ab} = S4[x_{,a}, x_{,b}] + S3[x_{,ab}], x_{,ab} = −G S3[x_{,a}, x_{,b}].
    // Δ_H L = Σ_ab H_ab [tr(G H_{,ab}) − tr(G H_{,a} G H_{,b})].
    let mut first = 0.0;
    let mut second = 0.0;
    // Σ_ab H_ab x_{,a} ⊗ x_{,b} = G H G = G, so the S4 part is Σ_i S4_i[bcef] G_ii[bc] G_ii[ef],
    // and the S3[x_{,ab}] part is −Σ_k tr(G S3[(G w)_k]) with w = Σ_ab H_ab S3[x_a, x_b] = v.
    let gii = |i: usize, a: usize, b: usize| g[(i * d + a) * dim + i * d + b];
    for i in 0..n {
        for a in 0..d {
            for b in 0..d {
                for c in 0..d {
                    for e in 0..d {
                        first += nodes[i].quartic[((a * d + b) * d + c) * d + e]
                            * gii(i, a, b)
                            * gii(i, c, e);
                    }
                }
            }
        }
    }
    let mut v = vec![0.0; dim];
    for i in 0..n {
        for a in 0..d {
            for b in 0..d {
                for c in 0..d {
                    v[i * d + a] += cubic(i, a, b, c) * gii(i, b, c);
                }
            }
        }
    }
    let gv = matmul(&g, &v, dim, dim, 1);
    // tr(G S3[G v]) = Σ_i Σ_bc G_ii[bc] S3_i[bce] (Gv)_{i e} = vᵀ G v.
    let mut tr_gs3 = 0.0;
    for i in 0..n {
        for b in 0..d {
            for c in 0..d {
                for e in 0..d {
                    tr_gs3 += gii(i, b, c) * cubic(i, b, c, e) * gv[i * d + e];
                }
            }
        }
    }
    first -= tr_gs3;
    // Σ_ab H_ab tr(G H_{,a} G H_{,b}) with H_{,a} = S3[G e_a]: the sum over
    // sources contracts the two G e_a legs into G, giving the sunset.
    for i in 0..n {
        for j in 0..n {
            for a in 0..d {
                for b in 0..d {
                    for c in 0..d {
                        let t1 = cubic(i, a, b, c);
                        if t1 == 0.0 {
                            continue;
                        }
                        for a2 in 0..d {
                            let g1 = g[(i * d + a) * dim + j * d + a2];
                            for b2 in 0..d {
                                let g2 = g[(i * d + b) * dim + j * d + b2];
                                for c2 in 0..d {
                                    second += t1
                                        * cubic(j, a2, b2, c2)
                                        * g1
                                        * g2
                                        * g[(i * d + c) * dim + j * d + c2];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(first - second)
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
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        }
    }

    fn symmetric_tensor(rng: &mut Lcg, d: usize, order: usize) -> Vec<f64> {
        let size = d.pow(order as u32);
        let raw: Vec<f64> = (0..size).map(|_| rng.next()).collect();
        let mut out = vec![0.0; size];
        for idx in 0..size {
            let mut digits: Vec<usize> = (0..order).map(|k| (idx / d.pow(k as u32)) % d).collect();
            digits.sort_unstable();
            let canon = digits.iter().rev().fold(0, |acc, &x| acc * d + x);
            out[idx] = raw[canon];
        }
        out
    }

    /// A stiff positive chain: `A_i = (2/h² + ω_i²) I + small`, `K_i = −I/h²`,
    /// the discretised `−ẍ + ω²x` with node-dependent couplings.
    fn chain(rng: &mut Lcg, d: usize, n: usize, h: f64, omega: f64) -> Vec<ChainNode> {
        (0..n)
            .map(|i| {
                let mut diag = vec![0.0; d * d];
                for a in 0..d {
                    for b in 0..d {
                        let x = 0.1 * omega * omega * rng.next();
                        diag[a * d + b] += x;
                        diag[b * d + a] += x;
                    }
                    diag[a * d + a] += 2.0 / (h * h) + omega * omega * (1.0 + a as f64);
                }
                let mut coupling = vec![0.0; d * d];
                for a in 0..d {
                    coupling[a * d + a] = -1.0 / (h * h);
                    for b in 0..d {
                        coupling[a * d + b] += 0.02 * rng.next() / (h * h) * ((i % 3) as f64);
                    }
                }
                ChainNode {
                    diagonal: diag,
                    coupling,
                    cubic: symmetric_tensor(rng, d, 3),
                    quartic: symmetric_tensor(rng, d, 4),
                }
            })
            .collect()
    }

    fn dense(
        d: usize,
        nodes: &[ChainNode],
        cyclic: bool,
        border: Option<&SignedBorder>,
    ) -> ChainNlo {
        let n = nodes.len();
        let dim = n * d;
        let mut h = vec![0.0; dim * dim];
        for i in 0..n {
            for a in 0..d {
                for b in 0..d {
                    h[(i * d + a) * dim + i * d + b] = nodes[i].diagonal[a * d + b];
                }
            }
            let next = (i + 1) % n;
            if next == 0 && !cyclic {
                continue;
            }
            for a in 0..d {
                for b in 0..d {
                    let k = nodes[i].coupling[a * d + b];
                    h[(i * d + a) * dim + next * d + b] += k;
                    h[(next * d + b) * dim + i * d + a] += k;
                }
            }
        }
        let lh = cholesky(&h, dim, "dense").unwrap();
        let mut g = spd_solve(&lh, &crate::linalg::eye(dim), dim, dim);
        if let Some(bd) = border {
            let k = bd.signs.len();
            for i in 0..n {
                for j in 0..n {
                    for a in 0..d {
                        for b in 0..d {
                            let s: f64 = (0..k)
                                .map(|c| {
                                    bd.signs[c] * bd.rows[i][a * k + c] * bd.rows[j][b * k + c]
                                })
                                .sum();
                            g[(i * d + a) * dim + j * d + b] += s;
                        }
                    }
                }
            }
        }
        let gg = |i: usize, a: usize, j: usize, b: usize| g[(i * d + a) * dim + j * d + b];
        let (mut q, mut u, mut t) = (0.0, 0.0, 0.0);
        let mut v = vec![0.0; dim];
        for i in 0..n {
            let nd = &nodes[i];
            for a in 0..d {
                for b in 0..d {
                    for c in 0..d {
                        v[i * d + a] += nd.cubic[(a * d + b) * d + c] * gg(i, b, i, c);
                        for e in 0..d {
                            q += nd.quartic[((a * d + b) * d + c) * d + e]
                                * gg(i, a, i, b)
                                * gg(i, c, i, e);
                        }
                    }
                }
            }
        }
        for i in 0..dim {
            for j in 0..dim {
                u += v[i] * g[i * dim + j] * v[j];
            }
        }
        for i in 0..n {
            for j in 0..n {
                for a in 0..d {
                    for b in 0..d {
                        for c in 0..d {
                            let t1 = nodes[i].cubic[(a * d + b) * d + c];
                            for x in 0..d {
                                for y in 0..d {
                                    for z in 0..d {
                                        t += t1
                                            * nodes[j].cubic[(x * d + y) * d + z]
                                            * gg(i, a, j, x)
                                            * gg(i, b, j, y)
                                            * gg(i, c, j, z);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        ChainNlo {
            quartic: q,
            tadpole: u,
            sunset: t,
            gamma: -q / 8.0 + u / 8.0 + t / 12.0,
            transfer_norm_sq: f64::NAN,
            anchor_conditioning: f64::NAN,
        }
    }

    fn close(a: f64, b: f64, what: &str) {
        assert!(
            (a - b).abs() <= 1e-11 * b.abs().max(1e-30) + 1e-300,
            "{what}: transfer {a} dense {b} relative {:.3e}",
            ((a - b) / b).abs()
        );
    }

    #[test]
    fn the_transfer_matches_the_dense_contraction_on_open_and_cyclic_chains() {
        let mut rng = Lcg(7);
        for (d, n, cyclic) in [(1, 9, false), (2, 11, true), (3, 8, true), (3, 10, false)] {
            let nodes = chain(&mut rng, d, n, 0.4, 1.3);
            let gt = GreenTransfer::new(d, &nodes, cyclic, None).unwrap();
            assert!(
                gt.transfer_norm_sq <= 1.0 + 1e-12,
                "‖P‖² {}",
                gt.transfer_norm_sq
            );
            let fast = gt.contract(&nodes).unwrap();
            let slow = dense(d, &nodes, cyclic, None);
            close(fast.quartic, slow.quartic, "quartic");
            close(fast.tadpole, slow.tadpole, "tadpole");
            close(fast.sunset, slow.sunset, "sunset");
        }
    }

    #[test]
    fn a_signed_border_joins_as_extra_columns() {
        let mut rng = Lcg(11);
        let (d, n) = (2, 9);
        let nodes = chain(&mut rng, d, n, 0.5, 1.0);
        let border = SignedBorder {
            rows: (0..n)
                .map(|_| (0..2 * d).map(|_| 0.3 * rng.next()).collect())
                .collect(),
            signs: vec![1.0, -1.0],
        };
        let gt = GreenTransfer::new(d, &nodes, true, Some(&border)).unwrap();
        let fast = gt.contract(&nodes).unwrap();
        let slow = dense(d, &nodes, true, Some(&border));
        close(fast.tadpole, slow.tadpole, "tadpole");
        close(fast.sunset, slow.sunset, "sunset");
    }

    #[test]
    fn the_hill_laplacian_is_the_wick_combination() {
        let mut rng = Lcg(23);
        for (d, n, cyclic) in [(2, 7, true), (3, 6, false)] {
            let nodes = chain(&mut rng, d, n, 0.6, 0.9);
            let wick = dense(d, &nodes, cyclic, None);
            let hill = forced_orbit_laplacian(d, &nodes, cyclic).unwrap();
            let expected = wick.quartic - wick.tadpole - wick.sunset;
            assert!(
                (hill - expected).abs() <= 1e-11 * expected.abs().max(1.0),
                "Δ_H ln det {hill} vs Q − U − T {expected}"
            );
            // Γ₁ = −Δ_H ln det H / 8 − T / 24.
            let gamma = -hill / 8.0 - wick.sunset / 24.0;
            assert!((gamma - wick.gamma).abs() <= 1e-11 * wick.gamma.abs().max(1.0));
        }
    }

    #[test]
    fn a_long_stiff_cycle_stays_bounded() {
        // ω T = 2 · 1200 · 0.05 = 120: a two-sided factorisation would carry
        // e^{±120}. The transfer stays nonexpansive and the sum is unchanged
        // when the cycle is run from a shifted anchor.
        let mut rng = Lcg(5);
        let (d, n) = (2, 1200);
        let nodes = chain(&mut rng, d, n, 0.05, 2.0);
        let gt = GreenTransfer::new(d, &nodes, true, None).unwrap();
        assert!(gt.transfer_norm_sq <= 1.0 + 1e-12);
        let a = gt.contract(&nodes).unwrap();
        let mut rotated = nodes[17..].to_vec();
        rotated.extend_from_slice(&nodes[..17]);
        let b = GreenTransfer::new(d, &rotated, true, None)
            .unwrap()
            .contract(&rotated)
            .unwrap();
        for (x, y, w) in [
            (a.quartic, b.quartic, "quartic"),
            (a.tadpole, b.tadpole, "tadpole"),
            (a.sunset, b.sunset, "sunset"),
        ] {
            assert!(
                x.is_finite() && (x - y).abs() <= 1e-10 * y.abs(),
                "{w}: {x} vs {y}"
            );
        }
    }

    #[test]
    fn the_chunked_contraction_is_the_one_pass_contraction() {
        let mut rng = Lcg(31);
        let (d, n) = (3, 97);
        let nodes = chain(&mut rng, d, n, 0.3, 1.1);
        let border = SignedBorder {
            rows: (0..n)
                .map(|_| (0..d).map(|_| 0.2 * rng.next()).collect())
                .collect(),
            signs: vec![-1.0],
        };
        let gt = GreenTransfer::new(d, &nodes, true, Some(&border)).unwrap();
        let one = gt.contract(&nodes).unwrap();
        for chunks in [2, 3, 7, 16, 97] {
            let many = gt.contract_chunked(&nodes, chunks).unwrap();
            for (x, y, w) in [
                (many.quartic, one.quartic, "quartic"),
                (many.tadpole, one.tadpole, "tadpole"),
                (many.sunset, one.sunset, "sunset"),
            ] {
                assert!(
                    (x - y).abs() <= 1e-12 * y.abs(),
                    "{chunks} pieces {w}: {x} vs {y}"
                );
            }
        }
    }
}
