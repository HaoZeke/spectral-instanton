//! Time-ordered Wick contraction through a semiseparable Green function.
//!
//! On a pinned arc the fluctuation Green function of a second-order matrix
//! operator is semiseparable: for `t ≤ s`, `G(t, s) = L(t) R(s)ᵀ` with
//! `d × r` factors whose rank `r` does not grow with the time sampling. The
//! sunset and tadpole double integrals then need no pairwise kernel. With
//! cubic vertices `T(t)` and features
//!
//! ```text
//! Φ_L(t)_abc = T_ijk(t) L_ia(t) L_jb(t) L_kc(t),   Φ_R likewise with R,
//! ```
//!
//! the ordered double sum is `Σ_{j≤k} w_j w_k ⟨Φ_L(t_j), Φ_R(t_k)⟩`; the
//! symmetry of `G` makes the opposite triangle equal, so the full sum is twice
//! the inclusive prefix sum minus its diagonal. The cost is linear in the
//! number of time samples with `O(r³)` state, against the quadratic time and
//! memory of a dense pairwise Green matrix.

/// Raw double sums `Σ T T G G G` (sunset) and `Σ τ G τ` (tadpole), where
/// `τ_n(t) = T_ijn(t) G_ij(t, t)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrderedLoops {
    pub sunset: f64,
    pub tadpole: f64,
}

/// One time sample: quadrature weight, symmetric cubic vertex `T` (`d³`,
/// row-major) and the semiseparable factors `L`, `R` (`d × r`, row-major).
pub struct Sample<'a> {
    pub weight: f64,
    pub cubic: &'a [f64],
    pub left: &'a [f64],
    pub right: &'a [f64],
}

fn features(t: &[f64], f: &[f64], d: usize, r: usize) -> Vec<f64> {
    // (ijk) → (ij c) → (i b c) → (a b c), one factor index at a time.
    let mut step1 = vec![0.0; d * d * r];
    for ij in 0..d * d {
        for k in 0..d {
            let tv = t[ij * d + k];
            if tv == 0.0 {
                continue;
            }
            for c in 0..r {
                step1[ij * r + c] += tv * f[k * r + c];
            }
        }
    }
    let mut step2 = vec![0.0; d * r * r];
    for i in 0..d {
        for j in 0..d {
            for b in 0..r {
                let fb = f[j * r + b];
                for c in 0..r {
                    step2[(i * r + b) * r + c] += fb * step1[(i * d + j) * r + c];
                }
            }
        }
    }
    let mut out = vec![0.0; r * r * r];
    for i in 0..d {
        for a in 0..r {
            let fa = f[i * r + a];
            for bc in 0..r * r {
                out[a * r * r + bc] += fa * step2[i * r * r + bc];
            }
        }
    }
    out
}

fn loop_vector(t: &[f64], left: &[f64], right: &[f64], d: usize, r: usize) -> Vec<f64> {
    let mut tau = vec![0.0; d];
    for i in 0..d {
        for j in 0..d {
            let g: f64 = (0..r).map(|a| left[i * r + a] * right[j * r + a]).sum();
            for n in 0..d {
                tau[n] += t[(i * d + j) * d + n] * g;
            }
        }
    }
    tau
}

fn project(f: &[f64], v: &[f64], d: usize, r: usize) -> Vec<f64> {
    (0..r)
        .map(|a| (0..d).map(|i| f[i * r + a] * v[i]).sum())
        .collect()
}

/// Ordered prefix contraction of the sunset and tadpole sums.
pub fn ordered_loops(samples: &[Sample<'_>], d: usize, r: usize) -> OrderedLoops {
    let mut prefix3 = vec![0.0; r * r * r];
    let mut prefix1 = vec![0.0; r];
    let (mut sunset, mut tadpole) = (0.0, 0.0);
    for s in samples {
        let phi_l = features(s.cubic, s.left, d, r);
        let phi_r = features(s.cubic, s.right, d, r);
        let tau = loop_vector(s.cubic, s.left, s.right, d, r);
        let u_l = project(s.left, &tau, d, r);
        let u_r = project(s.right, &tau, d, r);
        prefix3
            .iter_mut()
            .zip(&phi_l)
            .for_each(|(p, x)| *p += s.weight * x);
        prefix1
            .iter_mut()
            .zip(&u_l)
            .for_each(|(p, x)| *p += s.weight * x);
        let diag3: f64 = phi_l.iter().zip(&phi_r).map(|(a, b)| a * b).sum();
        let diag1: f64 = u_l.iter().zip(&u_r).map(|(a, b)| a * b).sum();
        let upper3: f64 = prefix3.iter().zip(&phi_r).map(|(a, b)| a * b).sum();
        let upper1: f64 = prefix1.iter().zip(&u_r).map(|(a, b)| a * b).sum();
        sunset += s.weight * (2.0 * upper3 - s.weight * diag3);
        tadpole += s.weight * (2.0 * upper1 - s.weight * diag1);
    }
    OrderedLoops { sunset, tadpole }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Arc {
        weights: Vec<f64>,
        cubic: Vec<Vec<f64>>,
        left: Vec<Vec<f64>>,
        right: Vec<Vec<f64>>,
    }

    /// Two Dirichlet oscillators rotated together: `G = U diag(g_a) Uᵀ`.
    fn arc(n: usize) -> Arc {
        let (d, r) = (2, 2);
        let omega = [1.3, 2.9];
        let (c, s) = (0.8_f64, 0.6_f64);
        let u = [c, -s, s, c];
        let mut seed = 0xD1B5_4A32_D192_ED03_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let mut arc = Arc {
            weights: vec![],
            cubic: vec![],
            left: vec![],
            right: vec![],
        };
        for k in 0..n {
            let t = (k as f64 + 0.5) / n as f64;
            arc.weights.push(1.0 / n as f64);
            let mut left = vec![0.0; d * r];
            let mut right = vec![0.0; d * r];
            for i in 0..d {
                for a in 0..r {
                    let w = omega[a];
                    left[i * r + a] = u[i * 2 + a] * (w * t).sinh();
                    right[i * r + a] = u[i * 2 + a] * (w * (1.0 - t)).sinh() / (w * w.sinh());
                }
            }
            let raw: Vec<f64> = (0..d * d * d).map(|_| next()).collect();
            let mut cubic = vec![0.0; d * d * d];
            for i in 0..d {
                for j in 0..d {
                    for l in 0..d {
                        let perms = [
                            (i, j, l),
                            (i, l, j),
                            (j, i, l),
                            (j, l, i),
                            (l, i, j),
                            (l, j, i),
                        ];
                        cubic[(i * d + j) * d + l] = perms
                            .iter()
                            .map(|&(p, q, m)| raw[(p * d + q) * d + m])
                            .sum::<f64>()
                            / 6.0;
                    }
                }
            }
            arc.left.push(left);
            arc.right.push(right);
            arc.cubic.push(cubic);
        }
        arc
    }

    fn green(arc: &Arc, j: usize, k: usize, d: usize, r: usize) -> Vec<f64> {
        let (a, b, flip) = if j <= k { (j, k, false) } else { (k, j, true) };
        let mut g = vec![0.0; d * d];
        for i in 0..d {
            for l in 0..d {
                let v: f64 = (0..r)
                    .map(|x| arc.left[a][i * r + x] * arc.right[b][l * r + x])
                    .sum();
                if flip {
                    g[l * d + i] = v;
                } else {
                    g[i * d + l] = v;
                }
            }
        }
        g
    }

    fn dense(arc: &Arc, d: usize, r: usize) -> OrderedLoops {
        let n = arc.weights.len();
        let tau: Vec<Vec<f64>> = (0..n)
            .map(|k| loop_vector(&arc.cubic[k], &arc.left[k], &arc.right[k], d, r))
            .collect();
        let (mut sunset, mut tadpole) = (0.0, 0.0);
        for j in 0..n {
            for k in 0..n {
                let g = green(arc, j, k, d, r);
                let w = arc.weights[j] * arc.weights[k];
                let (tj, tk) = (&arc.cubic[j], &arc.cubic[k]);
                let mut s = 0.0;
                for i1 in 0..d {
                    for i2 in 0..d {
                        for i3 in 0..d {
                            let a = tj[(i1 * d + i2) * d + i3];
                            for l1 in 0..d {
                                for l2 in 0..d {
                                    for l3 in 0..d {
                                        s += a
                                            * tk[(l1 * d + l2) * d + l3]
                                            * g[i1 * d + l1]
                                            * g[i2 * d + l2]
                                            * g[i3 * d + l3];
                                    }
                                }
                            }
                        }
                    }
                }
                sunset += w * s;
                for p in 0..d {
                    for q in 0..d {
                        tadpole += w * tau[j][p] * g[p * d + q] * tau[k][q];
                    }
                }
            }
        }
        OrderedLoops { sunset, tadpole }
    }

    #[test]
    fn the_prefix_contraction_reproduces_the_dense_double_sum() {
        let (d, r) = (2, 2);
        for n in [16, 64, 256] {
            let arc = arc(n);
            let samples: Vec<Sample> = (0..n)
                .map(|k| Sample {
                    weight: arc.weights[k],
                    cubic: &arc.cubic[k],
                    left: &arc.left[k],
                    right: &arc.right[k],
                })
                .collect();
            let fast = ordered_loops(&samples, d, r);
            let slow = dense(&arc, d, r);
            assert!(
                (fast.sunset - slow.sunset).abs() <= 1e-13 * slow.sunset.abs().max(1e-3),
                "n={n}: {fast:?} vs {slow:?}"
            );
            assert!(
                (fast.tadpole - slow.tadpole).abs() <= 1e-13 * slow.tadpole.abs().max(1e-3),
                "n={n}: {fast:?} vs {slow:?}"
            );
        }
    }
}
