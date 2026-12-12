//! Core-only signed cubic prefix. The bound covers exact-arithmetic TT
//! truncation, not floating-point roundoff or error in the Hill operator.
use crate::{linalg, SiError};
#[derive(Clone)]
struct Core {
    l: usize,
    n: usize,
    r: usize,
    a: Vec<f64>,
}
impl Core {
    fn new(l: usize, n: usize, r: usize) -> Self {
        Self {
            l,
            n,
            r,
            a: vec![0.; l * n * r],
        }
    }
    fn at(&self, i: usize, j: usize, k: usize) -> f64 {
        self.a[(i * self.n + j) * self.r + k]
    }
    fn set(&mut self, i: usize, j: usize, k: usize, x: f64) {
        self.a[(i * self.n + j) * self.r + k] = x;
    }
}
#[derive(Clone)]
struct Train([Core; 3]);
impl Train {
    fn cp(terms: &[(f64, Vec<f64>)], n: usize) -> Self {
        let r = terms.len().max(1);
        let mut x = [Core::new(1, n, r), Core::new(r, n, r), Core::new(r, n, 1)];
        for (k, (w, v)) in terms.iter().enumerate() {
            for (j, &z) in v.iter().enumerate() {
                x[0].set(0, j, k, w * z);
                x[1].set(k, j, k, z);
                x[2].set(k, j, 0, z);
            }
        }
        Self(x)
    }
    fn add(&self, b: &Self) -> Self {
        let a = &self.0;
        let b = &b.0;
        let mut out = [
            Core::new(1, a[0].n, a[0].r + b[0].r),
            Core::new(a[1].l + b[1].l, a[1].n, a[1].r + b[1].r),
            Core::new(a[2].l + b[2].l, a[2].n, 1),
        ];
        for k in 0..3 {
            for i in 0..a[k].l {
                for j in 0..a[k].n {
                    for h in 0..a[k].r {
                        out[k].set(i, j, h, a[k].at(i, j, h));
                    }
                }
            }
            let il = if k == 0 { 0 } else { a[k].l };
            let ir = if k == 2 { 0 } else { a[k].r };
            for i in 0..b[k].l {
                for j in 0..b[k].n {
                    for h in 0..b[k].r {
                        out[k].set(il + i, j, ir + h, b[k].at(i, j, h));
                    }
                }
            }
        }
        Self(out)
    }
    fn eval(&self, v: &[f64]) -> f64 {
        let mut previous = vec![1.];
        for c in &self.0 {
            let mut next = vec![0.; c.r];
            for (i, &x) in previous.iter().enumerate() {
                for (j, &y) in v.iter().enumerate() {
                    for (k, o) in next.iter_mut().enumerate() {
                        *o += x * y * c.at(i, j, k);
                    }
                }
            }
            previous = next;
        }
        previous[0]
    }
    fn transport(&mut self, p: &[f64], d: usize) {
        for c in &mut self.0 {
            let mut out = c.clone();
            let n = c.n;
            for i in 0..c.l {
                for j in 0..d {
                    for k in 0..c.r {
                        out.set(i, j, k, (0..d).map(|h| p[h * n + j] * c.at(i, h, k)).sum())
                    }
                }
            }
            *c = out;
        }
    }
    fn round(&mut self, tol: f64) -> Result<f64, SiError> {
        // Left orthogonalize by thin SVD absorption.
        for i in 0..2 {
            let c = &self.0[i];
            let (l, n, r) = (c.l, c.n, c.r);
            let (u, s, vt) = linalg::svd_full_thin(&c.a, l * n, r)?;
            let q = s.len();
            let next = &self.0[i + 1];
            let mut b = Core::new(q, next.n, next.r);
            for j in 0..q {
                for k in 0..next.n {
                    for h in 0..next.r {
                        b.set(
                            j,
                            k,
                            h,
                            s[j] * (0..r)
                                .map(|a| vt[j * r + a] * next.at(a, k, h))
                                .sum::<f64>(),
                        );
                    }
                }
            }
            self.0[i] = Core { l, n, r: q, a: u };
            self.0[i + 1] = b;
        }
        let mut discarded = 0.;
        for i in (1..3).rev() {
            let c = &self.0[i];
            let (l, n, r) = (c.l, c.n, c.r);
            let (u, s, vt) = linalg::svd_full_thin(&c.a, l, n * r)?;
            let mut q = s.len();
            let mut tail = 0.;
            while q > 1 && tail + s[q - 1] * s[q - 1] <= tol * tol / 2. {
                q -= 1;
                tail += s[q] * s[q];
            }
            discarded += tail;
            let prev = &self.0[i - 1];
            let mut b = Core::new(prev.l, prev.n, q);
            for a in 0..prev.l {
                for k in 0..prev.n {
                    for j in 0..q {
                        b.set(
                            a,
                            k,
                            j,
                            s[j] * (0..l)
                                .map(|h| prev.at(a, k, h) * u[h * s.len() + j])
                                .sum::<f64>(),
                        );
                    }
                }
            }
            self.0[i] = Core {
                l: q,
                n,
                r,
                a: vt[..q * n * r].to_vec(),
            };
            self.0[i - 1] = b;
        }
        Ok(discarded.sqrt())
    }
    fn rank(&self) -> usize {
        self.0[1].l.max(self.0[1].r)
    }
    fn storage(&self) -> usize {
        self.0.iter().map(|c| c.a.len()).sum()
    }
}
#[derive(Debug, Clone, Copy)]
pub struct SunsetBound {
    pub value: f64,
    pub truncation_bound: f64,
    pub max_rank: usize,
    pub max_core_entries: usize,
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
/// Exact cubic rank-one features; signs enter the right vertex. Transfer
/// matrices have identity border and act on the first d coordinates.
/// rho bounds the third tensor-power norm of every transfer.
pub(crate) fn cp_sunset<F>(
    n: usize,
    r: usize,
    d: usize,
    signs: &[f64],
    transfers: &[Vec<f64>],
    rho: f64,
    budget: f64,
    mut get: F,
) -> Result<SunsetBound, SiError>
where
    F: FnMut(usize) -> Vec<(f64, Vec<f64>)>,
{
    if n == 0
        || r == 0
        || d > r
        || signs.len() != r
        || transfers.len() != n
        || !(rho >= 1. && rho.is_finite() && budget >= 0. && budget.is_finite())
        || signs.iter().any(|s| s.abs() != 1.)
        || transfers
            .iter()
            .any(|p| p.len() != r * r || p.iter().any(|x| !x.is_finite()))
    {
        return Err(SiError::value("invalid TT control"));
    }
    for p in transfers {
        for a in 0..r {
            for b in 0..r {
                if (a >= d || b >= d) && p[a * r + b] != (if a == b { 1. } else { 0. }) {
                    return Err(SiError::value("TT transfer border is not identity"));
                }
            }
        }
    }
    let terms: Vec<_> = (0..n).map(&mut get).collect();
    if terms
        .iter()
        .flatten()
        .any(|(w, v)| !w.is_finite() || v.len() != r || v.iter().any(|x| !x.is_finite()))
    {
        return Err(SiError::value("invalid TT feature"));
    }
    let norms: Vec<f64> = terms
        .iter()
        .map(|t| t.iter().map(|(w, v)| w.abs() * dot(v, v).powf(1.5)).sum())
        .collect();
    let mut weight = vec![0.; n];
    for i in (0..n - 1).rev() {
        weight[i] = norms[i + 1] + rho * weight[i + 1];
    }
    if norms.iter().chain(&weight).any(|x| !x.is_finite()) {
        return Err(SiError::value("TT suffix bound overflow"));
    }
    let mut prefix: Option<Train> = None;
    let mut answer = SunsetBound {
        value: 0.,
        truncation_bound: 0.,
        max_rank: 0,
        max_core_entries: 0,
    };
    for (i, t) in terms.iter().enumerate() {
        let st: Vec<_> = t
            .iter()
            .map(|(w, v)| {
                (
                    *w,
                    v.iter().zip(signs).map(|(x, s)| x * s).collect::<Vec<_>>(),
                )
            })
            .collect();
        for (w, v) in t {
            for (a, z) in &st {
                answer.value += w * a * dot(v, z).powi(3);
            }
        }
        if let Some(p) = &prefix {
            for (w, v) in &st {
                answer.value += 2. * w * p.eval(v);
            }
        }
        if i + 1 == n {
            break;
        }
        // Bound transient rank by grouping CP terms by physical dimension.
        // Every truncation is made AFTER the transfer, so each has the
        // same suffix weight. An empty vertex still transports its prefix.
        let groups = t.len().div_ceil(r).max(1);
        let delta = if weight[i] > 0. {
            budget / (2. * (n - 1) as f64 * weight[i] * groups as f64)
        } else {
            0.
        };
        if let Some(p) = &mut prefix {
            p.transport(&transfers[i], d);
        }
        for group in t.chunks(r) {
            let mut z = Train::cp(group, r);
            z.transport(&transfers[i], d);
            let mut p = match prefix {
                Some(q) => q.add(&z),
                None => z,
            };
            let e = p.round(delta)?;
            answer.truncation_bound += 2. * weight[i] * e;
            answer.max_rank = answer.max_rank.max(p.rank());
            answer.max_core_entries = answer.max_core_entries.max(p.storage());
            prefix = Some(p);
        }
    }
    if !answer.value.is_finite() || !answer.truncation_bound.is_finite() {
        return Err(SiError::value("nonfinite TT contraction"));
    }
    Ok(answer)
}
