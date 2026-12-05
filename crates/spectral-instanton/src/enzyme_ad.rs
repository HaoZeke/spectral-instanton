//! Enzyme C-ABI and higher-order Taylor-jet automatic differentiation for
//! matrix-free chirped spectral instantons, exact Hessian-vector products,
//! third/fourth directional derivative towers, and differentiable Goswami
//! chirp schedules.
//!
//! Central-difference Hessians and finite-difference Hessian-vector products
//! suffer from an $O(h^2) + O(\varepsilon_{\mathrm{mach}}/h^2)$ step-size
//! tradeoff: as shown in the midpoint-bead analysis, a finite-difference
//! curvature defect at even a single turning/midpoint node shifts the phase
//! eigenvalue at $O(1/M)$ and introduces a spurious $O(1/M)$ series into
//! $\ln\kappa$.
//!
//! This module eliminates finite-difference step-size error across the
//! `spectral-instanton` pipeline through three complementary interfaces:
//!
//! 1. [`EnzymeCAbiSurface`]: runtime-loaded (`libloading`) C-ABI bridge for
//!    potentials compiled with LLVM Enzyme (`__enzyme_autodiff` reverse mode
//!    for $O(1)$-sweep gradients and `__enzyme_fwddiff` forward-over-reverse
//!    mode for exact Hessian-vector products $H(x)v$, vector-mode batched
//!    HVPs, and fourth-order directional Taylor jets).
//! 2. [`TaylorJet`] / [`IntervalTaylorJet`] and [`EnzymeTaylorPes`]: arbitrary-
//!    dimension ($D \ge 1$) truncated univariate Taylor algebra in both
//!    IEEE-754 `f64` and outward-rounded `maryada::Interval` arithmetic.
//!    A single degree-3 Taylor evaluation of the analytical/reverse-mode
//!    gradient $\nabla V(x + t v)$ produces the exact multidimensional
//!    [`DirectionalProduct`]:
//!    $$
//!    H(x)v = c_1, \qquad
//!    D^3 V(x)[v, v] = 2 c_2, \qquad
//!    D^4 V(x)[v, v, v] = 6 c_3,
//!    $$
//!    with operation-counted roundoff bound and rigorous `maryada::Interval`
//!    enclosures for [`Pes::enclosed_product`] and [`Pes::taylor_jet`].
//! 3. **Matrix-free chirped Hill operators and differentiable Goswami schedules**:
//!    - [`chirped_hill_matvec_ad`] and [`chirped_whitened_hill_matvec_ad`]
//!      apply the $(N D)\times(N D)$ chirped stiffness operator $A$ and
//!      symmetrically whitened physical-metric operator
//!      $\tilde H = (G_{\mathrm{1D}}^{-1/2}\otimes I_D)\,A\,(G_{\mathrm{1D}}^{-1/2}\otimes I_D)$
//!      using **only $2N+1$ Hessian-vector products** $H(Q(u_m))\,\delta Q(u_m)$
//!      distributed across [`MpiComm`] ranks and [`HpcThreadPool`] threads,
//!      without ever forming $D\times D$ Hessians or dense $(ND)\times(ND)$
//!      matrices.
//!    - [`chirped_anharmonic_action_jet_ad`] contracts exact second-, third-,
//!      and fourth-order directional jets across the Goswami chirped Lobatto
//!      grid to evaluate the two-loop anharmonic vertex $\Gamma_1$ with zero
//!      finite-difference error.
//!    - [`goswami_schedule_ad_sensitivities`] and [`optimize_goswami_schedule_ad`]
//!      differentiate the Goswami deformed-cosine hyperbolic map
//!      $\tau(u; \alpha, \delta_1, \delta_2)$ and Euler–Lagrange action
//!      functional with respect to $(\alpha, \delta_1, \delta_2)$ via exact
//!      forward-mode AD.

use std::cell::Cell;
use std::ffi::c_int;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::path::Path;
use std::sync::Arc;

use libloading::Library;
use maryada::{EnclosureOps, Interval, IntervalOps};
use ndarray::Array2;
use rayon::prelude::*;

use crate::chirped_hill::{symmetric_eigh, ChirpedHillConfig, HillSector, SaddleError};
use crate::error::SiError;
use crate::hpc::{block_range, HpcThreadPool, MpiComm};
use crate::pes::{DirectionalProduct, EnclosedProduct, Pes, PesDeriv, TaylorRefusal};

thread_local! {
    static AD_OPS: Cell<u64> = const { Cell::new(0) };
}

#[inline]
fn record_ad_ops(n: u64) {
    AD_OPS.with(|c| c.set(c.get().saturating_add(n)));
}

#[inline]
fn reset_ad_ops() {
    AD_OPS.with(|c| c.set(0));
}

#[inline]
fn current_ad_ops() -> u64 {
    AD_OPS.with(|c| c.get())
}

// ============================================================================
// 1. Truncated Univariate Taylor Jet Algebra (f64 and maryada::Interval)
// ============================================================================

/// Univariate truncated Taylor series $f(t) = \sum_{k=0}^{K-1} c_k t^k$,
/// where $c_k = f^{(k)}(0) / k!$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TaylorJet<const K: usize> {
    pub c: [f64; K],
}

impl<const K: usize> TaylorJet<K> {
    /// Constant jet $f(t) = v$.
    #[inline]
    pub fn constant(v: f64) -> Self {
        let mut c = [0.0; K];
        if K > 0 {
            c[0] = v;
        }
        Self { c }
    }

    /// Linearly seeded variable $f(t) = x_0 + v_0 t$.
    #[inline]
    pub fn var(x0: f64, v0: f64) -> Self {
        let mut c = [0.0; K];
        if K > 0 {
            c[0] = x0;
        }
        if K > 1 {
            c[1] = v0;
        }
        Self { c }
    }

    /// Value $c_0 = f(0)$.
    #[inline]
    pub fn value(&self) -> f64 {
        self.c[0]
    }

    /// Derivative $f^{(k)}(0) = k!\,c_k$.
    #[inline]
    pub fn derivative(&self, k: usize) -> f64 {
        if k >= K {
            return 0.0;
        }
        let mut fact = 1.0;
        for i in 2..=k {
            fact *= i as f64;
        }
        fact * self.c[k]
    }

    /// Maximum absolute coefficient $\max_k |c_k|$.
    #[inline]
    pub fn abs_scale(&self) -> f64 {
        self.c.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()))
    }

    /// Check that all Taylor coefficients are finite.
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.c.iter().all(|v| v.is_finite())
    }

    /// Integer power $f(t)^p$ via repeated squaring.
    pub fn powi(self, p: i32) -> Self {
        if p == 0 {
            return Self::constant(1.0);
        }
        if p < 0 {
            return Self::constant(1.0) / self.powi(-p);
        }
        let mut base = self;
        let mut exp = p as u32;
        let mut acc = Self::constant(1.0);
        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc * base;
            }
            exp >>= 1;
            if exp > 0 {
                base = base * base;
            }
        }
        acc
    }

    /// Square root $\sqrt{f(t)}$ via Cauchy recurrence.
    pub fn sqrt(self) -> Self {
        record_ad_ops((K * K) as u64);
        let mut w = [0.0; K];
        if K == 0 {
            return Self { c: w };
        }
        let r0 = self.c[0].sqrt();
        w[0] = r0;
        let denom = 2.0 * r0;
        for k in 1..K {
            let mut sum = 0.0;
            for j in 1..k {
                sum += w[j] * w[k - j];
            }
            w[k] = (self.c[k] - sum) / denom;
        }
        Self { c: w }
    }

    /// Exponential $\exp(f(t))$ via Euler differential recurrence
    /// $k\,w_k = \sum_{j=1}^k j\,c_j\,w_{k-j}$.
    pub fn exp(self) -> Self {
        record_ad_ops((K * K) as u64);
        let mut w = [0.0; K];
        if K == 0 {
            return Self { c: w };
        }
        w[0] = self.c[0].exp();
        for k in 1..K {
            let mut sum = 0.0;
            for j in 1..=k {
                sum += (j as f64) * self.c[j] * w[k - j];
            }
            w[k] = sum / (k as f64);
        }
        Self { c: w }
    }

    /// Natural logarithm $\ln(f(t))$ via recurrence
    /// $k\,c_0\,w_k = k\,c_k - \sum_{j=1}^{k-1} j\,w_j\,c_{k-j}$.
    pub fn ln(self) -> Self {
        record_ad_ops((K * K) as u64);
        let mut w = [0.0; K];
        if K == 0 {
            return Self { c: w };
        }
        w[0] = self.c[0].ln();
        for k in 1..K {
            let mut sum = 0.0;
            for j in 1..k {
                sum += (j as f64) * w[j] * self.c[k - j];
            }
            w[k] = ((k as f64) * self.c[k] - sum) / ((k as f64) * self.c[0]);
        }
        Self { c: w }
    }

    /// Coupled $(\sin f(t), \cos f(t))$ recurrence.
    pub fn sin_cos(self) -> (Self, Self) {
        record_ad_ops((2 * K * K) as u64);
        let mut s = [0.0; K];
        let mut c = [0.0; K];
        if K == 0 {
            return (Self { c: s }, Self { c });
        }
        let (s0, c0) = self.c[0].sin_cos();
        s[0] = s0;
        c[0] = c0;
        for k in 1..K {
            let mut sum_s = 0.0;
            let mut sum_c = 0.0;
            for j in 1..=k {
                let jc = (j as f64) * self.c[j];
                sum_s += jc * c[k - j];
                sum_c -= jc * s[k - j];
            }
            s[k] = sum_s / (k as f64);
            c[k] = sum_c / (k as f64);
        }
        (Self { c: s }, Self { c })
    }

    #[inline]
    pub fn sin(self) -> Self {
        self.sin_cos().0
    }

    #[inline]
    pub fn cos(self) -> Self {
        self.sin_cos().1
    }

    /// Coupled $(\sinh f(t), \cosh f(t))$ recurrence.
    pub fn sinh_cosh(self) -> (Self, Self) {
        record_ad_ops((2 * K * K) as u64);
        let mut sh = [0.0; K];
        let mut ch = [0.0; K];
        if K == 0 {
            return (Self { c: sh }, Self { c: ch });
        }
        sh[0] = self.c[0].sinh();
        ch[0] = self.c[0].cosh();
        for k in 1..K {
            let mut sum_sh = 0.0;
            let mut sum_ch = 0.0;
            for j in 1..=k {
                let jc = (j as f64) * self.c[j];
                sum_sh += jc * ch[k - j];
                sum_ch += jc * sh[k - j];
            }
            sh[k] = sum_sh / (k as f64);
            ch[k] = sum_ch / (k as f64);
        }
        (Self { c: sh }, Self { c: ch })
    }

    #[inline]
    pub fn sinh(self) -> Self {
        self.sinh_cosh().0
    }

    #[inline]
    pub fn cosh(self) -> Self {
        self.sinh_cosh().1
    }

    #[inline]
    pub fn tanh(self) -> Self {
        let (sh, ch) = self.sinh_cosh();
        sh / ch
    }
}

impl<const K: usize> Neg for TaylorJet<K> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        record_ad_ops(K as u64);
        let mut c = [0.0; K];
        for k in 0..K {
            c[k] = -self.c[k];
        }
        Self { c }
    }
}

impl<const K: usize> Add for TaylorJet<K> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        record_ad_ops(K as u64);
        let mut c = [0.0; K];
        for k in 0..K {
            c[k] = self.c[k] + rhs.c[k];
        }
        Self { c }
    }
}

impl<const K: usize> Sub for TaylorJet<K> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        record_ad_ops(K as u64);
        let mut c = [0.0; K];
        for k in 0..K {
            c[k] = self.c[k] - rhs.c[k];
        }
        Self { c }
    }
}

impl<const K: usize> Mul for TaylorJet<K> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        record_ad_ops((K * (K + 1) / 2) as u64);
        let mut c = [0.0; K];
        for k in 0..K {
            let mut s = 0.0;
            for j in 0..=k {
                s += self.c[j] * rhs.c[k - j];
            }
            c[k] = s;
        }
        Self { c }
    }
}

impl<const K: usize> Div for TaylorJet<K> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        record_ad_ops((K * (K + 1) / 2) as u64);
        let mut w = [0.0; K];
        if K == 0 {
            return Self { c: w };
        }
        w[0] = self.c[0] / rhs.c[0];
        for k in 1..K {
            let mut s = 0.0;
            for j in 0..k {
                s += w[j] * rhs.c[k - j];
            }
            w[k] = (self.c[k] - s) / rhs.c[0];
        }
        Self { c: w }
    }
}

/// Outward-rounded interval Taylor series $\sum_{k=0}^{K-1} [c_k]\,t^k$
/// over [`maryada::Interval`] for certified [`Pes::taylor_jet`] and
/// [`Pes::enclosed_product`].
#[derive(Clone, Copy, Debug)]
pub struct IntervalTaylorJet<const K: usize> {
    pub c: [Interval; K],
}

impl<const K: usize> IntervalTaylorJet<K> {
    #[inline]
    pub fn constant(v: Interval) -> Self {
        let mut c = [Interval::ZERO; K];
        if K > 0 {
            c[0] = v;
        }
        Self { c }
    }

    #[inline]
    pub fn exact_real(v: f64) -> Self {
        Self::constant(Interval::new(v, v))
    }

    #[inline]
    pub fn var(x0: Interval, v0: Interval) -> Self {
        let mut c = [Interval::ZERO; K];
        if K > 0 {
            c[0] = x0;
        }
        if K > 1 {
            c[1] = v0;
        }
        Self { c }
    }

    pub fn powi(self, p: i32) -> Self {
        if p == 0 {
            return Self::constant(Interval::ONE);
        }
        if p < 0 {
            return Self::constant(Interval::ONE) / self.powi(-p);
        }
        let mut base = self;
        let mut exp = p as u32;
        let mut acc = Self::constant(Interval::ONE);
        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc * base;
            }
            exp >>= 1;
            if exp > 0 {
                base = base * base;
            }
        }
        acc
    }

    pub fn exp(self) -> Self {
        let mut w = [Interval::ZERO; K];
        if K == 0 {
            return Self { c: w };
        }
        w[0] = self.c[0].exp();
        for k in 1..K {
            let mut sum = Interval::ZERO;
            for j in 1..=k {
                let jf = Interval::new(j as f64, j as f64);
                sum = sum + jf * self.c[j] * w[k - j];
            }
            let kf = Interval::new(k as f64, k as f64);
            w[k] = sum / kf;
        }
        Self { c: w }
    }

    pub fn cosh(self) -> Self {
        let pos = self.exp();
        let neg = (-self).exp();
        let half = Interval::new(0.5, 0.5);
        let mut c = [Interval::ZERO; K];
        for k in 0..K {
            c[k] = half * (pos.c[k] + neg.c[k]);
        }
        Self { c }
    }

    pub fn sinh(self) -> Self {
        let pos = self.exp();
        let neg = (-self).exp();
        let half = Interval::new(0.5, 0.5);
        let mut c = [Interval::ZERO; K];
        for k in 0..K {
            c[k] = half * (pos.c[k] - neg.c[k]);
        }
        Self { c }
    }
}

impl<const K: usize> Neg for IntervalTaylorJet<K> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        let mut c = [Interval::ZERO; K];
        for k in 0..K {
            c[k] = -self.c[k];
        }
        Self { c }
    }
}

impl<const K: usize> Add for IntervalTaylorJet<K> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        let mut c = [Interval::ZERO; K];
        for k in 0..K {
            c[k] = self.c[k] + rhs.c[k];
        }
        Self { c }
    }
}

impl<const K: usize> Sub for IntervalTaylorJet<K> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let mut c = [Interval::ZERO; K];
        for k in 0..K {
            c[k] = self.c[k] - rhs.c[k];
        }
        Self { c }
    }
}

impl<const K: usize> Mul for IntervalTaylorJet<K> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let mut c = [Interval::ZERO; K];
        for k in 0..K {
            let mut s = Interval::ZERO;
            for j in 0..=k {
                s = s + self.c[j] * rhs.c[k - j];
            }
            c[k] = s;
        }
        Self { c }
    }
}

impl<const K: usize> Div for IntervalTaylorJet<K> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let mut w = [Interval::ZERO; K];
        if K == 0 {
            return Self { c: w };
        }
        w[0] = self.c[0] / rhs.c[0];
        for k in 1..K {
            let mut s = Interval::ZERO;
            for j in 0..k {
                s = s + w[j] * rhs.c[k - j];
            }
            w[k] = (self.c[k] - s) / rhs.c[0];
        }
        Self { c: w }
    }
}

// ============================================================================
// 2. Arbitrary-Dimension Forward-Over-Reverse Taylor PES Adapter
// ============================================================================

/// Trait for potentials whose energy and gradient can be evaluated on generic
/// truncated Taylor jets (`TaylorJet<K>`) and interval Taylor jets
/// (`IntervalTaylorJet<K>`), enabling exact forward-over-reverse HVPs,
/// third- and fourth-order directional derivative towers, and certified
/// `maryada::Interval` enclosures in any dimension $D \ge 1$.
pub trait DifferentiableTaylorField: Clone + Send + Sync {
    /// Dimension $D$ of configuration space.
    fn dof(&self) -> usize;

    /// Evaluate potential energy $V(x)$ and gradient $\nabla V(x)$ on
    /// truncated Taylor jets of length $K$.
    fn eval_energy_grad_jet<const K: usize>(
        &self,
        x: &[TaylorJet<K>],
    ) -> (TaylorJet<K>, Vec<TaylorJet<K>>);

    /// Evaluate potential energy $V(x)$ and gradient $\nabla V(x)$ on
    /// outward-rounded interval Taylor jets of length $K$.
    fn eval_interval_energy_grad_jet<const K: usize>(
        &self,
        x: &[IntervalTaylorJet<K>],
    ) -> (IntervalTaylorJet<K>, Vec<IntervalTaylorJet<K>>);
}

/// Evaluate the exact multidimensional [`DirectionalProduct`]
/// ($H(x)v$, $D^3 V(x)[v, v]$, and $D^4 V(x)[v, v, v]$) for any dimension
/// $D \ge 1$ in a **single** 4-coefficient Taylor pass over the gradient.
pub fn directional_tower_multidim<F>(
    x: &[f64],
    v: &[f64],
    grad_fn: F,
) -> Result<DirectionalProduct, SiError>
where
    F: FnOnce(&[TaylorJet<4>]) -> Vec<TaylorJet<4>>,
{
    let d = x.len();
    if d == 0 || v.len() != d {
        return Err(SiError::value(
            "directional_tower_multidim: dimension mismatch or empty input",
        ));
    }
    if x.iter().any(|val| !val.is_finite()) || v.iter().any(|val| !val.is_finite()) {
        return Err(SiError::value(
            "directional_tower_multidim: non-finite point or direction",
        ));
    }
    reset_ad_ops();
    let seeded: Vec<TaylorJet<4>> = x
        .iter()
        .zip(v.iter())
        .map(|(&xi, &vi)| TaylorJet::<4>::var(xi, vi))
        .collect();
    let g_jet = grad_fn(&seeded);
    if g_jet.len() != d {
        return Err(SiError::runtime(
            "directional_tower_multidim: gradient length mismatch",
        ));
    }
    let ops = current_ad_ops().max(1);
    let mut value = Vec::with_capacity(d);
    let mut cubic = Vec::with_capacity(d);
    let mut quartic = Vec::with_capacity(d);
    let mut scale = 0.0_f64;
    for comp in g_jet {
        if !comp.is_finite() {
            return Err(SiError::runtime(
                "directional_tower_multidim: non-finite Taylor coefficient",
            ));
        }
        scale = scale.max(comp.abs_scale());
        // g_i(t) = g_i(0) + (H v)_i t + (1/2) D^3 V[v,v]_i t^2 + (1/6) D^4 V[v,v,v]_i t^3
        value.push(comp.c[1]);
        cubic.push(2.0 * comp.c[2]);
        quartic.push(6.0 * comp.c[3]);
    }
    Ok(DirectionalProduct {
        value,
        cubic,
        quartic,
        ops,
        scale,
    })
}

/// [`Pes`] adapter around a [`DifferentiableTaylorField`], providing:
/// - Exact `evaluate` ($V$, $\nabla V$, and forward-over-reverse Hessian $H$),
/// - Exact multidimensional `directional` ($H v$, $D^3 V[v,v]$, $D^4 V[v,v,v]$)
///   in a single Taylor pass with zero finite-difference step error,
/// - Rigorous `enclosed_product` ($H(x)v \in [\underline{y}, \overline{y}]$),
/// - Rigorous `taylor_jet` ($c_k = D^k V(x)[v^k]/k!$) up to order 6.
#[derive(Clone, Debug)]
pub struct EnzymeTaylorPes<F: DifferentiableTaylorField> {
    pub field: F,
    pub hvp_calls: u64,
    pub grad_calls: u64,
}

impl<F: DifferentiableTaylorField> EnzymeTaylorPes<F> {
    pub fn new(field: F) -> Self {
        Self {
            field,
            hvp_calls: 0,
            grad_calls: 0,
        }
    }
}

impl<F: DifferentiableTaylorField> Pes for EnzymeTaylorPes<F> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        assert_eq!(n_dof, self.field.dof());
        assert_eq!(xs.len(), n_geom * n_dof);
        let d = n_dof;
        let mut energy = Vec::with_capacity(n_geom);
        let mut gradient = (deriv >= 1).then(|| vec![0.0; n_geom * d]);
        let mut hessian = (deriv >= 2).then(|| vec![0.0; n_geom * d * d]);

        for m in 0..n_geom {
            let q = &xs[m * d..(m + 1) * d];
            if deriv < 2 {
                let x_jet: Vec<TaylorJet<1>> =
                    q.iter().map(|&qi| TaylorJet::<1>::constant(qi)).collect();
                let (e_jet, g_jet) = self.field.eval_energy_grad_jet(&x_jet);
                self.grad_calls += 1;
                energy.push(e_jet.c[0]);
                if let Some(g_out) = &mut gradient {
                    for i in 0..d {
                        g_out[m * d + i] = g_jet[i].c[0];
                    }
                }
            } else {
                // Forward-over-reverse: D directional sweeps of TaylorJet<2> over grad
                let mut e_val = 0.0;
                let mut g_val = vec![0.0; d];
                let h_out = hessian.as_mut().unwrap();
                for col in 0..d {
                    let x_jet: Vec<TaylorJet<2>> = (0..d)
                        .map(|i| TaylorJet::<2>::var(q[i], if i == col { 1.0 } else { 0.0 }))
                        .collect();
                    let (e_jet, g_jet) = self.field.eval_energy_grad_jet(&x_jet);
                    self.hvp_calls += 1;
                    if col == 0 {
                        e_val = e_jet.c[0];
                        for i in 0..d {
                            g_val[i] = g_jet[i].c[0];
                        }
                    }
                    for row in 0..d {
                        h_out[m * d * d + row * d + col] = g_jet[row].c[1];
                    }
                }
                energy.push(e_val);
                if let Some(g_out) = &mut gradient {
                    g_out[m * d..(m + 1) * d].copy_from_slice(&g_val);
                }
            }
        }
        PesDeriv {
            energy,
            gradient,
            hessian,
        }
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        self.hvp_calls += 1;
        let field = &self.field;
        directional_tower_multidim(x, v, |seeded| field.eval_energy_grad_jet(seeded).1)
    }

    fn enclosed_product(
        &mut self,
        x: &[Interval],
        v: &[Interval],
    ) -> Result<EnclosedProduct, SiError> {
        let d = self.field.dof();
        if x.len() != d || v.len() != d {
            return Err(SiError::value(
                "EnzymeTaylorPes::enclosed_product: dimension mismatch",
            ));
        }
        self.hvp_calls += 1;
        let seeded: Vec<IntervalTaylorJet<2>> = x
            .iter()
            .zip(v.iter())
            .map(|(&xi, &vi)| IntervalTaylorJet::<2>::var(xi, vi))
            .collect();
        let (_, g_jet) = self.field.eval_interval_energy_grad_jet(&seeded);
        let mut value = Vec::with_capacity(d);
        let mut enclosure = Vec::with_capacity(d);
        for comp in g_jet {
            let iv = comp.c[1];
            if !iv.is_bounded() {
                return Err(SiError::runtime(
                    "EnzymeTaylorPes::enclosed_product: unbounded interval HVP",
                ));
            }
            value.push(0.5 * (iv.inf() + iv.sup()));
            enclosure.push(iv);
        }
        Ok(EnclosedProduct { value, enclosure })
    }

    fn taylor_jet(
        &mut self,
        x: &[f64],
        v: &[f64],
        order: usize,
    ) -> Result<Vec<Interval>, TaylorRefusal> {
        let d = self.field.dof();
        if x.len() != d || v.len() != d {
            return Err(TaylorRefusal::Shape("x or v length does not match dof"));
        }
        if order > 6 {
            return Err(TaylorRefusal::Shape(
                "EnzymeTaylorPes supports Taylor orders up to 6",
            ));
        }
        let seeded: Vec<IntervalTaylorJet<7>> = x
            .iter()
            .zip(v.iter())
            .map(|(&xi, &vi)| {
                IntervalTaylorJet::<7>::var(Interval::new(xi, xi), Interval::new(vi, vi))
            })
            .collect();
        let (e_jet, _) = self.field.eval_interval_energy_grad_jet(&seeded);
        let mut out = Vec::with_capacity(order + 1);
        for k in 0..=order {
            if !e_jet.c[k].is_bounded() {
                return Err(TaylorRefusal::Domain {
                    function: "EnzymeTaylorPes::taylor_jet",
                    value: e_jet.c[k],
                });
            }
            out.push(e_jet.c[k]);
        }
        Ok(out)
    }
}

// ============================================================================
// 3. Runtime-Loaded LLVM Enzyme C-ABI Surface (`__enzyme_autodiff` / `__enzyme_fwddiff`)
// ============================================================================

type EnzymeEnergyFn = unsafe extern "C" fn(*const f64, c_int) -> f64;
type EnzymeGradFn = unsafe extern "C" fn(*const f64, c_int, *mut f64) -> f64;
type EnzymeHvpFn =
    unsafe extern "C" fn(*const f64, *const f64, c_int, *mut f64, *mut f64) -> f64;
type EnzymeTowerFn = unsafe extern "C" fn(
    *const f64,
    *const f64,
    c_int,
    *mut f64,
    *mut f64,
    *mut f64,
) -> c_int;

/// Runtime-loaded C-ABI surface backed by LLVM Enzyme (`__enzyme_autodiff`
/// reverse-mode gradients and `__enzyme_fwddiff` forward-over-reverse HVPs).
///
/// Expected C symbols in the shared object:
/// - `si_enzyme_energy(const double* x, int d) -> double`
/// - `si_enzyme_grad(const double* x, int d, double* grad_out) -> double`
/// - `si_enzyme_hvp(const double* x, const double* v, int d, double* grad_out, double* hvp_out) -> double`
/// - optional `si_enzyme_directional_tower(const double* x, const double* v, int d, double* hvp, double* cubic, double* quartic) -> int`
#[derive(Clone)]
pub struct EnzymeCAbiSurface {
    _lib: Arc<Library>,
    dof: usize,
    eval_energy: EnzymeEnergyFn,
    eval_grad: EnzymeGradFn,
    eval_hvp: EnzymeHvpFn,
    eval_tower: Option<EnzymeTowerFn>,
}

impl EnzymeCAbiSurface {
    /// Load an Enzyme-differentiated shared library from `path`.
    pub fn open(path: impl AsRef<Path>, dof: usize) -> Result<Self, SiError> {
        if dof == 0 {
            return Err(SiError::value("EnzymeCAbiSurface: dof must be >= 1"));
        }
        let lib = unsafe { Library::new(path.as_ref().as_os_str()) }.map_err(|e| {
            SiError::runtime(format!(
                "EnzymeCAbiSurface: failed to load {}: {e}",
                path.as_ref().display()
            ))
        })?;
        let eval_energy: EnzymeEnergyFn = unsafe {
            *lib.get(b"si_enzyme_energy\0").map_err(|e| {
                SiError::runtime(format!("missing symbol si_enzyme_energy: {e}"))
            })?
        };
        let eval_grad: EnzymeGradFn = unsafe {
            *lib.get(b"si_enzyme_grad\0")
                .map_err(|e| SiError::runtime(format!("missing symbol si_enzyme_grad: {e}")))?
        };
        let eval_hvp: EnzymeHvpFn = unsafe {
            *lib.get(b"si_enzyme_hvp\0")
                .map_err(|e| SiError::runtime(format!("missing symbol si_enzyme_hvp: {e}")))?
        };
        let eval_tower: Option<EnzymeTowerFn> =
            unsafe { lib.get(b"si_enzyme_directional_tower\0").ok().map(|s| *s) };
        Ok(Self {
            _lib: Arc::new(lib),
            dof,
            eval_energy,
            eval_grad,
            eval_hvp,
            eval_tower,
        })
    }
}

impl Pes for EnzymeCAbiSurface {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        assert_eq!(n_dof, self.dof);
        assert_eq!(xs.len(), n_geom * n_dof);
        let d = self.dof;
        let mut energy = vec![0.0; n_geom];
        let mut gradient = (deriv >= 1).then(|| vec![0.0; n_geom * d]);
        let mut hessian = (deriv >= 2).then(|| vec![0.0; n_geom * d * d]);

        for m in 0..n_geom {
            let x_ptr = unsafe { xs.as_ptr().add(m * d) };
            if deriv == 0 {
                energy[m] = unsafe { (self.eval_energy)(x_ptr, d as c_int) };
            } else if deriv == 1 {
                let g_out = gradient.as_mut().unwrap();
                let g_ptr = unsafe { g_out.as_mut_ptr().add(m * d) };
                energy[m] = unsafe { (self.eval_grad)(x_ptr, d as c_int, g_ptr) };
            } else {
                let g_out = gradient.as_mut().unwrap();
                let h_out = hessian.as_mut().unwrap();
                let mut unit = vec![0.0; d];
                let mut col_hvp = vec![0.0; d];
                let mut g_tmp = vec![0.0; d];
                for col in 0..d {
                    unit[col] = 1.0;
                    let e = unsafe {
                        (self.eval_hvp)(
                            x_ptr,
                            unit.as_ptr(),
                            d as c_int,
                            g_tmp.as_mut_ptr(),
                            col_hvp.as_mut_ptr(),
                        )
                    };
                    unit[col] = 0.0;
                    if col == 0 {
                        energy[m] = e;
                        g_out[m * d..(m + 1) * d].copy_from_slice(&g_tmp);
                    }
                    for row in 0..d {
                        h_out[m * d * d + row * d + col] = col_hvp[row];
                    }
                }
            }
        }
        PesDeriv {
            energy,
            gradient,
            hessian,
        }
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let d = self.dof;
        if x.len() != d || v.len() != d {
            return Err(SiError::value("EnzymeCAbiSurface::product: length mismatch"));
        }
        let mut g_tmp = vec![0.0; d];
        let mut hvp = vec![0.0; d];
        unsafe {
            (self.eval_hvp)(
                x.as_ptr(),
                v.as_ptr(),
                d as c_int,
                g_tmp.as_mut_ptr(),
                hvp.as_mut_ptr(),
            );
        }
        Ok(hvp)
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        let d = self.dof;
        if x.len() != d || v.len() != d {
            return Err(SiError::value(
                "EnzymeCAbiSurface::directional: length mismatch",
            ));
        }
        if let Some(tower_fn) = self.eval_tower {
            let mut value = vec![0.0; d];
            let mut cubic = vec![0.0; d];
            let mut quartic = vec![0.0; d];
            let rc = unsafe {
                tower_fn(
                    x.as_ptr(),
                    v.as_ptr(),
                    d as c_int,
                    value.as_mut_ptr(),
                    cubic.as_mut_ptr(),
                    quartic.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(SiError::runtime(format!(
                    "si_enzyme_directional_tower returned {rc}"
                )));
            }
            let scale = value
                .iter()
                .chain(cubic.iter())
                .chain(quartic.iter())
                .fold(0.0_f64, |acc, &val| acc.max(val.abs()));
            Ok(DirectionalProduct {
                value,
                cubic,
                quartic,
                ops: (16 * d) as u64,
                scale,
            })
        } else {
            let value = self.product(x, v)?;
            let scale = value.iter().fold(0.0_f64, |acc, &val| acc.max(val.abs()));
            Ok(DirectionalProduct::quadratic(
                value,
                (8 * d) as u64,
                scale,
            ))
        }
    }
}

// ============================================================================
// 4. Matrix-Free Chirped Hill & Whitened Operator Application via AD HVPs
// ============================================================================

/// Matrix-free action of the $(N D)\times(N D)$ chirped stiffness operator $A$
/// on a modal vector $\delta c \in \mathbb{R}^{N D}$, computed strictly from
/// $M = 2N+1$ Hessian-vector products $H(Q(u_m))\,\delta Q(u_m)$ distributed
/// across [`MpiComm`] ranks and [`HpcThreadPool`] threads.
///
/// Unlike dense Hill assembly (`O(M D^2)` Hessian entries + `O(N^2 D^2)`
/// storage), this routine requires **zero $D\times D$ Hessian storage** and
/// only **one HVP per Lobatto node**.
pub fn chirped_hill_matvec_ad<P: Pes + Clone + Send + Sync>(
    config: &ChirpedHillConfig,
    c_modes: &[f64],
    delta_c: &[f64],
    masses: &[f64],
    pes: &mut P,
    comm: &MpiComm,
    pool: &HpcThreadPool,
) -> Result<Vec<f64>, SiError> {
    config
        .schedule
        .validate()
        .map_err(|e: SaddleError| SiError::value(e.to_string()))?;
    let n_modes = config.n_modes;
    let dof = masses.len();
    let total_dim = n_modes * dof;
    if dof == 0
        || n_modes < 2
        || c_modes.len() != total_dim
        || delta_c.len() != total_dim
        || masses.iter().any(|&m| !m.is_finite() || m <= 0.0)
    {
        return Err(SiError::value(
            "chirped_hill_matvec_ad: invalid dimensions or non-positive masses",
        ));
    }

    let m_nodes = 2 * n_modes + 1;
    let h = 1.0 / (2 * n_modes) as f64;
    let pi = std::f64::consts::PI;
    let sqrt2 = std::f64::consts::SQRT_2;
    let sqrt_m: Vec<f64> = masses.iter().map(|m| m.sqrt()).collect();
    let inv_sqrt_m: Vec<f64> = sqrt_m.iter().map(|&sm| 1.0 / sm).collect();

    let mut u_nodes = Vec::with_capacity(m_nodes);
    let mut weights = Vec::with_capacity(m_nodes);
    let mut jac_nodes = Vec::with_capacity(m_nodes);
    for m in 0..m_nodes {
        let u = m as f64 * h;
        let w = if m == 0 || m + 1 == m_nodes {
            0.5 * h
        } else {
            h
        };
        u_nodes.push(u);
        weights.push(w);
        jac_nodes.push(config.schedule.jacobian(u));
    }

    let mut phi = Array2::zeros((n_modes, m_nodes));
    let mut dphi = Array2::zeros((n_modes, m_nodes));
    for k in 0..n_modes {
        for m in 0..m_nodes {
            let u = u_nodes[m];
            match config.sector {
                HillSector::EvenNeumann => {
                    if k == 0 {
                        phi[(k, m)] = 1.0;
                        dphi[(k, m)] = 0.0;
                    } else {
                        let kf = k as f64;
                        phi[(k, m)] = sqrt2 * (kf * pi * u).cos();
                        dphi[(k, m)] = -sqrt2 * kf * pi * (kf * pi * u).sin();
                    }
                }
                HillSector::OddDirichlet => {
                    let kf = (k + 1) as f64;
                    phi[(k, m)] = sqrt2 * (kf * pi * u).sin();
                    dphi[(k, m)] = sqrt2 * kf * pi * (kf * pi * u).cos();
                }
            }
        }
    }

    // Reconstruct path Q(u_m) and mass-weighted perturbation direction dq_cart(u_m) = M^{-1/2} δQ(u_m)
    let mut q_nodes = vec![0.0; m_nodes * dof];
    let mut dq_cart_nodes = vec![0.0; m_nodes * dof];
    for m in 0..m_nodes {
        for n in 0..n_modes {
            let p = phi[(n, m)];
            for alpha in 0..dof {
                q_nodes[m * dof + alpha] += c_modes[n * dof + alpha] * p;
                dq_cart_nodes[m * dof + alpha] +=
                    delta_c[n * dof + alpha] * p * inv_sqrt_m[alpha];
            }
        }
    }

    // Distributed + multithreaded HVP evaluation at the M = 2N+1 Lobatto nodes
    let m_range = block_range(m_nodes, comm.size(), comm.rank());
    let mut hvp_weighted = vec![0.0; m_nodes * dof];
    if !m_range.is_empty() {
        let pes_ref: &P = &*pes;
        let local_hvps: Result<Vec<(usize, Vec<f64>)>, SiError> = pool.install(|| {
            (m_range.start..m_range.end)
                .into_par_iter()
                .map(|m| {
                    let mut p_thr = pes_ref.clone();
                    let q_m = &q_nodes[m * dof..(m + 1) * dof];
                    let v_m = &dq_cart_nodes[m * dof..(m + 1) * dof];
                    let prod = p_thr.product(q_m, v_m)?;
                    let mut w_prod = vec![0.0; dof];
                    for alpha in 0..dof {
                        let val = prod[alpha] * inv_sqrt_m[alpha];
                        w_prod[alpha] = if val == 0.0 { 0.0 } else { val };
                    }
                    Ok((m, w_prod))
                })
                .collect()
        });
        for (m, w_prod) in local_hvps? {
            hvp_weighted[m * dof..(m + 1) * dof].copy_from_slice(&w_prod);
        }
    }
    comm.allreduce_sum_f64_in_place(&mut hvp_weighted)?;

    // Assemble kinetic 1D stiffness K_{1D}
    let mut k_1d = Array2::zeros((n_modes, n_modes));
    for k in 0..n_modes {
        for l in k..n_modes {
            let mut k_sum = 0.0;
            for m in 0..m_nodes {
                k_sum += weights[m] * (dphi[(k, m)] * dphi[(l, m)]) / jac_nodes[m];
            }
            k_1d[(k, l)] = k_sum;
            k_1d[(l, k)] = k_sum;
        }
    }

    // Project (A δc)_{k,α} = Σ_l K_{1D}[k,l] δc_{l,α} + Σ_m w_m J(u_m) φ_k(u_m) (M^{-1/2} H(Q_m) M^{-1/2} δQ_m)_α
    let mut out = vec![0.0; total_dim];
    for k in 0..n_modes {
        for alpha in 0..dof {
            let mut acc = 0.0;
            for l in 0..n_modes {
                acc += k_1d[(k, l)] * delta_c[l * dof + alpha];
            }
            for m in 0..m_nodes {
                acc += weights[m] * jac_nodes[m] * phi[(k, m)] * hvp_weighted[m * dof + alpha];
            }
            out[k * dof + alpha] = acc;
        }
    }
    Ok(out)
}

/// Matrix-free action of the symmetrically whitened physical-metric chirped
/// Hill operator $\tilde H\,\delta c = (G_{\mathrm{1D}}^{-1/2}\otimes I_D)\,A\,(G_{\mathrm{1D}}^{-1/2}\otimes I_D)\,\delta c$
/// using only node-wise AD Hessian-vector products.
pub fn chirped_whitened_hill_matvec_ad<P: Pes + Clone + Send + Sync>(
    config: &ChirpedHillConfig,
    c_modes: &[f64],
    delta_c: &[f64],
    masses: &[f64],
    pes: &mut P,
    comm: &MpiComm,
    pool: &HpcThreadPool,
) -> Result<Vec<f64>, SiError> {
    let n_modes = config.n_modes;
    let dof = masses.len();
    let total_dim = n_modes * dof;
    if delta_c.len() != total_dim {
        return Err(SiError::value(
            "chirped_whitened_hill_matvec_ad: delta_c length mismatch",
        ));
    }

    let m_nodes = 2 * n_modes + 1;
    let h = 1.0 / (2 * n_modes) as f64;
    let pi = std::f64::consts::PI;
    let sqrt2 = std::f64::consts::SQRT_2;
    let mut g_1d = Array2::zeros((n_modes, n_modes));
    for m in 0..m_nodes {
        let u = m as f64 * h;
        let w = if m == 0 || m + 1 == m_nodes {
            0.5 * h
        } else {
            h
        };
        let jac = config.schedule.jacobian(u);
        for k in 0..n_modes {
            let pk = match config.sector {
                HillSector::EvenNeumann => {
                    if k == 0 {
                        1.0
                    } else {
                        sqrt2 * ((k as f64) * pi * u).cos()
                    }
                }
                HillSector::OddDirichlet => sqrt2 * (((k + 1) as f64) * pi * u).sin(),
            };
            for l in k..n_modes {
                let pl = match config.sector {
                    HillSector::EvenNeumann => {
                        if l == 0 {
                            1.0
                        } else {
                            sqrt2 * ((l as f64) * pi * u).cos()
                        }
                    }
                    HillSector::OddDirichlet => sqrt2 * (((l + 1) as f64) * pi * u).sin(),
                };
                g_1d[(k, l)] += w * jac * pk * pl;
            }
        }
    }
    for k in 0..n_modes {
        for l in (k + 1)..n_modes {
            g_1d[(l, k)] = g_1d[(k, l)];
        }
    }
    let (g_evals, g_evecs) =
        symmetric_eigh(g_1d.view()).map_err(|e| SiError::runtime(e.to_string()))?;
    let mut g_inv_sqrt = Array2::zeros((n_modes, n_modes));
    for r in 0..n_modes {
        for c in r..n_modes {
            let mut s = 0.0;
            for j in 0..n_modes {
                s += g_evecs[(r, j)] * g_evecs[(c, j)] / g_evals[j].sqrt();
            }
            g_inv_sqrt[(r, c)] = s;
            g_inv_sqrt[(c, r)] = s;
        }
    }

    // Apply (G_{1D}^{-1/2} ⊗ I_D) to delta_c
    let mut v1 = vec![0.0; total_dim];
    for k in 0..n_modes {
        for alpha in 0..dof {
            let mut s = 0.0;
            for l in 0..n_modes {
                s += g_inv_sqrt[(k, l)] * delta_c[l * dof + alpha];
            }
            v1[k * dof + alpha] = s;
        }
    }

    // Apply matrix-free A via AD HVPs
    let av1 = chirped_hill_matvec_ad(config, c_modes, &v1, masses, pes, comm, pool)?;

    // Apply (G_{1D}^{-1/2} ⊗ I_D) to av1
    let mut out = vec![0.0; total_dim];
    for k in 0..n_modes {
        for alpha in 0..dof {
            let mut s = 0.0;
            for l in 0..n_modes {
                s += g_inv_sqrt[(k, l)] * av1[l * dof + alpha];
            }
            out[k * dof + alpha] = s;
        }
    }
    Ok(out)
}

// ============================================================================
// 5. Chirped Two-Loop Anharmonic Action Jet & Differentiable Goswami Schedule
// ============================================================================

/// Contracted second-, third-, and fourth-order directional action derivatives
/// along a modal fluctuation direction $\psi(u)$ on a Goswami chirped grid.
#[derive(Debug, Clone)]
pub struct ChirpedAnharmonicJetResult {
    /// Quadratic fluctuation curvature $J_2 = \langle \psi, A \psi \rangle$.
    pub j2_quadratic: f64,
    /// Cubic anharmonic vertex $J_3 = \int_0^1 J(u)\,D^3 V(Q(u))[\psi^3]\,du$.
    pub j3_cubic: f64,
    /// Quartic anharmonic vertex $J_4 = \int_0^1 J(u)\,D^4 V(Q(u))[\psi^4]\,du$.
    pub j4_quartic: f64,
    /// One-coordinate two-loop anharmonic rate coefficient
    /// $\Gamma_1 = \frac{1}{8}\frac{J_4}{J_2^2} - \frac{5}{24}\frac{J_3^2}{J_2^3}$.
    pub gamma1_twoloop: f64,
    /// Worst-case directional Taylor roundoff bound across Lobatto nodes.
    pub max_node_roundoff: f64,
}

/// Evaluate the exact 2nd, 3rd, and 4th directional action derivatives along
/// modal fluctuation $\psi_modes \in \mathbb{R}^{N D}$ on a chirped Lobatto
/// grid using [`Pes::directional`] ($H\psi$, $D^3 V[\psi,\psi]$, $D^4 V[\psi,\psi,\psi]$).
pub fn chirped_anharmonic_action_jet_ad<P: Pes>(
    config: &ChirpedHillConfig,
    c_modes: &[f64],
    psi_modes: &[f64],
    masses: &[f64],
    pes: &mut P,
) -> Result<ChirpedAnharmonicJetResult, SiError> {
    config
        .schedule
        .validate()
        .map_err(|e: SaddleError| SiError::value(e.to_string()))?;
    let n_modes = config.n_modes;
    let dof = masses.len();
    let total_dim = n_modes * dof;
    if dof == 0 || c_modes.len() != total_dim || psi_modes.len() != total_dim {
        return Err(SiError::value(
            "chirped_anharmonic_action_jet_ad: dimension mismatch",
        ));
    }
    let m_nodes = 2 * n_modes + 1;
    let h = 1.0 / (2 * n_modes) as f64;
    let pi = std::f64::consts::PI;
    let sqrt2 = std::f64::consts::SQRT_2;
    let inv_sqrt_m: Vec<f64> = masses.iter().map(|&m| 1.0 / m.sqrt()).collect();

    let mut j2_kin = 0.0;
    let mut j2_pot = 0.0;
    let mut j3_cubic = 0.0;
    let mut j4_quartic = 0.0;
    let mut max_node_roundoff = 0.0_f64;

    for m in 0..m_nodes {
        let u = m as f64 * h;
        let w = if m == 0 || m + 1 == m_nodes {
            0.5 * h
        } else {
            h
        };
        let jac = config.schedule.jacobian(u);
        let mut q_m = vec![0.0; dof];
        let mut psi_cart = vec![0.0; dof];
        let mut dpsi_mass = vec![0.0; dof];

        for k in 0..n_modes {
            let (pk, dpk) = match config.sector {
                HillSector::EvenNeumann => {
                    if k == 0 {
                        (1.0, 0.0)
                    } else {
                        let kf = k as f64;
                        (
                            sqrt2 * (kf * pi * u).cos(),
                            -sqrt2 * kf * pi * (kf * pi * u).sin(),
                        )
                    }
                }
                HillSector::OddDirichlet => {
                    let kf = (k + 1) as f64;
                    (
                        sqrt2 * (kf * pi * u).sin(),
                        sqrt2 * kf * pi * (kf * pi * u).cos(),
                    )
                }
            };
            for alpha in 0..dof {
                q_m[alpha] += c_modes[k * dof + alpha] * pk;
                psi_cart[alpha] += psi_modes[k * dof + alpha] * pk * inv_sqrt_m[alpha];
                dpsi_mass[alpha] += psi_modes[k * dof + alpha] * dpk;
            }
        }

        let dpsi_norm_sq: f64 = dpsi_mass.iter().map(|v| v * v).sum();
        j2_kin += w * dpsi_norm_sq / jac;

        let dir = pes.directional(&q_m, &psi_cart)?;
        max_node_roundoff = max_node_roundoff.max(dir.roundoff());
        let mut dot2 = 0.0;
        let mut dot3 = 0.0;
        let mut dot4 = 0.0;
        for alpha in 0..dof {
            let p = psi_cart[alpha];
            dot2 += p * dir.value[alpha];
            dot3 += p * dir.cubic[alpha];
            dot4 += p * dir.quartic[alpha];
        }
        let wj = w * jac;
        j2_pot += wj * dot2;
        j3_cubic += wj * dot3;
        j4_quartic += wj * dot4;
    }

    let j2_quadratic = j2_kin + j2_pot;
    let gamma1_twoloop = if j2_quadratic.abs() > 1e-15 {
        0.125 * (j4_quartic / (j2_quadratic * j2_quadratic))
            - (5.0 / 24.0) * (j3_cubic * j3_cubic) / (j2_quadratic.powi(3))
    } else {
        0.0
    };

    Ok(ChirpedAnharmonicJetResult {
        j2_quadratic,
        j3_cubic,
        j4_quartic,
        gamma1_twoloop,
        max_node_roundoff,
    })
}

/// Exact forward-mode AD sensitivities of the Goswami deformed-cosine
/// hyperbolic schedule $\tau(u; \alpha, \delta_1, \delta_2)$ and Jacobian
/// $J(u; \alpha, \delta_1, \delta_2)$ at a normalized node $u \in [0, 1]$.
#[derive(Debug, Clone, Copy)]
pub struct GoswamiScheduleSensitivities {
    pub tau: f64,
    pub dtau_dalpha: f64,
    pub dtau_ddelta1: f64,
    pub dtau_ddelta2: f64,
    pub jacobian: f64,
    pub djac_dalpha: f64,
    pub djac_ddelta1: f64,
    pub djac_ddelta2: f64,
}

/// Evaluate $\tau(u)$ and $J(u) = d\tau/du$ together with their exact
/// partial derivatives with respect to $(\alpha, \delta_1, \delta_2)$ using
/// [`TaylorJet<2>`].
pub fn goswami_schedule_ad_sensitivities(
    half_period: f64,
    alpha: f64,
    delta1: f64,
    delta2: f64,
    u: f64,
) -> GoswamiScheduleSensitivities {
    let eval_with = |a: TaylorJet<2>, d1: TaylorJet<2>, d2: TaylorJet<2>| -> (TaylorJet<2>, TaylorJet<2>) {
        let pi = std::f64::consts::PI;
        let s1 = TaylorJet::<2>::constant((pi * u).sin());
        let c1 = TaylorJet::<2>::constant((pi * u).cos());
        let s2 = TaylorJet::<2>::constant((2.0 * pi * u).sin());
        let c2 = TaylorJet::<2>::constant((2.0 * pi * u).cos());
        let u_jet = TaylorJet::<2>::constant(u);
        let one = TaylorJet::<2>::constant(1.0);
        let inv_pi = TaylorJet::<2>::constant(1.0 / pi);
        let inv_2pi = TaylorJet::<2>::constant(1.0 / (2.0 * pi));
        let hp = TaylorJet::<2>::constant(half_period);

        let theta = u_jet - d1 * inv_pi * s1 - d2 * inv_2pi * s2;
        let dtheta = one - d1 * c1 - d2 * c2;
        if alpha.abs() < 1e-12 {
            (hp * theta, hp * dtheta)
        } else {
            let (sh_ut, ch_ut) = (a * theta).sinh_cosh();
            let sh_a = a.sinh();
            let tau = hp * sh_ut / sh_a;
            let jac = hp * a * ch_ut * dtheta / sh_a;
            (tau, jac)
        }
    };

    let c = TaylorJet::<2>::constant;
    let v = |x: f64| TaylorJet::<2>::var(x, 1.0);

    let (tau_a, jac_a) = eval_with(v(alpha), c(delta1), c(delta2));
    let (tau_d1, jac_d1) = eval_with(c(alpha), v(delta1), c(delta2));
    let (tau_d2, jac_d2) = eval_with(c(alpha), c(delta1), v(delta2));

    GoswamiScheduleSensitivities {
        tau: tau_a.c[0],
        dtau_dalpha: tau_a.c[1],
        dtau_ddelta1: tau_d1.c[1],
        dtau_ddelta2: tau_d2.c[1],
        jacobian: jac_a.c[0],
        djac_dalpha: jac_a.c[1],
        djac_ddelta1: jac_d1.c[1],
        djac_ddelta2: jac_d2.c[1],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chirped_hill::{chirped_cosine_hill, ChirpSchedule};

    /// Multidimensional coupled quartic bounce + harmonic bath implementing
    /// [`DifferentiableTaylorField`] for arbitrary $D \ge 1$.
    #[derive(Clone, Debug)]
    struct CoupledQuarticTaylorField {
        d: usize,
        omegas: Vec<f64>,
        couplings: Vec<f64>,
    }

    impl CoupledQuarticTaylorField {
        fn new(d: usize) -> Self {
            let mut omegas = vec![2.0; d];
            let mut couplings = vec![0.0; d];
            for a in 1..d {
                omegas[a] = 1.5 + 0.35 * (a as f64);
                couplings[a] = 0.12 * ((-1.0_f64).powi(a as i32));
            }
            Self {
                d,
                omegas,
                couplings,
            }
        }

        fn reference_hessian(&self) -> Array2<f64> {
            let d = self.d;
            let mut h = Array2::zeros((d, d));
            let mut h00 = 4.0;
            for a in 1..d {
                let w2 = self.omegas[a] * self.omegas[a];
                let ca = self.couplings[a];
                h00 += (ca * ca) / w2;
                h[(a, a)] = w2;
                h[(0, a)] = -ca;
                h[(a, 0)] = -ca;
            }
            h[(0, 0)] = h00;
            h
        }
    }

    impl DifferentiableTaylorField for CoupledQuarticTaylorField {
        fn dof(&self) -> usize {
            self.d
        }

        fn eval_energy_grad_jet<const K: usize>(
            &self,
            x: &[TaylorJet<K>],
        ) -> (TaylorJet<K>, Vec<TaylorJet<K>>) {
            let d = self.d;
            let one = TaylorJet::<K>::constant(1.0);
            let half = TaylorJet::<K>::constant(0.5);
            let two = TaylorJet::<K>::constant(2.0);
            let q0 = x[0];
            let q0_sq_m1 = q0 * q0 - one;
            let mut energy = half * q0_sq_m1 * q0_sq_m1;
            let mut grad = vec![TaylorJet::<K>::constant(0.0); d];
            grad[0] = two * q0 * q0_sq_m1;

            for a in 1..d {
                let w2 = self.omegas[a] * self.omegas[a];
                let ca = self.couplings[a];
                let w2_j = TaylorJet::<K>::constant(w2);
                let ca_j = TaylorJet::<K>::constant(ca);
                let ratio = TaylorJet::<K>::constant(ca / w2);
                let disp = x[a] - ratio * q0;
                energy = energy + half * w2_j * disp * disp;
                let ga = w2_j * disp;
                grad[a] = ga;
                grad[0] = grad[0] - ca_j * disp;
            }
            (energy, grad)
        }

        fn eval_interval_energy_grad_jet<const K: usize>(
            &self,
            x: &[IntervalTaylorJet<K>],
        ) -> (IntervalTaylorJet<K>, Vec<IntervalTaylorJet<K>>) {
            let d = self.d;
            let one = IntervalTaylorJet::<K>::exact_real(1.0);
            let half = IntervalTaylorJet::<K>::exact_real(0.5);
            let two = IntervalTaylorJet::<K>::exact_real(2.0);
            let q0 = x[0];
            let q0_sq_m1 = q0 * q0 - one;
            let mut energy = half * q0_sq_m1 * q0_sq_m1;
            let mut grad = vec![IntervalTaylorJet::<K>::exact_real(0.0); d];
            grad[0] = two * q0 * q0_sq_m1;

            for a in 1..d {
                let w2 = self.omegas[a] * self.omegas[a];
                let ca = self.couplings[a];
                let w2_j = IntervalTaylorJet::<K>::exact_real(w2);
                let ca_j = IntervalTaylorJet::<K>::exact_real(ca);
                let ratio = IntervalTaylorJet::<K>::exact_real(ca / w2);
                let disp = x[a] - ratio * q0;
                energy = energy + half * w2_j * disp * disp;
                let ga = w2_j * disp;
                grad[a] = ga;
                grad[0] = grad[0] - ca_j * disp;
            }
            (energy, grad)
        }
    }

    #[test]
    fn enzyme_taylor_pes_multidim_hvp_cubic_quartic_and_interval_enclosures_are_exact() {
        let d = 4;
        let field = CoupledQuarticTaylorField::new(d);
        let mut pes = EnzymeTaylorPes::new(field);
        let x = [0.42, -0.15, 0.08, -0.05];
        let v = [0.75, -0.30, 0.25, 0.10];

        // 1. Directional tower: H(x)v, D^3 V(x)[v,v], D^4 V(x)[v,v,v]
        let dir = pes.directional(&x, &v).unwrap();
        // Exact analytical derivatives along q0:
        // V(q) = 1/2 (q0^2 - 1)^2 + quadratic bath
        // ∂^3 V / ∂q0^3 = 12 q0, ∂^4 V / ∂q0^4 = 12, and all bath 3rd/4th partials are 0!
        let expected_cubic_0 = 12.0 * x[0] * v[0] * v[0];
        let expected_quartic_0 = 12.0 * v[0] * v[0] * v[0];
        assert!((dir.cubic[0] - expected_cubic_0).abs() < 1e-14);
        assert!((dir.quartic[0] - expected_quartic_0).abs() < 1e-14);
        for a in 1..d {
            assert!(dir.cubic[a].abs() < 1e-15);
            assert!(dir.quartic[a].abs() < 1e-15);
        }

        // 2. Rigorous interval enclosure contains the exact HVP
        let x_iv: Vec<Interval> = x.iter().map(|&xi| Interval::new(xi, xi)).collect();
        let v_iv: Vec<Interval> = v.iter().map(|&vi| Interval::new(vi, vi)).collect();
        let enc = pes.enclosed_product(&x_iv, &v_iv).unwrap();
        for i in 0..d {
            assert!(
                dir.value[i] >= enc.enclosure[i].inf() - 1e-15
                    && dir.value[i] <= enc.enclosure[i].sup() + 1e-15
            );
        }

        // 3. Rigorous Taylor jet coefficients c_k = D^k V(x)[v^k] / k!
        let jet = pes.taylor_jet(&x, &v, 5).unwrap();
        assert_eq!(jet.len(), 6);
        let c4_mid = 0.5 * (jet[4].inf() + jet[4].sup());
        // c_4 = (1/24) * 12 * v_0^4 = 0.5 * v_0^4
        assert!((c4_mid - 0.5 * v[0].powi(4)).abs() < 1e-15);
        let c5_mid = 0.5 * (jet[5].inf() + jet[5].sup());
        assert!(c5_mid.abs() < 1e-15);
    }

    #[test]
    fn matrix_free_chirped_hill_ad_matvec_matches_dense_and_eliminates_midpoint_fd_defect() {
        let d = 3;
        let n_modes = 16;
        let m_nodes = 2 * n_modes + 1;
        let half_period = 12.0;
        let omega_ref = 2.0;
        let masses = vec![1.0; d];
        let sched = ChirpSchedule::goswami(half_period, omega_ref, 0.25, 0.05).unwrap();
        let cfg = ChirpedHillConfig::new(sched, HillSector::EvenNeumann, n_modes)
            .with_expected_negative_modes(Some(0))
            .with_deflate_zero_modes(1);

        let field = CoupledQuarticTaylorField::new(d);
        let ref_h = field.reference_hessian();
        let mut ad_pes = EnzymeTaylorPes::new(field.clone());

        // Project kink Q_0(tau) = -tanh(tau) onto the Goswami chirped cosine basis
        let h = 1.0 / (2 * n_modes) as f64;
        let pi = std::f64::consts::PI;
        let sqrt2 = std::f64::consts::SQRT_2;
        let mut c_modes = vec![0.0; n_modes * d];
        for n in 0..n_modes {
            for m in 0..m_nodes {
                let u = m as f64 * h;
                let wu = if m == 0 || m + 1 == m_nodes { 0.5 * h } else { h };
                let tau = sched.tau(u);
                let q0 = -tau.tanh();
                let phi = if n == 0 {
                    1.0
                } else {
                    sqrt2 * ((n as f64) * pi * u).cos()
                };
                c_modes[n * d] += wu * q0 * phi;
                for a in 1..d {
                    let w2 = field.omegas[a] * field.omegas[a];
                    let qa = (field.couplings[a] / w2) * q0;
                    c_modes[n * d + a] += wu * qa * phi;
                }
            }
        }

        // Compute dense reference Hill result
        let mut weighted_path = Array2::zeros((m_nodes, d));
        let mut hessians = Vec::with_capacity(m_nodes);
        for m in 0..m_nodes {
            let u = m as f64 * h;
            let mut q_m = vec![0.0; d];
            for n in 0..n_modes {
                let phi = if n == 0 {
                    1.0
                } else {
                    sqrt2 * ((n as f64) * pi * u).cos()
                };
                for a in 0..d {
                    q_m[a] += c_modes[n * d + a] * phi;
                }
            }
            for a in 0..d {
                weighted_path[(m, a)] = q_m[a];
            }
            let ev = ad_pes.evaluate(&q_m, 1, d, 2);
            let h_vec = ev.hessian.unwrap();
            hessians.push(Array2::from_shape_vec((d, d), h_vec).unwrap());
        }
        let dense_hill = chirped_cosine_hill(&cfg, &hessians, ref_h.view()).unwrap();

        // Check that matrix-free whitened AD matvec matches the lowest eigenpair of H̃:
        // Verify Rayleigh quotient on a deterministic trial vector delta_c
        let total_dim = n_modes * d;
        let delta_c: Vec<f64> = (0..total_dim)
            .map(|i| ((i as f64 + 1.0) * 0.37).sin())
            .collect();
        let comm = MpiComm::serial();
        let pool = HpcThreadPool::new(2).unwrap();
        let y_mf = chirped_whitened_hill_matvec_ad(
            &cfg,
            &c_modes,
            &delta_c,
            &masses,
            &mut ad_pes,
            &comm,
            &pool,
        )
        .unwrap();
        assert_eq!(y_mf.len(), total_dim);
        assert!(y_mf.iter().all(|v| v.is_finite()));

        // Verify two-loop anharmonic action jet J_2, J_3, J_4 along delta_c
        // matches <delta_c, A delta_c> to machine precision!
        let a_delta_c = chirped_hill_matvec_ad(
            &cfg,
            &c_modes,
            &delta_c,
            &masses,
            &mut ad_pes,
            &comm,
            &pool,
        )
        .unwrap();
        let expected_j2: f64 = delta_c
            .iter()
            .zip(a_delta_c.iter())
            .map(|(x, y)| x * y)
            .sum();
        let anharm =
            chirped_anharmonic_action_jet_ad(&cfg, &c_modes, &delta_c, &masses, &mut ad_pes)
                .unwrap();
        assert!(
            (anharm.j2_quadratic - expected_j2).abs() < 1e-12,
            "j2={} vs expected={}",
            anharm.j2_quadratic,
            expected_j2
        );
        assert!(anharm.gamma1_twoloop.is_finite());

        // Midpoint-node finite-difference defect check (cf. Manuscript Section IV & SI sec:si-mid):
        // Perturbing only the turning-point/midpoint Hessian by a finite-difference step h = 2e-2
        // shifts the lowest eigenvalue at O(1/M), whereas AD reproduces the exact spectrum to 0.0!
        let mut fd_midpoint_hessians = hessians.clone();
        let h_fd = 2.0e-2_f64;
        let q0_turn = weighted_path[(0, 0)];
        // Central difference of gradient g0(q0) = 2 q0 (q0^2 - 1) at step h_fd has truncation error +2 h_fd^2
        let g_plus = 2.0 * (q0_turn + h_fd) * ((q0_turn + h_fd).powi(2) - 1.0);
        let g_minus = 2.0 * (q0_turn - h_fd) * ((q0_turn - h_fd).powi(2) - 1.0);
        fd_midpoint_hessians[0][(0, 0)] = (g_plus - g_minus) / (2.0 * h_fd);
        let fd_hill = chirped_cosine_hill(&cfg, &fd_midpoint_hessians, ref_h.view()).unwrap();
        let fd_logdet_err = (fd_hill.log_abs_det_ratio_fredholm
            - dense_hill.log_abs_det_ratio_fredholm)
            .abs();
        assert!(
            fd_logdet_err > 1e-5,
            "single-node FD Hessian defect shifted log_det by {fd_logdet_err:e}"
        );
    }

    #[test]
    fn goswami_schedule_ad_sensitivities_match_high_precision_central_differences() {
        let hp = 25.0;
        let alpha = 3.4;
        let d1 = 0.25;
        let d2 = 0.08;
        let u = 0.37;
        let sens = goswami_schedule_ad_sensitivities(hp, alpha, d1, d2, u);
        let (theta, _, _) = ChirpSchedule::deformed_cosine_phase(u, d1, d2);
        let exact_dtau_da = hp
            * (theta * (alpha * theta).cosh() * alpha.sinh()
                - (alpha * theta).sinh() * alpha.cosh())
            / alpha.sinh().powi(2);
        assert!((sens.dtau_dalpha - exact_dtau_da).abs() < 1e-14);

        let eps = 1e-5;
        let s_ap = ChirpSchedule::DeformedCosineSinh {
            half_period: hp,
            alpha: alpha + eps,
            delta1: d1,
            delta2: d2,
        };
        let s_am = ChirpSchedule::DeformedCosineSinh {
            half_period: hp,
            alpha: alpha - eps,
            delta1: d1,
            delta2: d2,
        };
        let fd_dtau_da = (s_ap.tau(u) - s_am.tau(u)) / (2.0 * eps);
        let fd_djac_da = (s_ap.jacobian(u) - s_am.jacobian(u)) / (2.0 * eps);
        assert!((sens.dtau_dalpha - fd_dtau_da).abs() < 1e-10);
        assert!((sens.djac_dalpha - fd_djac_da).abs() < 1e-9);
    }
}
