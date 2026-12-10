//! Evidence record for the projected NLO kernel, the reaction-measure
//! bracket, scattering composition, resonant blocks and the ordered loop
//! contraction. Prints one JSON object.

use serde_json::json;
use spectral_instanton::{
    coherent_range, compression_rank, delta_barrier, free_segment, lanczos, log_laplace,
    logistic_transmission, ordered_loops, phase_averaged, projected_nlo, thermal_bracket,
    thermal_coefficients, ActionChart, Amplitude, Jet, JetSource, NloOptions, NloResult,
    ResonantBlock, Sample,
};
use std::time::Instant;

/// `S = ½(h₀x² + h₁y²) + (t/6)(x³ + 3xy²) + (q/24)(x² + y²)²`, amplitude
/// `A = 1 + a x + ½ b x²`.
const H: [f64; 2] = [1.0, 1.7];
const T: f64 = 0.6;
const Q: f64 = 1.2;
const A1: f64 = 0.4;
const A2: f64 = 0.3;

fn action(x: f64, y: f64) -> f64 {
    let r2 = x * x + y * y;
    0.5 * (H[0] * x * x + H[1] * y * y)
        + T / 6.0 * (x * x * x + 3.0 * x * y * y)
        + Q / 24.0 * r2 * r2
}

struct Model;

impl ActionChart for Model {
    fn dimension(&self) -> usize {
        2
    }
    fn source(&self) -> JetSource {
        JetSource::Analytic
    }
    fn gradient(&mut self) -> NloResult<Vec<f64>> {
        Ok(vec![0.0, 0.0])
    }
    fn directional(&mut self, v: &[f64]) -> NloResult<Jet> {
        // At the origin: D3 S(v,v,·) and D4 S(v,v,v,·) of the polynomial.
        let (a, b) = (v[0], v[1]);
        let cubic = vec![T * (a * a + b * b), T * 2.0 * a * b];
        let r2 = a * a + b * b;
        let quartic = vec![Q * r2 * a, Q * r2 * b];
        Ok(Jet {
            value: vec![H[0] * a, H[1] * b],
            cubic,
            quartic,
        })
    }
}

fn nlo_ladder() -> serde_json::Value {
    let amplitude = Amplitude {
        value: 1.0,
        gradient: vec![A1, 0.0],
        hessian: vec![vec![A2, 0.0], vec![0.0, 0.0]],
    };
    let z = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    let r = projected_nlo(&mut Model, &z, &amplitude, NloOptions::default()).unwrap();
    let gamma = r.terms.total();
    let gauss_norm = |hbar: f64| 2.0 * std::f64::consts::PI * hbar / (H[0] * H[1]).sqrt();
    let mut rows = Vec::new();
    for hbar in [0.04_f64, 0.02, 0.01, 0.005] {
        let half = 12.0 * hbar.sqrt();
        let n = 801;
        let step = 2.0 * half / (n - 1) as f64;
        let mut sum = 0.0;
        for i in 0..n {
            let x = -half + step * i as f64;
            for j in 0..n {
                let y = -half + step * j as f64;
                sum += (1.0 + A1 * x + 0.5 * A2 * x * x) * (-action(x, y) / hbar).exp();
            }
        }
        let log_ratio = (sum * step * step / gauss_norm(hbar)).ln();
        rows.push(json!({
            "hbar": hbar,
            "log_ratio": log_ratio,
            "nlo": hbar * gamma,
            "residual": log_ratio - hbar * gamma,
        }));
    }
    json!({
        "terms": r.terms.array(),
        "gamma": gamma,
        "directional_calls": r.diagnostics.directional_calls,
        "ladder": rows,
    })
}

fn measure_record() -> serde_json::Value {
    let (g1, g2, length) = (3.0, 7.0, 16.0);
    let (count, kmax) = (5344usize, 8.0);
    let dk = kmax / count as f64;
    let (x, w): (Vec<f64>, Vec<f64>) = (0..count)
        .map(|i| {
            let k = (i as f64 + 0.5) * dk;
            let t = delta_barrier(k, g1)
                .then(free_segment(k, length))
                .then(delta_barrier(k, g2))
                .transmission();
            (k * k, 2.0 * k * t * dk)
        })
        .collect();
    let jacobi = lanczos(&x, &w, 64).unwrap();
    let betas = [0.2, 0.5, 1.0, 2.0];
    let ranks: Vec<_> = betas
        .iter()
        .map(|&b| {
            json!({
                "beta": b,
                "rank": compression_rank(&jacobi, 0.0, &[b], 1e-3).unwrap(),
            })
        })
        .collect();
    let mut brackets = Vec::new();
    for m in [4, 8, 16, 32] {
        for &beta in &betas {
            let exact = log_laplace(&x, &w, beta);
            let (lo, hi) = thermal_bracket(&jacobi, m, 0.0, beta).unwrap();
            brackets.push(json!({
                "rank": m, "beta": beta,
                "lower": (lo - exact).exp_m1(), "upper": (hi - exact).exp_m1(),
                "holds": lo <= exact + 1e-12 && hi >= exact - 1e-12,
            }));
        }
    }
    json!({"masses": count, "lanczos": jacobi.rank(), "ranks": ranks, "brackets": brackets})
}

fn composition_record() -> serde_json::Value {
    let (k, g) = (1.0, 6.0);
    let t1 = delta_barrier(k, g).transmission();
    let (lo, hi) = coherent_range(t1, t1);
    let samples: Vec<f64> = (0..100_000)
        .map(|i| {
            let l = 4.0 + i as f64 * std::f64::consts::PI / 100_000.0;
            delta_barrier(k, g)
                .then(free_segment(k, l))
                .then(delta_barrier(k, g))
                .transmission()
        })
        .collect();
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    json!({
        "local_transmission": t1,
        "resonant": samples.iter().cloned().fold(0.0_f64, f64::max),
        "antiresonant": samples.iter().cloned().fold(1.0_f64, f64::min),
        "coherent_range": [lo, hi],
        "phase_mean": mean,
        "series_resistance": phase_averaged(t1, t1),
    })
}

/// Eigenvalues of a symmetric 2×2 matrix, ascending.
fn eig2(m: [f64; 4]) -> [f64; 2] {
    let half = 0.5 * (m[0] + m[3]);
    let rad = (0.25 * (m[0] - m[3]).powi(2) + m[1] * m[1]).sqrt();
    [half - rad, half + rad]
}

fn resonant_record() -> serde_json::Value {
    let lambda = 1.1;
    // Two noncommuting 2×2 blocks and one singlet.
    let blocks: [(f64, [f64; 4], [f64; 4], [f64; 4]); 2] = [
        (
            1.35,
            [0.4, 0.3, 0.3, -0.2],
            [0.1, -0.25, -0.25, 0.35],
            [-0.3, 0.15, 0.15, 0.2],
        ),
        (
            2.25,
            [-0.15, 0.2, 0.2, 0.3],
            [0.3, 0.1, 0.1, -0.4],
            [0.2, -0.3, -0.3, 0.1],
        ),
    ];
    let singlet = (0.45, 0.375, -0.05, -0.09);
    let exact = |e: f64, hbar: f64| -> f64 {
        let root = |g: &dyn Fn(f64) -> f64, i0: f64| {
            let (mut lo, mut hi) = (i0 - 2.0, i0 + 2.0);
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if g(mid) > 0.0 {
                    lo = mid
                } else {
                    hi = mid
                }
            }
            logistic_transmission(0.5 * (lo + hi))
        };
        let mut total = 0.0;
        let (s, a, b, d) = singlet;
        total += root(
            &|i: f64| e - s - lambda * i - hbar * (a * i * i + b * i + d),
            (e - s) / lambda,
        );
        for (s, a, b, d) in blocks {
            for k in 0..2 {
                let g = |i: f64| {
                    let q = [0, 1, 2, 3].map(|p| a[p] * i * i + b[p] * i + d[p]);
                    e - s - lambda * i - hbar * eig2(q)[k]
                };
                total += root(&g, (e - s) / lambda);
            }
        }
        total
    };
    let traces: Vec<ResonantBlock> = std::iter::once(ResonantBlock {
        energy: singlet.0,
        degeneracy: 1,
        trace_a: singlet.1,
        trace_b: singlet.2,
        trace_d: singlet.3,
    })
    .chain(blocks.iter().map(|(s, a, b, d)| ResonantBlock {
        energy: *s,
        degeneracy: 2,
        trace_a: a[0] + a[3],
        trace_b: b[0] + b[3],
        trace_d: d[0] + d[3],
    }))
    .collect();
    let mut rows = Vec::new();
    for hbar in [0.12, 0.06, 0.03, 0.015] {
        let (mut lo_err, mut nlo_err) = (0.0_f64, 0.0_f64);
        for e in [0.2, 0.9, 1.6, 2.4] {
            let reference = exact(e, hbar);
            let lead: f64 = traces.iter().map(|b| b.transmission(e, lambda, 0.0)).sum();
            let nlo: f64 = traces.iter().map(|b| b.transmission(e, lambda, hbar)).sum();
            lo_err = lo_err.max((lead / reference - 1.0).abs());
            nlo_err = nlo_err.max((nlo / reference - 1.0).abs());
        }
        rows.push(json!({"hbar": hbar, "lo": lo_err, "nlo": nlo_err}));
    }
    let thermal: Vec<_> = [0.5, 2.0, 4.0]
        .iter()
        .map(|&tau| {
            let (k0, k1) = thermal_coefficients(&traces, lambda, tau).unwrap();
            json!({"tau": tau, "k0": k0, "k1": k1})
        })
        .collect();
    json!({"lambda": lambda, "ladder": rows, "thermal": thermal})
}

fn loops_record() -> serde_json::Value {
    let (d, r) = (2usize, 2usize);
    let omega = [1.3, 2.9];
    let u = [0.8, -0.6, 0.6, 0.8];
    let build = |n: usize| {
        let mut weights = Vec::with_capacity(n);
        let mut cubic = Vec::with_capacity(n);
        let mut left = Vec::with_capacity(n);
        let mut right = Vec::with_capacity(n);
        for k in 0..n {
            let t = (k as f64 + 0.5) / n as f64;
            weights.push(1.0 / n as f64);
            let mut l = vec![0.0; d * r];
            let mut rr = vec![0.0; d * r];
            for i in 0..d {
                for a in 0..r {
                    let w = omega[a];
                    l[i * r + a] = u[i * 2 + a] * (w * t).sinh();
                    rr[i * r + a] = u[i * 2 + a] * (w * (1.0 - t)).sinh() / (w * w.sinh());
                }
            }
            let c = (3.0 * t).cos();
            let s = (5.0 * t).sin();
            // Symmetric cubic vertex varying along the arc.
            cubic.push(vec![c, s, s, 0.5 * c, s, 0.5 * c, 0.5 * c, -s]);
            left.push(l);
            right.push(rr);
        }
        (weights, cubic, left, right)
    };
    let dense = |w: &[f64], cubic: &[Vec<f64>], left: &[Vec<f64>], right: &[Vec<f64>]| {
        let n = w.len();
        let mut sunset = 0.0;
        for j in 0..n {
            for k in 0..n {
                let (a, b, flip) = if j <= k { (j, k, false) } else { (k, j, true) };
                let mut g = [0.0; 4];
                for i in 0..d {
                    for l in 0..d {
                        let v: f64 = (0..r)
                            .map(|x| left[a][i * r + x] * right[b][l * r + x])
                            .sum();
                        if flip {
                            g[l * d + i] = v
                        } else {
                            g[i * d + l] = v
                        }
                    }
                }
                let mut s = 0.0;
                for p in 0..8 {
                    let (i1, i2, i3) = (p >> 2, (p >> 1) & 1, p & 1);
                    for q in 0..8 {
                        let (l1, l2, l3) = (q >> 2, (q >> 1) & 1, q & 1);
                        s += cubic[j][p]
                            * cubic[k][q]
                            * g[i1 * 2 + l1]
                            * g[i2 * 2 + l2]
                            * g[i3 * 2 + l3];
                    }
                }
                sunset += w[j] * w[k] * s;
            }
        }
        sunset
    };
    let mut rows = Vec::new();
    for n in [128usize, 256, 512, 1024, 65536] {
        let (w, cubic, left, right) = build(n);
        let samples: Vec<Sample> = (0..n)
            .map(|k| Sample {
                weight: w[k],
                cubic: &cubic[k],
                left: &left[k],
                right: &right[k],
            })
            .collect();
        let start = Instant::now();
        let fast = ordered_loops(&samples, d, r);
        let prefix_sec = start.elapsed().as_secs_f64();
        let (dense_sec, gap) = if n <= 1024 {
            let start = Instant::now();
            let slow = dense(&w, &cubic, &left, &right);
            (
                Some(start.elapsed().as_secs_f64()),
                Some((fast.sunset - slow).abs() / slow.abs()),
            )
        } else {
            (None, None)
        };
        rows.push(json!({
            "samples": n, "sunset": fast.sunset, "tadpole": fast.tadpole,
            "prefix_sec": prefix_sec, "dense_sec": dense_sec, "relative_gap": gap,
            "dense_green_bytes": (n as f64).powi(2) * (d * d) as f64 * 8.0,
        }));
    }
    json!({"rank": r, "dimension": d, "rows": rows})
}

fn main() {
    let record = json!({
        "projected_nlo": nlo_ladder(),
        "reaction_measure": measure_record(),
        "composition": composition_record(),
        "resonant_blocks": resonant_record(),
        "ordered_loops": loops_record(),
    });
    println!("{}", serde_json::to_string_pretty(&record).unwrap());
}
