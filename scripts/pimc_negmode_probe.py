#!/usr/bin/env python3
"""Why the negative mode of the Eckart ring has no certified contour here.

The ring-polymer action of the Eckart barrier V(x) = V0 / cosh(x/a)^2 is
continued to z = x + i y. V has sech^2 poles at Im z = +-pi a / 2. The ring
saddle has one negative mode v with curvature -|lam|; Langer's contour is
z = x* + E u + i s v with real s. This script samples the positive modes from
their Gaussian, integrates s on a grid truncated at cut * sigma (sigma =
1/sqrt(|lam|)), and reports

  * how far the straight contour can go before a bead reaches a pole,
  * the truncated integral as a function of the cut, against the plain
    Gaussian mass erf(cut / sqrt(2)) that the same cut would give without
    any anharmonic correction.

No cut gives a plateau: the integrand is still of Gaussian size when the
first pole is reached, so the truncation error is not controlled.
"""
import sys
import numpy as np

GAMMA = 12.0
OMEGA = GAMMA / np.pi
V0 = OMEGA**2 / 2
A = 1.0
BETA_C = 2 * np.pi / OMEGA


def pot(z):
    return V0 / np.cosh(z / A) ** 2


def dpot(x):
    return -2 * V0 * np.tanh(x / A) / np.cosh(x / A) ** 2 / A


def d2pot(x):
    s = 1 / np.cosh(x / A) ** 2
    t = np.tanh(x / A)
    return 2 * V0 * s * (3 * t * t - 1) / A**2


def action(z, h):
    d = np.roll(z, -1) - z
    return np.sum(d * d / (2 * h)) + h * np.sum(pot(z))


def hessian(x, h):
    n = len(x)
    m = np.zeros((n, n))
    for i in range(n):
        m[i, i] = 2 / h + h * d2pot(x[i])
        m[i, (i + 1) % n] -= 1 / h
        m[i, (i - 1) % n] -= 1 / h
    return m


def saddle(b, n):
    h = b * BETA_C / n
    x = np.cos(2 * np.pi * np.arange(n) / n)
    for _ in range(200):
        g = (2 * x - np.roll(x, 1) - np.roll(x, -1)) / h + h * dpot(x)
        x = x + np.linalg.lstsq(hessian(x, h), -g, rcond=1e-10)[0]
        if np.linalg.norm(g) < 1e-11:
            break
    return x, h


def main():
    b = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    samples = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    cuts = [float(c) for c in (sys.argv[4] if len(sys.argv) > 4 else "0.2,0.3,0.4,0.5,0.6,0.7,0.8").split(",")]
    x, h = saddle(b, n)
    w, u = np.linalg.eigh(hessian(x, h))
    d = np.zeros((n, n))
    for i in range(n):
        d[i, (i + 1) % n] = 1 / (2 * h)
        d[i, (i - 1) % n] = -1 / (2 * h)
    t = d @ x
    t /= np.linalg.norm(t)
    zero = int(np.argmax(np.abs(u.T @ t)))
    keep = [i for i in range(n) if i != zero]
    lam, e = w[keep], u[:, keep]
    k = int(np.argmin(lam))
    if lam[k] >= 0:
        raise SystemExit("no negative mode")
    pos = [i for i in range(len(lam)) if i != k]
    v = e[:, k]
    sigma = 1 / np.sqrt(abs(lam[k]))
    jvec = (d.T @ t) / np.linalg.norm(d @ x)
    reach = (np.pi * A / 2) / np.max(np.abs(v))
    print(f"b {b} N {n} samples {samples} lam_neg {lam[k]:.6e} sigma {sigma:.4f} "
          f"first pole at s = {reach:.4f} = {reach / sigma:.4f} sigma")
    s0 = action(x.astype(complex), h)
    rng = np.random.default_rng(3)
    grid = np.linspace(-1, 1, 401)
    out = {c: [] for c in cuts}
    for _ in range(samples):
        y = rng.standard_normal(len(lam) - 1)
        up = e[:, pos] @ (y / np.sqrt(lam[pos]))
        qpos = 0.5 * np.sum(y * y)
        for c in cuts:
            s = grid * c * sigma
            vals = np.empty(len(s), dtype=complex)
            for j, sj in enumerate(s):
                z = x + up + 1j * sj * v
                dpot_ = action(z, h) - s0 - qpos - 0.5 * abs(lam[k]) * sj**2
                jac = 1 + jvec @ (up + 1j * sj * v)
                vals[j] = np.exp(-dpot_) * jac * np.exp(-0.5 * abs(lam[k]) * sj**2)
            out[c].append(np.trapz(vals, s) * np.sqrt(abs(lam[k]) / (2 * np.pi)))
    print("cut(sigma)  Re mean   se        gaussian mass erf(cut/sqrt2)  max|I|")
    from math import erf, sqrt
    for c in cuts:
        r = np.array(out[c])
        print(f"{c:6.2f}  {r.mean().real:10.5f}  {r.std() / np.sqrt(len(r)):9.5f}  "
              f"{erf(c / sqrt(2)):10.5f}  {np.abs(r).max():10.4f}")


if __name__ == "__main__":
    main()