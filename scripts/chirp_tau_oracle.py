#!/usr/bin/env python3
"""Independent physical-tau oracle for chirped (CosineDecay) instanton orbits.

Given a chirped cosine orbit x(phi) = sum_{k=0}^{K-1} c_k cos(k phi) with
analytic grid map phi <-> theta = 2*pi*tau/beta Parameterized by (theta_star, sigma),
this script independently:
  (a) Recomputes x(tau), dx/dtau, and d^2x/dtau^2 in physical units by direct
      interpolation with the grid-map Jacobian G(phi) = dtheta/dphi in 50-digit
      mpmath arithmetic and checks them against high-order mpmath finite
      differences, turning-point boundary conditions, and reflection symmetry.
  (b) Checks the physical-tau kinetic action B_tau = int_0^beta sum_a m_a |dx_a/dtau|^2 dtau,
      total Euclidean action S_tau, and the Euclidean energy-conservation identity
      E(tau) = (1/2) sum_a m_a |dx_a/dtau|^2 - V(x(tau)) along the orbit against
      the integrated Euler-Lagrange power defect bar.
  (c) Samples the mass-weighted Hessian W(tau) = M^{-1/2} nabla^2 V(x(tau)) M^{-1/2}
      in physical imaginary time and scores the fluctuation prefactor via the
      coercive Gauss-Legendre panel Fredholm Dirichlet-to-Neumann (DtN) operator,
      comparing proton (CoupledWell) at 150, 100, 50, 20, and 10 K against
      Gel'fand-Yaglom referees. 50, 20, and 10 K are read from
      docs/measurements/proton-gy-referee-summary.csv. 5 K is run and left unscored.
      The DtN split is centred by solving for tau* so the turning-point tails
      match, and the rate uses the Schur sum d00_L + d00_R.

Every count (dealiased transform grid M, cosine basis doublings K, coercive panel
counts N_L and N_R from omega_max * h_p <= pi / 2, and Gauss-Legendre orders) is
derived from the system with zero hardcoded orbit data.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import mpmath as mp
import numpy as np
from scipy.linalg import eigh
from scipy.special import roots_legendre

AMU_DALTON = 1822.8885
MASS_PROTON = AMU_DALTON * 1.00782503
KB_CODATA_2018 = 3.1668115634556e-6
KB_CODATA_2014 = 3.1668152e-6
REFEREE_CSV = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "measurements"
    / "proton-gy-referee-summary.csv"
)


def pre_codata_kelvin(t_kelvin: float) -> float:
    return t_kelvin * (KB_CODATA_2014 / KB_CODATA_2018)


def beta_from_kelvin(t_kelvin: float) -> float:
    return 1.0 / (KB_CODATA_2018 * t_kelvin)


def sinhc_vec(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    small = np.abs(x) < 1.0e-4
    xs = x[small]
    x2 = xs * xs
    out[small] = 1.0 + x2 / 6.0 + (x2 * x2) / 120.0
    xl = x[~small]
    out[~small] = np.sinh(xl) / xl
    return out


def sinhc_prime_vec(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    small = np.abs(x) < 1.0e-4
    xs = x[small]
    x2 = xs * xs
    out[small] = xs * (1.0 / 3.0 + x2 / 30.0 + (x2 * x2) / 840.0)
    xl = x[~small]
    out[~small] = (xl * np.cosh(xl) - np.sinh(xl)) / (xl * xl)
    return out


class ChirpMap:
    """Analytic arcsinh chirp map between theta in [0, pi] and phi in [0, pi]."""

    def __init__(self, theta_star: float, sigma: float) -> None:
        self.theta_star = float(theta_star)
        self.sigma = float(sigma)
        half = 0.5 * self.theta_star
        sin_h = math.sin(half)
        cos_h = math.cos(half)
        self.s_plus = math.asinh(2.0 * sin_h * sin_h / self.sigma)
        self.s_minus = -math.asinh(2.0 * cos_h * cos_h / self.sigma)

    def forward(self, theta: np.ndarray) -> np.ndarray:
        theta_arr = np.asarray(theta, dtype=np.float64)
        above = 2.0 * (np.sin(0.5 * theta_arr) ** 2) / self.sigma
        below = 2.0 * (np.cos(0.5 * theta_arr) ** 2) / self.sigma
        half = 0.5 * self.theta_star
        a = 2.0 * (math.sin(half) ** 2) / self.sigma
        c = 2.0 * (math.cos(half) ** 2) / self.sigma
        b = a - above

        def asinh_gap_vec(hi: float, lo: np.ndarray, gap: np.ndarray) -> np.ndarray:
            roots = math.sqrt(1.0 + hi * hi) + np.sqrt(1.0 + lo * lo)
            bracket = 1.0 + (hi + lo) / roots
            return np.log1p(gap * bracket * np.exp(-np.arcsinh(lo)))

        upper = np.maximum(asinh_gap_vec(a, b, above), 0.0)
        lower = np.maximum(asinh_gap_vec(c, -b, below), 0.0)
        return 2.0 * np.arctan2(np.sqrt(upper), np.sqrt(lower))

    def inverse(self, phi: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        phi_arr = np.asarray(phi, dtype=np.float64)
        ds = self.s_plus - self.s_minus
        sin_h = np.sin(0.5 * phi_arr)
        cos_h = np.cos(0.5 * phi_arr)
        hp = sin_h * sin_h
        hm = cos_h * cos_h
        s = np.where(hp <= hm, self.s_plus - ds * hp, self.s_minus + ds * hm)
        ap = 0.5 * ds * hp
        am = 0.5 * ds * hm
        sp_a = self.s_plus - ap
        sm_a = self.s_minus + am
        qp = np.cosh(sp_a) * sinhc_vec(ap)
        qm = np.cosh(sm_a) * sinhc_vec(am)
        r = np.sqrt(qp * qm)
        g = np.cosh(s) / r
        sin_p = np.sin(phi_arr)
        dqp = -0.25 * ds * sin_p * (
            np.sinh(sp_a) * sinhc_vec(ap) - np.cosh(sp_a) * sinhc_prime_vec(ap)
        )
        dqm = -0.25 * ds * sin_p * (
            np.sinh(sm_a) * sinhc_vec(am) + np.cosh(sm_a) * sinhc_prime_vec(am)
        )
        dr = 0.5 * (dqp * qm + qp * dqm) / r
        ds_dphi = -0.5 * ds * sin_p
        g_phi = (np.sinh(s) * ds_dphi * r - np.cosh(s) * dr) / (r * r)
        one_minus_u = 2.0 * self.sigma * np.cosh(sp_a) * np.sinh(ap)
        one_plus_u = 2.0 * self.sigma * np.cosh(sm_a) * np.sinh(am)
        theta = 2.0 * np.arctan2(np.sqrt(one_minus_u), np.sqrt(one_plus_u))
        return theta, g, g_phi

    def forward_mp(self, theta: mp.mpf) -> Tuple[mp.mpf, mp.mpf, mp.mpf]:
        """Return (phi, G(phi) = dtheta/dphi, dG/dphi) at theta in high-precision mpmath."""
        th_star = mp.mpf(repr(self.theta_star))
        sig = mp.mpf(repr(self.sigma))
        half_star = th_star / 2
        s_plus = mp.asinh(2 * mp.sin(half_star) ** 2 / sig)
        s_minus = -mp.asinh(2 * mp.cos(half_star) ** 2 / sig)
        ds = s_plus - s_minus

        du = -2 * mp.sin((theta + th_star) / 2) * mp.sin((theta - th_star) / 2)
        s = mp.asinh(du / sig)
        v = (2 * s - (s_plus + s_minus)) / ds
        if v > 1:
            v = mp.mpf(1)
        elif v < -1:
            v = mp.mpf(-1)
        phi = mp.acos(v)

        hp = mp.sin(phi / 2) ** 2
        hm = mp.cos(phi / 2) ** 2
        ap = ds * hp / 2
        am = ds * hm / 2
        sp_a = s_plus - ap
        sm_a = s_minus + am

        def mp_sinhc(z: mp.mpf) -> mp.mpf:
            if abs(z) < mp.mpf("1e-12"):
                z2 = z * z
                return 1 + z2 / 6 + z2 * z2 / 120
            return mp.sinh(z) / z

        def mp_sinhc_prime(z: mp.mpf) -> mp.mpf:
            if abs(z) < mp.mpf("1e-12"):
                z2 = z * z
                return z * (mp.mpf(1) / 3 + z2 / 30 + z2 * z2 / 840)
            return (z * mp.cosh(z) - mp.sinh(z)) / (z * z)

        qp = mp.cosh(sp_a) * mp_sinhc(ap)
        qm = mp.cosh(sm_a) * mp_sinhc(am)
        r = mp.sqrt(qp * qm)
        g = mp.cosh(s) / r
        sin_p = mp.sin(phi)
        dqp = -ds * sin_p / 4 * (
            mp.sinh(sp_a) * mp_sinhc(ap) - mp.cosh(sp_a) * mp_sinhc_prime(ap)
        )
        dqm = -ds * sin_p / 4 * (
            mp.sinh(sm_a) * mp_sinhc(am) + mp.cosh(sm_a) * mp_sinhc_prime(am)
        )
        dr = (dqp * qm + qp * dqm) / (2 * r)
        ds_dphi = -ds * sin_p / 2
        g_phi = (mp.sinh(s) * ds_dphi * r - mp.cosh(s) * dr) / (r * r)
        return phi, g, g_phi


class ChirpGrid:
    """Trapezoidal-in-phi grid on [0, pi] mapped to physical tau in [0, beta / 2]."""

    def __init__(self, cmap: ChirpMap, beta: float, m: int) -> None:
        self.map = cmap
        self.beta = float(beta)
        self.m = int(m)
        j = np.arange(m + 1, dtype=np.float64)
        self.phi = math.pi * j / m
        self.theta, self.g, self.g_phi = cmap.inverse(self.phi)
        omega = 2.0 * math.pi / beta
        self.tau = self.theta / omega
        self.rate = omega / self.g
        self.accel = -omega * self.g_phi / (self.g * self.g) * self.rate
        w = np.full(m + 1, math.pi / m, dtype=np.float64)
        w[0] *= 0.5
        w[m] *= 0.5
        self.weights = w


# ---------------------------------------------------------------------------
# Generic PES interface and toy test surfaces (CoupledWell, DoubleWell, Eckart)
# ---------------------------------------------------------------------------

BatchSurface = Callable[
    [np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]
]
MpSurface = Callable[[List[mp.mpf]], Tuple[mp.mpf, List[mp.mpf]]]


def make_coupled_well(v0: float = 1.0) -> Tuple[BatchSurface, MpSurface, np.ndarray, np.ndarray, float]:
    x0 = 5.0 * math.sqrt(v0)
    alpha = 1.0 / x0
    spring = 8.0 * v0 / (x0 * x0)

    def batch(xs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts = np.asarray(xs, dtype=np.float64)
        x = pts[:, 0]
        y = pts[:, 1]
        u = x / x0
        u2 = u * u
        energy_x = v0 * (u2 - 1.0) ** 2
        grad_x = 4.0 * v0 * u * (u2 - 1.0) / x0
        hess_x = 4.0 * v0 / (x0 * x0) * (3.0 * u2 - 1.0)
        transverse = y - alpha * x * x
        dp_dx = -2.0 * alpha * x
        energy = energy_x + 0.5 * spring * transverse * transverse
        gx = grad_x + spring * transverse * dp_dx
        gy = spring * transverse
        hxx = hess_x + spring * (dp_dx * dp_dx + transverse * (-2.0 * alpha))
        hxy = spring * dp_dx
        hyy = np.full_like(x, spring)
        grad = np.stack([gx, gy], axis=1)
        hess = np.zeros((len(x), 2, 2), dtype=np.float64)
        hess[:, 0, 0] = hxx
        hess[:, 0, 1] = hxy
        hess[:, 1, 0] = hxy
        hess[:, 1, 1] = hyy
        return energy, grad, hess

    def mp_eval(pt: List[mp.mpf]) -> Tuple[mp.mpf, List[mp.mpf]]:
        v0_m = mp.mpf(repr(v0))
        x0_m = 5 * mp.sqrt(v0_m)
        alpha_m = 1 / x0_m
        spring_m = 8 * v0_m / (x0_m * x0_m)
        x_m, y_m = pt[0], pt[1]
        u_m = x_m / x0_m
        u2_m = u_m * u_m
        en_x = v0_m * (u2_m - 1) ** 2
        gr_x = 4 * v0_m * u_m * (u2_m - 1) / x0_m
        tr = y_m - alpha_m * x_m * x_m
        dp = -2 * alpha_m * x_m
        en = en_x + spring_m * tr * tr / 2
        return en, [gr_x + spring_m * tr * dp, spring_m * tr]

    masses = np.array([MASS_PROTON, MASS_PROTON], dtype=np.float64)
    x_ts = np.array([0.0, 0.0], dtype=np.float64)
    return batch, mp_eval, masses, x_ts, float(v0)


def make_double_well(v0: float = 1.0) -> Tuple[BatchSurface, MpSurface, np.ndarray, np.ndarray, float]:
    x0 = 5.0 * math.sqrt(v0)

    def batch(xs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts = np.asarray(xs, dtype=np.float64)
        x = pts[:, 0]
        u = x / x0
        u2 = u * u
        energy = v0 * (u2 - 1.0) ** 2
        grad = (4.0 * v0 * u * (u2 - 1.0) / x0)[:, None]
        hess = (4.0 * v0 / (x0 * x0) * (3.0 * u2 - 1.0))[:, None, None]
        return energy, grad, hess

    def mp_eval(pt: List[mp.mpf]) -> Tuple[mp.mpf, List[mp.mpf]]:
        v0_m = mp.mpf(repr(v0))
        x0_m = 5 * mp.sqrt(v0_m)
        u_m = pt[0] / x0_m
        u2_m = u_m * u_m
        return v0_m * (u2_m - 1) ** 2, [4 * v0_m * u_m * (u2_m - 1) / x0_m]

    masses = np.array([MASS_PROTON], dtype=np.float64)
    x_ts = np.array([0.0], dtype=np.float64)
    return batch, mp_eval, masses, x_ts, float(v0)


def make_eckart(
    opacity: float = 12.0, temp_k: float = 300.0
) -> Tuple[BatchSurface, MpSurface, np.ndarray, np.ndarray, float]:
    mass = 1.0
    omega_b = KB_CODATA_2018 * temp_k * math.pi
    v0 = opacity * omega_b / (2.0 * math.pi)
    length = math.sqrt(2.0 * v0 / (mass * omega_b * omega_b))

    def batch(xs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts = np.asarray(xs, dtype=np.float64)
        x = pts[:, 0]
        u = x / length
        ch = np.cosh(u)
        th = np.tanh(u)
        sech2 = 1.0 / (ch * ch)
        energy = v0 * sech2
        grad = (-2.0 * v0 * sech2 * th / length)[:, None]
        hess = (-2.0 * v0 * sech2 * (1.0 - 3.0 * th * th) / (length * length))[
            :, None, None
        ]
        return energy, grad, hess

    def mp_eval(pt: List[mp.mpf]) -> Tuple[mp.mpf, List[mp.mpf]]:
        v0_m = mp.mpf(repr(v0))
        len_m = mp.mpf(repr(length))
        u_m = pt[0] / len_m
        sech2 = 1 / mp.cosh(u_m) ** 2
        return v0_m * sech2, [-2 * v0_m * sech2 * mp.tanh(u_m) / len_m]

    masses = np.array([mass], dtype=np.float64)
    x_ts = np.array([0.0], dtype=np.float64)
    return batch, mp_eval, masses, x_ts, float(v0)


# ---------------------------------------------------------------------------
# Generic physical-tau evaluation & high-precision mpmath oracle
# ---------------------------------------------------------------------------


def eval_orbit_physical_tau(
    coeff: np.ndarray,
    k_count: int,
    masses: np.ndarray,
    cmap: ChirpMap,
    beta: float,
    taus: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate x(tau), dx/dtau, d^2x/dtau^2, phi(tau), and G(phi(tau)) at arbitrary taus."""
    d = len(masses)
    c_mat = np.asarray(coeff, dtype=np.float64).reshape(k_count, d)
    omega = 2.0 * math.pi / beta
    taus_arr = np.asarray(taus, dtype=np.float64)
    # Use reflection symmetry for tau in [0, beta]
    half_beta = 0.5 * beta
    reflected = taus_arr > half_beta
    tau_fold = np.where(reflected, beta - taus_arr, taus_arr)
    sign = np.where(reflected, -1.0, 1.0)

    theta_fold = np.clip(omega * tau_fold, 0.0, math.pi)
    phi = cmap.forward(theta_fold)
    _, g, g_phi = cmap.inverse(phi)
    phi_dot = omega / g
    phi_ddot = -(omega * omega) * g_phi / (g * g * g)

    ks = np.arange(k_count, dtype=np.float64)
    k_phi = np.outer(phi, ks)
    cos_k = np.cos(k_phi)
    sin_k = -np.sin(k_phi) * ks[None, :]
    cos2_k = -cos_k * (ks * ks)[None, :]

    x = cos_k @ c_mat
    x_phi = sin_k @ c_mat
    x_phiphi = cos2_k @ c_mat

    dx_dtau = (sign * phi_dot)[:, None] * x_phi
    d2x_dtau2 = (phi_dot * phi_dot)[:, None] * x_phiphi + phi_ddot[:, None] * x_phi
    return x, dx_dtau, d2x_dtau2, phi, g


def eval_orbit_mpmath_point(
    coeff: np.ndarray,
    k_count: int,
    d: int,
    cmap: ChirpMap,
    beta: float,
    tau_val: mp.mpf,
) -> Tuple[List[mp.mpf], List[mp.mpf], List[mp.mpf], mp.mpf, mp.mpf]:
    """Evaluate x(tau), dx/dtau, d^2x/dtau^2 at a single mp.mpf tau in 50-digit mpmath."""
    beta_m = mp.mpf(repr(beta))
    omega_m = 2 * mp.pi / beta_m
    if tau_val > beta_m / 2:
        tau_fold = beta_m - tau_val
        sign = mp.mpf(-1)
    else:
        tau_fold = tau_val
        sign = mp.mpf(1)
    theta = omega_m * tau_fold
    phi, g, g_phi = cmap.forward_mp(theta)
    phi_dot = omega_m / g
    phi_ddot = -(omega_m * omega_m) * g_phi / (g * g * g)

    c_mat = np.asarray(coeff, dtype=np.float64).reshape(k_count, d)
    x = [mp.mpf(0) for _ in range(d)]
    x_phi = [mp.mpf(0) for _ in range(d)]
    x_phiphi = [mp.mpf(0) for _ in range(d)]
    for k in range(k_count):
        k_m = mp.mpf(k)
        ck = mp.cos(k_m * phi)
        sk = mp.sin(k_m * phi)
        for a in range(d):
            c_ka = mp.mpf(repr(float(c_mat[k, a])))
            x[a] += c_ka * ck
            x_phi[a] -= k_m * c_ka * sk
            x_phiphi[a] -= (k_m * k_m) * c_ka * ck

    dx_dtau = [sign * phi_dot * x_phi[a] for a in range(d)]
    d2x_dtau2 = [
        (phi_dot * phi_dot) * x_phiphi[a] + phi_ddot * x_phi[a] for a in range(d)
    ]
    return x, dx_dtau, d2x_dtau2, phi, g


def verify_physical_tau_kinematics_and_energy(
    coeff: np.ndarray,
    k_count: int,
    masses: np.ndarray,
    cmap: ChirpMap,
    beta: float,
    e_ts: float,
    batch_pes: BatchSurface,
    mp_pes: Optional[MpSurface] = None,
    dps: int = 50,
) -> Dict[str, float]:
    """Run independent physical-tau checks (a) and (b) on a generic chirped orbit."""
    mp.mp.dps = dps
    d = len(masses)
    omega = 2.0 * math.pi / beta

    # 1. Turning points tau = 0 and tau = beta / 2
    x_end, v_end, _, phi_end, _ = eval_orbit_physical_tau(
        coeff, k_count, masses, cmap, beta, np.array([0.0, 0.5 * beta, beta])
    )
    turning_vel_max = float(np.max(np.abs(v_end)))
    period_pos_gap = float(np.max(np.abs(x_end[0] - x_end[2])))

    # 2. Reflection symmetry on an independent physical-tau grid
    tau_probe = np.linspace(0.03 * beta, 0.47 * beta, 37)
    x_left, v_left, a_left, _, _ = eval_orbit_physical_tau(
        coeff, k_count, masses, cmap, beta, tau_probe
    )
    x_right, v_right, a_right, _, _ = eval_orbit_physical_tau(
        coeff, k_count, masses, cmap, beta, beta - tau_probe
    )
    sym_pos_gap = float(np.max(np.abs(x_left - x_right)))
    sym_vel_gap = float(np.max(np.abs(v_left + v_right)))
    sym_acc_gap = float(np.max(np.abs(a_left - a_right)))

    # 3. Map round-trip and high-precision mpmath finite-difference check at interior physical taus
    tau_star = cmap.theta_star / omega
    width_tau = (beta / (2.0 * math.pi)) * math.asin(
        min(0.99, cmap.sigma / max(math.sin(cmap.theta_star), 1.0e-12))
    )
    offsets = [-1.5, -0.7, -0.25, 0.0, 0.25, 0.7, 1.5]
    sample_taus = [
        min(max(tau_star + c * width_tau, 0.02 * beta), 0.48 * beta)
        for c in offsets
    ]
    h_fd = mp.mpf("1e-8") * mp.mpf(repr(max(min(width_tau, 0.05 * beta), 1.0e-6)))
    # 8th-order central finite-difference weights
    fd1_w = [
        (-4, mp.mpf(1) / 280),
        (-3, -mp.mpf(4) / 105),
        (-2, mp.mpf(1) / 5),
        (-1, -mp.mpf(4) / 5),
        (1, mp.mpf(4) / 5),
        (2, -mp.mpf(1) / 5),
        (3, mp.mpf(4) / 105),
        (4, -mp.mpf(1) / 280),
    ]
    fd2_w = [
        (-4, -mp.mpf(1) / 560),
        (-3, mp.mpf(8) / 315),
        (-2, -mp.mpf(1) / 5),
        (-1, mp.mpf(8) / 5),
        (0, -mp.mpf(205) / 72),
        (1, mp.mpf(8) / 5),
        (2, -mp.mpf(1) / 5),
        (3, mp.mpf(8) / 315),
        (4, -mp.mpf(1) / 560),
    ]

    max_f64_vs_mp_pos = 0.0
    max_f64_vs_mp_vel = 0.0
    max_mp_fd_vel_rel = 0.0
    max_mp_fd_acc_rel = 0.0

    f64_x, f64_v, f64_a, _, _ = eval_orbit_physical_tau(
        coeff, k_count, masses, cmap, beta, np.array(sample_taus)
    )
    for idx, t_flt in enumerate(sample_taus):
        t_mp = mp.mpf(repr(t_flt))
        xm, vm, am, _, _ = eval_orbit_mpmath_point(
            coeff, k_count, d, cmap, beta, t_mp
        )
        for a in range(d):
            max_f64_vs_mp_pos = max(
                max_f64_vs_mp_pos, abs(float(f64_x[idx, a]) - float(xm[a]))
            )
            vel_scale = max(abs(float(vm[a])), 1.0e-12)
            max_f64_vs_mp_vel = max(
                max_f64_vs_mp_vel,
                abs(float(f64_v[idx, a]) - float(vm[a])) / vel_scale,
            )

        stencil_x: Dict[int, List[mp.mpf]] = {0: xm}
        for s_idx in [-4, -3, -2, -1, 1, 2, 3, 4]:
            xs, _, _, _, _ = eval_orbit_mpmath_point(
                coeff, k_count, d, cmap, beta, t_mp + s_idx * h_fd
            )
            stencil_x[s_idx] = xs
        for a in range(d):
            v_fd = sum(w * stencil_x[s_idx][a] for s_idx, w in fd1_w) / h_fd
            a_fd = sum(w * stencil_x[s_idx][a] for s_idx, w in fd2_w) / (
                h_fd * h_fd
            )
            v_sc = max(abs(vm[a]), mp.mpf("1e-16"))
            a_sc = max(abs(am[a]), mp.mpf("1e-16"))
            max_mp_fd_vel_rel = max(
                max_mp_fd_vel_rel, float(abs(vm[a] - v_fd) / v_sc)
            )
            max_mp_fd_acc_rel = max(
                max_mp_fd_acc_rel, float(abs(am[a] - a_fd) / a_sc)
            )

    # 4. Physical-tau composite Gauss-Legendre integration for kinetic action,
    #    total action, Euclidean energy conservation, and Euler-Lagrange power bar.
    _, _, hess_ts = batch_pes(np.zeros((1, d), dtype=np.float64))
    w_ts = hess_ts[0] / np.sqrt(np.outer(masses, masses))
    evals_ts = np.linalg.eigvalsh(w_ts)
    omega_max = math.sqrt(max(float(np.max(np.abs(evals_ts))), 1.0 / (beta * beta)))
    h_max = math.pi / (2.0 * omega_max)
    n_left = max(8, int(math.ceil(tau_star / h_max)))
    n_right = max(8, int(math.ceil((0.5 * beta - tau_star) / h_max)))
    edges = np.concatenate(
        [
            np.linspace(0.0, tau_star, n_left + 1)[:-1],
            np.linspace(tau_star, 0.5 * beta, n_right + 1),
        ]
    )

    quad_results = {}
    for q_order in (16, 24):
        gl_u, gl_w = roots_legendre(q_order)
        tau_nodes_list = []
        tau_weights_list = []
        for p_idx in range(len(edges) - 1):
            t0, t1 = edges[p_idx], edges[p_idx + 1]
            half_h = 0.5 * (t1 - t0)
            mid_t = 0.5 * (t0 + t1)
            tau_nodes_list.append(mid_t + half_h * gl_u)
            tau_weights_list.append(half_h * gl_w)
        tau_nodes = np.concatenate(tau_nodes_list)
        tau_weights = np.concatenate(tau_weights_list)

        x_q, v_q, a_q, _, _ = eval_orbit_physical_tau(
            coeff, k_count, masses, cmap, beta, tau_nodes
        )
        en_q, grad_q, _ = batch_pes(x_q)
        kin_density = 0.5 * ((v_q * v_q) @ masses)
        b_tau = float(2.0 * np.sum(tau_weights * (2.0 * kin_density)))
        pot_tau = float(2.0 * np.sum(tau_weights * (en_q - e_ts)))
        s_tau = 0.5 * b_tau + pot_tau

        # Euclidean energy E(tau) = (1/2) sum_a m_a |dx_a/dtau|^2 - V(x(tau))
        e_euclid = kin_density - en_q
        e0_arr, _, _ = batch_pes(x_end[0:1])
        e_turn_0 = -float(e0_arr[0])
        e1_arr, _, _ = batch_pes(x_end[1:2])
        e_turn_half = -float(e1_arr[0])
        e_mean = float(2.0 * np.sum(tau_weights * e_euclid) / beta)
        energy_spread = float(np.max(np.abs(e_euclid - e_turn_0)))
        turning_energy_gap = abs(e_turn_0 - e_turn_half)

        # Euler-Lagrange residual r_EL(tau) = M d^2x/dtau^2 - grad V(x(tau))
        # and integrated power defect int_0^{beta/2} |<r_EL(tau), dx/dtau>| dtau
        el_res = a_q * masses[None, :] - grad_q
        power_defect = np.abs(np.sum(el_res * v_q, axis=1))
        el_power_bar = float(np.sum(tau_weights * power_defect))
        el_l2_norm = float(
            math.sqrt(
                2.0
                * np.sum(
                    tau_weights
                    * np.sum((el_res / np.sqrt(masses)[None, :]) ** 2, axis=1)
                )
            )
        )

        # Virial / Legendre identity: S_tau - B_tau - beta * (E_mean + e_ts) == 0
        virial_gap = abs(s_tau - b_tau + beta * (e_mean + e_ts))

        quad_results[q_order] = {
            "b_tau": b_tau,
            "s_tau": s_tau,
            "e_turn_0": e_turn_0,
            "e_turn_half": e_turn_half,
            "e_mean": e_mean,
            "energy_spread": energy_spread,
            "turning_energy_gap": turning_energy_gap,
            "el_power_bar": el_power_bar,
            "el_l2_norm": el_l2_norm,
            "virial_gap": virial_gap,
        }

    # Check native phi-grid values for direct comparison
    m_native = max(2 * k_count, 64)
    grid = ChirpGrid(cmap, beta, m_native)
    ks = np.arange(k_count, dtype=np.float64)
    c_mat = np.asarray(coeff, dtype=np.float64).reshape(k_count, d)
    path_phi = np.cos(np.outer(grid.phi, ks)) @ c_mat
    xphi_phi = (-np.sin(np.outer(grid.phi, ks)) * ks[None, :]) @ c_mat
    en_phi, _, _ = batch_pes(path_phi)
    b_phi = float(
        2.0 * np.sum((grid.weights * grid.rate) * ((xphi_phi * xphi_phi) @ masses))
    )
    s_phi = 0.5 * b_phi + float(
        2.0 * np.sum((grid.weights / grid.rate) * (en_phi - e_ts))
    )

    q24 = quad_results[24]
    q16 = quad_results[16]
    b_quad_bar = abs(q24["b_tau"] - q16["b_tau"])
    s_quad_bar = abs(q24["s_tau"] - q16["s_tau"])

    return {
        "turning_vel_max": turning_vel_max,
        "period_pos_gap": period_pos_gap,
        "sym_pos_gap": sym_pos_gap,
        "sym_vel_gap": sym_vel_gap,
        "sym_acc_gap": sym_acc_gap,
        "max_f64_vs_mp_pos": max_f64_vs_mp_pos,
        "max_f64_vs_mp_vel": max_f64_vs_mp_vel,
        "max_mp_fd_vel_rel": max_mp_fd_vel_rel,
        "max_mp_fd_acc_rel": max_mp_fd_acc_rel,
        "b_tau": q24["b_tau"],
        "b_phi": b_phi,
        "b_gap": abs(q24["b_tau"] - b_phi),
        "b_quad_bar": b_quad_bar,
        "s_tau": q24["s_tau"],
        "s_phi": s_phi,
        "s_gap": abs(q24["s_tau"] - s_phi),
        "s_quad_bar": s_quad_bar,
        "energy_spread": q24["energy_spread"],
        "turning_energy_gap": q24["turning_energy_gap"],
        "el_power_bar": q24["el_power_bar"],
        "el_l2_norm": q24["el_l2_norm"],
        "virial_gap": q24["virial_gap"],
        "n_panels": n_left + n_right,
    }


# ---------------------------------------------------------------------------
# Coercive Gauss-Legendre panel Fredholm DtN scorer in physical tau
# ---------------------------------------------------------------------------


def panel_dtn_blocks(
    tau_a: float,
    tau_b: float,
    q_order: int,
    w_nodes: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute (A_p, B_p, C_p, log_det_y_d) for [-d^2/dtau^2 + W(tau)] on [tau_a, tau_b].

    With q_order interior Lobatto bubbles phi_k(u) of degree k + 1 <= q_order + 1,
    w_nodes is sampled at n_quad = q_order + 2 Gauss-Legendre points so polynomials
    up to degree 2*q_order + 2 are integrated without aliasing. By the boundary
    Gel'fand-Yaglom identity Y_D(tau_b) = -B_p^{-1}, log|det Y_D(tau_b)| = -log|det B_p|.
    """
    h = tau_b - tau_a
    n_quad = w_nodes.shape[0]
    d = w_nodes.shape[1]
    u, weights = roots_legendre(n_quad)
    p_vals = np.zeros((q_order + 2, n_quad), dtype=np.float64)
    p_vals[0, :] = 1.0
    p_vals[1, :] = u
    for m in range(1, q_order + 1):
        p_vals[m + 1, :] = (
            (2 * m + 1) * u * p_vals[m, :] - m * p_vals[m - 1, :]
        ) / (m + 1)

    bubbles = np.zeros((q_order, n_quad), dtype=np.float64)
    for k in range(1, q_order + 1):
        bubbles[k - 1, :] = (p_vals[k + 1, :] - p_vals[k - 1, :]) / math.sqrt(
            2.0 * (2 * k + 1)
        )
    b0 = 0.5 * (1.0 - u)
    b1 = 0.5 * (1.0 + u)
    half_h = 0.5 * h

    d_mat = (2.0 / h) * np.eye(q_order * d, dtype=np.float64)
    w_weighted = (half_h * weights)[:, None, None] * w_nodes
    pot_int = np.einsum(
        "iq,jq,qab->iajb", bubbles, bubbles, w_weighted, optimize=True
    ).reshape(q_order * d, q_order * d)
    d_mat = d_mat + pot_int
    d_mat = 0.5 * (d_mat + d_mat.T)

    e0 = np.einsum(
        "iq,q,qab->iab", bubbles, b0, w_weighted, optimize=True
    ).reshape(q_order * d, d)
    e1 = np.einsum(
        "iq,q,qab->iab", bubbles, b1, w_weighted, optimize=True
    ).reshape(q_order * d, d)

    inv_h = (1.0 / h) * np.eye(d, dtype=np.float64)
    a0 = inv_h + np.einsum("q,qab->ab", b0 * b0, w_weighted, optimize=True)
    c0 = inv_h + np.einsum("q,qab->ab", b1 * b1, w_weighted, optimize=True)
    b0_blk = -inv_h + np.einsum("q,qab->ab", b0 * b1, w_weighted, optimize=True)

    evals_d, evecs_d = eigh(d_mat)
    if np.any(evals_d <= 0.0):
        raise RuntimeError(
            "Interior panel block D_p is not coercive (positive definite)"
        )
    inv_d_e0 = evecs_d @ ((evecs_d.T @ e0) / evals_d[:, None])
    inv_d_e1 = evecs_d @ ((evecs_d.T @ e1) / evals_d[:, None])

    a_p = 0.5 * (a0 - e0.T @ inv_d_e0 + (a0 - e0.T @ inv_d_e0).T)
    c_p = 0.5 * (c0 - e1.T @ inv_d_e1 + (c0 - e1.T @ inv_d_e1).T)
    b_p = b0_blk - e0.T @ inv_d_e1
    _, log_abs_det_b = np.linalg.slogdet(b_p)
    log_det_y_d = -float(log_abs_det_b)
    return a_p, b_p, c_p, log_det_y_d


def combine_two_panels(
    a1: np.ndarray,
    b1: np.ndarray,
    c1: np.ndarray,
    a2: np.ndarray,
    b2: np.ndarray,
    c2: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Eliminate shared interior boundary between two adjacent DtN panels."""
    m = 0.5 * ((c1 + a2) + (c1 + a2).T)
    evals, evecs = eigh(m)
    if np.any(evals <= 0.0):
        raise RuntimeError("Shared panel junction C_1 + A_2 is not positive definite")
    ld = float(np.sum(np.log(evals)))
    inv_m_b1t = evecs @ ((evecs.T @ b1.T) / evals[:, None])
    inv_m_b2 = evecs @ ((evecs.T @ b2) / evals[:, None])
    a_new = 0.5 * ((a1 - b1 @ inv_m_b1t) + (a1 - b1 @ inv_m_b1t).T)
    c_new = 0.5 * ((c2 - b2.T @ inv_m_b2) + (c2 - b2.T @ inv_m_b2).T)
    b_new = -b1 @ inv_m_b2
    return a_new, b_new, c_new, ld


def reduce_panel_chain(
    panels: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Reduce a coercive panel chain on a sub-interval to its endpoint DtN triple."""
    a, b, c, ld = panels[0]
    for a2, b2, c2, ld2 in panels[1:]:
        a, b, c, ld_mid = combine_two_panels(a, b, c, a2, b2, c2)
        ld += ld2 + ld_mid
    return a, b, c, ld


def orthonormal_complement(u0: np.ndarray) -> np.ndarray:
    """Return a d x (d - 1) matrix whose columns form an orthonormal complement of u0."""
    d = len(u0)
    if d == 1:
        return np.zeros((1, 0), dtype=np.float64)
    if d == 2:
        return np.array([[-u0[1]], [u0[0]]], dtype=np.float64)
    # Householder reflector mapping e_0 to u0
    v = u0.copy()
    sign = 1.0 if v[0] >= 0.0 else -1.0
    v[0] += sign
    v /= np.linalg.norm(v)
    q = np.eye(d, dtype=np.float64) - 2.0 * np.outer(v, v)
    return q[:, 1:]


def fredholm_panel_score(
    coeff: np.ndarray,
    k_count: int,
    masses: np.ndarray,
    cmap: ChirpMap,
    beta: float,
    action: float,
    b_int: float,
    batch_pes: BatchSurface,
    q_orders: Tuple[int, ...] = (18, 24),
    grad_inf_norm: float = 0.0,
) -> Dict[str, float]:
    """Sample native Hessians in physical tau and score the Fredholm prefactor via inward DtN reduction."""
    d = len(masses)
    inv_sqrt_m = 1.0 / np.sqrt(masses)
    mass_scale = np.outer(inv_sqrt_m, inv_sqrt_m)

    _, _, hess_ts = batch_pes(np.zeros((1, d), dtype=np.float64))
    w_ts = hess_ts[0] * mass_scale
    evals_ts = np.linalg.eigvalsh(w_ts)
    log_2sinh = float(
        np.sum(
            [
                math.log(2.0 * math.sinh(0.5 * beta * math.sqrt(val)))
                for val in evals_ts[1:]
            ]
        )
    )

    x_ends, _, _, _, _ = eval_orbit_physical_tau(
        coeff, k_count, masses, cmap, beta, np.array([0.0, 0.5 * beta])
    )
    _, _, h_ends = batch_pes(x_ends)
    highest = float(np.max(np.abs(evals_ts)))
    for i in range(2):
        ev = np.linalg.eigvalsh(h_ends[i] * mass_scale)
        highest = max(highest, float(np.max(np.abs(ev))))
    omega_max = math.sqrt(max(highest, 1.0 / (beta * beta)))
    h_max = math.pi / (2.0 * omega_max)
    omega = 2.0 * math.pi / beta
    tau_star = cmap.theta_star / omega
    n_left = max(4, int(math.ceil(tau_star / h_max)))
    n_right = max(4, int(math.ceil((0.5 * beta - tau_star) / h_max)))
    edges_l = np.linspace(0.0, tau_star, n_left + 1)
    edges_r = np.linspace(tau_star, 0.5 * beta, n_right + 1)
    n_panels = n_left + n_right

    _, v_star, _, _, _ = eval_orbit_physical_tau(
        coeff, k_count, masses, cmap, beta, np.array([tau_star])
    )
    psi_star = v_star[0] * np.sqrt(masses)
    psi_norm2_star = float(np.dot(psi_star, psi_star))
    u0 = psi_star / math.sqrt(psi_norm2_star)
    u_perp = orthonormal_complement(u0)

    raw_vals: List[float] = []
    lam_minus_vals: List[float] = []
    ld_dir_vals: List[float] = []
    ld_neu_vals: List[float] = []
    d00_raw_l_last = 0.0
    d00_raw_r_last = 0.0
    gauge_drift_last = 0.0

    for q_order in q_orders:
        n_quad = q_order + 2
        gl_u, _ = roots_legendre(n_quad)

        def build_chain(edges: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
            n_p = len(edges) - 1
            taus = np.empty((n_p, n_quad), dtype=np.float64)
            for i in range(n_p):
                taus[i, :] = 0.5 * (edges[i] + edges[i + 1]) + 0.5 * (
                    edges[i + 1] - edges[i]
                ) * gl_u
            x_f, _, _, _, _ = eval_orbit_physical_tau(
                coeff, k_count, masses, cmap, beta, taus.reshape(-1)
            )
            _, _, h_f = batch_pes(x_f)
            w_f = (h_f * mass_scale[None, :, :]).reshape(n_p, n_quad, d, d)
            chain = []
            for i in range(n_p):
                chain.append(
                    panel_dtn_blocks(
                        float(edges[i]), float(edges[i + 1]), q_order, w_f[i]
                    )
                )
            return chain

        a_l, b_l, c_l, ld_l = reduce_panel_chain(build_chain(edges_l))
        a_r, b_r, c_r, ld_r = reduce_panel_chain(build_chain(edges_r))

        m_d = 0.5 * ((c_l + a_r) + (c_l + a_r).T)
        if d > 1:
            md_perp = u_perp.T @ m_d @ u_perp
            _, ld_md_perp = np.linalg.slogdet(md_perp)
            ld_md_perp_f = float(ld_md_perp)
            til_u0 = u0 - (
                u_perp @ np.linalg.solve(md_perp, u_perp.T @ m_d @ u0)
            ).reshape(-1)
        else:
            ld_md_perp_f = 0.0
            til_u0 = u0.copy()

        ld_dir_primed = (
            ld_l
            + ld_r
            + ld_md_perp_f
            + math.log((0.5 * b_int) / psi_norm2_star)
        )

        _, ld_al = np.linalg.slogdet(a_l)
        _, ld_cr = np.linalg.slogdet(c_r)
        ld_ends = float(ld_al) + float(ld_cr)

        delta_l = 0.5 * (
            (b_l.T @ np.linalg.solve(a_l, b_l))
            + (b_l.T @ np.linalg.solve(a_l, b_l)).T
        )
        delta_r = 0.5 * (
            (b_r @ np.linalg.solve(c_r, b_r.T))
            + (b_r @ np.linalg.solve(c_r, b_r.T)).T
        )
        delta = delta_l + delta_r
        m_n = m_d - delta

        d00_raw_l = float(til_u0 @ delta_l @ til_u0)
        d00_raw_r = float(til_u0 @ delta_r @ til_u0)
        if not (d00_raw_l > 0.0 and d00_raw_r > 0.0):
            raise ChirpRefusal(
                "tail_sign",
                (
                    "turning-point Neumann tails are not positive: "
                    f"d00_L={d00_raw_l} d00_R={d00_raw_r}"
                ),
                {},
            )
        # Exact Schur sum. A pure tau* shift multiplies the two tails by
        # reciprocal factors; their sum is stationary only at d00_L = d00_R.
        d_00 = d00_raw_l + d00_raw_r
        geom = 2.0 * math.sqrt(d00_raw_l * d00_raw_r)
        gauge_drift = 0.5 * abs(math.log(d_00 / geom))
        d00_raw_l_last = d00_raw_l
        d00_raw_r_last = d00_raw_r
        gauge_drift_last = gauge_drift

        if d > 1:
            mn_perp = u_perp.T @ m_n @ u_perp
            _, ld_mn_perp = np.linalg.slogdet(mn_perp)
            ld_mn_perp_f = float(ld_mn_perp)
            d_0p = til_u0 @ delta @ u_perp
            schur_n = d_00 + float(d_0p @ np.linalg.solve(mn_perp, d_0p.T))
        else:
            ld_mn_perp_f = 0.0
            schur_n = d_00
        if not schur_n > 0.0:
            raise ChirpRefusal(
                "tail_sign",
                f"Neumann Schur complement is not positive: {schur_n}",
                {},
            )

        ld_neu = ld_l + ld_r + ld_ends + ld_mn_perp_f + math.log(schur_n)
        lam_minus = -schur_n * psi_norm2_star / (0.5 * b_int)
        raw = (
            -0.5 * (d * math.log(4.0) + ld_dir_primed + ld_neu)
            + 1.0 * math.log(beta)
        )
        raw_vals.append(raw)
        lam_minus_vals.append(lam_minus)
        ld_dir_vals.append(ld_dir_primed)
        ld_neu_vals.append(ld_neu)

    quad_bar = abs(raw_vals[-1] - raw_vals[-2]) if len(raw_vals) >= 2 else 0.0
    m_nodes = max(2 * k_count, 64) + 1
    eps = float(np.finfo(np.float64).eps)
    action_round_bar = m_nodes * eps * (abs(action) + abs(b_int))
    dtn_round_bar = (
        n_panels * d * eps * (abs(ld_dir_vals[-1]) + abs(ld_neu_vals[-1]))
    )
    res_bar = math.sqrt(beta) * grad_inf_norm
    # Residual of an inexact tau* centre: the ln-kappa shift between the
    # arithmetic Schur sum and the equal-tail value.
    rate_bar = quad_bar + action_round_bar + dtn_round_bar + res_bar + gauge_drift_last

    phase = 0.5 * math.log(2.0 * math.pi * b_int)
    ln_kappa = -action + phase + raw_vals[-1] + log_2sinh
    return {
        "ln_kappa": ln_kappa,
        "raw_log_det": raw_vals[-1],
        "ld_dir_primed": ld_dir_vals[-1],
        "ld_neu": ld_neu_vals[-1],
        "phase": phase,
        "log_2sinh": log_2sinh,
        "lam_minus": lam_minus_vals[-1],
        "quad_bar": quad_bar,
        "action_round_bar": action_round_bar,
        "dtn_round_bar": dtn_round_bar,
        "rate_bar": rate_bar,
        "n_panels": n_panels,
        "d00_raw_l": d00_raw_l_last,
        "d00_raw_r": d00_raw_r_last,
        "gauge_drift": gauge_drift_last,
        "tau_star": tau_star,
    }


# ---------------------------------------------------------------------------
# Standalone chirped pseudo-arclength continuation solver & CLI
# ---------------------------------------------------------------------------


def cosine_coefficients(samples: np.ndarray, k_count: int, m: int) -> np.ndarray:
    j = np.arange(m + 1, dtype=np.float64)
    phi = math.pi * j / m
    ks = np.arange(k_count, dtype=np.float64)
    cos_mat = np.cos(np.outer(ks, phi))
    w = np.full(m + 1, 2.0 / m, dtype=np.float64)
    w[0] *= 0.5
    w[m] *= 0.5
    out = (cos_mat * w[None, :]) @ samples
    out[0, :] *= 0.5
    return out.reshape(-1)


def evaluate_chirp(
    coeff: np.ndarray,
    k_count: int,
    masses: np.ndarray,
    grid: ChirpGrid,
    e_ts: float,
    pes_batch: BatchSurface,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    float,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    d = len(masses)
    ks = np.arange(k_count, dtype=np.float64)
    cos_mat = np.cos(np.outer(grid.phi, ks))
    sin_mat = -np.sin(np.outer(grid.phi, ks)) * ks
    c_mat = coeff.reshape(k_count, d)
    path = cos_mat @ c_mat
    xphi = sin_mat @ c_mat
    energy, grad, hess = pes_batch(path)
    tau_w = grid.weights / grid.rate
    vel2 = (xphi * xphi) @ masses
    b_int = float(2.0 * np.sum((grid.weights * grid.rate) * vel2))
    pot_int = float(2.0 * np.sum(tau_w * (energy - e_ts)))
    action = 0.5 * b_int + pot_int
    k_node = (grid.weights * grid.rate)[:, None] * (xphi * masses[None, :])
    v_node = tau_w[:, None] * grad
    kin = (2.0 * (sin_mat.T @ k_node)).reshape(-1)
    pot = (2.0 * (cos_mat.T @ v_node)).reshape(-1)
    return (
        path,
        xphi,
        energy,
        grad,
        hess,
        action,
        b_int,
        pot + kin,
        pot - kin,
        cos_mat,
        sin_mat,
    )


def assemble_jacobian(
    k_count: int,
    masses: np.ndarray,
    grid: ChirpGrid,
    cos_mat: np.ndarray,
    sin_mat: np.ndarray,
    hess: np.ndarray,
) -> np.ndarray:
    d = len(masses)
    tau_w = grid.weights / grid.rate
    k_w = grid.weights * grid.rate
    k_blk = 2.0 * (sin_mat.T * k_w[None, :]) @ sin_mat
    jac = np.kron(k_blk, np.diag(masses))
    w_hess = tau_w[:, None, None] * hess
    pot_jac = 2.0 * np.einsum(
        "tk,tl,tab->kalb", cos_mat, cos_mat, w_hess, optimize=True
    ).reshape(k_count * d, k_count * d)
    return jac + pot_jac


def fitted_map(
    coeff: np.ndarray, k_count: int, masses: np.ndarray, grid: ChirpGrid
) -> ChirpMap:
    d = len(masses)
    ks = np.arange(k_count, dtype=np.float64)
    sin_mat = -np.sin(np.outer(grid.phi, ks)) * ks
    xphi = sin_mat @ coeff.reshape(k_count, d)
    density = (xphi * xphi) @ masses
    rho = density * (grid.rate * grid.rate)
    dtau = grid.weights / grid.rate
    zeroth = float(np.sum(rho * dtau))
    first = float(np.sum(rho * grid.tau * dtau))
    second = float(np.sum(rho * rho * dtau))
    centre = first / zeroth
    width = zeroth * zeroth / second
    omega = 2.0 * math.pi / grid.beta
    theta_star = omega * centre
    sigma = math.sin(theta_star) * math.sin(omega * width)
    return ChirpMap(theta_star, sigma)


def reproject(
    coeff: np.ndarray,
    k_count: int,
    d: int,
    old_map: ChirpMap,
    new_grid: ChirpGrid,
) -> np.ndarray:
    ks = np.arange(k_count, dtype=np.float64)
    old_phi = old_map.forward(new_grid.theta)
    path = np.cos(np.outer(old_phi, ks)) @ coeff.reshape(k_count, d)
    return cosine_coefficients(path, k_count, new_grid.m)


def cosine_tail_fraction(
    coeff: np.ndarray, k_count: int, masses: np.ndarray
) -> float:
    d = len(masses)
    c = coeff.reshape(k_count, d)
    ks = np.arange(k_count, dtype=np.float64)
    e_k = (ks * ks) * ((c * c) @ masses)
    tot = float(np.sum(e_k[1:]))
    return float(np.sum(e_k[(3 * k_count) // 4 :]) / tot) if tot > 0.0 else 0.0


def decay_fitted_map(
    coeff: np.ndarray, k_count: int, masses: np.ndarray, grid: ChirpGrid
) -> ChirpMap:
    moment = fitted_map(coeff, k_count, masses, grid)
    d = len(masses)
    moment_grid = ChirpGrid(moment, grid.beta, grid.m)
    best_score = cosine_tail_fraction(
        reproject(coeff, k_count, d, grid.map, moment_grid), k_count, masses
    )
    best = moment
    for factor in [0.5, 0.75, 1.5, 2.0]:
        cand = ChirpMap(moment.theta_star, factor * moment.sigma)
        cgrid = ChirpGrid(cand, grid.beta, grid.m)
        score = cosine_tail_fraction(
            reproject(coeff, k_count, d, grid.map, cgrid), k_count, masses
        )
        if score < best_score:
            best = cand
            best_score = score
    return best


def dealias_m(k_count: int) -> int:
    return max(2 * k_count, 64)


def scaled_vec(v: np.ndarray, k_count: int, masses: np.ndarray) -> np.ndarray:
    return (v.reshape(k_count, len(masses)) / np.sqrt(masses)[None, :]).reshape(-1)


def weighted_vec(c: np.ndarray, k_count: int, masses: np.ndarray) -> np.ndarray:
    return (c.reshape(k_count, len(masses)) * np.sqrt(masses)[None, :]).reshape(-1)


def metric_dot(
    a: np.ndarray, b: np.ndarray, k_count: int, d: int, omega_b: float
) -> float:
    w = np.full(k_count, 0.5 * omega_b, dtype=np.float64)
    w[0] = omega_b
    return float(np.sum(w[:, None] * a.reshape(k_count, d) * b.reshape(k_count, d)))


class ChirpRefusal(RuntimeError):
    """Typed stop for the chirped continuation. `partial` holds finished betas."""

    def __init__(self, kind: str, message: str, partial: dict) -> None:
        super().__init__(message)
        self.kind = kind
        self.partial = partial


def kinetic_centre_and_grad(
    coeff: np.ndarray, k_count: int, masses: np.ndarray, cmap: ChirpMap, beta: float
) -> Tuple[float, np.ndarray]:
    """Kinetic-density centre and its derivative in the mass-weighted coefficient metric."""
    grid = ChirpGrid(cmap, beta, dealias_m(k_count))
    d = len(masses)
    ks = np.arange(k_count, dtype=np.float64)
    sin_mat = -np.sin(np.outer(grid.phi, ks)) * ks
    xphi = sin_mat @ coeff.reshape(k_count, d)
    density = (xphi * xphi) @ masses
    rw = grid.rate * grid.weights
    z_density = rw * density
    zeroth = float(np.sum(z_density))
    if not zeroth > 0.0:
        raise ChirpRefusal(
            "tau_gauge", "kinetic density vanished while centering tau*", {}
        )
    first = float(np.sum(z_density * grid.tau))
    weighted_x = (2.0 * rw)[:, None] * xphi * masses[None, :]
    grad_z = sin_mat.T @ weighted_x
    grad_f = sin_mat.T @ (weighted_x * grid.tau[:, None])
    grad_c = (grad_f * zeroth - grad_z * first) / (zeroth * zeroth)
    grad_q = (grad_c / np.sqrt(masses)[None, :]).reshape(-1)
    return first / zeroth, grad_q


def turning_frequency(pes_batch: BatchSurface, masses: np.ndarray, x: np.ndarray) -> float:
    """Smallest positive mass-weighted curvature frequency at one configuration."""
    _, _, hess = pes_batch(np.asarray(x, dtype=np.float64).reshape(1, -1))
    w = hess[0] / np.sqrt(np.outer(masses, masses))
    ev = np.linalg.eigvalsh(w)
    positive = ev[ev > 0.0]
    if positive.size == 0:
        raise ChirpRefusal(
            "tau_gauge", "a turning point has no positive curvature", {}
        )
    return math.sqrt(float(positive[0]))


def shift_kink(
    coeff: np.ndarray,
    k_count: int,
    masses: np.ndarray,
    old_map: ChirpMap,
    beta: float,
    tau_from: float,
    tau_to: float,
) -> Tuple[np.ndarray, ChirpMap]:
    """Move the kinetic centre from tau_from to tau_to with endpoints held fixed.

    The time warp is piecewise linear. It does not impose well symmetry: tau_to
    is whatever the tail balance asks for, and the chirp width is the physical
    width of the orbit being shifted.
    """
    half = 0.5 * beta
    if not (0.0 < tau_from < half and 0.0 < tau_to < half):
        raise ChirpRefusal("tau_gauge", "tau* is outside (0, beta/2)", {})
    omega = 2.0 * math.pi / beta
    new_theta = omega * tau_to
    sin_old = math.sin(old_map.theta_star)
    if not abs(sin_old) > 0.0:
        raise ChirpRefusal("tau_gauge", "the chirp centre has a vanishing sine", {})
    new_sigma = math.sin(new_theta) * (old_map.sigma / sin_old)
    if not new_sigma > 0.0:
        raise ChirpRefusal("tau_gauge", "centred chirp sigma is not positive", {})
    new_map = ChirpMap(new_theta, new_sigma)
    new_grid = ChirpGrid(new_map, beta, dealias_m(k_count))
    tau_old = np.empty_like(new_grid.tau)
    left = new_grid.tau <= tau_to
    tau_old[left] = new_grid.tau[left] * (tau_from / tau_to)
    slope = (half - tau_from) / (half - tau_to)
    tau_old[~left] = tau_from + (new_grid.tau[~left] - tau_to) * slope
    x, _, _, _, _ = eval_orbit_physical_tau(
        coeff, k_count, masses, old_map, beta, tau_old
    )
    return cosine_coefficients(x, k_count, new_grid.m), new_map


def polish_centred(
    coeff: np.ndarray,
    k_count: int,
    masses: np.ndarray,
    cmap: ChirpMap,
    beta: float,
    e_ts: float,
    pes_batch: BatchSurface,
    tol: float,
    tau_target: float,
) -> Tuple[np.ndarray, float, float, float]:
    """Fixed-beta Newton with the kinetic centre held at tau_target."""
    d = len(masses)
    n = k_count * d
    cur = coeff.copy()
    target = tol / math.sqrt(float(n))
    centre_tol = beta * float(np.finfo(np.float64).eps)
    action = 0.0
    b_int = 0.0
    g = 0.0
    path = cur.reshape(k_count, d)
    grid = ChirpGrid(cmap, beta, dealias_m(k_count))
    best: Optional[Tuple[float, np.ndarray, np.ndarray, float, float, ChirpGrid]] = None
    prev_g: Optional[float] = None
    for _ in range(25):
        grid = ChirpGrid(cmap, beta, dealias_m(k_count))
        (
            path,
            _,
            _,
            _,
            hess,
            action,
            b_int,
            res,
            _,
            cos_mat,
            sin_mat,
        ) = evaluate_chirp(cur, k_count, masses, grid, e_ts, pes_batch)
        rq = scaled_vec(res, k_count, masses)
        g = float(np.max(np.abs(rq)))
        centre, grad_q = kinetic_centre_and_grad(cur, k_count, masses, cmap, beta)
        centre_err = tau_target - centre
        grad_norm = math.sqrt(float(np.dot(grad_q, grad_q)))
        if not grad_norm > 0.0:
            raise ChirpRefusal("tau_gauge", "tau* constraint gradient vanished", {})
        centre_ok = abs(centre_err) <= centre_tol
        if centre_ok and (best is None or g < best[0]):
            best = (g, cur.copy(), path.copy(), float(action), float(b_int), grid)
        # Keep iterating while the residual is still falling. The tau* mode is
        # flat, so the first iterate under the continuation tolerance is not
        # the polished orbit.
        if centre_ok and g <= target and prev_g is not None and not g < prev_g:
            break
        prev_g = g
        jac_c = assemble_jacobian(k_count, masses, grid, cos_mat, sin_mat, hess)
        inv_sqrt_m = np.tile(1.0 / np.sqrt(masses), k_count)
        jac_q = (jac_c * inv_sqrt_m[:, None]) * inv_sqrt_m[None, :]
        grad_n = grad_q / grad_norm
        aug = np.zeros((n + 1, n + 1), dtype=np.float64)
        aug[:n, :n] = jac_q
        aug[:n, n] = grad_n
        aug[n, :n] = grad_n
        rhs = np.zeros(n + 1, dtype=np.float64)
        rhs[:n] = -rq
        rhs[n] = centre_err / grad_norm
        try:
            sol = np.linalg.solve(aug, rhs)
        except np.linalg.LinAlgError as err:
            raise ChirpRefusal(
                "tau_gauge", f"centred Newton matrix was singular: {err}", {}
            ) from err
        step = sol[:n]
        if not np.all(np.isfinite(step)):
            raise ChirpRefusal("tau_gauge", "centred Newton step was not finite", {})
        cur = cur + scaled_vec(step, k_count, masses)
    if best is None or not best[0] <= target:
        raise ChirpRefusal(
            "tau_gauge",
            "centred Newton did not meet the residual and tau* constraints",
            {},
        )
    g, _, path, action, b_int, grid = best
    final = cosine_coefficients(path, k_count, grid.m)
    return final, float(action), float(b_int), g


def center_tau_star(
    coeff: np.ndarray,
    k_count: int,
    masses: np.ndarray,
    cmap: ChirpMap,
    beta: float,
    e_ts: float,
    pes_batch: BatchSurface,
    tol: float,
    action: float,
    b_int: float,
    grad_inf: float,
) -> Tuple[np.ndarray, ChirpMap, float, float, float]:
    """Solve for the tau* at which the turning-point tails are equal.

    The unknown is the kink location. Nothing here sets that location to
    beta/4 or kills Fourier parities.
    """
    half = 0.5 * beta
    tau_kink, _ = kinetic_centre_and_grad(coeff, k_count, masses, cmap, beta)
    if not (0.0 < tau_kink < half):
        raise ChirpRefusal("tau_gauge", "kinetic centre is outside (0, beta/2)", {})

    def placed(
        tau_target: float,
    ) -> Tuple[float, float, float, Tuple[np.ndarray, ChirpMap, float, float, float]]:
        shifted, new_map = shift_kink(
            coeff, k_count, masses, cmap, beta, tau_kink, tau_target
        )
        final, act, bint, g = polish_centred(
            shifted, k_count, masses, new_map, beta, e_ts, pes_batch, tol, tau_target
        )
        fred = fredholm_panel_score(
            final,
            k_count,
            masses,
            new_map,
            beta,
            act,
            bint,
            pes_batch,
            q_orders=(24,),
            grad_inf_norm=g,
        )
        imbalance = math.log(fred["d00_raw_l"]) - math.log(fred["d00_raw_r"])
        state = (final, new_map, act, bint, g)
        round_bar = fred["action_round_bar"] + fred["dtn_round_bar"]
        print(
            f"CENTER beta={fmt(beta)} tau_star={fmt(tau_target)} "
            f"imbalance={fmt(imbalance)} gauge_drift={fmt(fred['gauge_drift'])} "
            f"d00_l={fmt(fred['d00_raw_l'])} d00_r={fmt(fred['d00_raw_r'])}"
        )
        return imbalance, round_bar, fred["gauge_drift"], state

    probe = fredholm_panel_score(
        coeff,
        k_count,
        masses,
        cmap,
        beta,
        action,
        b_int,
        pes_batch,
        q_orders=(24,),
        grad_inf_norm=grad_inf,
    )
    probe_bar = probe["action_round_bar"] + probe["dtn_round_bar"]
    if probe["gauge_drift"] <= probe_bar:
        return coeff, cmap, action, b_int, grad_inf

    x_ends, _, _, _, _ = eval_orbit_physical_tau(
        coeff, k_count, masses, cmap, beta, np.array([0.0, half])
    )
    omega_l = turning_frequency(pes_batch, masses, x_ends[0])
    omega_r = turning_frequency(pes_batch, masses, x_ends[1])
    f0 = math.log(probe["d00_raw_l"]) - math.log(probe["d00_raw_r"])
    tau_seed = tau_kink + f0 / (2.0 * (omega_l + omega_r))
    if not (0.0 < tau_seed < half):
        raise ChirpRefusal(
            "tau_gauge", "the first tau* estimate left (0, beta/2)", {}
        )

    samples = []
    f_a, bar_a, drift_a, state_a = placed(tau_kink)
    samples.append((tau_kink, f_a, drift_a, bar_a, state_a))
    if drift_a <= bar_a:
        return state_a
    f_b, bar_b, drift_b, state_b = placed(tau_seed)
    samples.append((tau_seed, f_b, drift_b, bar_b, state_b))
    if drift_b <= bar_b:
        return state_b

    tau_a, tau_b = tau_kink, tau_seed
    eps_tau = beta * float(np.finfo(np.float64).eps)
    while True:
        if f_a == f_b:
            raise ChirpRefusal("tau_gauge", "tau* secant saw a flat imbalance", {})
        tau_next = tau_b - f_b * (tau_b - tau_a) / (f_b - f_a)
        if not (0.0 < tau_next < half):
            if f_a * f_b < 0.0:
                tau_next = 0.5 * (tau_a + tau_b)
            else:
                raise ChirpRefusal(
                    "tau_gauge",
                    "tau* left (0, beta/2) before the tails balanced",
                    {},
                )
        if any(abs(tau_next - item[0]) <= eps_tau for item in samples):
            best = min(samples, key=lambda item: abs(item[1]))
            return best[4]
        f_n, bar_n, drift_n, state_n = placed(tau_next)
        samples.append((tau_next, f_n, drift_n, bar_n, state_n))
        if drift_n <= bar_n or abs(tau_next - tau_b) <= eps_tau:
            return state_n
        if f_a * f_n <= 0.0:
            tau_b, f_b, state_b = tau_next, f_n, state_n
        elif f_b * f_n <= 0.0:
            tau_a, f_a, state_a = tau_next, f_n, state_n
        elif abs(f_n) < min(abs(f_a), abs(f_b)):
            if abs(f_a) >= abs(f_b):
                tau_a, f_a, state_a = tau_next, f_n, state_n
            else:
                tau_b, f_b, state_b = tau_next, f_n, state_n
        else:
            best = min(samples, key=lambda item: abs(item[1]))
            return best[4]


def solve_chirped_branch(
    pes_batch: BatchSurface,
    masses: np.ndarray,
    x_ts: np.ndarray,
    betas_target: List[float],
    k0: int = 3,
    tol: float = 5.0e-8,
) -> Dict[float, Tuple[np.ndarray, int, ChirpMap, ChirpGrid, float, float, float]]:
    d = len(masses)
    e_ts_arr, _, hess_ts = pes_batch(np.asarray(x_ts, dtype=np.float64)[None, :])
    e_ts = float(e_ts_arr[0])
    w_ts = hess_ts[0] / np.sqrt(np.outer(masses, masses))
    evals, evecs = np.linalg.eigh(w_ts)
    omega_b = math.sqrt(-evals[0])
    lam_c = math.log(2.0 * math.pi / omega_b)

    k_count = k0
    cmap = ChirpMap(0.5 * math.pi, math.sin(2.0 * math.pi / 3.0))
    coeff = np.zeros(k_count * d, dtype=np.float64)
    coeff[:d] = x_ts
    lam = lam_c

    mode = evecs[:, 0] / np.sqrt(masses)
    m0 = dealias_m(k_count)
    grid0 = ChirpGrid(cmap, 2.0 * math.pi, m0)
    null_c = cosine_coefficients(np.outer(np.cos(grid0.tau), mode), k_count, m0)
    null_q = weighted_vec(null_c, k_count, masses)
    tan_q = null_q / math.sqrt(metric_dot(null_q, null_q, k_count, d, omega_b))
    tan_lam = 0.0

    results: Dict[
        float, Tuple[np.ndarray, int, ChirpMap, ChirpGrid, float, float, float]
    ] = {}
    radius = 0.35
    for beta_target in betas_target:
        lam_target = math.log(beta_target)
        while True:
            terminal = tan_lam > 0.0 and lam + radius * tan_lam >= lam_target
            step = (lam_target - lam) / tan_lam if terminal else radius
            cur_coeff = coeff + step * scaled_vec(tan_q, k_count, masses)
            cur_lam = lam_target if terminal else lam + step * tan_lam
            target = tol / math.sqrt(k_count * d) if terminal else tol
            accepted = True
            alias_prev: Optional[float] = None
            while True:
                converged = False
                for it in range(25):
                    grid = ChirpGrid(
                        cmap, math.exp(cur_lam), dealias_m(k_count)
                    )
                    (
                        path,
                        _,
                        _,
                        _,
                        hess,
                        action,
                        b_int,
                        res,
                        res_lam,
                        cos_mat,
                        sin_mat,
                    ) = evaluate_chirp(
                        cur_coeff, k_count, masses, grid, e_ts, pes_batch
                    )
                    rq = scaled_vec(res, k_count, masses)
                    rq_lam = scaled_vec(res_lam, k_count, masses)
                    g = float(np.max(np.abs(rq)))
                    if g <= target and (terminal or it >= 1):
                        converged = True
                        break
                    jac_c = assemble_jacobian(
                        k_count, masses, grid, cos_mat, sin_mat, hess
                    )
                    inv_sqrt_m = np.tile(1.0 / np.sqrt(masses), k_count)
                    jac_q = (jac_c * inv_sqrt_m[:, None]) * inv_sqrt_m[None, :]
                    if terminal:
                        dq = np.linalg.solve(jac_q, -rq)
                        dlam = 0.0
                    else:
                        dq_from = weighted_vec(
                            cur_coeff - coeff, k_count, masses
                        )
                        n_arc = (
                            metric_dot(dq_from, tan_q, k_count, d, omega_b)
                            + (cur_lam - lam) * tan_lam
                            - step
                        )
                        w_row = np.full(
                            (k_count, d), 0.5 * omega_b, dtype=np.float64
                        )
                        w_row[0, :] = omega_b
                        n_dim = k_count * d
                        aug = np.zeros((n_dim + 1, n_dim + 1), dtype=np.float64)
                        aug[:n_dim, :n_dim] = jac_q
                        aug[:n_dim, n_dim] = rq_lam
                        aug[n_dim, :n_dim] = (w_row.reshape(-1)) * tan_q
                        aug[n_dim, n_dim] = tan_lam
                        rhs = np.zeros(n_dim + 1, dtype=np.float64)
                        rhs[:n_dim] = -rq
                        rhs[n_dim] = -n_arc
                        sol = np.linalg.solve(aug, rhs)
                        dq, dlam = sol[:n_dim], float(sol[n_dim])
                    cur_coeff = cur_coeff + scaled_vec(dq, k_count, masses)
                    cur_lam = cur_lam + dlam
                if not converged:
                    accepted = False
                    break
                k_new = 2 * k_count
                lifted = np.zeros(k_new * d, dtype=np.float64)
                lifted[: k_count * d] = cur_coeff
                fine_grid = ChirpGrid(
                    cmap, math.exp(cur_lam), dealias_m(k_new)
                )
                _, _, _, _, _, _, _, r_fine, _, _, _ = evaluate_chirp(
                    lifted, k_new, masses, fine_grid, e_ts, pes_batch
                )
                rq_fine = scaled_vec(r_fine, k_new, masses)
                rq_coarse = np.zeros(k_new * d, dtype=np.float64)
                rq_coarse[: k_count * d] = rq
                alias = float(np.max(np.abs(rq_fine - rq_coarse)))
                if alias <= target:
                    break
                if alias_prev is not None and not alias < alias_prev:
                    raise ChirpRefusal(
                        "cosine_doubling",
                        (
                            "cosine doubling did not reduce the aliasing residual "
                            f"at beta {beta_target}: {alias} versus {alias_prev}"
                        ),
                        results,
                    )
                alias_prev = alias
                old_c = np.zeros(k_new * d, dtype=np.float64)
                old_c[: k_count * d] = coeff
                coeff = old_c
                old_tq = np.zeros(k_new * d, dtype=np.float64)
                old_tq[: k_count * d] = tan_q
                tan_q = old_tq
                k_count = k_new
                cur_coeff = lifted
                if terminal:
                    target = tol / math.sqrt(k_count * d)
            if not accepted:
                radius *= 0.5
                if not radius > tol:
                    raise ChirpRefusal(
                        "trust_radius",
                        (
                            "chirp continuation trust radius fell through the residual "
                            f"tolerance {tol} at beta {beta_target}"
                        ),
                        results,
                    )
                continue
            if terminal:
                final_coeff = cosine_coefficients(path, k_count, grid.m)
                (
                    centered_coeff,
                    centered_map,
                    centered_action,
                    centered_b,
                    centered_g,
                ) = center_tau_star(
                    final_coeff,
                    k_count,
                    masses,
                    cmap,
                    math.exp(cur_lam),
                    e_ts,
                    pes_batch,
                    tol,
                    action,
                    b_int,
                    g,
                )
                centered_grid = ChirpGrid(
                    centered_map, math.exp(cur_lam), dealias_m(k_count)
                )
                results[beta_target] = (
                    centered_coeff.copy(),
                    k_count,
                    centered_map,
                    centered_grid,
                    centered_action,
                    centered_b,
                    centered_g,
                )
            new_map = decay_fitted_map(cur_coeff, k_count, masses, grid)
            new_grid = ChirpGrid(
                new_map, math.exp(cur_lam), dealias_m(k_count)
            )
            cur_coeff = reproject(cur_coeff, k_count, d, cmap, new_grid)
            coeff_rep = reproject(coeff, k_count, d, cmap, new_grid)
            tan_c_rep = reproject(
                scaled_vec(tan_q, k_count, masses), k_count, d, cmap, new_grid
            )
            tan_q_rep = weighted_vec(tan_c_rep, k_count, masses)
            cmap = new_map
            sec_q = weighted_vec(cur_coeff - coeff_rep, k_count, masses)
            sec_lam = cur_lam - lam
            sec_norm = math.sqrt(
                metric_dot(sec_q, sec_q, k_count, d, omega_b)
                + sec_lam * sec_lam
            )
            sec_q /= sec_norm
            sec_lam /= sec_norm
            if (
                metric_dot(sec_q, tan_q_rep, k_count, d, omega_b)
                + sec_lam * tan_lam
                < 0.0
            ):
                sec_q = -sec_q
                sec_lam = -sec_lam
            coeff, lam, tan_q, tan_lam = cur_coeff, cur_lam, sec_q, sec_lam
            radius = min(radius * 1.4, 0.55)
            if terminal:
                break
    return results


# 150 K and 100 K are not rows of the GY summary. 50/20/10 K are read from it.
LANE_REFEREES_WITHOUT_SUMMARY: Dict[float, str] = {
    150.0: "1114.3970945219859",
    100.0: "2150.6218435445658",
}
CSV_SCORED_KELVIN = (50.0, 20.0, 10.0)


def load_gy_summary() -> Dict[float, Tuple[str, float]]:
    """`(ln_kappa text, total_conv_est)` from the GY summary, keyed by temperature."""
    rows: Dict[float, Tuple[str, float]] = {}
    if not REFEREE_CSV.exists():
        return rows
    with REFEREE_CSV.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows[float(row["temperature_K"])] = (
                row["ln_kappa"].strip(),
                float(row["total_conv_est"]),
            )
    return rows


def scored_referee(
    t_k: float, summary: Dict[float, Tuple[str, float]]
) -> Optional[str]:
    """Referee text for a scored temperature. 5 K stays unscored."""
    lane = LANE_REFEREES_WITHOUT_SUMMARY.get(t_k)
    if lane is not None:
        return lane
    if t_k in CSV_SCORED_KELVIN:
        found = summary.get(t_k)
        if found is None:
            raise ChirpRefusal(
                "route_unavailable",
                f"proton GY summary has no ln_kappa for {t_k} K",
                {},
            )
        return found[0]
    return None


def resolve_surface(
    name: str, param: float = 1.0
) -> Tuple[BatchSurface, MpSurface, np.ndarray, np.ndarray, float]:
    key = name.lower()
    if key in ("coupled_well", "proton"):
        return make_coupled_well(param)
    if key in ("double_well", "doublewell"):
        return make_double_well()
    if key == "eckart":
        return make_eckart()
    if key in ("cbe", "cbepes", "hch4", "h+ch4"):
        raise ChirpRefusal(
            "route_unavailable",
            "the physical-tau oracle has no CbePes evaluator; "
            "H+CH4 is scored by cold_ln_kappa on CbePes",
            {},
        )
    raise ChirpRefusal("route_unavailable", f"unknown surface {name}", {})


def energy_identity_holds(spread: float, power_bar: float) -> bool:
    slack = float(np.finfo(np.float64).eps) * (abs(spread) + abs(power_bar))
    return spread <= power_bar + slack


def fmt(value: float) -> str:
    return format(value, ".17g")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--orbit-file",
        type=Path,
        default=None,
        help="Optional JSON file containing a chirped orbit exported from Rust",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write full oracle report as JSON",
    )
    parser.add_argument(
        "--temperatures",
        type=str,
        default="150,100,50,20,10,5",
        help="Comma-separated proton temperatures in kelvin. 5 is unscored.",
    )
    parser.add_argument(
        "--extra-surfaces",
        action="store_true",
        help="Also run the 1D double well and Eckart checks",
    )
    args = parser.parse_args()

    if args.orbit_file is not None:
        payload = json.loads(args.orbit_file.read_text(encoding="utf-8"))
        surface_name = payload.get("surface", "coupled_well")
        try:
            coupling = float(payload.get("coupling", 1.0))
            batch_pes, mp_pes, masses_default, _, e_ts_default = resolve_surface(
                surface_name, coupling
            )
        except ChirpRefusal as refusal:
            print(f"ROW status={refusal.kind} detail={refusal}")
            sys.exit(2)
        coeff = np.asarray(payload["coeff"], dtype=np.float64)
        k_count = int(payload["k_count"])
        masses = np.asarray(
            payload.get("masses", masses_default.tolist()), dtype=np.float64
        )
        cmap = ChirpMap(float(payload["theta_star"]), float(payload["sigma"]))
        beta = float(payload["beta"])
        e_ts = float(payload.get("e_ts", e_ts_default))
        action = float(payload["action"])
        b_int = float(payload["b_int"])
        grad_inf_norm = float(payload.get("grad_inf_norm", 0.0))

        kin_energy = verify_physical_tau_kinematics_and_energy(
            coeff, k_count, masses, cmap, beta, e_ts, batch_pes, mp_pes
        )
        fred = fredholm_panel_score(
            coeff,
            k_count,
            masses,
            cmap,
            beta,
            action,
            b_int,
            batch_pes,
            grad_inf_norm=grad_inf_norm,
        )
        out = {
            "surface": surface_name,
            "kinematics_and_energy": kin_energy,
            "fredholm": fred,
            "rust_action": action,
            "rust_b_int": b_int,
            "action_gap": abs(kin_energy["s_tau"] - action),
            "b_gap_vs_rust": abs(kin_energy["b_tau"] - b_int),
        }
        if args.output_json is not None:
            args.output_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
        print(
            "ROW status=orbit "
            f"s_tau={fmt(kin_energy['s_tau'])} rust_action={fmt(action)} "
            f"action_gap={fmt(out['action_gap'])} "
            f"b_tau={fmt(kin_energy['b_tau'])} rust_b_int={fmt(b_int)} "
            f"b_gap_vs_rust={fmt(out['b_gap_vs_rust'])} "
            f"ln_kappa={fmt(fred['ln_kappa'])} oracle_bar={fmt(fred['rate_bar'])} "
            f"gauge_drift={fmt(fred['gauge_drift'])} "
            f"d00_raw_l={fmt(fred['d00_raw_l'])} d00_raw_r={fmt(fred['d00_raw_r'])} "
            f"n_panels={fred['n_panels']} k_count={k_count}"
        )
        if "cold_ln_kappa" in payload and "cold_bar" in payload:
            cold_ln = float(payload["cold_ln_kappa"])
            cold_bar = float(payload["cold_bar"])
            rate_gap = abs(fred["ln_kappa"] - cold_ln)
            summed = fred["rate_bar"] + cold_bar
            print(
                "ROW status=same_orbit "
                f"physical_ln_kappa={fmt(fred['ln_kappa'])} "
                f"cold_ln_kappa={fmt(cold_ln)} gap={fmt(rate_gap)} "
                f"oracle_bar={fmt(fred['rate_bar'])} cold_bar={fmt(cold_bar)} "
                f"summed_bar={fmt(summed)} contained={rate_gap <= summed} "
                f"action_gap={fmt(out['action_gap'])} "
                f"b_gap_vs_rust={fmt(out['b_gap_vs_rust'])}"
            )
        return

    summary = load_gy_summary()
    temps_k = [float(part) for part in args.temperatures.split(",") if part.strip()]
    betas = [beta_from_kelvin(pre_codata_kelvin(t)) for t in temps_k]
    batch_pes, mp_pes, masses, x_ts, e_ts = make_coupled_well(1.0)
    refusal: Optional[ChirpRefusal] = None
    try:
        orbits = solve_chirped_branch(batch_pes, masses, x_ts, betas)
    except ChirpRefusal as err:
        orbits = err.partial
        refusal = err
        print(f"REFUSAL kind={err.kind} detail={err}")

    report_rows = []
    failed = refusal is not None
    print(
        "=== Proton (CoupledWell 2D) Chirp Physical-Tau Oracle & Fredholm Referee Table ==="
    )
    for t_k, beta in zip(temps_k, betas):
        if beta not in orbits:
            kind = refusal.kind if refusal is not None else "missing"
            print(
                f"ROW temperature_K={fmt(t_k)} status=not_solved kind={kind} "
                "gap=unscored summed_bar=unscored"
            )
            failed = True
            continue
        coeff, k_count, cmap, _, action, b_int, grad_inf = orbits[beta]
        kin = verify_physical_tau_kinematics_and_energy(
            coeff, k_count, masses, cmap, beta, e_ts, batch_pes, mp_pes
        )
        fred = fredholm_panel_score(
            coeff,
            k_count,
            masses,
            cmap,
            beta,
            action,
            b_int,
            batch_pes,
            grad_inf_norm=grad_inf,
        )
        energy_ok = energy_identity_holds(kin["energy_spread"], kin["el_power_bar"])
        if not energy_ok:
            failed = True
        row = {
            "temperature_K": t_k,
            "beta": beta,
            "k_count": k_count,
            "dealias_m": dealias_m(k_count),
            "theta_star": cmap.theta_star,
            "sigma": cmap.sigma,
            "n_panels": fred["n_panels"],
            "ln_kappa": fred["ln_kappa"],
            "oracle_bar": fred["rate_bar"],
            "lam_minus": fred["lam_minus"],
            "b_tau": kin["b_tau"],
            "b_phi": kin["b_phi"],
            "b_gap": kin["b_gap"],
            "s_tau": kin["s_tau"],
            "s_phi": kin["s_phi"],
            "s_gap": kin["s_gap"],
            "phi_action": action,
            "phi_b_int": b_int,
            "action_gap_vs_solver": abs(kin["s_tau"] - action),
            "b_gap_vs_solver": abs(kin["b_tau"] - b_int),
            "energy_spread": kin["energy_spread"],
            "el_power_bar": kin["el_power_bar"],
            "energy_identity": energy_ok,
            "max_mp_fd_vel_rel": kin["max_mp_fd_vel_rel"],
            "max_mp_fd_acc_rel": kin["max_mp_fd_acc_rel"],
            "d00_raw_l": fred["d00_raw_l"],
            "d00_raw_r": fred["d00_raw_r"],
            "gauge_drift": fred["gauge_drift"],
            "tau_star": fred["tau_star"],
            "turning_vel_max": kin["turning_vel_max"],
            "sym_pos_gap": kin["sym_pos_gap"],
            "sym_vel_gap": kin["sym_vel_gap"],
        }
        referee_text = scored_referee(t_k, summary)
        if referee_text is None:
            row["status"] = "unscored"
            row["gap"] = None
            row["referee_ln_kappa"] = None
            row["referee_bar"] = None
            row["summed_bar"] = None
            row["contained"] = None
            print(
                f"ROW temperature_K={fmt(t_k)} status=unscored "
                f"ln_kappa={fmt(fred['ln_kappa'])} oracle_bar={fmt(fred['rate_bar'])} "
                f"gap=unscored summed_bar=unscored "
                f"k_count={k_count} dealias_m={dealias_m(k_count)} "
                f"n_panels={fred['n_panels']} lam_minus={fmt(fred['lam_minus'])} "
                f"b_tau={fmt(kin['b_tau'])} b_phi={fmt(kin['b_phi'])} "
                f"b_gap={fmt(kin['b_gap'])} s_tau={fmt(kin['s_tau'])} "
                f"s_phi={fmt(kin['s_phi'])} s_gap={fmt(kin['s_gap'])} "
                f"phi_action={fmt(action)} phi_b_int={fmt(b_int)} "
                f"action_gap_vs_solver={fmt(row['action_gap_vs_solver'])} "
                f"b_gap_vs_solver={fmt(row['b_gap_vs_solver'])} "
                f"energy_spread={fmt(kin['energy_spread'])} "
                f"el_power_bar={fmt(kin['el_power_bar'])} energy_identity={energy_ok} "
            f"d00_raw_l={fmt(fred['d00_raw_l'])} d00_raw_r={fmt(fred['d00_raw_r'])} "
            f"gauge_drift={fmt(fred['gauge_drift'])} tau_star={fmt(fred['tau_star'])} "
                f"max_mp_fd_vel_rel={fmt(kin['max_mp_fd_vel_rel'])} "
                f"max_mp_fd_acc_rel={fmt(kin['max_mp_fd_acc_rel'])}"
            )
        else:
            referee = float(referee_text)
            gap = abs(fred["ln_kappa"] - referee)
            found = summary.get(t_k)
            referee_bar = None if found is None else found[1]
            if referee_bar is None:
                summed_bar = fred["rate_bar"]
                referee_bar_text = "absent"
            else:
                summed_bar = fred["rate_bar"] + referee_bar
                referee_bar_text = fmt(referee_bar)
            contained = gap <= summed_bar
            if not contained:
                failed = True
            row.update(
                {
                    "status": "scored",
                    "referee_ln_kappa": referee_text,
                    "gap": gap,
                    "referee_bar": referee_bar,
                    "summed_bar": summed_bar,
                    "contained": contained,
                }
            )
            print(
                f"ROW temperature_K={fmt(t_k)} status=scored "
                f"ln_kappa={fmt(fred['ln_kappa'])} referee={referee_text} "
                f"gap={fmt(gap)} oracle_bar={fmt(fred['rate_bar'])} "
                f"referee_bar={referee_bar_text} summed_bar={fmt(summed_bar)} "
                f"contained={contained} "
                f"k_count={k_count} dealias_m={dealias_m(k_count)} "
                f"n_panels={fred['n_panels']} lam_minus={fmt(fred['lam_minus'])} "
                f"b_tau={fmt(kin['b_tau'])} b_phi={fmt(kin['b_phi'])} "
                f"b_gap={fmt(kin['b_gap'])} s_tau={fmt(kin['s_tau'])} "
                f"s_phi={fmt(kin['s_phi'])} s_gap={fmt(kin['s_gap'])} "
                f"phi_action={fmt(action)} phi_b_int={fmt(b_int)} "
                f"action_gap_vs_solver={fmt(row['action_gap_vs_solver'])} "
                f"b_gap_vs_solver={fmt(row['b_gap_vs_solver'])} "
                f"energy_spread={fmt(kin['energy_spread'])} "
                f"el_power_bar={fmt(kin['el_power_bar'])} energy_identity={energy_ok} "
            f"d00_raw_l={fmt(fred['d00_raw_l'])} d00_raw_r={fmt(fred['d00_raw_r'])} "
            f"gauge_drift={fmt(fred['gauge_drift'])} tau_star={fmt(fred['tau_star'])} "
                f"max_mp_fd_vel_rel={fmt(kin['max_mp_fd_vel_rel'])} "
                f"max_mp_fd_acc_rel={fmt(kin['max_mp_fd_acc_rel'])}"
            )
        report_rows.append(row)

    extra_surfaces = {}
    if args.extra_surfaces:
        for s_name, s_beta in [("double_well", 8000.0), ("eckart", 1200.0)]:
            b_pes, m_pes, s_masses, s_xts, s_ets = resolve_surface(s_name)
            try:
                s_orbits = solve_chirped_branch(b_pes, s_masses, s_xts, [s_beta])
            except ChirpRefusal as err:
                print(f"ROW surface={s_name} status={err.kind} detail={err}")
                extra_surfaces[s_name] = {"status": err.kind, "detail": str(err)}
                continue
            s_coeff, s_k, s_cmap, _, s_act, s_bint, s_grad = s_orbits[s_beta]
            s_kin = verify_physical_tau_kinematics_and_energy(
                s_coeff, s_k, s_masses, s_cmap, s_beta, s_ets, b_pes, m_pes
            )
            s_fred = fredholm_panel_score(
                s_coeff,
                s_k,
                s_masses,
                s_cmap,
                s_beta,
                s_act,
                s_bint,
                b_pes,
                grad_inf_norm=s_grad,
            )
            energy_ok = energy_identity_holds(
                s_kin["energy_spread"], s_kin["el_power_bar"]
            )
            extra_surfaces[s_name] = {
                "beta": s_beta,
                "k_count": s_k,
                "ln_kappa": s_fred["ln_kappa"],
                "rate_bar": s_fred["rate_bar"],
                "lam_minus": s_fred["lam_minus"],
                "energy_spread": s_kin["energy_spread"],
                "el_power_bar": s_kin["el_power_bar"],
                "energy_identity": energy_ok,
                "b_gap": s_kin["b_gap"],
            }
            print(
                f"ROW surface={s_name} status=unscored beta={fmt(s_beta)} "
                f"k_count={s_k} ln_kappa={fmt(s_fred['ln_kappa'])} "
                f"oracle_bar={fmt(s_fred['rate_bar'])} "
                f"energy_spread={fmt(s_kin['energy_spread'])} "
                f"el_power_bar={fmt(s_kin['el_power_bar'])} energy_identity={energy_ok}"
            )

    if args.output_json is not None:
        args.output_json.write_text(
            json.dumps(
                {
                    "proton_ladder": report_rows,
                    "extra_surfaces": extra_surfaces,
                    "refusal": None
                    if refusal is None
                    else {"kind": refusal.kind, "detail": str(refusal)},
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    if failed:
        sys.exit(2)


if __name__ == "__main__":
    main()

