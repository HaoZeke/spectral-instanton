#!/usr/bin/env python3
"""Collinear H + H2 instanton rates on LSTH, spectral arm against i-PI.

Both arms call potlibc surface ``h3lsth``.
Masses are 1.00794 u.
The value is the IUPAC hydrogen standard atomic weight before 2009.
The protium mass is a different number.
The energy zero is the separated H + H2 asymptote.
The reactant partition function is the usual separated-reactant product.
That product is an H atom times H2, divided by the H2 symmetry number 2.
H2 contributes translation and a classical linear rotation.
One quantum vibration is included as well.
Neither arm multiplies by a count of equivalent transition states.
i-PI 3.3.1 has no linear acoustic-sum-rule implementation.
The optimizer uses the crystal sum rule.
The rate uses eqs. 4, 6a, 8, 9 and 11 from JPCL 7, 4374 (2016).
A temperature passes when both ladders are complete.
The absolute ln k gap is at most the sum of the two bars.
The spectral bar is the maximum of the mean certified bar and the sample
standard deviation of at least six repeats.
The i-PI bar is a bead-doubling step with two guarded endpoints.
The first endpoints are 64 beads and 128 beads.
Both must pass the dropped-mode guard.
The guard compares the absolute value with ``ZERO_CM``.
An imaginary dropped mode is negative.
A refused 64-bead endpoint extends the ladder by one doubling.
A refused 128-bead endpoint extends the ladder by one doubling.
The next endpoints are 128 beads and 256 beads.
A refused 256-bead endpoint stops the ladder.
The ladder records success 0.
A passing 256-bead endpoint can extend the ladder to 512 beads.
The last endpoints are 256 beads and 512 beads.
The compared rate is the upper endpoint.
A ladder with no guarded step records an empty bar and success 0.
Rungs outside the bar still drop six modes.
Those rungs record the signed dropped frequency and skip the guard.
``H3IPI_EXTRA_TEMPS`` names opt-in temperatures.
An incomplete opt-in ladder records success 0.
The process exit follows the two required temperatures.
``comparison.csv`` has one row per temperature.
``temperature_K`` is the temperature in kelvin.
``ln_k_spectral`` is the spectral ln k.
``spectral_bar`` is the larger of the mean certified bar and the log kappa
sample deviation.
``ln_k_ipi`` is the i-PI ln k at the compared rung.
``ipi_bar`` is the absolute ln k change across the guarded step.
``full_beads`` is the bead count of the compared rung.
``delta`` is the spectral ln k minus the i-PI ln k.
``combined_bar`` is the sum of the two bars.
``success`` is 1 for a complete ladder inside the combined bar.
``spectral_forces`` is the median spectral gradient count, setup included.
``spectral_hvps`` is the median spectral Hessian-vector count, setup included.
``spectral_wall_s`` is the median spectral wall time in seconds.
``ipi_forces`` is the compared-rung driver count.
``ipi_wall_s`` is the compared-rung wall time in seconds.
``ladder_forces`` is the driver count summed over finished rungs.
``ladder_wall_s`` is the wall time summed over finished rungs.
``bar_lo_beads`` is the lower endpoint of the guarded step.
``bar_lo_dropped_cm`` is the signed loudest dropped mode there.
``bar_hi_dropped_cm`` is that mode at the compared rung.
``kept_cm`` is the signed quietest kept mode at the compared rung.
An incomplete ladder fills only ``temperature_K``, ``spectral_bar``,
``success`` and the three spectral cost columns.
An incomplete ladder sets ``success`` to 0.
A finished ladder writes the same row when the compared rung has no kept
mode or no driver count.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

BOHR_TO_ANGSTROM = 0.529177210903
HARTREE_TO_EV = 27.211386245988
EV_TO_HARTREE = 1.0 / HARTREE_TO_EV
KB_HARTREE = 3.1668115634556e-6
AMU = 1822.8885
# IUPAC hydrogen standard atomic weight before 2009, 1.00794 u.
# The current standard is an interval with conventional value 1.008.
# Rust H_MASS and the i-PI element table use 1.00794 u.
MASS_U = 1.00794
MASS = MASS_U * AMU
ENERGY_SHIFT = -8.029885090188316e-11
HALF_BEADS = (8, 16, 32, 64)
TEMPERATURES = (310.295696, 258.579747)
OPTIONAL_TEMPERATURE = 206.86
REPEATS = 6
ZERO_CM = 30.0

# i-PI 3.3.1 pin.
# The package name on PyPI is ipi.
IPI_VERSION = "3.3.1"


def _installed_ipi_version():
    from ipi import __version__

    return __version__


def require_ipi_version():
    """The rate reads i-PI 3.3.1 restart arrays and spring Hessians."""
    try:
        found = _installed_ipi_version()
    except ImportError as error:
        raise SystemExit(f"i-PI {IPI_VERSION} is required: {error}")
    if found != IPI_VERSION:
        raise SystemExit(f"i-PI {IPI_VERSION} is required, found {found}")


def _ipi():
    from ipi.engine.motion.instanton import SpringMapper
    from ipi.engine.simulation import Simulation
    from ipi.utils.instools import red2comp
    from ipi.utils.units import Constants, unit_to_internal

    return SpringMapper, Simulation, red2comp, Constants, unit_to_internal


def kelvin_to_au():
    """Spectral k_B.

    i-PI's own kelvin factor differs in the sixth digit.
    The i-PI input is the spectral k_B T in hartree.
    i-PI applies that value directly.
    """
    return KB_HARTREE


class _Config(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("atom_count", ctypes.c_uint64),
        ("surface_id", ctypes.c_char * 128),
    ]


class Surface:
    """potlibc engine.

    Positions are in bohr.
    Energy is in hartree.
    The gradient is in hartree per bohr.
    """

    def __init__(self, engine, surface="h3lsth"):
        self.lib = ctypes.CDLL(engine)
        self.lib.rgpot_engine_create.restype = ctypes.c_void_p
        self.lib.rgpot_engine_create.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.lib.rgpot_engine_force.restype = ctypes.c_int
        self.lib.rgpot_engine_force.argtypes = [
            ctypes.c_void_p,
            ctypes.c_long,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self.lib.rgpot_engine_destroy.argtypes = [ctypes.c_void_p]
        cfg = _Config()
        cfg.magic = 0x504F544C
        cfg.size = ctypes.sizeof(_Config)
        cfg.version = 2
        cfg.reserved = 0
        cfg.atom_count = 0
        cfg.surface_id = surface.encode()
        err = ctypes.create_string_buffer(1024)
        self.pot = self.lib.rgpot_engine_create(
            ctypes.byref(cfg), ctypes.sizeof(cfg), err, len(err)
        )
        if not self.pot:
            raise SystemExit(err.value.decode())
        self.z = (ctypes.c_int * 3)(1, 1, 1)
        self.box = (ctypes.c_double * 9)(80, 0, 0, 0, 80, 0, 0, 0, 80)
        self.calls = 0

    def gradient(self, bohr):
        pos = (ctypes.c_double * 9)(*[value * BOHR_TO_ANGSTROM for value in bohr])
        forces = (ctypes.c_double * 9)()
        energy = ctypes.c_double()
        variance = ctypes.c_double()
        rc = self.lib.rgpot_engine_force(
            self.pot,
            3,
            pos,
            self.z,
            forces,
            ctypes.byref(energy),
            ctypes.byref(variance),
            self.box,
            None,
            None,
        )
        if rc != 0:
            raise SystemExit(f"potlibc force returned {rc}")
        self.calls += 1
        grad = [-forces[i] * BOHR_TO_ANGSTROM * EV_TO_HARTREE for i in range(9)]
        return energy.value * EV_TO_HARTREE, np.array(grad)

    def hessian(self, bohr, step=1e-5):
        size = len(bohr)
        columns = []
        for axis in range(size):
            plus = np.array(bohr, dtype=float)
            minus = np.array(bohr, dtype=float)
            plus[axis] += step
            minus[axis] -= step
            _, g_plus = self.gradient(plus)
            _, g_minus = self.gradient(minus)
            columns.append((g_plus - g_minus) / (2.0 * step))
        matrix = np.stack(columns, axis=1)
        return 0.5 * (matrix + matrix.T)

    def close(self):
        self.lib.rgpot_engine_destroy(self.pot)


def _bisect(lo, hi, slope):
    f_lo = slope(lo)
    f_hi = slope(hi)
    if f_lo * f_hi >= 0.0:
        raise SystemExit("bisect was not bracketed")
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        f_mid = slope(mid)
        if f_lo * f_mid <= 0.0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return 0.5 * (lo + hi)


def characterize(engine):
    """Saddle bond, H + H2 asymptote, H2 frequency and both linear inertias."""
    surface = Surface(engine)

    def saddle_slope(bond):
        _, grad = surface.gradient([-bond, 0.0, 0.0, 0.0, 0.0, 0.0, bond, 0.0, 0.0])
        return -grad[0] + grad[6]

    bond = _bisect(1.40, 2.20, saddle_slope)
    saddle = np.array([-bond, 0.0, 0.0, 0.0, 0.0, 0.0, bond, 0.0, 0.0])
    e_ts, _ = surface.gradient(saddle)
    h_ts = surface.hessian(saddle)

    def h2_slope(bond_h2):
        # Atom 1 sits at the H2 bond.
        # Atom 2 sits at 60 bohr.
        geom = [0.0, 0.0, 0.0, bond_h2, 0.0, 0.0, 60.0, 0.0, 0.0]
        _, grad = surface.gradient(geom)
        return grad[3]

    bond_h2 = _bisect(1.20, 1.70, h2_slope)
    reactant_geom = np.array([0.0, 0.0, 0.0, bond_h2, 0.0, 0.0, 60.0, 0.0, 0.0])
    e_r, _ = surface.gradient(reactant_geom)
    h_r = surface.hessian(reactant_geom)
    surface.close()

    omega_ts = _stable_frequencies(h_ts, 5)
    omega_h2 = _h2_frequency(h_r)
    info = {
        "bond_ts": bond,
        "bond_h2": bond_h2,
        "E_ts": e_ts - e_r,
        "E_raw_ts": e_ts,
        "E_raw_r": e_r,
        "I_ts": _linear_inertia(saddle),
        "I_h2": 0.5 * MASS * bond_h2 * bond_h2,
        "omega_ts": omega_ts,
        "omega_h2": omega_h2,
        "M_ts": 3.0 * MASS,
        "hessian_ts": h_ts,
        "saddle": saddle,
        "calls": surface.calls,
    }
    return info


def _mass_weighted_frequencies(hessian):
    scale = np.full(hessian.shape[0], MASS)
    weighted = hessian / np.sqrt(np.outer(scale, scale))
    values = np.linalg.eigvalsh(0.5 * (weighted + weighted.T))
    return np.sign(values) * np.sqrt(np.abs(values))


def _stable_frequencies(hessian, rigid):
    freq = _mass_weighted_frequencies(hessian)
    order = np.argsort(np.abs(freq))
    kept = freq[order[rigid:]]
    stable = np.sort(kept[kept > 0.0])
    return stable


def _h2_frequency(hessian):
    freq = _mass_weighted_frequencies(hessian)
    positive = np.sort(freq[freq > 0.0])
    if positive.size < 1:
        raise SystemExit("the separated H2 geometry has no vibrational frequency")
    return float(positive[-1])


def _linear_inertia(geometry):
    """Nonzero principal moment of a linear, equal-mass geometry in bohr."""
    coords = np.asarray(geometry, dtype=float).reshape(-1, 3)
    com = coords.mean(axis=0)
    rel = coords - com
    inertia = np.zeros((3, 3))
    for row in rel:
        inertia += MASS * ((np.dot(row, row) * np.eye(3)) - np.outer(row, row))
    moments = np.linalg.eigvalsh(0.5 * (inertia + inertia.T))
    nonzero = moments[moments > 1e-8]
    if nonzero.size != 2:
        raise SystemExit(f"expected two nonzero moments, found {moments}")
    if abs(nonzero[0] - nonzero[1]) / nonzero[1] > 1e-8:
        raise SystemExit(f"linear moments differ: {nonzero}")
    return float(nonzero[0])


def ln_q_reactant(beta, info):
    ln_h = 1.5 * math.log(MASS / (2.0 * math.pi * beta))
    ln_h2_trans = 1.5 * math.log((2.0 * MASS) / (2.0 * math.pi * beta))
    ln_h2_rot = math.log(2.0 * info["I_h2"] / beta)
    ln_h2_vib = -math.log(2.0 * math.sinh(0.5 * beta * info["omega_h2"]))
    # The H2 symmetry number is 2.
    # The transition-state rotor uses symmetry number 1.
    return ln_h + ln_h2_trans + ln_h2_rot + ln_h2_vib - math.log(2.0)


def ln_k_tst(beta, info):
    """Continuum quantum-harmonic TST rate, already divided by Q_r.

    The vibrational product is the reciprocal of the stable-mode ``2 sinh``
    factor inside the spectral ``log_kappa``.
    """
    ln_prefac = -math.log(2.0 * math.pi * beta)
    ln_trans = 1.5 * math.log(info["M_ts"] / (2.0 * math.pi * beta))
    ln_rot = math.log(2.0 * info["I_ts"] / beta)
    ln_vib = 0.0
    for omega in info["omega_ts"]:
        ln_vib -= math.log(2.0 * math.sinh(0.5 * beta * float(omega)))
    return (
        ln_prefac
        + ln_trans
        + ln_rot
        + ln_vib
        - ln_q_reactant(beta, info)
        - beta * info["E_ts"]
    )


def ln_k_spectral(log_kappa, temperature, info):
    beta = 1.0 / (KB_HARTREE * temperature)
    return float(log_kappa) + ln_k_tst(beta, info)


def _polymer_inertia(q, masses_dof):
    """Eq. 5 of Beyer et al., J. Phys. Chem. Lett. 7, 4374 (2016)."""
    frames = np.asarray(q, dtype=float)
    nbeads, ndof = frames.shape
    atoms = ndof // 3
    coords = frames.reshape(nbeads * atoms, 3)
    mass_atom = masses_dof.reshape(nbeads, atoms, 3)[:, :, 0].reshape(-1)
    com = np.sum(coords * mass_atom[:, None], axis=0) / np.sum(mass_atom)
    inertia = np.zeros((3, 3))
    for xyz, mass in zip(coords, mass_atom):
        rel = xyz - com
        inertia += mass * ((np.dot(rel, rel) * np.eye(3)) - np.outer(rel, rel))
    moments = np.sort(np.linalg.eigvalsh(0.5 * (inertia + inertia.T)))
    return moments


class DroppedModeError(RuntimeError):
    """A mode dropped as a rigid zero sits at or above ``ZERO_CM``."""


def require_rigid_zeros(zero_cm):
    """A bar endpoint refuses a dropped mode at or above ``ZERO_CM``.

    ``zero_cm`` is signed.
    An imaginary mode is negative.
    The refusal uses the absolute value.
    A NaN frequency is refused.
    """
    if not abs(zero_cm) < ZERO_CM:
        raise DroppedModeError(
            f"zero_cm {zero_cm:.6f} cm^-1 is not below ZERO_CM {ZERO_CM:g}"
        )
    return zero_cm


def dropped_and_kept_cm(rest_cm, dropped):
    """Signed loudest dropped mode and signed quietest kept mode in cm^-1.

    ``rest_cm`` excludes the imaginary instanton mode.
    ``dropped`` indexes the six modes dropped as zeros.
    The kept mode is empty when nothing is kept.
    """
    rest_cm = np.asarray(rest_cm, dtype=float)
    dropped_cm = rest_cm[dropped]
    zero_cm = float(dropped_cm[int(np.argmax(np.abs(dropped_cm)))])
    kept_cm_values = np.delete(rest_cm, dropped)
    if kept_cm_values.size:
        kept_cm = float(kept_cm_values[int(np.argmin(np.abs(kept_cm_values)))])
    else:
        kept_cm = ""
    return zero_cm, kept_cm


def instanton_ln_k(restart, info):
    """Absolute ln k from a finished i-PI rate restart.

    Q_trans follows eq. 4 of the 2016 paper.
    Q_rot follows eq. 6a, with no symmetry number.
    Q_vib follows eq. 11.
    The product keeps the imaginary mode as an absolute value.
    It drops five rigid zeros and one cyclic zero.
    The action is eq. 9 and the prefactor is eq. 8.
    Each atom contributes its mass once.
    The bead array stores that mass on every Cartesian component.
    """
    SpringMapper, Simulation, red2comp, _, _ = _ipi()
    with open(restart) as handle:
        simulation = Simulation.load_from_xml(
            handle, custom_verbosity="quiet", request_banner=False, read_only=True
        )
    motion = simulation.syslist[0].motion
    beads = motion.beads
    n_half = int(beads.nbeads)
    natoms = int(beads.natoms)
    hessian = np.array(motion.optarrays["hessian"], dtype=float)
    pots = np.array(motion.optarrays["old_u"], dtype=float).reshape(-1)
    shift = float(np.array(motion.optarrays["energy_shift"]).reshape(-1)[0])
    q_half = np.array(beads.q, dtype=float)
    q_half, pots, hessian, shift = _prefer_final(
        restart, n_half, q_half, pots, hessian, shift
    )
    temperature = float(simulation.syslist[0].ensemble.temp)
    h0 = red2comp(hessian, n_half, natoms)
    q_full, nbeads, physical = _double(q_half, n_half, natoms, h0)
    m3_half = np.array(beads.m3, dtype=float)
    m3 = np.concatenate((m3_half, m3_half), axis=0)
    omega2 = (temperature * nbeads) ** 2
    spring = SpringMapper.spring_hessian(
        natoms, nbeads, m3_half[0], omega2, mode="full"
    )
    full = physical + spring
    scale = m3.reshape(-1)
    weighted = full / np.sqrt(np.outer(scale, scale))
    values = np.linalg.eigvalsh(0.5 * (weighted + weighted.T))
    freq = np.sign(values) * np.sqrt(np.abs(values))
    cm = freq / _cm_to_au(1.0)
    order = np.argsort(values)
    freq = freq[order]
    cm = cm[order]
    negative = [w for w in freq if w < -_cm_to_au(ZERO_CM)]
    if len(negative) < 1:
        return {
            "ok": False,
            "reason": "no imaginary mode",
            "cm": cm[:12].tolist(),
            "nbeads": nbeads,
        }
    zeros = [w for w in freq if abs(w) <= _cm_to_au(ZERO_CM) and w >= -1e-8]
    # The most negative entry is the imaginary mode.
    # Six further modes are the rigid zeros and the cyclic zero.
    rest = freq[1:]
    smallest = np.argsort(np.abs(rest))[:6]
    zero_modes = rest[smallest]
    zero_cm, kept_cm = dropped_and_kept_cm(cm[1:], smallest)
    drop = set(int(i) for i in smallest)
    kept = [float(w) for i, w in enumerate(rest) if i not in drop]
    kept.append(abs(float(freq[0])))
    beta = 1.0 / temperature
    beta_n = beta / nbeads
    ln_q_vib = 0.0
    for eta in kept:
        ln_q_vib -= math.log(beta_n * abs(eta))
    moments = _polymer_inertia(q_full, m3)
    nonzero = moments[moments > 1e-6]
    if nonzero.size < 2:
        return {
            "ok": False,
            "reason": f"inertia moments {moments.tolist()}",
            "cm": cm[:12].tolist(),
            "nbeads": nbeads,
        }
    i_b = float(np.sqrt(nonzero[-1] * nonzero[-2]))
    # Eq. 6a.
    # I_B is one nonzero principal moment of the whole polymer.
    ln_q_rot = math.log(2.0 * i_b / beta_n)
    molecular_mass = float(np.sum(m3_half[0][0::3]))
    # Eq. 4.
    # beta_N is beta / N, so the factor carries N**3.
    ln_q_trans = 1.5 * math.log(
        (nbeads * molecular_mass) / (2.0 * math.pi * beta_n)
    )
    b_n = _cyclic_bn(q_full, m3)
    spring_energy = _cyclic_spring(q_full, m3, omega2)
    potential = 2.0 * float(np.sum(pots)) - nbeads * shift
    action = beta_n * (potential + spring_energy)
    ln_prefac = -math.log(beta_n) + 0.5 * math.log(b_n / (2.0 * math.pi * beta_n))
    ln_rate_qr = ln_prefac + ln_q_trans + ln_q_rot + ln_q_vib - action
    ln_k = ln_rate_qr - ln_q_reactant(beta, info)
    return {
        "ok": True,
        "ln_k": ln_k,
        "action": action,
        "b_n": b_n,
        "nbeads": nbeads,
        "zero_cm": zero_cm,
        "kept_cm": kept_cm,
        "cm": cm[:12].tolist(),
        "i_b": i_b,
        "ln_q_vib": ln_q_vib,
        "ln_q_rot": ln_q_rot,
        "n_negative": len(negative),
    }


def _cm_to_au(cm):
    _, _, _, _, unit_to_internal = _ipi()
    return cm * float(unit_to_internal("frequency", "hertz", 1.0)) * 3e10


def _prefer_final(restart, n_half, q_half, pots, hessian, shift):
    """The restart omits the hessian computed after the last accepted step.

    The printed final geometry belongs to that step.
    So do the printed energies and the printed hessian.
    Printed energies already have the asymptote subtracted.
    """
    folder = Path(restart).parent
    hess_files = sorted(path for path in folder.glob("*FINAL*.hess*") if path.is_file())
    ener_files = sorted(folder.glob("*FINAL*.ener"))
    xyz_files = [
        path
        for path in sorted(folder.glob("*FINAL*.xyz"))
        if "forces" not in path.name
    ]
    if not (hess_files and ener_files and xyz_files):
        return q_half, pots, hessian, shift
    flat = np.loadtxt(hess_files[-1])
    hessian = np.asarray(flat, dtype=float).reshape(9, 9 * n_half)
    pots = _read_ener_hartree(ener_files[-1])
    return _read_xyz_bohr(xyz_files[-1]), pots, hessian, 0.0


def _read_ener_hartree(path):
    values = []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        values.append(float(line.split()[1]) * EV_TO_HARTREE)
    return np.array(values)


def _read_xyz_bohr(path):
    frames = []
    atoms = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[0] == "H":
            atoms.append([float(parts[1]), float(parts[2]), float(parts[3])])
            if len(atoms) == 3:
                frames.append(np.concatenate(atoms) / BOHR_TO_ANGSTROM)
                atoms = []
    return np.array(frames)


def _double(q0, n_half, natoms, h0):
    q = np.concatenate((q0, np.flipud(q0)), axis=0)
    nbeads = 2 * n_half
    block = 3 * natoms
    span = block * n_half
    hessian = np.zeros((span * 2, span * 2))
    hessian[0:span, 0:span] = h0
    for bead in range(n_half):
        start = bead * block + span
        source = (n_half - 1 - bead) * block
        hessian[start : start + block, start : start + block] = h0[
            source : source + block, source : source + block
        ]
    return q, nbeads, hessian


def _cyclic_bn(q, m3):
    total = 0.0
    nbeads = q.shape[0]
    for bead in range(nbeads):
        nxt = (bead + 1) % nbeads
        dq = q[nxt] - q[bead]
        total += float(np.dot(m3[bead] * dq, dq))
    return total


def _cyclic_spring(q, m3, omega2):
    total = 0.0
    nbeads = q.shape[0]
    for bead in range(nbeads):
        nxt = (bead + 1) % nbeads
        dq = q[nxt] - q[bead]
        total += 0.5 * omega2 * float(np.dot(m3[bead] * dq, dq))
    return total


def collapsed_rotor_matches_molecule(info):
    """A collapsed polymer's nonzero moment is N times the molecule's."""
    nbeads = 16
    q = np.tile(info["saddle"], (nbeads, 1))
    m3 = np.tile(MASS, (nbeads, 9))
    moments = _polymer_inertia(q, m3)
    i_b = float(moments[-1])
    expected = nbeads * info["I_ts"]
    if abs(i_b - expected) / expected > 1e-8:
        raise SystemExit(f"collapsed inertia {i_b} != {expected}")


def write_xyz(path, frames):
    frames = np.atleast_2d(frames)
    if frames.shape[1] != 9:
        frames = frames.reshape(frames.shape[0], 9)
    lines = []
    for frame in frames:
        lines.append("3")
        lines.append("# positions{atomic_unit}")
        for atom in range(3):
            x, y, z = frame[3 * atom : 3 * atom + 3]
            lines.append(f"H {x:.16e} {y:.16e} {z:.16e}")
    path.write_text("\n".join(lines) + "\n")


def write_input(path, temperature, n_half, address, from_saddle, shift):
    hessian = ""
    if from_saddle:
        hessian = '        <hessian mode="file" shape="(9, 9)">hessian.dat</hessian>\n'
    text = f"""<simulation verbosity="medium">
  <output prefix="inst">
    <properties stride="1" filename="out"> [ step, potential ] </properties>
  </output>
  <total_steps>120</total_steps>
  <prng><seed>1</seed></prng>
  <ffsocket name="lsth" mode="unix">
    <address>{address}</address>
  </ffsocket>
  <system>
    <initialize nbeads="{n_half}">
      <file mode="xyz">start.xyz</file>
      <cell mode="abc">[200.0, 200.0, 200.0]</cell>
    </initialize>
    <forces><force forcefield="lsth"></force></forces>
    <ensemble>
      <temperature units="atomic_unit">{KB_HARTREE * temperature:.16e}</temperature>
    </ensemble>
    <motion mode="instanton">
      <instanton mode="rate">
        <alt_out>1</alt_out>
        <tolerances>
          <energy>5e-6</energy>
          <force>5e-6</force>
          <position>1e-3</position>
        </tolerances>
        <delta>0.1</delta>
        <opt>nichols</opt>
        <hessian_update>powell</hessian_update>
        <hessian_asr>crystal</hessian_asr>
        <hessian_init>true</hessian_init>
{hessian}        <hessian_final>true</hessian_final>
        <biggest_step>0.3</biggest_step>
        <energy_shift>{shift:.16e}</energy_shift>
      </instanton>
    </motion>
  </system>
</simulation>
"""
    path.write_text(text)


def double_path(q):
    nbeads = q.shape[0]
    target = 2 * nbeads
    out = np.zeros((target, q.shape[1]))
    for index in range(target):
        position = index * (nbeads - 1) / (target - 1)
        lower = int(math.floor(position))
        if lower >= nbeads - 1:
            out[index] = q[-1]
        else:
            weight = position - lower
            out[index] = (1.0 - weight) * q[lower] + weight * q[lower + 1]
    return out


def _require_env(name):
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"{name} is required")
    return value


def _on_path(name):
    found = shutil.which(name)
    if not found:
        raise SystemExit(f"{name} is not on PATH")
    return found


def _env():
    """Environment for one serial i-PI rung.

    ``LD_LIBRARY_PATH`` stays as the caller set it.
    ``RGPOT_POTLIBC_ENGINE`` and ``POTLIBC_PLUGIN_DIR`` must already be set.
    """
    _require_env("RGPOT_POTLIBC_ENGINE")
    _require_env("POTLIBC_PLUGIN_DIR")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["GOTO_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["RAYON_NUM_THREADS"] = "1"
    return env


def run_ipi(workdir, temperature, n_half, frames, address, info):
    workdir = Path(workdir)
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    from_saddle = frames.shape[0] == 1
    write_xyz(workdir / "start.xyz", frames)
    if from_saddle:
        np.savetxt(workdir / "hessian.dat", info["hessian_ts"].reshape(-1))
    write_input(
        workdir / "input.xml",
        temperature,
        n_half,
        address,
        from_saddle,
        info["E_raw_r"],
    )
    env = _env()
    ipi = _on_path("i-pi")
    driver = _on_path("rgpot-ipi-driver")
    # i-PI refuses to bind over an existing file and unlinks it only on a
    # clean exit, so a killed rung would block every later run.
    socket = Path(f"/tmp/ipi_{address}")
    socket.unlink(missing_ok=True)
    started = time.perf_counter()
    # i-PI 3.3.1 installs a Python entry point whose shebang names python.
    server = subprocess.Popen(
        ["python3", ipi, "input.xml"],
        cwd=workdir,
        env=env,
        stdout=open(workdir / "ipi.log", "w"),
        stderr=subprocess.STDOUT,
    )
    deadline = time.perf_counter() + 60.0
    while not socket.exists():
        if server.poll() is not None:
            return _failed(workdir, temperature, n_half, "i-PI exited before the socket")
        if time.perf_counter() > deadline:
            _stop(server, socket)
            return _failed(workdir, temperature, n_half, "i-PI opened no socket")
        time.sleep(0.1)
    client = subprocess.Popen(
        [
            driver,
            "--pot",
            "potlibc id h3lsth",
            "--species",
            "H,H,H",
            "--preserve-open-cell",
            "--no-extras",
            "-v",
            "-u",
            "-a",
            address,
            "--timeout",
            "600",
            "--connect-timeout",
            "30",
        ],
        cwd=workdir,
        env=env,
        stdout=open(workdir / "driver.log", "w"),
        stderr=subprocess.STDOUT,
    )
    try:
        client.wait(timeout=600)
    except subprocess.TimeoutExpired:
        _stop(client, None)
        _stop(server, socket)
        return _failed(workdir, temperature, n_half, "the driver timed out")
    try:
        server.wait(timeout=60)
    except subprocess.TimeoutExpired:
        _stop(server, socket)
        return _failed(workdir, temperature, n_half, "i-PI did not exit")
    wall = time.perf_counter() - started
    driver_log = (workdir / "driver.log").read_text()
    ipi_log = (workdir / "ipi.log").read_text()
    calls = _evaluations(driver_log)
    converged = "Geometry optimization converged" in ipi_log
    restart = workdir / "RESTART"
    row = {
        "temperature_K": temperature,
        "half_beads": n_half,
        "full_beads": 2 * n_half,
        "wall_s": wall,
        "pes_calls": calls,
        "converged": converged,
        "from_saddle": from_saddle,
        "ok": False,
        "ln_k": "",
        "reason": "",
    }
    if not converged or not restart.exists():
        row["reason"] = "optimization did not converge"
        _write_row(workdir, row)
        return row
    rate = instanton_ln_k(restart, info)
    row["ok"] = bool(rate["ok"])
    row["reason"] = rate.get("reason", "")
    if rate["ok"]:
        row["ln_k"] = rate["ln_k"]
        row["action"] = rate["action"]
        row["b_n"] = rate["b_n"]
        row["zero_cm"] = rate.get("zero_cm", "")
        row["kept_cm"] = rate.get("kept_cm", "")
        row["restart"] = str(restart)
    (workdir / "frequencies_cm.txt").write_text(
        "\n".join(f"{value:.8e}" for value in rate.get("cm", [])) + "\n"
    )
    _write_row(workdir, row)
    return row


def _stop(process, socket):
    process.kill()
    process.wait()
    if socket is not None:
        socket.unlink(missing_ok=True)


def _evaluations(log):
    marker = "EXIT after "
    if marker not in log:
        return ""
    tail = log.split(marker, 1)[1]
    return int(tail.split()[0])


def _failed(workdir, temperature, n_half, reason):
    row = {
        "temperature_K": temperature,
        "half_beads": n_half,
        "full_beads": 2 * n_half,
        "wall_s": "",
        "pes_calls": "",
        "converged": False,
        "from_saddle": "",
        "ok": False,
        "ln_k": "",
        "reason": reason,
    }
    _write_row(workdir, row)
    return row


def _write_row(workdir, row):
    with open(Path(workdir) / "row.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def load_half_path(restart):
    _, Simulation, _, _, _ = _ipi()
    with open(restart) as handle:
        simulation = Simulation.load_from_xml(
            handle, custom_verbosity="quiet", request_banner=False, read_only=True
        )
    return np.array(simulation.syslist[0].motion.beads.q, dtype=float)


def run_temperature(root, temperature, info, address_base):
    root = Path(root)
    rows = []
    previous = None
    for index, n_half in enumerate(HALF_BEADS):
        work = root / f"T{temperature:.6f}" / f"n{n_half}"
        address = f"{address_base}{index}"
        if previous is None:
            frames = info["saddle"].reshape(1, 9)
        else:
            frames = double_path(previous)
        row = run_ipi(work, temperature, n_half, frames, address, info)
        if not row["ok"] and previous is not None:
            retry = root / f"T{temperature:.6f}" / f"n{n_half}-saddle"
            row = run_ipi(
                retry,
                temperature,
                n_half,
                info["saddle"].reshape(1, 9),
                address + "s",
                info,
            )
        rows.append(row)
        if row["ok"] and row.get("restart"):
            previous = load_half_path(row["restart"])
        else:
            return rows
    for extension in (0, 1):
        nxt = next_full_beads(rows)
        if nxt is None:
            break
        work = root / f"T{temperature:.6f}" / f"n{nxt // 2}"
        address = f"{address_base}e{extension}"
        frames = double_path(previous)
        row = run_ipi(work, temperature, nxt // 2, frames, address, info)
        if not row["ok"] and previous is not None:
            retry = root / f"T{temperature:.6f}" / f"n{nxt // 2}-saddle"
            row = run_ipi(
                retry,
                temperature,
                nxt // 2,
                info["saddle"].reshape(1, 9),
                address + "s",
                info,
            )
        rows.append(row)
        if row["ok"] and row.get("restart"):
            previous = load_half_path(row["restart"])
        else:
            break
    return rows


# Full-bead counts of the doubling bar, from the first step through 512.
BAR_STEPS = ((64, 128), (128, 256), (256, 512))


def _finished_map(rows):
    finished = [row for row in rows if row.get("ok") and str(row.get("ln_k", "")) != ""]
    finished.sort(key=lambda row: int(row["full_beads"]))
    return finished, {int(row["full_beads"]): row for row in finished}


def guard_passes(row):
    """True when this rung may be an endpoint of the doubling bar."""
    try:
        require_rigid_zeros(float(row["zero_cm"]))
    except (DroppedModeError, KeyError, TypeError, ValueError):
        return False
    return True


def next_full_beads(rows):
    """The next full-bead count to run, or None when the ladder should stop.

    A refused 64-bead endpoint asks for one more doubling.
    A refused 128-bead endpoint asks for one more doubling.
    A refused 256-bead endpoint stops the ladder.
    The 512-bead rung runs only when that endpoint passes the guard.
    """
    _finished, by_beads = _finished_map(rows)
    for beads in (16, 32, 64, 128):
        if beads not in by_beads:
            return None
    for lo, hi in BAR_STEPS:
        lo_row = by_beads.get(lo)
        hi_row = by_beads.get(hi)
        if lo_row is None:
            return None
        if hi_row is None:
            if hi == 512 and not guard_passes(lo_row):
                return None
            return hi
        if guard_passes(lo_row) and guard_passes(hi_row):
            return None
    return None


def select_bar(rows):
    """The guarded doubling step, or None when every allowed step fails.

    Both endpoints must pass the dropped-mode guard.
    The ladder uses a step only when both endpoints pass.
    """
    _finished, by_beads = _finished_map(rows)
    for lo, hi in BAR_STEPS:
        lo_row = by_beads.get(lo)
        hi_row = by_beads.get(hi)
        if lo_row is None or hi_row is None:
            return None
        if guard_passes(lo_row) and guard_passes(hi_row):
            width = abs(float(hi_row["ln_k"]) - float(lo_row["ln_k"]))
            return {
                "lo": lo,
                "hi": hi,
                "width": width,
                "lo_row": lo_row,
                "hi_row": hi_row,
            }
    return None


def ipi_bar(rows):
    """Absolute ln k change across the guarded doubling step.

    The first endpoints are 64 beads and 128 beads.
    A refused 64-bead endpoint moves the bar up by one doubling.
    A refused 128-bead endpoint moves the bar up by one doubling.
    A refused 256-bead endpoint adds no 512-bead rung.
    The last endpoints are 256 beads and 512 beads.
    """
    finished, _by_beads = _finished_map(rows)
    chosen = select_bar(rows)
    if chosen is None:
        return None, finished
    return chosen["width"], finished


def combined_success(delta, spectral_bar, ipi_width):
    """Success when the absolute ln k gap is at most the sum of the two bars."""
    if ipi_width is None or spectral_bar is None:
        return False
    return abs(delta) <= (spectral_bar + ipi_width)


def spectral_summary(csv_path):
    """Sample mean of log kappa and the sample standard deviation.

    The bar is the larger of the mean certified bar and that deviation.
    """
    groups = {}
    with open(csv_path, newline="") as handle:
        for row in csv.DictReader(handle):
            groups.setdefault(float(row["temperature_K"]), []).append(row)
    summary = {}
    for temperature, rows in groups.items():
        if len(rows) < REPEATS:
            raise SystemExit(f"{temperature} K has {len(rows)} repeats")
        logs = np.array([float(row["log_kappa"]) for row in rows])
        bars = np.array([float(row["bar"]) for row in rows])
        forces = np.array([int(row["forces"]) + int(row["setup_forces"]) for row in rows])
        hvps = np.array([int(row["hvps"]) + int(row["setup_hvps"]) for row in rows])
        wall = np.array([float(row["wall_s"]) for row in rows])
        summary[temperature] = {
            "mean_log_kappa": float(logs.mean()),
            "std_log_kappa": float(logs.std(ddof=1)),
            "mean_bar": float(bars.mean()),
            "bar": float(max(bars.mean(), logs.std(ddof=1))),
            "pes_calls": float(np.median(forces + hvps)),
            "forces": float(np.median(forces)),
            "hvps": float(np.median(hvps)),
            "wall_s": float(np.median(wall)),
            "repeats": len(rows),
        }
    return summary


COMPARISON_HEADER = (
    "temperature_K,ln_k_spectral,spectral_bar,ln_k_ipi,ipi_bar,full_beads,"
    "delta,combined_bar,success,spectral_forces,spectral_hvps,spectral_wall_s,"
    "ipi_forces,ipi_wall_s,ladder_forces,ladder_wall_s,"
    "bar_lo_beads,bar_lo_dropped_cm,bar_hi_dropped_cm,kept_cm"
)


def extra_temperatures():
    """Opt-in temperatures from ``H3IPI_EXTRA_TEMPS``.

    The two required temperatures stay out of this list.
    """
    raw = os.environ.get("H3IPI_EXTRA_TEMPS", "").strip()
    found = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        value = float(part)
        if value in TEMPERATURES or value in found:
            continue
        found.append(value)
    return tuple(found)


def _cell_blank(value):
    """True for a missing or empty comparison cell."""
    return value is None or str(value).strip() == ""


def compare(spectral_csv, ipi_rows, info, out_csv):
    spectral = spectral_summary(spectral_csv)
    lines = [COMPARISON_HEADER]
    table = []
    temperatures = list(TEMPERATURES)
    for temperature in extra_temperatures():
        if temperature in spectral or temperature in ipi_rows:
            temperatures.append(temperature)
    for temperature in temperatures:
        if temperature not in spectral:
            raise SystemExit(f"spectral CSV has no rows at {temperature} K")
        spec = spectral[temperature]
        rows = ipi_rows.get(temperature, [])
        chosen = select_bar(rows)
        if not sequence_converged(rows) or chosen is None:
            record = _blank(temperature, spec, "i-PI bead sequence is incomplete")
            table.append(record)
            lines.append(_failure_line(temperature, spec))
            continue
        _width, finished = ipi_bar(rows)
        last = chosen["hi_row"]
        if _cell_blank(last.get("kept_cm")) or _cell_blank(last.get("pes_calls")):
            record = _blank(
                temperature, spec, "compared rung has no kept mode or driver count"
            )
            table.append(record)
            lines.append(_failure_line(temperature, spec))
            continue
        ln_s = ln_k_spectral(spec["mean_log_kappa"], temperature, info)
        ln_i = float(last["ln_k"])
        delta = ln_s - ln_i
        bar = spec["bar"]
        width = chosen["width"]
        ok = combined_success(delta, bar, width) and sequence_converged(rows)
        ipi_forces = int(last["pes_calls"])
        ipi_wall = float(last["wall_s"])
        ladder_forces = sum(int(row["pes_calls"]) for row in finished if row["pes_calls"] != "")
        ladder_wall = sum(float(row["wall_s"]) for row in finished if row["wall_s"] != "")
        record = {
            "temperature_K": temperature,
            "ln_k_spectral": ln_s,
            "spectral_bar": bar,
            "ln_k_ipi": ln_i,
            "ipi_bar": width,
            "full_beads": chosen["hi"],
            "bar_lo_beads": chosen["lo"],
            "bar_lo_dropped_cm": float(chosen["lo_row"]["zero_cm"]),
            "bar_hi_dropped_cm": float(last["zero_cm"]),
            "kept_cm": float(last["kept_cm"]),
            "delta": delta,
            "combined_bar": bar + width,
            "success": ok,
            "spectral_forces": spec["forces"],
            "spectral_hvps": spec["hvps"],
            "spectral_wall_s": spec["wall_s"],
            "ipi_forces": ipi_forces,
            "ipi_wall_s": ipi_wall,
            "ladder_forces": ladder_forces,
            "ladder_wall_s": ladder_wall,
            "log_kappa": spec["mean_log_kappa"],
            "sequence": [(row["full_beads"], row["ln_k"]) for row in finished],
        }
        table.append(record)
        lines.append(
            f"{temperature:.6f},{ln_s:.16e},{bar:.16e},{ln_i:.16e},{width:.16e},"
            f"{chosen['hi']},{delta:.16e},{bar + width:.16e},{int(ok)},"
            f"{spec['forces']:.0f},{spec['hvps']:.0f},{spec['wall_s']:.6f},"
            f"{ipi_forces},{ipi_wall:.6f},{ladder_forces},{ladder_wall:.6f},"
            f"{chosen['lo']},{float(chosen['lo_row']['zero_cm']):.6f},"
            f"{float(last['zero_cm']):.6f},{float(last['kept_cm']):.6f}"
        )
    Path(out_csv).write_text("\n".join(lines) + "\n")
    return table


def _failure_line(temperature, spec):
    return (
        f"{temperature:.6f},,{spec['bar']:.16e},,,,,"
        f",0,{spec['forces']:.0f},{spec['hvps']:.0f},{spec['wall_s']:.6f},,,,"
        ",,,,"
    )


def _blank(temperature, spec, reason):
    return {
        "temperature_K": temperature,
        "log_kappa": spec["mean_log_kappa"],
        "spectral_bar": spec["bar"],
        "reason": reason,
        "success": False,
        "ipi_bar": None,
    }


def sequence_converged(rows):
    """True when a guarded doubling step is present and the ladder reaches it."""
    chosen = select_bar(rows)
    if chosen is None:
        return False
    _finished, by_beads = _finished_map(rows)
    needed = [16, 32, 64, 128]
    if chosen["hi"] >= 256:
        needed.append(256)
    if chosen["hi"] >= 512:
        needed.append(512)
    return all(beads in by_beads for beads in needed)


def unfinished(rows):
    """Required temperatures whose bead sequence did not finish.

    An opt-in temperature stays out of this list.
    """
    missing = []
    for temperature in TEMPERATURES:
        if temperature not in rows or not sequence_converged(rows[temperature]):
            missing.append(temperature)
    return missing


def run_ladders(work, info, prefix):
    """i-PI ladders for the required temperatures, then any opt-in ones.

    Opt-in temperatures run only after every required ladder converges.
    """
    rows = {}
    for offset, temperature in enumerate(TEMPERATURES):
        rows[temperature] = run_temperature(
            work, temperature, info, address_base=f"{prefix}t{offset}"
        )
        if not sequence_converged(rows[temperature]):
            return rows
    for offset, temperature in enumerate(extra_temperatures()):
        rows[temperature] = run_temperature(
            work, temperature, info, address_base=f"{prefix}x{offset}"
        )
    return rows


def assert_masses_match():
    """Rust, i-PI and this script share one hydrogen mass.

    The shared value is 1.00794 u, the IUPAC hydrogen standard atomic weight
    before 2009.
    The amu factor is 1822.8885 in all three.
    """
    root = Path(__file__).resolve().parents[1] / "crates" / "spectral-instanton" / "src"
    h3 = (root / "h3lsth.rs").read_text()
    cbe = (root / "cbe.rs").read_text()
    rust_u = re.search(r"const H_MASS: f64 = ([0-9.]+) \* AMU;", h3)
    rust_amu = re.search(r"pub const AMU: f64 = ([0-9.]+);", cbe)
    if rust_u is None or rust_amu is None:
        raise SystemExit("H_MASS or AMU is missing from the Rust sources")
    from ipi.utils.units import Constants, Elements

    found = (
        MASS_U,
        float(rust_u.group(1)),
        float(Elements.mass_list["H"]),
        AMU,
        float(rust_amu.group(1)),
        float(Constants.amu),
    )
    expected = (1.00794, 1.00794, 1.00794, 1822.8885, 1822.8885, 1822.8885)
    if found != expected:
        raise SystemExit(
            "hydrogen mass mismatch: "
            f"python {found[0]} u, rust {found[1]} u, i-PI {found[2]} u; "
            f"amu python {found[3]}, rust {found[4]}, i-PI {found[5]}"
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--engine", default=os.environ.get("RGPOT_POTLIBC_ENGINE", ""))
    parser.add_argument("--work", default="/tmp/h3ipi3-ipi")
    parser.add_argument("--spectral-csv", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--characterize-only", action="store_true")
    args = parser.parse_args()
    if not args.engine:
        raise SystemExit("RGPOT_POTLIBC_ENGINE is required")
    kelvin_to_au()
    info = characterize(args.engine)
    collapsed_rotor_matches_molecule(info)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    np.savetxt(work / "hessian.dat", info["hessian_ts"].reshape(-1))
    meta = {key: info[key] for key in info if key not in ("hessian_ts", "saddle")}
    meta["omega_ts"] = [float(w) for w in info["omega_ts"]]
    (work / "reactant.txt").write_text(repr(meta) + "\n")
    if args.characterize_only:
        print(meta)
        return
    require_ipi_version()
    assert_masses_match()
    # Socket names carry the process id so concurrent runs stay apart.
    rows = run_ladders(work, info, f"h3p{os.getpid()}")
    (work / "ipi_rows.txt").write_text(repr(rows) + "\n")
    if args.spectral_csv and args.out:
        table = compare(args.spectral_csv, rows, info, args.out)
        print(table)
    missing = unfinished(rows)
    if missing:
        listed = ", ".join(f"{temperature:.6f}" for temperature in missing)
        raise SystemExit(f"i-PI bead sequence did not finish at {listed} K")


if __name__ == "__main__":
    main()
