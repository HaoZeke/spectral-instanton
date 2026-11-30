#!/usr/bin/env python3
"""
High-precision mpmath reference comparison for eigvalsh / dsyevd audit.
Compares dsyevd(jobz='V'), dsyevd(jobz='N'), dsyevr(jobz='N'), dsyevr(jobz='V'),
dsyev(jobz='N'), and dsyev(jobz='V') on both Netlib LAPACK 3.12.0 and OpenBLAS 0.3.26
against a 60-digit mpmath reference (mp.eigsy) on the exact binary64 entries.
"""
import glob
import json
import math
import multiprocessing as mp_proc
import os
import re
import struct
import tempfile
import time
import numpy as np
import mpmath as mp

DPS = 60
AUDIT_DIR = os.environ.get(
    "EIGVALSH_AUDIT_DIR", os.path.join(tempfile.gettempdir(), "eigvalsh_audit")
)
mp.mp.dps = DPS


def ulp_diff_f64(a: float, b: float) -> int:
    if a == b:
        return 0
    if math.isnan(a) or math.isnan(b):
        return (1 << 64) - 1
    ia = struct.unpack("<q", struct.pack("<d", a))[0]
    ib = struct.unpack("<q", struct.pack("<d", b))[0]
    if ia < 0:
        ia = -0x8000000000000000 - ia
    if ib < 0:
        ib = -0x8000000000000000 - ib
    return abs(ia - ib)


def f64_hex(x: float) -> str:
    u = struct.unpack("<Q", struct.pack("<d", x))[0]
    return f"0x{u:016x}"


def kernel_shift(a: np.ndarray, n: int) -> float:
    norm_inf = 0.0
    for i in range(n):
        row = float(np.sum(np.abs(a[i, :])))
        if row > norm_inf:
            norm_inf = row
    return max(norm_inf, 1.0) * (n * np.finfo(np.float64).eps)


def primed_from_eigs_f64(evals: np.ndarray, n_remove: int, shift: float):
    n = len(evals)
    order = sorted(range(n), key=lambda i: abs(float(evals[i])))
    k = min(n_remove, n)
    drop = set(order[:k])
    kept = [float(evals[i]) for i in range(n) if i not in drop]
    logabs = 0.0
    n_neg = 0
    for v in kept:
        if abs(v) == 0.0:
            logabs = float("-inf")
        elif math.isfinite(logabs):
            logabs += math.log(abs(v))
        if v < -shift:
            n_neg += 1
    strict_neg = sum(1 for v in evals if float(v) < 0.0)
    min_kept = min((abs(v) for v in kept), default=0.0)
    return logabs, n_neg, strict_neg, min_kept


def solve_one_matrix(mat_file: str):
    mp.mp.dps = DPS
    base = os.path.basename(mat_file)
    m = re.match(r"^(.*)__n(\d+)__r(\d+)\.f64$", base)
    if not m:
        return None
    name, n_str, r_str = m.group(1), int(m.group(2)), int(m.group(3))
    n = n_str
    n_remove = r_str

    raw = np.fromfile(mat_file, dtype="<f8")
    assert len(raw) == n * n, f"{mat_file}: expected {n*n}, got {len(raw)}"
    a_f64 = raw.reshape((n, n))
    # LAPACK routines in linalg.rs use uplo='U' on column-major copy of row-major `a`.
    # Wait: `to_col(a, n, n)` transposes row-major `a` into column-major `acol` so
    # `acol[j*n + i] = a[i*n + j]`. Thus LAPACK uplo='U' reads `i <= j`, which is
    # the upper triangle `a[i, j]` (`i <= j`) of `a_f64`!
    a_sym = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        a_sym[i, i] = a_f64[i, i]
        for j in range(i + 1, n):
            a_sym[i, j] = a_f64[i, j]
            a_sym[j, i] = a_f64[i, j]

    shift = kernel_shift(a_f64, n)
    t0 = time.time()
    cache_dir = f"{AUDIT_DIR}/eigs_mpmath"
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = f"{cache_dir}/{name}__n{n}.txt"
    if os.path.exists(cache_path):
        with open(cache_path, "r") as cf:
            mp_eigs_sorted = sorted(mp.mpf(line.strip()) for line in cf if line.strip())
        elapsed = 0.0
    else:
        mp_mat = mp.matrix([[mp.mpf(float(a_sym[i, j])) for j in range(n)] for i in range(n)])
        mp_eigs = mp.eigsy(mp_mat, eigvals_only=True)
        mp_eigs_sorted = sorted(mp_eigs)
        elapsed = time.time() - t0
        with open(cache_path, "w") as cf:
            for v in mp_eigs_sorted:
                cf.write(mp.nstr(v, DPS) + "\n")

    # Round each exact mpmath eigenvalue to nearest f64
    ref_eigs_f64 = np.array([float(v) for v in mp_eigs_sorted], dtype=np.float64)

    # High-precision primed logdet in mpmath
    order_mp = sorted(range(n), key=lambda i: abs(mp_eigs_sorted[i]))
    k = min(n_remove, n)
    drop_mp = set(order_mp[:k])
    mp_logabs = mp.mpf(0)
    mp_neg_shift = 0
    for i in range(n):
        if i in drop_mp:
            continue
        mp_logabs += mp.log(abs(mp_eigs_sorted[i]))
        if mp_eigs_sorted[i] < -mp.mpf(shift):
            mp_neg_shift += 1
    mp_strict_neg = sum(1 for v in mp_eigs_sorted if v < 0)
    ref_logabs_f64 = float(mp_logabs)

    # Also compute ts_terms log_2sinh if this is a ts_terms or saddle_modes matrix
    result = {
        "name": name,
        "n": n,
        "n_remove": n_remove,
        "shift": shift,
        "mp_elapsed_s": elapsed,
        "ref_logabs_f64": ref_logabs_f64,
        "ref_logabs_hex": f64_hex(ref_logabs_f64),
        "ref_neg_shift": mp_neg_shift,
        "ref_strict_neg": mp_strict_neg,
        "ref_min_eig": float(mp_eigs_sorted[0]),
        "ref_max_eig": float(mp_eigs_sorted[-1]),
        "blas": {},
    }

    for blas in ("netlib", "openblas"):
        result["blas"][blas] = {}
        for solver in ("dsyevd_V", "dsyevd_N", "dsyevr_N", "dsyevr_V", "dsyev_N", "dsyev_V"):
            ev_path = f"{AUDIT_DIR}/eigs_{blas}/{name}__{solver}.f64"
            if not os.path.exists(ev_path):
                continue
            w = np.fromfile(ev_path, dtype="<f8")
            logabs, n_neg, strict_neg, min_kept = primed_from_eigs_f64(w, n_remove, shift)
            # Compare against mpmath exact eigenvalues
            abs_err = np.max(np.abs(w - ref_eigs_f64))
            scale = max(float(np.max(np.abs(ref_eigs_f64))), 1e-300)
            rel_norm_err = float(abs_err / scale)
            max_ulp_eig = max(ulp_diff_f64(float(w[i]), float(ref_eigs_f64[i])) for i in range(n))
            # Max ulp on KEPT eigenvalues (excluding dropped zero/translation/rotation modes)
            kept_ulp_eig = max(
                (ulp_diff_f64(float(w[i]), float(ref_eigs_f64[i])) for i in range(n) if i not in drop_mp),
                default=0,
            )
            kept_rel_err = max(
                (
                    abs(float(w[i]) - float(ref_eigs_f64[i])) / max(abs(float(ref_eigs_f64[i])), 1e-300)
                    for i in range(n)
                    if i not in drop_mp
                ),
                default=0.0,
            )
            logabs_err = abs(logabs - ref_logabs_f64)
            logabs_ulp = ulp_diff_f64(logabs, ref_logabs_f64)
            result["blas"][blas][solver] = {
                "logabs": logabs,
                "logabs_hex": f64_hex(logabs),
                "logabs_err_vs_mp": logabs_err,
                "logabs_ulp_vs_mp": logabs_ulp,
                "n_neg_shift": n_neg,
                "strict_neg": strict_neg,
                "min_kept": min_kept,
                "max_abs_eig_err_vs_mp": float(abs_err),
                "max_rel_norm_err_vs_mp": rel_norm_err,
                "max_ulp_all_eig_vs_mp": max_ulp_eig,
                "max_ulp_kept_eig_vs_mp": kept_ulp_eig,
                "max_rel_kept_eig_vs_mp": kept_rel_err,
            }
    return result


if __name__ == "__main__":
    files = sorted(glob.glob(f"{AUDIT_DIR}/matrices/*.f64"))
    print(f"Found {len(files)} matrices total")
    t0 = time.time()
    with mp_proc.Pool(processes=min(8, os.cpu_count() or 4)) as pool:
        results = [r for r in pool.map(solve_one_matrix, files) if r is not None]
    out_json = f"{AUDIT_DIR}/mpmath_comparison.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {len(results)} matrix comparisons to {out_json} in {time.time()-t0:.2f}s")
