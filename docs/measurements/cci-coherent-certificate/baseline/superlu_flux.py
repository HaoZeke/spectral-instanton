"""Whole-grid CAP flux with SciPy's SuperLU, on the operator exported by
`si-cci-certificate direct --export`.

P(E) = 4 Tr[W_L G W_R G*], G = (E - H + iW)^-1: one SuperLU factorization of
(H - iW) - E per energy, solved against sqrt(W_L) on the left absorbers in
blocks of 256 columns and contracted with W_R on the right absorbers.

Usage: python superlu_flux.py OUT_DIR REFERENCE_JSON STRIDE
"""

import json
import sys
import time

import numpy as np
import scipy
import scipy.io
import scipy.sparse
import scipy.sparse.linalg


def main(out, reference, stride):
    a = scipy.io.mmread(f"{out}/full-grid.mtx").tocsc()
    ab = json.load(open(f"{out}/full-grid-absorbers.json"))
    ref = json.load(open(reference))
    left = np.array([k for k, _ in ab["left"]])
    wl = np.sqrt(np.array([w for _, w in ab["left"]]))
    right = np.array([k for k, _ in ab["right"]])
    wr = np.array([w for _, w in ab["right"]])
    eye = scipy.sparse.identity(a.shape[0], dtype=complex, format="csc")
    rows = []
    for j in range(0, len(ab["energies"]), stride):
        e = ab["energies"][j]
        t0 = time.perf_counter()
        lu = scipy.sparse.linalg.splu((a - e * eye).tocsc())
        p = 0.0
        for c0 in range(0, len(left), 256):
            cols = slice(c0, c0 + 256)
            rhs = np.zeros((a.shape[0], len(left[cols])), dtype=complex)
            rhs[left[cols], np.arange(len(left[cols]))] = wl[cols]
            x = lu.solve(rhs)
            p += float(wr @ (np.abs(x[right, :]) ** 2).sum(axis=1))
        p *= 4.0
        sec = time.perf_counter() - t0
        rel = abs(p - ref["p"][j]) / abs(ref["p"][j])
        rows.append({"index": j, "energy": e, "p": p, "seconds": sec, "relative_vs_archive": rel})
        print(json.dumps(rows[-1]), flush=True)
    secs = [r["seconds"] for r in rows]
    summary = {
        "solver": "scipy.sparse.linalg.splu (SuperLU)",
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "dof": a.shape[0],
        "nnz": a.nnz,
        "energies": len(rows),
        "seconds_per_energy_mean": float(np.mean(secs)),
        "seconds_per_energy_max": float(np.max(secs)),
        "max_relative_vs_archive": max(r["relative_vs_archive"] for r in rows),
        "rows": rows,
    }
    json.dump(summary, open(f"{out}/superlu-flux.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
