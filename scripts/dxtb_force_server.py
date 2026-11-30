"""Energies and gradients of the malonaldehyde GFN2-xTB surface over a pipe.

The surface is the kit's ``pes_gfn2`` (dxtb 0.4.0, the ladder's SCF
settings), imported from the directory given as the first argument. Every
geometry is computed in this process, whatever the kit's worker count, so
repeated geometries return identical values whichever call they come from,
and the server never opens the kit's multiprocessing pool, whose POSIX
semaphores live under /dev/shm. It works in a fresh temporary directory
(``tempfile``, which honours TMPDIR), removed when it exits.

Protocol on stdin/stdout, little-endian: a request is ``n`` (u64) and then
``n * 27`` f64 coordinates in bohr; ``n = 0`` ends the server. The reply is
``n`` energies (hartree) and then ``n * 27`` gradient components
(hartree/bohr), all f64.
"""
import os
import struct
import sys
import tempfile

import numpy as np


def solver(pes):
    """The function from an (n, DIM) array to the kit's (e, g, h) triples."""
    return lambda xs: [pes._one(row.copy(), 1) for row in xs]


def main():
    kit = os.path.abspath(sys.argv[1])
    with tempfile.TemporaryDirectory(prefix="dxtb_force_server_") as work:
        os.chdir(work)
        sys.path.insert(0, kit)
        import pes_gfn2

        serve(pes_gfn2)


def serve(pes):
    dim = pes.DIM
    solve = solver(pes)
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    while True:
        head = inp.read(8)
        if len(head) < 8:
            return
        (n,) = struct.unpack("<Q", head)
        if n == 0:
            return
        raw = inp.read(8 * n * dim)
        xs = np.frombuffer(raw, dtype="<f8").reshape(n, dim)
        parts = solve(xs)
        e = np.array([p[0] for p in parts], dtype="<f8")
        g = np.array([p[1] for p in parts], dtype="<f8").reshape(-1)
        out.write(e.tobytes())
        out.write(g.tobytes())
        out.flush()


if __name__ == "__main__":
    main()
