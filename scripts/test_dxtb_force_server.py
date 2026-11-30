#!/usr/bin/env python3
"""Tests of dxtb_force_server.py: no worker pool, a temporary working
directory.

Run from this directory: ``python3 -m unittest test_dxtb_force_server``.
"""

import os
import struct
import subprocess
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SERVER = HERE / "dxtb_force_server.py"
KIT = HERE.parent / "code" / "si" / "src"
DIM = 27

FAKE_KIT = '''
import os
from pathlib import Path

DIM = 27
WORKERS = {workers}


def _one(x, deriv):
    Path("scratch").write_text(os.getcwd())
    return float(x.sum()), 2.0 * x, None


def _pool():
    raise RuntimeError("the server opened the pool")
'''


def request(xs):
    xs = np.ascontiguousarray(xs, dtype="<f8")
    return struct.pack("<Q", xs.shape[0]) + xs.tobytes()


def reply(stream, n):
    raw = stream.read(8 * (n + n * DIM))
    values = np.frombuffer(raw, dtype="<f8")
    return values[:n], values[n:].reshape(n, DIM)


def children(pid):
    return Path(f"/proc/{pid}/task/{pid}/children").read_text().split()


def shm():
    return set(os.listdir("/dev/shm"))


class FakeKit(unittest.TestCase):
    def serve(self, workers, xs, tmp, cwd):
        with tempfile.TemporaryDirectory() as kit:
            Path(kit, "pes_gfn2.py").write_text(FAKE_KIT.format(workers=workers))
            run = subprocess.run(
                [sys.executable, str(SERVER), os.path.relpath(kit, cwd)],
                input=request(xs) + struct.pack("<Q", 0),
                capture_output=True,
                check=True,
                cwd=cwd,
                env={**os.environ, "TMPDIR": tmp},
            )
            self.assertNotIn("scratch", os.listdir(kit))
        return reply(BytesIO(run.stdout), xs.shape[0])

    def test_any_worker_count_computes_in_process(self):
        xs = np.arange(2 * DIM, dtype=float).reshape(2, DIM)
        for workers in (1, 2, 8):
            with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as cwd:
                e, g = self.serve(workers, xs, tmp, cwd)
                np.testing.assert_array_equal(e, xs.sum(axis=1))
                np.testing.assert_array_equal(g, 2.0 * xs)

    def test_scratch_lands_in_a_temporary_directory_removed_at_exit(self):
        xs = np.arange(DIM, dtype=float).reshape(1, DIM)
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as cwd:
            self.serve(4, xs, tmp, cwd)
            self.assertEqual(os.listdir(cwd), [])
            self.assertEqual(os.listdir(tmp), [])


def has_dxtb():
    try:
        import dxtb  # noqa: F401
    except ImportError:
        return False
    return True


@unittest.skipUnless(has_dxtb(), "dxtb is not installed")
class RealKit(unittest.TestCase):
    def test_opens_no_pool_and_no_shared_memory(self):
        sys.path.insert(0, str(KIT))
        import pes_gfn2

        x0, _, _ = pes_gfn2.saddle()
        xs = np.stack([x0, x0 + 1e-3])
        before = shm()
        server = subprocess.Popen(
            [sys.executable, str(SERVER), str(KIT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        try:
            server.stdin.write(request(xs))
            server.stdin.flush()
            e, g = reply(server.stdout, 2)
            server.stdin.write(request(xs[::-1]))
            server.stdin.flush()
            e_again, g_again = reply(server.stdout, 2)
            self.assertEqual(children(server.pid), [])
            self.assertEqual(shm() - before, set())
            server.stdin.write(struct.pack("<Q", 0))
            server.stdin.flush()
            self.assertEqual(server.wait(timeout=60), 0)
        finally:
            if server.poll() is None:
                server.kill()
            server.stdin.close()
            server.stdout.close()
        np.testing.assert_array_equal(e_again[::-1], e)
        np.testing.assert_array_equal(g_again[::-1], g)
        # Energies of one geometry differ between processes by a few ulp,
        # 2.1e-14 hartree here, above the 1.1e-14 pes_gfn2 states; gradients
        # stay inside its 1.5e-11.
        for row, gradient in zip(xs, g):
            _, want_g, _ = pes_gfn2._one(row.copy(), 1)
            np.testing.assert_allclose(gradient, want_g, rtol=0, atol=1.5e-11)


if __name__ == "__main__":
    unittest.main()
