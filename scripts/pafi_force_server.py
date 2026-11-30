#!/usr/bin/env python3
"""Line-oriented force server for the canonical rgflux PAFI driver."""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--surface-dir", type=Path, required=True)
    parser.add_argument("--module", choices=("pes_gfn2", "pes_cbe"), required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.surface_dir.resolve()))
    surface = importlib.import_module(args.module)
    dof = len(surface.MASSES)

    for line in sys.stdin:
        fields = line.split()
        if len(fields) != dof:
            raise ValueError(f"expected {dof} coordinates, received {len(fields)}")
        positions = np.asarray([float(field) for field in fields], dtype=np.float64)
        energy, gradient, _ = surface.evaluate(positions, 1)
        values = [float(energy[0]), *(-np.asarray(gradient[0], dtype=np.float64))]
        print("\t".join(f"{value:.17e}" for value in values), flush=True)


if __name__ == "__main__":
    main()
