#!/usr/bin/env python3
"""Serial wall and counter measurements for the explicit beta-ladder route."""

import argparse
import csv
import io
import json
import os
import statistics
import subprocess
import time
from pathlib import Path


def run(binary: Path, surface: str, route: str, backend: str) -> dict:
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if backend == "netlib":
        roots = ["/usr/lib/x86_64-linux-gnu/blas", "/usr/lib/x86_64-linux-gnu/lapack"]
        prior = env.get("LD_LIBRARY_PATH")
        if prior:
            roots.append(prior)
        env["LD_LIBRARY_PATH"] = ":".join(roots)
    flag = "--cold-only" if route == "independent" else "--ladder-only"
    started = time.perf_counter()
    completed = subprocess.run(
        [str(binary), surface, flag],
        check=True,
        capture_output=True,
        env=env,
        text=True,
    )
    elapsed = time.perf_counter() - started
    rows = list(csv.DictReader(io.StringIO(completed.stdout)))
    if not rows:
        raise RuntimeError(f"{backend} {surface} {route} returned no rows")
    return {"wall_s": elapsed, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("--samples", type=int, default=6)
    args = parser.parse_args()
    if args.samples < 6:
        raise ValueError("at least six serial samples are required")

    result = {"samples": args.samples, "backends": {}}
    for backend in ("openblas", "netlib"):
        backend_rows = {}
        for surface in ("proton", "cbe", "hch4"):
            surface_rows = {}
            for route in ("independent", "beta-recycled"):
                samples = [run(args.binary, surface, route, backend) for _ in range(args.samples)]
                walls = [sample["wall_s"] for sample in samples]
                first = samples[0]["rows"]
                if any(sample["rows"] != first for sample in samples[1:]):
                    raise RuntimeError(f"non-deterministic rows for {backend} {surface} {route}")
                surface_rows[route] = {
                    "wall_s": walls,
                    "wall_median_s": statistics.median(walls),
                    "rows": first,
                }
            backend_rows[surface] = surface_rows
        result["backends"][backend] = backend_rows
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
