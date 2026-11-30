"""Prepare real-system reference files for the unchanged Rust LCT lab harness."""

import argparse
import json
from pathlib import Path

import numpy as np

BOHR_PER_ANGSTROM = 1.8897261254578281
KB_DEFAULT = 3.166811563e-6


def write_ref(path, coeff, beta, omega_max):
    k, d = coeff.shape
    with path.open("w") as stream:
        stream.write(f"{k} {d} {beta:.17e} {0.5 * np.pi:.17e} {1e9:.17e} {omega_max:.17e}\n")
        for value in coeff.reshape(-1):
            stream.write(f"{value:.17e}\n")


def con_coordinates(path):
    lines = path.read_text().splitlines()
    frames = []
    for index, line in enumerate(lines):
        if line == "Coordinates of Component 1":
            frame = [[float(value) for value in lines[index + atom].split()[:3]] for atom in range(1, 4)]
            frames.append(frame)
    return np.asarray(frames)


def cosine_coefficients(samples, count):
    panels = samples.shape[0] - 1
    nodes = np.arange(panels + 1)
    weights = np.ones(panels + 1)
    weights[[0, -1]] = 0.5
    angles = np.pi * np.arange(count)[:, None] * nodes[None, :] / panels
    coeff = (2.0 / panels) * np.einsum("kj,j,jd->kd", np.cos(angles), weights, samples)
    coeff[0] *= 0.5
    return coeff


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--malonaldehyde", type=Path, required=True)
    parser.add_argument("--h3", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    malo_data = args.malonaldehyde / "data"
    temperatures = {100: "orbit-malo100-k64.npy", 150: "orbit-malo150-k16.npy", 200: "orbit-malo200-k16.npy", 250: "orbit-malo250-k8.npy"}
    omega_malo = np.sqrt(2.0695514721987866e-4)
    for temperature, filename in temperatures.items():
        coeff = np.load(malo_data / filename)
        if temperature == 100:
            record = json.loads((malo_data / "malo-spectral.json").read_text())
        else:
            record = json.loads((malo_data / f"malo-spectral-{temperature}K.json").read_text())
        beta = float(record["beta"])
        write_ref(args.out / f"malo_{temperature}.ref", coeff, beta, omega_malo)

    h3_rows = [
        (310.295696, "path-h3lsth-310.30K.con", 64),
        (258.579747, "path-h3lsth-258.58K.con", 256),
    ]
    omega_h3 = np.sqrt(8.64601355e-2)
    for temperature, filename, count in h3_rows:
        periodic = con_coordinates(args.h3 / "paths" / filename)
        half = periodic[: periodic.shape[0] // 2 + 1].reshape(periodic.shape[0] // 2 + 1, -1)
        coeff = cosine_coefficients(half * BOHR_PER_ANGSTROM, count)
        beta = 1.0 / (KB_DEFAULT * temperature)
        write_ref(args.out / f"h3_{temperature:.2f}.ref", coeff, beta, omega_h3)


if __name__ == "__main__":
    main()
