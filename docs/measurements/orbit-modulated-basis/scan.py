"""Compare cosine and orbit-modulated spans on deposited malonaldehyde paths."""

import argparse
import json
from pathlib import Path

import numpy as np

AMU = 1822.888486209
ETA = 2.0e-6


def cosine_series(coeff, theta):
    modes = np.arange(coeff.shape[0])
    values = np.cos(theta[:, None] * modes[None, :]) @ coeff
    derivatives = -(np.sin(theta[:, None] * modes[None, :]) * modes[None, :]) @ coeff
    return values, derivatives


def orbit_phase(derivatives, theta, masses):
    density = np.einsum("ij,j,ij->i", derivatives, masses, derivatives)
    mean = np.trapezoid(density, theta) / np.pi
    monitor = np.sqrt(density + 0.05 * mean)
    moments = np.empty(8)
    monitor_mean = np.trapezoid(monitor, theta) / np.pi
    for index in range(8):
        mode = index + 1
        moments[index] = (
            2.0
            * np.trapezoid(monitor * np.cos(mode * theta), theta)
            / np.pi
            / monitor_mean
        )
    variation = np.abs(moments).sum()
    operations = 4 * moments.size + 2
    positivity_budget = 1.0 - operations * np.finfo(float).eps
    contrast_budget = monitor.min() / monitor.max()
    normalization = 1.0
    if variation * normalization >= positivity_budget:
        normalization = positivity_budget / variation
    if variation * normalization > contrast_budget:
        normalization = contrast_budget / variation
    moments *= normalization
    modes = np.arange(1, 9)
    rate = 1.0 + np.cos(theta[:, None] * modes[None, :]) @ moments
    phase = theta + np.sin(theta[:, None] * modes[None, :]) @ (moments / modes)
    return phase, rate, normalization


def basis(phase, rate, count, gaussian):
    modes = np.arange(count)
    window = np.sqrt(rate) * np.exp(-gaussian * np.cos(phase) ** 2)
    values = np.cos(phase[:, None] * modes[None, :]) * window[:, None]
    values[:, 0] = 1.0
    return values


def project(values, target):
    weights = np.ones(values.shape[0])
    weights[[0, -1]] = 0.5
    weighted = values * weights[:, None]
    gram = values.T @ weighted
    rhs = values.T @ (target * weights[:, None])
    return np.linalg.solve(gram, rhs), np.linalg.cond(gram)


def radius(coeff, beta, masses, omega_max, gaussian):
    panels = 4096
    theta = np.linspace(0.0, np.pi, panels + 1)
    target, target_p = cosine_series(coeff, theta)
    phase, rate, normalization = orbit_phase(target_p, theta, masses)
    omega = 2.0 * np.pi / beta
    rows = {}
    for name, use_phase, use_rate in [
        ("cosine", theta, np.ones(theta.size)),
        ("orbit", phase, rate),
    ]:
        for count in range(1, coeff.shape[0] + 1):
            values = basis(use_phase, use_rate, count, gaussian if name == "orbit" else 0.0)
            solved, condition = project(values, target)
            reconstructed = values @ solved
            reconstructed_p = np.gradient(reconstructed, theta, axis=0, edge_order=2)
            error = reconstructed - target
            error_p = reconstructed_p - target_p
            norm = omega * np.trapezoid(np.einsum("ij,ij->i", error_p, error_p), theta)
            norm += omega_max * omega_max / omega * np.trapezoid(
                np.einsum("ij,ij->i", error, error), theta
            )
            if norm <= ETA:
                rows[name] = (
                    count,
                    norm,
                    condition,
                    rate.min(),
                    rate.max(),
                    normalization if name == "orbit" else None,
                )
                break
    return rows


def references(malonaldehyde):
    data = malonaldehyde / "data"
    omega_malo = np.sqrt(2.0695514721987866e-4)
    files = {
        250.0: "orbit-malo250-k8.npy",
        200.0: "orbit-malo200-k16.npy",
        150.0: "orbit-malo150-k16.npy",
        100.0: "orbit-malo100-k64.npy",
    }
    atom_masses = np.array(
        [15.9994, 12.0107, 12.0107, 12.0107, 15.9994, 1.00794, 1.00794, 1.00794, 1.00794]
    )
    malonaldehyde_masses = np.repeat(atom_masses * AMU, 3)
    for temperature, filename in files.items():
        record_name = (
            "malo-spectral.json"
            if temperature == 100.0
            else f"malo-spectral-{int(temperature)}K.json"
        )
        record = json.loads((data / record_name).read_text())
        yield (
            "malonaldehyde",
            temperature,
            np.load(data / filename),
            float(record["beta"]),
            malonaldehyde_masses,
            omega_malo,
        )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--malonaldehyde", type=Path, required=True)
    parser.add_argument("--gaussian", type=float, default=0.0)
    args = parser.parse_args()
    print(
        "system\tT_K\tbasis\tcount\terror\tcondition\trate_lower\trate_upper"
        "\tphase_normalization"
    )
    for system, temperature, coeff, beta, masses, omega_max in references(
        args.malonaldehyde
    ):
        for name, values in radius(coeff, beta, masses, omega_max, args.gaussian).items():
            count, error, condition, lower, upper, normalization = values
            normalization_text = "none" if normalization is None else f"{normalization:.8e}"
            print(
                f"{system}\t{temperature}\t{name}\t{count}\t{error:.8e}\t"
                f"{condition:.8e}\t{lower:.8e}\t{upper:.8e}\t{normalization_text}"
            )


if __name__ == "__main__":
    main()
