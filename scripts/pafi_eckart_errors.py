#!/usr/bin/env python3
"""Reproduce the Eckart PAFI and RPI+PC log-kappa error table."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


TEMPERATURES = (150.0, 100.0, 50.0, 20.0, 10.0)
RPI_PC_CORRECTION = math.log1p(math.pi**2 / 48.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("docs/measurements/exact-eckart-summary.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("logs/eckart-rpi-pc-ln-kappa.tsv"),
    )
    args = parser.parse_args()

    with args.summary.open(newline="") as source:
        rows = {float(row["temperature_K"]): row for row in csv.DictReader(source)}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as target:
        writer = csv.writer(target, delimiter="\t", lineterminator="\n")
        writer.writerow(
            (
                "temperature_K",
                "exact_ln_kappa",
                "standard_pafi_ln_kappa",
                "standard_pafi_error",
                "rpi_pc_correction",
                "rpi_pc_error",
            )
        )
        for temperature in TEMPERATURES:
            row = rows[temperature]
            exact = float(row["exact_ln_kappa"])
            standard = float(row["shooting_ln_kappa"])
            error = standard - exact
            writer.writerow(
                (
                    f"{temperature:.0f}",
                    f"{exact:.10f}",
                    f"{standard:.10f}",
                    f"{error:.10f}",
                    f"{RPI_PC_CORRECTION:.10f}",
                    f"{error + RPI_PC_CORRECTION:.10f}",
                )
            )


if __name__ == "__main__":
    main()
