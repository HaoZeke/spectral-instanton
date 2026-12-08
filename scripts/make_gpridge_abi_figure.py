#!/usr/bin/env python3
"""Render docs/_static/figures/gpridge-batch-hessian.{svg,png} from measured
output of `cargo run --release --features gpridge --example gpridge_batch_hessian`."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "indigo": "#1b6ca8",
    "teal": "#2b7a5b",
    "amber": "#c25e1a",
    "slate": "#6d655e",
    "grid": "#e2ddd5",
    "ink": "#221f1c",
    "bg": "#fbf9f5",
}


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: make_gpridge_abi_figure.py <gpridge-abi-126.tsv> <out_dir>")
    tsv_path = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    with tsv_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))

    summary = [r for r in rows if r["kind"] == "summary"]
    profiles: dict[int, list[dict[str, str]]] = {}
    for r in rows:
        if r["kind"] == "profile":
            profiles.setdefault(int(r["n_train"]), []).append(r)

    n_train = [int(r["n_train"]) for r in summary]
    h_err = [max(float(r["radial_h_err"]), 1e-12) for r in summary]
    tstd = [np.sqrt(max(float(r["trace_var"]), 1e-24)) for r in summary]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.edgecolor": PALETTE["ink"],
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "axes.facecolor": PALETTE["bg"],
            "figure.facecolor": "#ffffff",
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=150)

    ax1.semilogy(
        n_train,
        h_err,
        color=PALETTE["indigo"],
        marker="o",
        linewidth=2.1,
        markersize=6.2,
        label=r"Mean radial error $|H_{xx}^{\mathrm{GP}} - H_{xx}^{\mathrm{exact}}|$",
    )
    ax1.semilogy(
        n_train,
        tstd,
        color=PALETTE["teal"],
        marker="s",
        linestyle="--",
        linewidth=2.0,
        markersize=5.8,
        label=r"Posterior std $\sqrt{\mathrm{Var}[\mathrm{Tr}(W H_{\mathrm{GP}})]}$",
    )
    ax1.set_xlabel("Training observations $N$ (energy + gradient)")
    ax1.set_ylabel("Hessian error / posterior std")
    ax1.set_title("(a) ABI 1.26 batch Hessian error & trace uncertainty")
    ax1.grid(color=PALETTE["grid"], linewidth=0.7, which="major")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="#ffffff", edgecolor=PALETTE["grid"], fontsize=8.0, loc="upper right")

    for n, color, marker in [(4, PALETTE["amber"], "o"), (8, PALETTE["indigo"], "s"), (16, PALETTE["teal"], "^")]:
        pts = sorted(profiles.get(n, []), key=lambda p: float(p["r"]))
        rs = [float(p["r"]) for p in pts]
        stds = [np.sqrt(max(float(p["trace_var"]), 1e-24)) for p in pts]
        ax2.semilogy(rs, stds, color=color, marker=marker, markersize=4.5, linewidth=1.9, label=f"$N = {n}$ training points")

    ax2.set_xlabel("Bond coordinate $r$ (surface length units)")
    ax2.set_ylabel(r"Curvature std $\sqrt{\mathrm{Var}[H_{xx}^{\mathrm{GP}}(r)]}$")
    ax2.set_title("(b) Spatial curvature uncertainty along the coordinate")
    ax2.grid(color=PALETTE["grid"], linewidth=0.7, which="major")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor="#ffffff", edgecolor=PALETTE["grid"], fontsize=8.2, loc="upper right")

    fig.tight_layout()
    for ext in ("svg", "png"):
        out = out_dir / f"gpridge-batch-hessian.{ext}"
        fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_dir / 'gpridge-batch-hessian.svg'} and .png")


if __name__ == "__main__":
    main()
