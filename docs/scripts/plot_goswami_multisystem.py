#!/usr/bin/env python3
"""Render docs/src/figures/goswami-multisystem.{png,svg} from measured
`si-goswami-factor` output across Eckart and Gaussian barriers."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROW_RE = re.compile(
    r"^(?P<sys>[a-zA-Z0-9._-]+)\.row\s+rho=(?P<rho>[0-9.]+)\s+exact=\S+(?:\s+\(bar=[^)]+\))?\s+"
    r"bell=\S+\s+inst=\S+\s+kemble=(?P<kemble>[+-]?[0-9.]+)%\s+"
    r"G=(?P<g>[+-]?[0-9.]+)%\s+G_lin=(?P<glin>[+-]?[0-9.]+)%\s+"
    r"G_dyn=(?P<gdyn>[+-]?[0-9.]+)%"
)

PALETTE = {
    "kemble": "#7a6f66",
    "static": "#c25e1a",
    "dyn": "#1b6ca8",
    "grid": "#e2ddd5",
    "ink": "#221f1c",
}


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: plot_goswami_multisystem.py <goswami_factor_multisystem.txt> <out_dir>")
    src = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    data: dict[str, list[dict[str, float]]] = {}
    for line in src.read_text().splitlines():
        m = ROW_RE.match(line.strip())
        if not m:
            continue
        sys_name = m.group("sys")
        rho = float(m.group("rho"))
        if rho > 3.05:
            continue
        data.setdefault(sys_name, []).append(
            {
                "rho": rho,
                "kemble": float(m.group("kemble")),
                "g": float(m.group("g")),
                "gdyn": float(m.group("gdyn")),
            }
        )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.edgecolor": PALETTE["ink"],
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "axes.facecolor": "#fbf9f5",
            "figure.facecolor": "#ffffff",
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.9), dpi=150)
    panels = [
        ("eckart.a12", r"(a) Symmetric Eckart ($\alpha=12$)"),
        ("gaussian.a12", r"(b) Gaussian ($\alpha=12$)"),
        ("gaussian.a6", r"(c) Shallow Gaussian ($\alpha=6$)"),
    ]
    for ax, (key, title) in zip(axes, panels):
        rows = sorted(data.get(key, []), key=lambda r: r["rho"])
        rho = [r["rho"] for r in rows]
        ax.axhline(0.0, color=PALETTE["ink"], linewidth=0.8, alpha=0.5)
        ax.plot(rho, [r["kemble"] for r in rows], ":", color=PALETTE["kemble"], marker="d", markersize=4.5, label="Kemble ($W_2=0$)")
        ax.plot(rho, [r["g"] for r in rows], "--", color=PALETTE["static"], marker="s", markersize=5, label="Static $W_2$")
        ax.plot(rho, [r["gdyn"] for r in rows], "-", color=PALETTE["dyn"], linewidth=2.2, marker="o", markersize=5.5, label=r"Dynamic $W_2^{\mathrm{dyn}}$ (rgmin)")
        ax.set_title(title)
        ax.set_xlabel(r"$\rho = \beta / \beta_c$")
        ax.grid(color=PALETTE["grid"], linewidth=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=True, facecolor="#ffffff", edgecolor=PALETTE["grid"], fontsize=8.0, loc="best")
    axes[0].set_ylabel("Relative error vs exact quantum rate (%)")

    fig.tight_layout()
    png_path = out_dir / "goswami-multisystem.png"
    svg_path = out_dir / "goswami-multisystem.svg"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    print(f"wrote {png_path} and {svg_path}")


if __name__ == "__main__":
    main()
