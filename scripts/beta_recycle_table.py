#!/usr/bin/env python3
"""Render docs/measurements/beta-recycle.md tables from the counter CSVs."""
import csv
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs" / "measurements"
BEGIN = "<!-- BEGIN GENERATED TABLES -->"
END = "<!-- END GENERATED TABLES -->"
THRESHOLD = 0.10


def rows(name):
    with open(DOCS / name, newline="") as handle:
        return list(csv.DictReader(handle))


def cost(row):
    return int(row["forces"]) + int(row["hvps"])


def pct(new, old):
    return f"{100.0 * (old - new) / old:+.1f}%"


def paired(counts):
    cold = {(r["surface"], r["T_K"]): r for r in counts if r["route"] == "cold"}
    ladder = {(r["surface"], r["T_K"]): r for r in counts if r["route"] == "ladder"}
    return [(key, cold[key], ladder[key]) for key in cold]


def table_one(counts):
    lines = [
        "| surface | T (K) | route | force calls | HVPs | forces+HVPs | orbit HVPs | det HVPs | cosines | Newton steps |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (surface, kelvin), cold, ladder in paired(counts):
        for name, row in (("cold", cold), ("ladder", ladder)):
            lines.append(
                f"| {surface} | {kelvin} | {name} | {row['forces']} | {row['hvps']} | {cost(row)} "
                f"| {row['orbit_hvps']} | {row['det_hvps']} | {row['k_count']} | {row['newton_steps']} |"
            )
    lines += [
        "",
        "| surface | T (K) | forces+HVPs cold | ladder | reduction | abs ln k ladder - ln k cold | ladder gap to referee | cold gap to referee | summed bar |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for (surface, kelvin), cold, ladder in paired(counts):
        delta = abs(float(ladder["ln_kappa"]) - float(cold["ln_kappa"]))
        summed = float(cold["bar"]) + float(ladder["bar"])
        lines.append(
            f"| {surface} | {kelvin} | {cost(cold)} | {cost(ladder)} | {pct(cost(ladder), cost(cold))} "
            f"| {delta:.3e} | {float(ladder['referee_gap']):.3e} | {float(cold['referee_gap']):.3e} | {summed:.3e} |"
        )
    return lines


def totals(counts):
    pairs = paired(counts)
    seeded = [p for p in pairs if p[0][1] != "150"]
    out = ["| scope | cold forces+HVPs | ladder forces+HVPs | reduction |", "|---|---|---|---|"]
    verdict = None
    for label, chosen in (
        ("all measured rungs", pairs),
        ("seeded rungs only (150 K is a cold start in both)", seeded),
    ):
        cold = sum(cost(c) for _, c, _ in chosen)
        ladder = sum(cost(l) for _, _, l in chosen)
        out.append(f"| {label} | {cold} | {ladder} | {pct(ladder, cold)} |")
        if label == "all measured rungs":
            verdict = (cold - ladder) / cold
    for surface in ("proton", "cbe"):
        chosen = [p for p in pairs if p[0][0] == surface]
        cold = sum(cost(c) for _, c, _ in chosen)
        ladder = sum(cost(l) for _, _, l in chosen)
        out.append(f"| {surface}, all rungs | {cold} | {ladder} | {pct(ladder, cold)} |")
    return out, verdict


def table_ablation(counts, ablation):
    variants = {}
    for row in ablation:
        variants.setdefault(row["variant"], []).append(row)
    variants = {"both (shipped)": [r for r in counts if r["route"] == "ladder"], **variants}
    cold = {(r["surface"], r["T_K"]): r for r in counts if r["route"] == "cold"}
    keys = [k for k in cold if k[1] != "150"]
    header = "| variant | " + " | ".join(f"{s} {t} K" for s, t in keys) + " | total | vs cold |"
    out = [header, "|---|" + "---|" * (len(keys) + 2)]
    cold_total = sum(cost(cold[k]) for k in keys)
    out.append(
        "| cold start | "
        + " | ".join(f"{cold[k]['forces']} / {cold[k]['hvps']}" for k in keys)
        + f" | {cold_total} | |"
    )
    for name, chosen in variants.items():
        by_key = {(r["surface"], r["T_K"]): r for r in chosen}
        refused = [k for k in keys if by_key[k]["status"] != "ok"]
        cells = []
        for k in keys:
            row = by_key[k]
            cells.append(f"{row['forces']} / {row['hvps']}" if row["status"] == "ok" else f"{row['status']} refusal")
        if refused:
            out.append(f"| {name} | " + " | ".join(cells) + " | not a rate on every rung | |")
            continue
        total = sum(cost(by_key[k]) for k in keys)
        out.append(f"| {name} | " + " | ".join(cells) + f" | {total} | {pct(total, cold_total)} |")
    out.append("")
    out.append("Cells are force calls / HVPs of the seeded rungs; total is their sum. A refusal is the typed error the rung returned.")
    return out


def table_refusals(refusals):
    out = [
        "| surface | T (K) | cold | ladder |",
        "|---|---|---|---|",
    ]
    cold = {(r["surface"], r["T_K"]): r for r in refusals if r["route"] == "cold"}
    ladder = {(r["surface"], r["T_K"]): r for r in refusals if r["route"] == "ladder"}

    def show(row):
        if row["status"] == "ok":
            return f"ok, ln k {float(row['ln_kappa']):.9g}, bar {float(row['bar']):.2e}, referee gap {row['referee_gap']}"
        return f"{row['status']} refusal: {row['ln_kappa']}"

    for key in cold:
        out.append(f"| {key[0]} | {key[1]} | {show(cold[key])} | {show(ladder[key])} |")
    return out


def main():
    counts = rows("beta-recycle-counts.csv")
    ablation = rows("beta-recycle-ablation.csv")
    refusals = rows("beta-recycle-refusals.csv")
    total_lines, fraction = totals(counts)
    verdict = "feature kit" if fraction >= THRESHOLD else "negative kit"
    blas = (DOCS / "beta-recycle-blas.txt").read_text().strip().replace("\n", "; ")
    body = [
        BEGIN,
        "",
        f"BLAS in the generating run (ldd): {blas}",
        "",
        "### Counts per rung",
        "",
        *table_one(counts),
        "",
        "### Totals",
        "",
        *total_lines,
        "",
        f"Total force+HVP reduction over all measured rungs: {100.0 * fraction:.2f}% "
        f"(threshold {100.0 * THRESHOLD:.0f}%): **{verdict}**.",
        "",
        "### Ablation",
        "",
        *table_ablation(counts, ablation),
        "",
        "### Refusals",
        "",
        *table_refusals(refusals),
        "",
        END,
    ]
    path = DOCS / "beta-recycle.md"
    text = path.read_text() if path.exists() else f"{BEGIN}\n{END}\n"
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    path.write_text(head + "\n".join(body) + tail)


if __name__ == "__main__":
    main()
