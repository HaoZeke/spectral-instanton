#!/usr/bin/env python3
"""Check the stored one-orbit trace-formula rows.

The geometric series is evaluated here. The Eckart, H+CH4, and proton rows
are read from the JSONL files beside this script. This process does not call
the instanton solver, does not build a monodromy matrix, and does not turn
``b_int`` into a periodic-orbit action.

H+CH4 and proton lines are printed as a hypothesis record. They are not a
trace-formula rate.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROWS = Path(__file__).resolve().parent / "rows"
ACTIONS = (0.001, 0.1, 0.4, 1.5, 4.0, 12.0)
TERM_FLOOR = 1e-18


def closed_form(action: float) -> float:
    return 1.0 / (1.0 + math.exp(action))


def alternating_sum(action: float) -> tuple[float, int, float]:
    ratio = math.exp(-action)
    if not 0.0 < ratio < 1.0:
        raise SystemExit(f"action {action} is outside the open contraction disk")
    total = 0.0
    term = ratio
    sign = 1.0
    count = 0
    while term >= TERM_FLOOR:
        total += sign * term
        count += 1
        sign = -sign
        term *= ratio
        if count > 1_000_000:
            raise SystemExit(f"series for action {action} did not reach the term floor")
    return total, count, term


def load_lines(name: str) -> list[dict]:
    path = ROWS / name
    rows = []
    for line in path.read_text().splitlines():
        if line:
            rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"{name} has no rows")
    return rows


def check_identity() -> None:
    print("identity q/(1+q) = 1/(1+exp(W0)), q = exp(-W0)")
    for action in ACTIONS:
        partial, count, omitted = alternating_sum(action)
        closed = closed_form(action)
        gap = abs(partial - closed)
        print(
            f"W0={action:.3f} terms={count} omitted_term={omitted:.3e} "
            f"abs_gap={gap:.3e} closed={closed:.16e}"
        )


def check_eckart() -> None:
    print("eckart stored rows: trace versus Kemble, hypothesis not involved")
    for row in load_lines("eckart.jsonl"):
        gap = abs(row["trace_minus_kemble"])
        bar = row["trace_bar"]
        if gap > bar:
            raise SystemExit(
                f"Eckart beta/beta_c={row['reduced_beta']} gap {gap} exceeds bar {bar}"
            )
        collective = row["collective_gap"]
        trace_gap = row["trace_gap"]
        closer = "collective_closer_to_exact" if collective < trace_gap else "trace_closer_to_exact"
        print(
            f"beta/beta_c={row['reduced_beta']:.4g} T={row['temperature']:.8g} "
            f"trace_minus_kemble={row['trace_minus_kemble']:.8e} "
            f"trace_bar={bar:.8e} panels={row['trace_panels']} "
            f"trace_gap={trace_gap:.8e} collective_gap={collective:.8e} "
            f"instanton_gap={row['instanton_gap']:.8e} {closer}"
        )


def print_hypothesis(name: str) -> None:
    row = load_lines(name)[0]
    print(
        f"hypothesis_not_a_trace_formula_rate file={name} "
        f"T={row['temperature']:.16e} cold_ln_kappa={row['ln_kappa']:.16e} "
        f"cold_bar={row['bar']:.8e} shift={row['repetition_log_shift']:.8e} "
        f"underflows={str(row['shift_underflows']).lower()} "
        f"w0_is_b_int={row['w0'] == row['b_int']} "
        f"hyperbolic_as_classified={row['hyperbolic']} maslov={row['maslov']} "
        f"selberg_log_ratio={row['selberg_log_ratio']}"
    )


def main() -> int:
    check_identity()
    check_eckart()
    print("molecular rows use b_int as W0; that identification is Eckart-only")
    for name in (
        "cbe-300.jsonl",
        "cbe-pre-300.jsonl",
        "cbe-200.jsonl",
        "cbe-pre-200.jsonl",
        "cbe-150.jsonl",
        "cbe-pre-150.jsonl",
        "cbe-100.jsonl",
        "cbe-pre-100.jsonl",
        "proton-300.jsonl",
        "proton-200.jsonl",
        "proton-150.jsonl",
        "proton-100.jsonl",
    ):
        print_hypothesis(name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
