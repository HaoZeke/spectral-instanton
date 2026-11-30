#!/usr/bin/env python3
"""Summarise raw si-gpridge-local logs into one CSV row per (row, BLAS, variant).

usage: make_csv.py <raw-dir> [<raw-dir> ...] > rows.csv

Each <raw-dir> holds one sub-directory per BLAS (openblas, netlib) of
<row>-r<k>.out files, where <row> is <tag>-<T>-<variant> (hch4-300-Acons,
proton-150-old, direct-hch4-300, ...).  The exit status is the last line of
each file.  `ln_kappa_gap_to_direct` is |ln kappa - the direct engine's value
for the same system, temperature and BLAS|; it is empty where no rate was
reported.  Forces and Hessian-vector products (hvps) are the true-engine
evaluations the run spent: loop plus validation passes (`total_*`) for the
validated binary, loop only for the binaries that had no validation.  Where a
run printed no LOCALGP or SPENT line (an early refusal) the counts are empty.
"""
import csv, glob, os, re, statistics, sys


def kv(line):
    return dict(re.findall(r"(?<![\w])(\w+)=(\S+)", line))


def parse(path):
    txt = open(path, errors="replace").read()
    r = {"file": os.path.basename(path)}
    m = re.search(r"^exit (\d+)", txt, re.M)
    r["exit"] = m.group(1) if m else "none"
    for line in txt.splitlines():
        if line.startswith("LOCALGP system"):
            r["lg"] = kv(line)
        elif line.startswith("LOCALGP failed"):
            r["failed"] = line[len("LOCALGP failed: "):]
        elif line.startswith("SPENT"):
            r["spent"] = kv(line)
        elif line.startswith("DIRECT"):
            r["direct"] = kv(line)
    return r


def mean(xs):
    return statistics.mean(xs) if xs else None


def sd(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0 if xs else None


def num(x, fmt):
    return "" if x is None else format(x, fmt)


FIELDS = [
    "run", "blas", "row", "system", "T_K", "curvature", "variant", "n",
    "settled", "exit_status", "ln_kappa", "ln_kappa_gap_to_direct",
    "loop_forces", "validation_forces", "total_forces",
    "loop_hvps", "validation_hvps", "total_hvps",
    "validation_passes", "rounds", "wall_s_mean", "wall_s_sd", "outcome",
]
CURV = {"hch4": "true", "hchft": "final-true", "proton": "true", "protonft": "final-true"}
VARIANT = {"old": "old: conservative, no validation (08570ec4)",
           "r6": "r6: energy-scale, no validation (975bc3b2)",
           "Acons": "(A) conservative", "Aes": "(A) energy-scale",
           "direct": "direct engine"}


def collect(raw):
    rows = []
    for blas_dir in sorted(glob.glob(os.path.join(raw, "*", ""))):
        blas = os.path.basename(os.path.dirname(blas_dir))
        groups = {}
        for f in sorted(glob.glob(blas_dir + "*.out")):
            g = re.sub(r"-r\d+\.out$", "", os.path.basename(f))
            groups.setdefault(g, []).append(parse(f))
        direct = {}
        for g, rs in groups.items():
            if g.startswith("direct-") and "direct" in rs[0]:
                direct[g[len("direct-"):]] = float(rs[0]["direct"]["ln_kappa"])
        for g, rs in groups.items():
            parts = g.split("-")
            if parts[0] == "direct":
                tag, T, var = parts[1], parts[2], "direct"
                key = f"{tag}-{T}"
            else:
                tag, T, var = parts
                key = f"{tag}-{T}"
            sysname = "hch4" if tag.startswith("hch") else "proton"
            dkey = f"{sysname}-{T}"
            ref = direct.get(dkey)
            lgs = [r["lg"] for r in rs if "lg" in r]
            conv = [l for l in lgs if l.get("converged") == "true"]
            lk = [float(l["ln_kappa"]) for l in conv]
            gaps = [abs(x - ref) for x in lk] if ref is not None else []
            if var == "direct":
                ds = [r["direct"] for r in rs if "direct" in r]
                lk = [float(d["ln_kappa"]) for d in ds]
                gaps = []
                forces = [float(d["true_forces"]) for d in ds]
                hvps = [float(d["true_hvps"]) for d in ds]
                walls = [float(d["wall_s"]) for d in ds]
                row = dict(settled=f"{len(ds)}/{len(rs)}", forces=(forces, None, forces),
                           hvps=(hvps, None, hvps), passes=None, rounds=None, outcome="direct engine")
            else:
                walls = [float(l["wall_s"]) for l in lgs]
                if not lgs:
                    walls = [float(r["spent"]["wall_s"]) for r in rs if "spent" in r]
                has_val = any("validations" in l for l in lgs) or any(
                    "validations" in r.get("spent", {}) for r in rs)
                src = lgs if lgs else [r["spent"] for r in rs if "spent" in r]
                lf = [float(s["true_gradient"]) for s in src if "true_gradient" in s]
                lp = [float(s["true_curvature_products"]) for s in src
                      if "true_curvature_products" in s]
                vf = [float(s.get("validation_true_forces", 0)) for s in src] if has_val else None
                vp = [float(s.get("validation_true_products", 0)) for s in src] if has_val else None
                tf = [float(s["total_true_forces"]) for s in src] if has_val and src and all(
                    "total_true_forces" in s for s in src) else lf
                tp = [float(s["total_true_products"]) for s in src] if has_val and lgs else lp
                passes = [float(s.get("validations", 0)) for s in src] if has_val else None
                rounds = [float(l["rounds"]) for l in lgs] if lgs else None
                fails = sorted({r["failed"] for r in rs if "failed" in r})
                if conv:
                    outcome = "converged" if not fails else "mixed"
                elif fails:
                    outcome = "refused: " + fails[0]
                elif lgs:
                    outcome = "not settled within its rounds, no rate"
                else:
                    outcome = "no result (exit %s)" % ",".join(sorted({r["exit"] for r in rs}))
                row = dict(settled=f"{len(conv)}/{len(rs)}", forces=(lf, vf, tf),
                           hvps=(lp, vp, tp), passes=passes, rounds=rounds, outcome=outcome)
            lf, vf, tf = row["forces"]
            lp, vp, tp = row["hvps"]
            rows.append({
                "run": os.path.basename(os.path.normpath(raw)), "blas": blas, "row": g,
                "system": sysname, "T_K": T,
                "curvature": "-" if var == "direct" else ("final-true" if (tag, T) == ("hch4", "300") else CURV[tag]),
                "variant": VARIANT[var], "n": len(rs), "settled": row["settled"],
                "exit_status": "/".join(sorted({r["exit"] for r in rs})),
                "ln_kappa": num(mean(lk), ".9f"),
                "ln_kappa_gap_to_direct": num(max(gaps) if gaps else None, ".3e"),
                "loop_forces": num(mean(lf), ".0f") if lf else "",
                "validation_forces": num(mean(vf), ".0f") if vf else "",
                "total_forces": num(mean(tf), ".0f") if tf else "",
                "loop_hvps": num(mean(lp), ".0f") if lp else "",
                "validation_hvps": num(mean(vp), ".0f") if vp else "",
                "total_hvps": num(mean(tp), ".0f") if tp else "",
                "validation_passes": num(mean(row["passes"]), ".1f") if row["passes"] else "",
                "rounds": num(mean(row["rounds"]), ".0f") if row["rounds"] else "",
                "wall_s_mean": num(mean(walls), ".3f") if walls else "",
                "wall_s_sd": num(sd(walls), ".3f") if walls else "",
                "outcome": row["outcome"],
            })
    return rows


def main():
    w = csv.DictWriter(sys.stdout, FIELDS, lineterminator="\n")
    w.writeheader()
    for raw in sys.argv[1:]:
        for r in collect(raw):
            w.writerow(r)


if __name__ == "__main__":
    main()
