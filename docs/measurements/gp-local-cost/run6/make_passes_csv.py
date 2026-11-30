#!/usr/bin/env python3
"""One CSV row per validation pass logged by the raw si-gpridge-local runs.

usage: make_passes_csv.py <raw-dir> > passes.csv

<raw-dir> holds openblas/ and netlib/ with the <row>-r<k>.out logs that
make_csv.py reads.  A pass is a `VALIDATE <n> hybrid=.. validated=.. gap=..
true_forces=.. true_products=.. wall_s=..` line.  `validated` and `gap` are
empty where the true engine refused the pass.
"""
import csv, glob, os, re, sys

FIELDS = ["blas", "log", "pass", "hybrid", "validated", "gap",
          "true_forces", "true_products", "wall_s"]


def main(root):
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(FIELDS)
    for blas in ("openblas", "netlib"):
        for path in sorted(glob.glob(os.path.join(root, blas, "*.out"))):
            for line in open(path, errors="replace"):
                if not line.startswith("VALIDATE "):
                    continue
                n = line.split()[1]
                kv = dict(re.findall(r"(\w+)=(\S+)", line))
                clean = lambda v: "" if v in (None, "None") else v
                out.writerow([blas, os.path.basename(path), n,
                              clean(kv.get("hybrid")), clean(kv.get("validated")),
                              clean(kv.get("gap")), kv.get("true_forces"),
                              kv.get("true_products"), kv.get("wall_s")])


if __name__ == "__main__":
    main(sys.argv[1])
