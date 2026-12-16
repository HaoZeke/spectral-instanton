"""asv entry for the collinear LSTH comparison.

The result is 1 when every required temperature meets the success rule.
The result is 0 when any required temperature misses that rule.
A temperature passes when both ladders are complete.
The absolute ln k gap is at most the sum of the two bars.
The i-PI bar uses two guarded endpoints, first 64 beads and 128 beads.
A refused 256-bead endpoint stops the ladder with success 0.
The Snakefile reruns the spectral arm and the i-PI arm.
The benchmark allows 600 seconds.
Opt-in temperatures stay out of this result.
"""

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from h3lsth_ipi import TEMPERATURES


class LsthIpi:
    timeout = 600

    def track_success(self):
        bench = Path(__file__).resolve().parents[1]
        env = os.environ.copy()
        env.setdefault("H3IPI_REPEATS", "6")
        env.setdefault("H3IPI_TEMPS", "310.295696,258.579747")
        env.pop("H3IPI_EXTRA_TEMPS", None)
        subprocess.run(
            [
                "snakemake",
                "-c1",
                "--force",
                "--snakefile",
                str(bench / "Snakefile"),
                "lsth_ipi_rates",
            ],
            check=True,
            cwd=bench,
            env=env,
        )
        text = (bench / "results" / "comparison.csv").read_text().strip().splitlines()
        successes = []
        for line in text[1:]:
            fields = line.split(",")
            if float(fields[0]) in TEMPERATURES:
                successes.append(fields[8] == "1")
        if len(successes) != len(TEMPERATURES):
            return 0.0
        return 1.0 if all(successes) else 0.0
