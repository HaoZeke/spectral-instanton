# bead-multigrid: negative record (not merged)

## Scope

This note records why the bead-multigrid speedup lane was not merged.
It is a negative result record, not a recommendation for production routing.

## Patch provenance and replay anchor

The evaluated change is unmerged.

- Unmerged author commit id: `3f49adfd` (not reachable from repository refs)
- Unmerged tree id: `71b58104dfc60c63ec223d393e969758ddc987a6` (not merged)
- Reachable replay base: `develop` at `3060c2cee5a2dd7a389d319e6f0c1cdfbb39127b`
- Committed patch file: `docs/measurements/bead-multigrid/bead-multigrid-1-unmerged.patch`
- Patch file sha256: `09d677ebf152a7cda2837ceb46c733b44e9e538a1c67aaf93237908ce12bb6ce`
- Stable git patch-id: `79a7c4b48c766f8e899953a60beb9783588579c3`

A deterministic replay script is committed at
`docs/measurements/bead-multigrid/repro/replay.sh`.
It reapplies the patch to a reachable base and reruns serial measurements with
`--test-threads=1`, `OPENBLAS_NUM_THREADS=1`, and `OMP_NUM_THREADS=1`.

## Committed evidence table

All rows below are backed by committed text logs under
`docs/measurements/bead-multigrid/logs/`.
Long-form historical logs remain external.

| Claim | Value | Evidence file |
|---|---|---|
| proton 50 K matched rows (`ladder-indep` vs `ladder-multigrid`) | `newton=39`, `forces=5847`, `hvps=55466` | `rows-head-netlib.log` |
| H+CH4 100 K matched rows (`ladder-indep` vs `ladder-multigrid`) | `newton=34`, `forces=3947`, `hvps=51467` | `rows-head-netlib.log` |
| `BetaRecycled` 50 K drift (Netlib) | `5274.9484166539769 -> 5274.9484166700422` | `rows-base-netlib.log`, `rows-head-netlib.log` |
| `BetaRecycled` 50 K drift (OpenBLAS) | `5274.9484166572493 -> 5274.9484166707944` | `rows-base-openblas.log`, `rows-head-openblas.log` |
| prolongation minus lift maxima (fixed chirp map) | absolute `3.7e-14`, relative `7.6e-14` | `prolong-vs-lift-netlib.log` |
| proton 50 K HVP split | total `55466`, determinant `12114` | `rows-scratch-min24-netlib.log` |
| floor-24 table backend | Netlib | `rows-scratch-min24-netlib.log` |
| floor-24 100 K (`default/BetaRecycled/multigrid`) | `26193 / 17473 / 25582` | `rows-scratch-min24-netlib.log` |
| floor-24 50 K (`default/BetaRecycled/multigrid`) | `55466 / 53783 / 50316` | `rows-scratch-min24-netlib.log` |

## Why the lane was rejected

### 1) Matched-success rows were fallback rows

For proton 50 K and H+CH4 100 K, the reported matched-success counters are
identical between `ladder-indep` and `ladder-multigrid`.
Those rows are therefore not evidence of seeded multigrid speedup.

### 2) Existing `BetaRecycled` behavior changed

The patch perturbed `BetaRecycled` 50 K values on both backends:

- Netlib: `5274.9484166539769 -> 5274.9484166700422`
- OpenBLAS: `5274.9484166572493 -> 5274.9484166707944`

This is a behavior change to an existing route, not just a new route addition.

### 3) Prolongation adds no practical information for a fixed chirp map

When the chirp map (`theta`, `sigma`) is fixed between coarse and fine levels,
the measured prolongation-vs-lift deltas stay at roundoff scale
(max absolute `3.7e-14`, max relative `7.6e-14`).

### 4) Coarse-floor basin failures persist

The hardcoded low coarse floor destabilizes seeded progression.
Raising the floor to 24 modes (scratch instrumentation) improves proton 100 K
and proton 50 K orbit solves, but proton 20 K still fails later with
`the sector extrapolation stopped converging at level 8`.

### 5) Determinant work caps total savings

At proton 50 K, determinant HVPs are `12114` out of total `55466`.
Even with orbit-side savings, that fixed determinant share limits end-to-end gain.

## 26193 vs 35900 at proton 100 K

This is code drift, not a route difference.

- The `4424 / 35900 / 35` row in `docs/measurements/beta-recycle-counts.csv`
  (columns `forces / hvps / newton_steps`) was produced by
  `cargo run --release --example beta_recycle_counts -- table` at commit
  `33d4cf70` and predates later `cold.rs` changes
  (`docs/measurements/bead-multigrid/logs/proton-100-cold-33d4cf70.log`).
- At replay base `3060c2ce`, `cargo run --release --example beta_recycle_counts -- table --cold-only`
  reports proton 100 K `cold_ln_kappa` as `3007 / 26193 / 36`
  (columns `forces / hvps / newton_steps`)
  (`docs/measurements/bead-multigrid/logs/proton-100-cold-3060c2ce.log`).

## Conclusion

Do not land the bead-multigrid lane as a performance feature in this form.
The recorded negatives are: fallback-driven matched rows, drift in existing
`BetaRecycled` behavior, fixed-map prolongation effectively equivalent to lift,
basin failures at coarse truncation, and determinant-cost caps.
