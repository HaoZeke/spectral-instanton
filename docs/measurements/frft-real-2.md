# LCT/FrFT basis comparison on real instanton paths

This note narrows the conclusion of `chirp-transform-frft.md`. The coupled
proton well and the analytic CBE surface are model systems; they cannot by
themselves support a general statement about molecular instantons. The
comparison here uses the deposited GFN2-xTB malonaldehyde paths and LSTH
H+H2 paths. H+CH4/CBE is retained as a many-coordinate sensitivity and
in-solver-count check, not as the decisive real-surface evidence.

## Result

On the systems measured here, no global linear chirp reduces the
velocity-window radius at residual `2e-6`. Integer-radius plateaus are reported
canonically at `kappa = 0`, rather than at the negative edge encountered first
by the old scan. The residual energy at the selected radius is retained as a
secondary plateau diagnostic and is exactly even in `kappa`.
That diagnostic selects `|kappa| = 0.1` inside the unchanged plateau for
H+CH4 plain 150/100 K and warped 100 K; it selects zero on the other rows.
These are residual differences within the same integer basis size, not mode
savings or a preferred chirp sign.

Anisotropy does not reverse that result. Separate heavy-atom, transferring-H,
and spectator-H scans on malonaldehyde give no radius reduction. On H+CH4,
the incoming-H block saves one mode at 150 and 100 K, but applying the three
block-specific chirps together leaves the global radii unchanged at 19 and
33. The curved many-atom path therefore changes fitted rates slightly without
making an anisotropic LCT window smaller.

The existing real arcsinh map is a different result: it saves one mode on
malonaldehyde at 150 K and three at 100 K, and saves two and seven modes on
H+CH4 at 150 and 100 K. It is worse by one mode on the short 250 and 200 K
malonaldehyde paths and ties on LSTH H+H2. Adding an LCT chirp after that warp
never improves the radius. This supports keeping the nonlinear arcsinh map
opt-in or objective-selected while rejecting a new linear LCT/FrFT feature.

After like-for-like parity counting, Hermite-Gauss still loses on all nine
rows: 25, 27, 23, 21 functions on symmetric malonaldehyde and 29, 35 on
symmetric H+H2. H+CH4 is asymmetric, so halving does not apply; its optimized
raw counts remain 54, 129, 147. Its midpoint-centred raw counts are 57, 149,
173, reported to make the non-applicability explicit.

The cosine and arcsinh windows halve under the same mirror symmetry, so the
like-for-like comparison is against their kept counts, not their radii:
malonaldehyde 3/4/5/7 (cosine) and 3/4/5/6 (arcsinh), H+H2 4/5 for both.
Hermite-Gauss still needs 3.0 to 8.3 times as many functions. At 1,024 panels
the H+CH4 150 and 100 K raw counts are 124 and 140, not 129 and 147;
the other rows do not change (`chirp-transform-frft.md`).

The complete radii are in `frft-real-2/basis.tsv`; group scans are in
`frft-real-2/anisotropy.tsv`.

## Method

The fast unitary `O(N log N)` LCT, alias checks, residual-energy definition,
Hermite recurrence, and scan code are reused from the prior kit. Imported
cosine paths are first fitted with the production kinetic-moment arcsinh map
and reprojected without a surface call. Plain windows are evaluated in
physical `theta`; arcsinh windows are evaluated in fitted `phi`.

The LCT grid has 2,048 half-period panels. The linear scan is
`kappa = -4.0, -3.9, ..., 4.0`; collective-coordinate scans use
`-2.0, -1.9, ..., 2.0`. Full rotations, shears, and scales still collapse to
the input chirp rate `a/b` for a centred symmetric window, as derived and
tested in the prior note. Hermite-Gauss scans use 512 panels, up to 200
orders, 24 logarithmic widths, and 21 centres. A symmetric midpoint-centred
path uses only one Hermite parity, so the like-for-like count is
`ceil(K_pi/2 / 2)`, not the raw total order cutoff `K`. H+CH4 has
`theta* != pi/2`; no parity vanishes there and its raw optimized count is the
like-for-like count. Repeating the 250 K malonaldehyde row at 1,024 panels and
400 raw orders gives the same raw count, 49, hence 25 active-parity functions.

Malonaldehyde uses the deposited 8, 16, 16, and 64 cosine paths at 250, 200,
150, and 100 K. Its `omega_max` is the largest certified stationary-point
mass-weighted curvature. H+H2 uses DCT-I projections of the deposited
512-frame and 2,048-frame LSTH paths at 310.30 and 258.58 K; no converged
206.86 K spectral path was deposited. Its conservative scale is the measured
LSTH saddle curvature. These scales affect the absolute residual convention,
not the observed equality between zero and fitted linear chirps.

## Solver counts and bars

Where the Rust production solver is available, `frft-real-2/counts.tsv`
compares the kinetic-moment arcsinh map, plain cosine, and the separate
opt-in `ColdGridMap::CosineDecay` kit. At H+CH4 150 and 100 K,
`CosineDecay` uses 18,806 and 50,690 total HVPs, below both alternatives,
with mixed Newton/force tradeoffs. At 300 K `CosineDecay` gives
12 / 5,895 / 645 (Newton / HVP / forces), between plain cosine and production
in HVPs and forces while using two fewer Newton steps than production.

The 300 K production and cosine values differ in `ln kappa` by `2.03e-6`.
Their individual bars are `5.247e-5` and `5.253e-5`; the comparison bar is
their sum, `1.050e-4`. The 150 and 100 K `CosineDecay` referee gaps are
`4.49e-8` and `1.83e-7`, below their summed bars. No tolerance was changed.

`CosineDecay` is per-system opt-in only. It regresses proton 100 K HVPs by
7.5% (`35,900 -> 38,604`) and proton 50 K by 22.7%
(`55,466 -> 68,035`). Where measured, `chirp-deep-2` supersedes it and lowers
all three counts simultaneously (for example CBE 150 K
19 / 19,592 / 1,892 and CBE 100 K 29 / 44,929 / 3,714).

The malonaldehyde kit uses the older Python cosine solver and has no
like-for-like Rust chirp arm; its deposited surface counts are reported
without inventing a comparison. LSTH H+H2 has path snapshots at two
temperatures, but the 310.30 K determinant ladder does not settle and the
258.58 K Newton rate run did not finish. Those rows are basis measurements,
not successful rates.

## Unavailable systems and refusals

- Flexible-TIP4P water dimer still has no converged instanton. At 0.95
  `Tc`, the four-cosine continuation refuses because the true MINRES residual
  is `9.497434008482629e-4`, above its certified `9.197652693756617e-4`
  bound. The check was not loosened and the failed two-cosine seed was not
  treated as a path.
- The two externally supplied ammonia-borane input sets (not deposited in
  this repository) do
  contain the PySCF B3LYP/def2-SV(P)+gCP driver, basis, geometries, and Rust
  host. They do not contain a deposited converged
  `orbit_{T}_sample0.f64`, so no post-hoc basis scan is possible without
  rerunning the multi-hour serial DFT arm. The historical 300/250/200 K rows
  were withdrawn with the second input set because their Hill determinant
  used the squared-exponential jet; no replacement analytic-product sample
  has been run.
- H+H2 at 206.86 K has a converged i-PI path but no finished spectral path
  suitable for this like-for-like transform comparison.

## Decision

No library feature is added. On the measured malonaldehyde and LSTH H+H2
paths, a global LCT/FrFT chirp does not beat zero; on the measured
many-coordinate H+CH4 model, per-collective-coordinate chirps do not reduce
the combined radius. This docs-only kit supersedes the scope and counting
claims of `chirp-transform-frft.md`, while retaining its transform derivation.
