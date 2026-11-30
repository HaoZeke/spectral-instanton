# Linear canonical and fractional Fourier bases for the instanton orbit (`chirp-transform-frft`)

Stack base: `ac07197701646e98483d20933c544a384371b8cb` (`cold-shooting`).
Toolchain: `rustc 1.88.0`, `OPENBLAS_NUM_THREADS=1`, `--test-threads=1`, system netlib
BLAS/LAPACK for the reference runs. Docs-only kit: no file under `crates/` changes.

The arcsinh-chirped cosine basis (`crates/spectral-instanton/src/chirp.rs`) is due to
Debabrata Goswami (Phys. Rev. Lett. 88, 177901).

Scope correction: these six rows (the two-coordinate proton well at 150, 100, 50 and
20 K, and the analytic CBE surface at 150 and 100 K, one orbit each) are model-system
evidence. `frft-real-2.md` supersedes any generalisation from them and repeats the basis
comparison on deposited malonaldehyde and LSTH H+H2 paths.

## Verdict

On these six model rows, a linear canonical transform (LCT) basis, with the
fractional Fourier transform (FrFT) as its rotation subfamily, does not provide
a production-rung reduction. This statement is scoped to the rows measured.

1. **The family collapses.** The span of a `K`-sample window in the output domain of an LCT
   depends on the matrix only through the input chirp rate `κ = a/b`. Rotation angle, shear
   and output scaling are different parameterisations of `κ` plus a window position and a
   window width. A fit over the symplectic group is a one-parameter fit.
2. **The radius-minimizing plateau contains `κ = 0` on five rows.** Those
   plateaus are reported canonically at zero; their old negative values were
   scan-order artefacts (the scan visits the negative edge first). The residual is exactly
   even in `κ` for a real even orbit, so `κ = 0` is a stationary point and a nonzero
   best `κ` has no identified sign. Proton 20 K alone saves two raw window nodes at
   `|κ| = 0.6`, below one production rung.
3. **After the arcsinh warp, zero is again on the minimum-radius plateau
   except at proton 50 K.** That row saves two raw window nodes at
   `|κ| = 0.2`, also below one production rung. `|κ| = 1` on top of the warp
   costs 1.04 to 3.5 times the modes.
4. **Hermite–Gauss counting must respect midpoint parity on both sides.** The raw
   total-order cutoffs are not like-for-like with the one-sided Fourier radius, but neither
   is the halved Hermite–Gauss count like-for-like with the unhalved window radius: at
   `c = π/2` the same mirror symmetry removes half of the cosine and arcsinh modes too. With
   every family restricted to the dominant parity of each component, the proton counts are
   Hermite–Gauss 100, 58, 31 and 57 at 150, 100, 50 and 20 K (107 at 150 K at 512
   panels), against arcsinh 11, 14, 31 and 47 and cosine 13, 19, 38 and 94. Hermite–Gauss
   therefore ties arcsinh at proton 50 K (31 against 31), beats the cosine window there
   (31 against 38), and loses to arcsinh at 150, 100 and 20 K. The earlier statement that it
   beats the raw arcsinh radius at 50 K (31 against 61) and 20 K (57 against 93) compared a
   halved count with an unhalved one. On every real row with a mirror map it needs 3.0 to 8.3
   times the functions of either window. CBE has no orthogonal mirror map, so its comparison
   is all-orders only. No verdict flips.
5. **The truncation bar of a fitted basis is derived and measured** (below). It is
   `E² + λ E` with `E` the energy-norm tail, `λ` a measured first-order sensitivity of
   `ln κ`. It predicts the forced-`K` solver error to 0.95 to 0.99 on proton
   150/100 K; proton 50 K and CBE are conservative at 0.10 to 0.60. It is not
   a-priori: `E` is the tail of the truncated converged orbit, so the bar can be evaluated only
   after the orbit exists. It is a post-hoc companion to the solver's doubling certificate,
   not a replacement.

The cheap fast algorithms are implemented and verified (`lct.rs.txt` in the kit), but there is
nothing in the solver for them to accelerate.

## Verdict table

| Question | Answer |
|---|---|
| Fit rotation and shear to the orbit | One parameter, `κ`; the minimum-radius plateau contains zero except for two-node raw-window gains at proton 20 K plain and proton 50 K warped |
| Modes against cosine | Equal on five rows; proton 20 K saves two raw nodes, below one production rung; 1.00 to 2.76 times more at `|κ| = 1` (1.00 to 1.07 at proton 50 and 20 K) |
| Hermite–Gauss against cosine and arcsinh, parity-restricted all round | Ties arcsinh only at proton 50 K (31 against 31); loses at proton 150, 100, 20 K and on every real row |
| Modes against the production chirp | The production chirp needs 17 to 93 velocity-window modes where the unwarped cosine needs 19 to 187; adding an LCT on top changes nothing at `κ ≈ 0` |
| Fast discrete FrFT/LCT | `O(N log N)`, unitary, verified; no consumer |
| Truncation bar | `E² + λ E`, evaluated on the converged orbit (post-hoc); `λ = 0.043, 0.043, 0.16, 0.28, 0.17` (proton 150/100/50, CBE 150/100) |
| Newton/HVP/forces against cosine and chirp | Measured at `κ = 0` only (the cosine row); no solver run at `κ ≠ 0`, because the solver is real and a linear chirp is complex |
| Proton 20 K | Not changed: the base refuses with typed `Index` (Morse index 0, not 1) at 192 cosines; with the index check bypassed in the lab the sector determinant refuses; in-solver cosine is refused earlier (typed `Runtime`) |

## The family

For a symplectic matrix `M = [[a, b], [c, d]]` with `a d − b c = 1` and `b ≠ 0`,

```
(L_M f)(u) = (i b)^(-1/2) ∫ exp[ iπ (d u² − 2 u t + a t²) / b ] f(t) dt
```

The FrFT of angle `α` is the rotation `[[cos α, sin α], [−sin α, cos α]]`. Multiplication
by the chirp `exp(iπ c t²)` is the shear `[[1, 0], [c, 1]]`. A linear chirp of the orbit is a
shear in time–frequency.

The sampled algorithm is a diagonal quadratic phase, an FFT, then a diagonal quadratic phase.
It is unitary when `Δu Δt = |b| / N` and alias-free when the quadratic phase steps stay
at or below `π`. Both are checked and a violating grid is refused with a typed error. The
kit's `lct.rs.txt` holds it, with unit tests for the matrix algebra, equality with the double
sum, `L⁻¹ = L†` with Parseval, the Hermite–Gauss eigenvalues `exp(−i n α)`, and refusal of
aliased and degenerate grids.

The orbit is real, even about `τ = 0` and `τ = β/2`, and expanded on the half period
`θ ∈ [0, π]` (`θ = 2π τ / β`). The window that matters is a symmetric radius `w` about
`u = 0`: the smallest `w` for which projecting the even-extended velocity signal onto the
window leaves the energy-norm residual

```
E²(e) = ω ∫ e_θ² dθ + (Ω² / ω) ∫ e² dθ,    ω = 2π/β,  Ω = ω_max
```

below `η = 2e-6`.

## The collapse

Let `W` be the diagonal projector onto a window of output samples. The window span in the
input domain is `L⁻¹ W L`'s range. The output chirp `exp(iπ d u² / b)` is a unimodular diagonal
operator, so it commutes with `W` and drops out of the span. The output scale is absorbed
into the window width. What remains is

```
range = exp(−iπ κ t²) · { f : f̂ supported on the window },   κ = a / b
```

so the span depends on `(κ, window position, window width)` and on nothing else. A shift in
`θ` is a window position; the width is `K`. For the real, even orbit the window is
centred, which leaves `κ`. The three-parameter family `(α, c₁, s)` (rotation, pre-shear, scale) that
`lct_landscape` scans on a grid (871 feasible points for the velocity signal) reproduces the one-parameter result
(`data/lct_landscape.txt`): the best radius equals the Fourier radius or is within two nodes of it
(proton 50 K at `η = 2e-8`: 89 against 91; proton 20 K: 185 against 187, 223 against 225;
all other rows and both signals and both `η = 2e-6, 2e-8` equal the Fourier radius).

`κ = 0` is the plain cosine window. The production map is `x(φ) = Σ c_k cos(kφ)` with `φ` an
arcsinh warp of `θ` about `θ*` of width `σ`; it is a nonlinear member of this class that no
LCT matrix reaches, and `σ → ∞` is the cosine basis.

## Minimum window by `κ`

`lct_kappa_scan` (`data/kappa_scan.txt`): the smallest window radius for `η = 2e-6` on the
velocity signal, scanned over `κ ∈ [−4, 4]` in steps of 0.1 (columns show integer `κ`).

| Row | `κ = 0` | best (at `|κ|`) | `|κ| = 1` | `|κ| = 4` |
|---|---:|---:|---:|---:|
| proton 150 K | 25 | 25 (0.0) | 69 | 147 |
| proton 100 K | 37 | 37 (0.0) | 53 | 121 |
| proton 50 K | 75 | 75 (0.0) | 80 | 110 |
| proton 20 K | 187 | 185 (0.6) | 187 | 215 |
| CBE 150 K | 19 | 19 (0.0) | 38 | 99 |
| CBE 100 K | 33 | 33 (0.0) | 39 | 99 |

Where the integer radius ties, the table chooses `κ = 0` rather than the
negative edge visited first by the scan. Residual `E²` at that radius is a
secondary diagnostic and is exactly even in `κ` (`data/kappa_scan.txt` has identical `+κ` and
`−κ` columns at every integer `κ`), so the proton 20 K and warped proton 50 K gains are
stated as `|κ|`: the sign is not identified. The position signal gives a finite
window only at `κ = 0` (the chirped windows do not reach `η` at any radius
that the grid holds).

After the arcsinh warp (`lct_after_the_arcsinh_warp`, `data/arcsinh_lct.txt`; the LCT acts on the
signal as a function of the warped angle `φ`):

| Row | `κ = 0` | best (at `|κ|`) | `|κ| = 1` |
|---|---:|---:|---:|
| proton 150 K | 21 | 21 (0.0) | 74 |
| proton 100 K | 27 | 27 (0.0) | 60 |
| proton 50 K | 61 | 59 (0.2) | 66 |
| proton 20 K | 93 | 93 (0.0) | 97 |
| CBE 150 K | 17 | 17 (0.0) | 42 |
| CBE 100 K | 26 | 26 (0.0) | 44 |

The warp reduces the radius from 25/37/75/187/19/33 to
21/27/61/93/17/26. The minimum-radius plateau contains zero except at proton
50 K, where `|κ| = 0.2` saves two raw nodes, below one rung of the `3·2^j`
ladder.

Hermite–Gauss functions (`data/hermite_gauss.txt` for the first all-orders scan,
`data/hermite_parity.txt` for the recount): best count over a scan of 24 scales and 21 centres,
`η = 2e-6`, 1,024 panels, up to 400 functions. "All" counts every order. "Kept" counts the
orders of the dominant parity of each component for Hermite–Gauss, and the retained Fourier
indices of that parity for the cosine and arcsinh windows. All three families halve (to within
one function), so only the kept columns are like-for-like with each other. Where the
coordinates are mixed, a mirror map `S` with `f(π − t) = S f(t)` is fitted by orthogonal
Procrustes (polar factor of `Σ f(π − t) f(t)ᵀ`, singular values below `1e-10` of the top
dropped) and the coordinates are rotated into the eigenvectors of `S`; the energy norm is
invariant under the rotation. Rows with no orthogonal mirror map within `1e-4` relative
(CBE, relative mismatch 0.1 to 1.2) are all-orders only.

| Row | HG all | HG kept | cosine all / kept | arcsinh all / kept |
|---|---:|---:|---:|---:|
| proton 150 K | 200 | 100 | 25 / 13 | 21 / 11 |
| proton 100 K | 112 | 58 | 37 / 19 | 27 / 14 |
| proton 50 K | 61 | 31 | 75 / 38 | 61 / 31 |
| proton 20 K | 113 | 57 (†) | 187 / 94 (†) | 93 / 47 (†) |
| CBE 150 K | 124 | no mirror map | 19 | 17 |
| CBE 100 K | 140 | no mirror map | 33 | 26 |
| malonaldehyde 250 K | 49 | 25 | 4 / 3 | 5 / 3 |
| malonaldehyde 200 K | 53 | 27 | 6 / 4 | 7 / 4 |
| malonaldehyde 150 K | 46 | 23 (†) | 9 / 5 (†) | 8 / 5 (†) |
| malonaldehyde 100 K | 42 | 21 | 13 / 7 | 10 / 6 |
| H+CH4 300 K | 54 | no mirror map | 6 | 6 |
| H+H2 310.30 K | 57 | 29 | 7 / 4 | 7 / 4 |
| H+H2 258.58 K | 69 | 35 | 9 / 5 | 9 / 5 |

(†) Symmetrised orbit; see Limits.

The H+CH4 150 and 100 K rows are the CBE rows above. The quadrature matters at the 7% level:
at 512 panels proton 150 K gives 214 (107 kept), proton 100 K 116, CBE 150 and 100 K 129 and
147 (`frft-real-2/basis.tsv`), against 200, 112, 124 and 140 at 1,024 panels; the proton 50 and
20 K, malonaldehyde, H+H2 and H+CH4 300 K counts do not change. The 200 at proton 150 K is
therefore a 1,024-panel value and not a `kmax = 200` boundary.

## Truncation bar

Let `q*` be the converged orbit and `e = q_K − q*` the error of a `K`-term truncation, in
mass-weighted coordinates. `E` is the half-period energy norm above, in `q`-space.

**Action.** With `J = −d²/dτ² + V''`, `ΔS = ½⟨e, J e⟩ + O(e³)` over a full period. Since
`|V''| ≤ Ω²` along the orbit, `|⟨e, J e⟩| ≤ ∫(ė² + Ω² e²) dτ = 2 E²` on the full period
(twice the half period), so `|ΔS| ≤ E² + O(E³)`. The bound is saturated by high-frequency
tail modes, where the kinetic term dominates, so `|ΔS| / E² → 1` as `K` grows.

Measured (`data/bar_data.txt`, all 6 rows, `K` from 6 to 256, both families): the
supremum of `|ΔS| / E²` is 0.90 to 0.93 for `E > 1e-3` and 0.92 to 0.98 for `E > 1e-5`
(below that the action difference is at roundoff). The ratio never exceeds 1.

**Prefactor, phase and rotation.** `Δ(ln det + phase + rot) = ⟨g, e⟩ + O(E²)`, so
`|·| ≤ λ E` for `λ` the supremum of `|Δ| / E` in the perturbative window. The
phase and rotation parts are small: `|Δ phase| / E ≤ 5.4e-4` for the proton rows and
`1.5e-2` for CBE; `|Δ rot| / E ≤ 1.1e-5`.

**Bar.**

```
bar_trunc(K) = E_K² + λ E_K
```

`λ` is calibrated on the window `E ≤ 1e-3` over both families, and points whose
`|Δ ln κ|` is below the determinant extrapolation floor `3e-8` are excluded.

| Row | `λ` cosine | `λ` chirp | `λ` used | held-out cos → chirp | chirp → cos |
|---|---:|---:|---:|---:|---:|
| proton 150 K | 0.0418 | 0.0429 | 0.0429 | 1.027 | 0.974 |
| proton 100 K | 0.0406 | 0.0425 | 0.0425 | 1.045 | 0.957 |
| proton 50 K | 0.1407 | 0.1557 | 0.1557 | 1.102 | 0.900 |
| CBE 150 K | 0.2420 | 0.2810 | 0.2810 | 1.161 | 0.861 |
| CBE 100 K | 0.1362 | 0.1703 | 0.1703 | 1.246 | 0.800 |

The held-out columns are the largest ratio `|Δ ln κ| / bar` when `λ` is calibrated on one
family and tested on the other, over points whose predicted bar is at most `2e-4`.
`λ` is a property of the orbit, not the basis; a value calibrated on one family
under-covers the other by up to 25%, which is the calibration uncertainty. The `λ` used is the
larger of the two, which covers both families (joint ratio 0.997 to 1.000). Proton 20 K has no
determinant, so only the action and phase parts can be measured there (`|ΔS| / E²` is 0.43 to 0.92 over the
resolved `K`).

Independent check against the full solver at fixed `K` (`data/forced_k.txt`), where
the orbit is a Galerkin solution in the `K`-term basis rather than a truncation of the converged
orbit, restricted to bars between `1e-7` (the solver's own terminal tolerance `tol/√N`,
which sums with the truncation bar) and `2e-4`:

| Row | Family | `K` | `E` | bar | measured `|Δ ln κ|` | ratio |
|---|---|---:|---:|---:|---:|---:|
| proton 150 K | chirp | 24 | 2.37e-4 | 1.02e-5 | 9.95e-6 | 0.97 |
| proton 150 K | cosine | 24 | 1.92e-3 | 8.60e-5 | 8.49e-5 | 0.99 |
| proton 150 K | cosine | 32 | 4.99e-5 | 2.14e-6 | 2.04e-6 | 0.95 |
| proton 100 K | chirp | 32 | 1.62e-4 | 6.92e-6 | 6.65e-6 | 0.96 |
| proton 100 K | cosine | 32 | 6.96e-3 | 3.44e-4 | 3.33e-4 | 0.97 |
| proton 100 K | cosine | 48 | 5.56e-5 | 2.37e-6 | 2.32e-6 | 0.98 |
| proton 50 K | chirp | 96 | 1.52e-6 | 2.37e-7 | 1.42e-7 | 0.60 |
| proton 50 K | cosine | 96 | 5.70e-5 | 8.88e-6 | 9.29e-7 | 0.10 |
| CBE 150 K | chirp | 24 | 7.07e-5 | 1.99e-5 | 1.02e-5 | 0.51 |
| CBE 150 K | cosine | 24 | 2.71e-4 | 7.62e-5 | 3.93e-5 | 0.52 |
| CBE 100 K | chirp | 48 | 1.30e-5 | 2.21e-6 | 1.04e-6 | 0.47 |
| CBE 100 K | cosine | 48 | 4.82e-5 | 8.20e-6 | 2.82e-6 | 0.34 |

Every ratio is at most 1 inside the validity window. Two entries lie outside it and are
stated plainly: proton 50 K `K = 48` (chirp ratio 8.3, cosine 11.8), where `E` is 1.3e-2 and 7.6e-2
and the quadratic term `λ₂ E²` with `λ₂` of order 160 to 230 for the determinant dominates, so the
linear bar does not apply; and the entries at `E ≲ 1e-8`, where the measured `Δ ln κ` is the
solver's terminal tolerance (1e-8 to 1e-7), not truncation. The rule that the pieces add (the
bars sum) is the form `bar_trunc + tol`, in line with the solver's `det.bar + tol`.

**What `λ` is.** Single-mode probes (`data/gradient_probe.txt`, central differences at
`E = 2e-3`, one energy-normalised cosine mode at a time) give the gradient `g_k` of `ln κ`
in the dual energy norm. For proton 150 K it is flat in `k`: the largest `|g_k|` over `k ≥ 8` is 0.028, and the
`ℓ²` dual norm of the tail is 0.10 at `k ≥ 8` and 0.077 at `k ≥ 24` (40 modes probed). For proton 100 K: 0.022 and
0.098 at `k ≥ 8`, 0.087 at `k ≥ 24`, 0.044 at `k ≥ 48` (56 modes probed). The measured `λ` (0.043)
sits between the largest single-mode sensitivity and the `ℓ²` bound, as it should for a tail that is
a geometric sum of modes. The `ℓ²` dual norm is a rigorous bound for the cosine family
(`Σ_{k ≥ K} g_k e_k ≤ ‖g_{≥K}‖ E_K`) when the probe runs to the end of the tail; the probes stop at
40 and 56 modes and proton 50 K at 14, so the rigorous tail is not closed here and `λ` stays
a measured quantity.

### Modes needed against a bar

Smallest `K` on the measured grid with `bar_trunc(K) ≤ B`, using the table above
(`data/bar_calibration.out`; the grid is 6, 8, …, 16, 20, …, 40, 48, 56, 64, 80, 96, 128, …):

| Row | cosine `5e-5` | chirp `5e-5` | cosine `1e-6` | chirp `1e-6` | cosine `1e-8` | chirp `1e-8` | solver `K` |
|---|---:|---:|---:|---:|---:|---:|---:|
| proton 150 K | 28 | 24 | 36 | 32 | 48 | 40 | 48 |
| proton 100 K | 40 | 28 | 56 | 40 | 80 | 48 | 96 |
| proton 50 K | 96 | 80 | 128 | 96 | 160 | 128 | 192 |
| CBE 150 K | 28 | 24 | 40 | 36 | 56 | 48 | 48 |
| CBE 100 K | 40 | 36 | 64 | 56 | 96 | 80 | 96 |

The production solver stops at the next native rung `3·2^j` after its doubling check passes;
the bar needs fewer modes than the rung on five rows. That slack is a map-fit and
ladder-granularity question (the `chirp-transform` lane's tail-fit map, `BasisFit::Tail`, takes the proton
rows to 24/48/48 cosines), not a transform question, and is not repeated here.

## Solver counts, same ladder

`ColdOptions::default()` with the map fixed to `σ → ∞` (cosine) or the production chirp, same
ladder, same `3·2^j` rungs, same terminal checks (`data/solver_counts.txt`). One pinned core. `wall` was
read from the lab harness clock; it is not in `src/`.

| Row | Basis | `K` | Forces | HVPs | Newton | bar |
|---|---|---:|---:|---:|---:|---:|
| proton 150 K | chirp | 48 | 2,122 | 9,341 | 27 | 5.24e-5 |
| | cosine | 48 | 2,053 | 12,780 | 25 | 5.24e-5 |
| proton 100 K | chirp | 96 | 4,424 | 35,900 | 35 | 5.44e-5 |
| | cosine | 96 | 3,907 | 37,339 | 29 | 5.44e-5 |
| proton 50 K | chirp | 192 | 5,847 | 55,466 | 39 | 7.02e-5 |
| | cosine | 192 | 5,943 | 135,603 | 34 | 7.01e-5 |
| proton 20 K | chirp | 192 | 12,476 (orbit) | refused in the determinant | 53 | |
| | cosine | | typed `Runtime`: fixed-β Newton did not decrease the merit | | | |
| CBE 150 K | chirp | 48 | 2,065 | 21,458 | 24 | 5.30e-5 |
| | cosine | 48 | 2,156 | 24,745 | 24 | 5.50e-5 |
| CBE 100 K | chirp | 96 | 3,947 | 51,467 | 34 | 5.83e-5 |
| | cosine | 96 | 4,243 | 54,017 | 36 | 6.56e-5 |

The chirp rows reproduce the base counts. In-solver cosine on the same ladder uses
about the same forces and more HVPs (up to 2.4 times at proton 50 K); the 6 to 10 times
fewer forces than cosine in the preamble refers to the separate unchirped route at its own
`1e-7` target, which is a different algorithm and is not what is compared here.

At `κ = 0` an LCT is the cosine row of this table. At `κ ≠ 0` there is no solver run: a linear
chirp multiplies the basis by `exp(−iπ κ t²)`, which is complex valued, while the orbit and the
solver are real and the solver has no complex-orbit path. The only `κ ≠ 0` measurement is the
window radius above (1.00 to 2.76 times the cosine radius at `|κ| = 1`). This note makes no
claim about forces, HVPs or Newton steps for a fitted transform.

Fixed `K` forces the ladder to run every rung at that `K` (`data/forced_k.txt`), which is
more work, not less: proton 150 K chirp at `K = 24` uses 2,589 forces and 10,374 HVPs against 2,122 and
9,341 at the default, with `Δ ln κ = −1.0e-5`; cosine at `K = 24` is `−8.5e-5` and misses the
`5e-5` target.

## Relation to the sibling lanes

- `chirp-transform-1` reaches the same verdict for a global rotation or shear by a different
  route (the orbit is even, so its Wigner distribution is symmetric) and ships the tail-fitted
  map. This lane adds the collapse of the full LCT family to `κ`, the measured fits, and the
  truncation bar (post-hoc: it needs the converged orbit).
- `chirp-z` owns the Bluestein transform; the kit's transform is the LCT/FrFT, which
  contains Bluestein as a special case (a chirp, an FFT and a chirp) and is not duplicated in `src/`.

## What would change the verdict

A basis whose span is not a chirped-Fourier window: a non-affine phase such as the arcsinh
map (already in `src/`), a map with a second centre or width, or a complex orbit. The linear
canonical group does not contain these.

## Kit

`docs/measurements/chirp-transform-frft/`

- `lct.rs.txt`: the `O(N log N)` LCT/FrFT (`Canonical`, `Lct`, tests).
- `lab.rs.txt`, `lab-hooks.patch`: the measurement harness and the four `cold.rs` hooks it
  needs (`skip_index`, `forced_k`, `no_doubling`, `fixed_map`), as a test-only
  module. Apply the patch, which already adds `mod lct;` to `lib.rs` (do not add it again),
  then copy `lct.rs.txt` to `src/lct.rs` and, after `mkdir -p src/cold`, `lab.rs.txt` to
  `src/cold/lab.rs`. The parity recount (`parity_recount`, `hermite_gauss_basis_counts`) and the
  mirror fit are in `lab.rs.txt`.
- `bar_calibration.py`, `gradient_tails.py`: the `λ` calibration and the dual-norm tails.
- `data/`: raw output (`bar_data.txt`, `gradient_probe.txt`, `kappa_scan.txt`,
  `arcsinh_lct.txt`, `hermite_gauss.txt`, `hermite_parity.txt`, `parity_recount.txt`,
  `solver_counts.txt`, `forced_k.txt`, `pipeline_truncation.txt`) and the derived `*.out`
  files. `hermite_parity.txt` holds the all-orders and parity-restricted Hermite–Gauss counts
  of every row; `parity_recount.txt` the cosine and arcsinh all-modes radii, kept counts and
  mirror fits.

`LAB_OUT` is the directory of reference orbits (`<row>.ref`: a header of `K d β θ* σ ω_max`
followed by the `K × d` cosine coefficients). Every test needs it set except `forced_k_counts`
and `solver_counts_cosine_vs_chirp`, which run the production solver from the saddle. Fill it
with `reference_stats`, which solves and writes the proton and CBE rows (`proton_150`,
`proton_100`, `proton_50`, `proton_20`, `cbe_300`, `cbe_150`, `cbe_100`; about 6 minutes on one
core; `LAB_ROWS=proton_150,...` restricts it). The `malo_*` and `h3_*` rows are written into
the same directory by `real_refs.py`. `LAB_ROWS` also restricts the scan and count tests.

Run, from `crates/spectral-instanton` with the harness applied:

```bash
export LAB_OUT="${TMPDIR:-/tmp}/chirp-transform-frft"
mkdir -p "$LAB_OUT"
OPENBLAS_NUM_THREADS=1 cargo test --release --lib cold::lab::bar_data -- --nocapture --test-threads=1
OPENBLAS_NUM_THREADS=1 cargo test --release --lib cold::lab::lct_kappa_scan -- --nocapture
LAB_ROW=proton_150 LAB_KMAX=40 cargo test --release --lib cold::lab::gradient_probe -- --nocapture
OPENBLAS_NUM_THREADS=1 LAB_PANELS=1024 LAB_KMAX=400 cargo test --release --lib cold::lab::hermite_gauss_basis_counts -- --nocapture --test-threads=1
OPENBLAS_NUM_THREADS=1 LAB_PANELS=2048 cargo test --release --lib cold::lab::parity_recount -- --nocapture --test-threads=1
```

Before the first command, run `reference_stats` once (same flags as `bar_data`).

## Limits

- Measured: proton 150, 100, 50, 20 K and CBE 150, 100 K, at one orbit each. Proton 20 K has
  no determinant (typed refusal in the base).
- The parity counts at proton 20 K are for the mirror-symmetrised orbit: the relative mirror
  mismatch is `4e-9`, but the discarded energy is `6.2e-4` (cosine signal) and `3.2e-5`
  (arcsinh signal), above `η = 2e-6`. Malonaldehyde 150 K is the other such row (discarded
  `5.6e-6` to `6.4e-6`). Those kept counts are not certified at `η` against the raw orbit; the
  all-modes counts are. The orderings agree with the all-modes ones.
- Hermite–Gauss counts depend on the panel count by up to about 7% (see the table note).
- `λ` is calibrated, not proved; the held-out spread (up to 25%) is its uncertainty. The
  validity window is a predicted bar of at most `2e-4`.
- The rigorous dual-norm tail is open: the single-mode probes cover 40 and 56 modes at
  proton 150 and 100 K and 14 at proton 50 K, and CBE has no probes.
- CBE 50/40 K typed `Index` refusals were not re-run in this lane; the lane changes no code.
