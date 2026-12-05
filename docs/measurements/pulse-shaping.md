# Pulse-shaping maps

Base: `e6574bb656104a5a1cf0f618ae5394032cd8d795` (`develop`).

`crates/spectral-instanton/src/pulse.rs` holds three arcsinh fits and a
truncation diagnostic. `PulseBasis::LinearChirp` calls `chirp::fitted_map`.
`PulseBasis::WkbChirp` refits `(θ*, σ)` from kinetic-density moments.
`PulseBasis::OptimalControl` continues from that map by a two-parameter
Gauss–Newton fit of the upper-half spectral tail. The exported jet is
`SpectralTailJet`. It is not the Khaneja propagator iteration. The cold
solver does not call this module, so the default cold path is unchanged.

## Citations

D. Goswami and W. S. Warren, *J. Chem. Phys.* **99**, 4509–4517 (1993),
[doi:10.1063/1.466050](https://doi.org/10.1063/1.466050).

D. Goswami and W. S. Warren, *Phys. Rev. A* **50**, 5190–5196 (1994),
[doi:10.1103/PhysRevA.50.5190](https://doi.org/10.1103/PhysRevA.50.5190).

J. S. Melinger, S. R. Gandhi, A. Hariharan, D. Goswami, and W. S. Warren,
*J. Chem. Phys.* **101**, 6439–6454 (1994),
[doi:10.1063/1.468368](https://doi.org/10.1063/1.468368).

B. M. Goodson, D. Goswami, H. Rabitz, and W. S. Warren, *J. Chem. Phys.*
**112**, 5081–5090 (2000),
[doi:10.1063/1.481062](https://doi.org/10.1063/1.481062).

Debabrata Goswami, *Phys. Rev. Lett.* **88**, 177901 (2002),
[doi:10.1103/PhysRevLett.88.177901](https://doi.org/10.1103/PhysRevLett.88.177901).

Debabrata Goswami, *Phys. Rep.* **374**, 385–481 (2003),
[doi:10.1016/S0370-1573(02)00480-5](https://doi.org/10.1016/S0370-1573(02)00480-5).

N. Khaneja, T. Reiss, C. Kehlet, T. Schulte-Herbrüggen, and S. J. Glaser,
*J. Magn. Reson.* **172**, 296–305 (2005),
[doi:10.1016/j.jmr.2004.11.004](https://doi.org/10.1016/j.jmr.2004.11.004).

None of those papers defines the half-period arcsinh cosine map in
`chirp.rs` or the two-parameter spectral fit in `pulse.rs`.

The recurrence field in Goodson, Goswami, Rabitz, and Warren is the
orbit-modulated basis closed in `orbit-modulated-basis.md`. This module
does not build that basis. The exact-WKB uniform correction closed in
`exact-wkb-uniform.md` is a different object, and this module does not add
it. `odd_wkb` is unchanged. The fixed-width chirp measured in
`lowt-scaling-negative.md` is not this fit and is not restored.

## Why an exact cosine expansion requires pulse-shaped chirping

Expanding a low-temperature bounce `q(τ)` in exact cosines `cos(k θ)` of the
uniform angle `θ = 2π τ / β ∈ [0, π]` is limited by complex singularity
pinching: a barrier-crossing kink `q(τ) ~ tanh((τ − τ*) / τ_0)` with core
timescale `τ_0 ~ ω_b^{-1}` has complex poles at `τ − τ* = ±i(π/2) τ_0`. In
the uniform angle `θ`, the strip of analyticity shrinks as
`η = (π² / β) τ_0 = O((β ω_b)^{-1})`, so `|c_k| ∝ exp(−η k)` and `K = O(β ω_b)`.

In `pulse.rs`, along a classical bounce with kinetic density
`ρ(τ) = |q̇(τ)|² ∝ sech⁴((τ − τ*) / τ_0)`, the unweighted first-order
participation width in `LinearChirp` is
`w_1 = (∫ ρ dτ)² / ∫ ρ² dτ = (35 / 18) τ_0 ≈ 1.944 τ_0 > (π / 2) τ_0`,
which places the arcsinh branch point outside the nearest kink pole. Using
the second-order participation width
`w_2 = (∫ ρ² dτ)² / ∫ ρ⁴ dτ = (1287 / 980) τ_0 ≈ 1.313 τ_0`, the geometric
WKB extrapolation in `WkbChirp`,
`w_WKB = w_2² / w_1 = (18 · 1287²) / (35 · 980²) τ_0 ≈ 0.887 τ_0 < (π / 2) τ_0`,
places the arcsinh branch point strictly inside the kink pole and widens the
analyticity strip in the warped phase `φ`, while `ρ(τ)⁴` centroid weighting
locks `θ*` onto the barrier crossing.

## Deformed-cosine + hyperbolic schedules and Euclidean action / path metric (`chirped_hill.rs`)

In optical pulse shaping (Goswami and Warren 1993, 1994; Melinger et al.
1994; Goswami 2002, 2003), an exact sinusoidal phase modulation has rigid
curvature at its extrema and zero second derivative at its inflection points,
coupling the sweep rate across resonance to the turnaround in the wings.
`crates/spectral-instanton/src/chirped_hill.rs` implements the Euclidean
half-period analogue `ChirpSchedule::DeformedCosineSinh` (`goswami_warren`),
composing the deformed harmonic phase
`ϑ(u) = u − (δ_1 / π) sin(π u) − (δ_2 / (2π)) sin(2π u)` (`|δ_1| + |δ_2| < 1`)
with the hyperbolic sweep `τ(ϑ) = T_half sinh(α ϑ) / sinh α` on `u ∈ [0, 1]`.
Because `ϑ'(0) = 1 − δ_1 − δ_2` and `ϑ'(1) = 1 + δ_1 − δ_2`, choosing
`δ_1 + δ_2 > 0` matches the barrier core step `J(0) = τ_core = π√3 / ω_ref`
with a strictly smaller hyperbolic exponent `α` than an undeformed
`BarrierSinh` sweep (`δ_1 = δ_2 = 0`), while the second harmonic `δ_2 > δ_1`
compresses both turning points (`u = 0` and `u = 1`) relative to mid-transit
(`u = 1/2`) and lowers the global Jacobian aspect ratio `J_max / J_min`.

Under `τ = τ(u)` with `J(u) = dτ/du > 0`:
- **Euclidean action and virial identity**:
  `S_half[Q] = T_kin[Q] + V_pot[Q] = ∫_0^1 [|Q'(u)|² / (2 J(u)) + J(u) V(Q(u))] du`,
  with `V_pot[Q] − T_kin[Q] = ½ β (∂S/∂β)|_{Q(u)}` and abbreviated half-action
  `W_half[Q] = 2 T_kin[Q] = ½ B`.
- **Euler–Lagrange Christoffel drift**:
  `R_u(u) = −(Q'(u) / J(u))' + J(u) ∇V(Q(u)) = −Q''(u)/J(u) + (J'(u)/J(u)²) Q'(u) + J(u) ∇V(Q(u)) = J(u) R_τ(u)`,
  where `+(J'(u)/J(u)²) Q'(u)` is the 1D Riemannian affine-connection drift force.
- **Feynman path integral and metric congruence**:
  Comparing the fluctuation path integral around `q_cl` against the reference
  harmonic path integral on the same nonuniform Trotter time partition
  `Δτ_j = J(u_j) Δu` cancels the local Wiener measure factors
  `∏_j (2π ħ Δτ_j)^{−D/2}` identically and induces the physical-time Gram
  matrix `G = I_D ⊗ G_{1D}` with `(G_{1D})_{ij} = ∫_0^1 J(u) φ_i(u) φ_j(u) du`.
  Symmetric whitening `H̃ = G^{−1/2} A G^{−1/2}` preserves the Morse index by
  Sylvester's law of inertia, and deflating zero modes (`deflate_zero_modes > 0`
  in `ChirpedHillConfig`) removes the physical-metric zero mode of `H̃` using
  `ln det H̃_0 = ln det A_0 − D ln det G_{1D}`.

## Truncation bar

`TruncationBar::total` is the sum of `quadrature_action`,
`quadrature_phase`, `spectral_tail`, and `newton_solve`. A non-finite
caller buffer is `SiError::Value`. A component that is not finite and
non-negative makes `derive_truncation_bar` return `SiError::Runtime`. The
sum does not replace an orbit tolerance. No cold rate reads the diagnostic
in this tree.

No cold rate row was run for these fits here. Nothing in this note is
certified past `1e-4` in `ln κ`.
