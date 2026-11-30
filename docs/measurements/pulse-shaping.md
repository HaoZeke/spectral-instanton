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

Debabrata Goswami, *Phys. Rev. Lett.* **88**, 177901 (2002),
[doi:10.1103/PhysRevLett.88.177901](https://doi.org/10.1103/PhysRevLett.88.177901).

D. Z. Goodson, D. Goswami, H. Rabitz, and W. S. Warren, *J. Chem. Phys.*
**112**, 5081–5090 (2000),
[doi:10.1063/1.481062](https://doi.org/10.1063/1.481062).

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

## Truncation bar

`TruncationBar::total` is the sum of `quadrature_action`,
`quadrature_phase`, `spectral_tail`, and `newton_solve`. A non-finite
caller buffer is `SiError::Value`. A component that is not finite and
non-negative makes `derive_truncation_bar` return `SiError::Runtime`. The
sum does not replace an orbit tolerance. No cold rate reads the diagnostic
in this tree.

No cold rate row was run for these fits here. Nothing in this note is
certified past `1e-4` in `ln κ`.
