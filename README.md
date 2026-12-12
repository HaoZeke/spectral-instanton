# Spectral instanton

This repository contains the numerical source releases for the comparison of cosine instantons, Hill determinants and ring polymers. The [reproduction workflow](https://github.com/HaoZeke/spectral_instanton_repro) maps each calculation to a tag and supplies the numerical records.

* [spectral-instanton](crates/spectral-instanton) represents a periodic orbit with cosines and evaluates fluctuations with a Hill determinant.
* [generic-pes-rate](crates/generic-pes-rate) implements an independent calculation in bead coordinates.

## Versions

Use `jcp-2026.3` for the methane benchmark with curvature interpolation, continuation in the square root of the distance from crossover, secant updates and reuse of the chord Hessians. These options are disabled by default. The chord step can reuse a factor built from Hessians on the same grid at the same period. Convergence is checked with the residual evaluated on the current orbit.

Use `jcp-2026.2` for the three-temperature refinement benchmark. The terminal orbit is refined on its retained grid before computing its index and tangent. A chord step uses a coarser curvature grid, while the residual is checked on the full grid. The periodic QR calculation separates expanding from contracting directions before multiplying ill-conditioned blocks. Reported numerical estimates remain conditional on the convergence and conditioning checks of each calculation.

Use `jcp-2026.1` to reproduce the original call profiles, `v0.11.0` for the single-core comparison and `v0.7.0` for the reference ring ladder. The independent replay in the workflow records both nominal and matched inverse temperatures for the coupled double well. A timing and its accuracy belong to the same solver, input and hardware configuration.

## Build and check

Each crate has its own Cargo lockfile. On Linux, supply a Rust toolchain, C and Fortran compilers, CMake, BLAS and LAPACK. The reference checks also use NumPy, SciPy and mpmath. The methane feature builds the bundled surface. From `crates/spectral-instanton` run

```console
cargo build --locked --release --all-targets --features cbe-surface
cargo test --locked --release --features cbe-surface
```

From `crates/generic-pes-rate` run `cargo test --locked --release`. Consult the crate documentation for optional external potential libraries. No compiled shared objects are distributed.

The [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE) license applies at your option, subject to the notices in the third-party sources. The Corchado--Bravo--Espinosa-García surface includes its [upstream notice](crates/spectral-instanton/cbe-surface/pot/license_MIT.txt).
