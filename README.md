# Spectral instanton

Tag `jcp-2026.1` contains the solver and reference tests for this version of the tunneling-factor calculations by Rohit Goswami. The [reproducibility package](https://github.com/HaoZeke/spectral_instanton_repro) maps each benchmark to its version. The current call-count comparison uses `jcp-2026.1`.

* [spectral-instanton](crates/spectral-instanton) approximates a periodic orbit with cosines and evaluates fluctuations with a Hill determinant.
* [generic-pes-rate](crates/generic-pes-rate) supplies a companion implementation in bead coordinates.

The two crates have separate Cargo lockfiles. Build on Linux with Rust, CMake, BLAS and LAPACK. The reference checks also use NumPy, SciPy and mpmath. From either crate directory run `cargo test --release --locked`. For the methane surface use the Fortran sources and instructions in the reproducibility package. Historical versions refer to a locally built shared library. Compiled libraries are excluded from these source snapshots.

All Rust and Fortran code, test fixtures and dependency manifests are retained from the corresponding solver tag. The release tree contains only the two crates, their checks, licenses and release metadata. Documentation links point to the numerical workflow. The [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE) license applies at your option, subject to the notices in the third-party sources.
