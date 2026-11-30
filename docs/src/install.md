# Installation

## What a default build needs

- **Linux on x86-64.** Other platforms are not tested. Part of the test
  suite reads `/proc`.
- **Rust through [rustup](https://rustup.rs).** `crates/spectral-instanton`
  pins Rust 1.89.0 in `rust-toolchain.toml`; rustup installs that version
  the first time you run `cargo` there. `crates/generic-pes-rate` builds
  with 1.89 or newer.
- **A system LAPACK and BLAS.** The crate links `-llapack -lblas`.

  | Distribution | Packages |
  |---|---|
  | Debian, Ubuntu | `liblapack-dev libblas-dev`, or `libopenblas-dev` |
  | Fedora | `lapack-devel blas-devel` |
  | Arch | `lapack blas` |

- **A C compiler and CMake.** Two dependencies compile C in their build
  scripts.
- **`git` and network access on the first build.** Dependencies from seven
  GitHub repositories are fetched at pinned revisions: `eindir`,
  `GaussJacobiQuad`, `linkcell`, `readcon-core`, `rgmin`, `rgsaddle` and
  `rgpot`. The rest come from crates.io.

A default build runs no Fortran, Python or C++ compiler, and it writes
nothing outside cargo's build directory.

## Build

```sh
git clone https://github.com/lode-org/spectral-instanton
cd spectral-instanton/crates/spectral-instanton
cargo build --release --bin spectral-instanton
```

The executable is `target/release/spectral-instanton` under that
directory. To build the companion crate:

```sh
cd ../generic-pes-rate
cargo build --release
```

There is no workspace manifest; each crate has its own `Cargo.lock` and
its own `target` directory.

## Test

```sh
cd crates/spectral-instanton && cargo test
cd ../generic-pes-rate && cargo test --release
```

The library of `generic-pes-rate` needs no system LAPACK, but its
validation tests (`tests/validate.rs`) call LAPACK directly and link the
system library. Run them with `--release`: two of them work on matrices of
order 762 and take minutes even when optimised.

## Cargo features of `spectral-instanton`

All features are off by default.

| Feature | What it adds | What it needs |
|---|---|---|
| `cbe-surface` | Builds the H + CH4 potential library into cargo's build directory, and enables the tests that use it | `python3`, `gfortran`, a repository checkout |
| `gpridge` | The Gaussian-process curvature adapter, the `gpridge` configuration kind, and the `si-gpridge-*` research programs | At run time, the gpridge C API shared library |
| `con` | The research programs that read `.con` geometries for CPMD and rgpot engines | At run time, the engine shared library |
| `rgpot` | The `RgpotPes` closure adapter | — |
| `pyo3` | The Python extension module | Python 3.9 or newer; build with maturin |
| `rayon` | Reserved; it does not enable threading | — |

## The H + CH4 surface

The Corchado–Bravo–Espinosa-García surface for H + CH4 is Fortran. Its
sources are vendored under `crates/spectral-instanton/cbe-surface/pot`. A default build does not
compile them. There are two ways to get the library:

1. Build it once by hand, from the repository root:

   ```sh
   python3 crates/spectral-instanton/cbe-surface/complex_step.py \
       crates/spectral-instanton/cbe-surface/pot build/cbe-complex build/libcbe.so
   ```

2. Build the crate with `--features cbe-surface`, which runs the same
   script and keeps the result under cargo's `OUT_DIR`.

At run time the library is looked for, in this order: the path in
`SPECTRAL_INSTANTON_CBE_LIB`; the library the `cbe-surface` feature built;
`build/libcbe.so` under the working directory or any directory above it;
`libcbe.so` beside the executable.

## Python module

```sh
cd crates/spectral-instanton
python -m pip install maturin
maturin develop --release
```

See [the Python interface](python.md).

## Building this book

```sh
cargo install mdbook   # or: cargo binstall mdbook
mdbook build           # from the repository root; output in target/book
```
