# Limitations

Read this page before relying on a number from this software. It lists
what the checks do not cover and where a route is narrower than its name
suggests.

## What the stopping bar is

`stopping_bar.total` combines an extrapolation step for the determinant,
the tolerance allocated to the orbit, and nominal rounding terms. It is an
estimate of how far the calculation was from converged when it stopped. It
is not a rigorous enclosure of the error in `ln κ`.

It does not include:

- finite-difference noise in a Hessian or a Hessian-vector product built
  from differences of gradients;
- the model error of a Gaussian-process surrogate;
- the error of the semiclassical approximation itself.

## A determinant on a single mesh carries no certificate

The refined determinant routes accept a value only after it has been
recomputed on finer meshes and the change between successive refinements
has fallen under the bar. That needs at least three meshes.

A fluctuation determinant evaluated once, on one mesh of imaginary-time
nodes, has no such check behind it and no error bar. This applies to:

- any determinant scored by an external tool from Hessians dumped at a
  fixed set of nodes;
- the nested-interpolation route of the H + CH4 code path when its
  interpolation test does not pass: it falls back to the full grid and
  reports an interpolation error of zero, which means "not estimated",
  not "exact".

Treat such a value as uncertified. A change of a few tenths in `ln κ`
between two meshes, or a change of sign of the determinant, means the mesh
is not resolved.

## Gaussian-process curvature is not true curvature

With `kind = "gpridge"` and in the `si-gpridge-*` examples, a Gaussian
process is fitted to true energies and gradients, and its posterior mean
supplies second derivatives. The process is not trained on second
derivatives.

- The orbit's Newton Jacobian uses the posterior-mean curvature. This
  affects how the orbit converges, not where: the residual is checked on
  the true surface.
- On the `gpridge` route of the main command, the count of negative
  directions that gates a rate is computed from posterior-mean
  Hessian-vector products even when `hill_true = true`. Only the
  determinant evaluated after that gate reads the true surface.
- A fluctuation determinant built from posterior-mean curvature inherits
  the surrogate's error, and no bar reported by this software measures
  that error.

When a rate depends on Gaussian-process curvature, check it against true
curvature on at least one temperature before using it.

## The surrogate orbit loop

The surrogate loop (`surrogate_orbit`) returns its last orbit together
with the true residual it reached. An orbit at the true-residual tolerance
has its Morse index counted on the true surface and is refused unless that
index is one. An orbit above the tolerance (the loop stalled or ran out of
passes) is returned uncertified, so that the caller can finish the solve on
the true surface: the H + CH4 scoring route and `si-gpridge-cpmd` do that
with `solve_orbit`, which counts the index of the orbit it returns. If you
call `surrogate_orbit` yourself, compare the returned residual with the
tolerance and finish the solve the same way before scoring.

## The orbit index after continuation

`find_instanton` refuses a continuation step that converges to an orbit of
index other than one, and counts the index again on the orbit it returns.
`find_instanton_from` and `solve_orbit` do the same.

## Zero modes are removed by rank

The unbordered determinant drops a fixed number of eigenvalues of smallest
magnitude: seven for a molecule. If the system has fewer true zero modes
than that (a linear molecule, an atom held fixed, an orbit that keeps a
symmetry), a small genuine vibration is dropped in place of a zero mode,
and nothing flags it. The bead-space crate has the same behaviour for its
single removed mode, and takes `ln|λ|` over the kept eigenvalues without
counting negative ones.

## Input handling

- **Cell angles.** For a `.con` geometry only the box lengths are read. A
  cell with angles other than 90° is treated as orthorhombic, with no
  error.
- **Closure surfaces.** `CallbackPes` wraps a closure that returns
  energies, gradients and Hessians. The rate routes need a directional
  second derivative, which the wrapper does not provide, so they refuse
  it. Implement the `Pes` trait, including `directional` or `product`, for
  your own surface.
- **Missing derivatives.** A surface that omits a requested gradient or
  Hessian is refused with an error. The H + CH4 adapter returns no dense
  Hessian; it provides Hessian-vector products.
- **Research programs.** `spectral-instanton` is the command meant for
  users, and the only one with `--help` and full validation. The `si-*`
  programs in `crates/spectral-instanton/src/bin/` are the research drivers
  behind the measurements and the manuscript workflow, run with
  `cargo run --release --bin NAME` (some need `--features gpridge` or
  `--features con`; see `Cargo.toml`). They reject unknown flags, but
  several still stop with a panic message on a missing required flag or an
  unparsable value, and they do not all validate temperatures.
- `si-morse-index --surface malonaldehyde` is not available and always
  reports that.

## Process-wide settings

Several tuning switches are process-wide (`set_amplitude_bracket`,
`set_amplitude_root`, `set_surrogate_stall_ratio`,
`set_hill_interpolation`, `set_uniform_two_grid` and others). One of them,
the amplitude bracket, is consumed by the next orbit solve on any thread.
Do not change them from concurrent threads, and expect results to depend
on test thread count if you do.

The H + CH4 library holds Fortran global state. Only one `CbePes` may be
live in a process; opening a second is an error.

## Reproducibility of the test suite

- Some tests compare `ln κ` bit for bit with values recorded on one
  OpenBLAS build, and choose the expected value by whether `libopenblas`
  appears in `/proc/self/maps`. Another BLAS, another OpenBLAS kernel, or
  a platform without `/proc` can fail them with differences far inside the
  stopping bar. Such a failure is environmental.
- One test asserts exact operation counts on H + CH4.
- `tests/golden_rule.rs` needs `python3` with `mpmath`, `numpy` and
  `scipy`.
- Tests behind `--features gpridge` need `GPR_CAPI`.
- Tests that need the H + CH4 surface are ignored unless the crate is built
  with `--features cbe-surface`.
- Several reference values in the tests come from this project's own
  second implementation, not from an independent code. Independent checks
  are the closed-form symmetric Eckart factor, the exact Eckart thermal
  rate, an `mpmath` golden-rule value, and one i-PI value for H + CH4 at
  300 K.

## Constants

Records made before the CODATA 2018 constant was adopted used
`k_B = 3.1668152e-6` Hartree per kelvin. The same nominal temperature
gives a `β` that differs by about one part in a million between the two
conventions. Use `kb_convention = "pre_codata"` to reproduce an older
record. The manuscript records and their `CONSTANTS.tsv` are in the paper
repository and use the older value.

## Platform

Linux on x86-64 is the only tested platform. The crates cannot be
published to crates.io as they stand, because several dependencies are
pinned to git revisions.
