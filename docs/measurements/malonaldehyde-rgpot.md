# Malonaldehyde rgpot driver

`si-malonaldehyde-rgpot` is a driver, not a `Pes` implementation. It sends
every energy and force request through rgpot's generic engine ABI and places
that evaluator behind the same `RgpotGate` used by the physical-model runs.
The committed CON frames are the archived dxtb minimum and saddle.

Build rgpot with RPC and XTB enabled. Encode the engine configuration with the
schema from that same rgpot checkout:

```text
capnp encode CppCore/rgpot/rpc/Potentials.capnp BuiltinParams \
  < crates/spectral-instanton/testdata/malonaldehyde_xtb.capnp \
  > malonaldehyde-xtb.bin
```

Then run:

```text
cargo +1.89.0 run --release \
  --manifest-path crates/spectral-instanton/Cargo.toml \
  --features con --bin si-malonaldehyde-rgpot -- \
  /path/to/libxtb_engine.so malonaldehyde-xtb.bin \
  /path/to/instanton-rev13/malonaldehyde half 150

cargo +1.89.0 run --release \
  --manifest-path crates/spectral-instanton/Cargo.toml \
  --features con --bin si-malonaldehyde-rgpot -- \
  /path/to/libxtb_engine.so malonaldehyde-xtb.bin \
  /path/to/instanton-rev13/malonaldehyde half 100
```

The output reports both station energies and maximum gradients, maximum
elementwise differences from the archived dense Hessians, and the cold-path
force and HVP counts before reporting the rate. A refused row prints the typed
refusal without printing a Morse index. The temperature is the fifth
positional argument, as in the commands above, or `--temperature KELVIN`;
giving both is refused. It defaults to 100. Away from 100 K a result line
carries the Morse index of the orbit, and the automatic-symmetry line the
Newton step count. `--preconditioner saddle|nodal` (default `saddle`) may
follow the positional arguments; `ARCHIVE_ROOT` may be `-` to skip the Hessian
comparison and the route `half|auto|both` follows it. The half-period route
calls `cold_ln_kappa_with_preconditioner`, and `nodal` is accepted with the
`half` route only, because the automatic-symmetry entry point takes no
preconditioner. With neither flag the half route is the saddle-block run at
100 K. The half rate line carries `ln kappa`, its bit pattern and the bar; the
archived 100 K kappa and referee are compared only when the temperature is
100 K. The nodal comparison is in `docs/measurements/mhz-precond-2.md`.

## Surface identity and current limitation

rgpot already supplies generic GFN2-xTB backends through libxtb and tblite.
The accompanying rgpot patch makes `libxtb_engine` honor its structured XTB
configuration instead of silently using defaults. On the archived structures
the driver's energies differ from dxtb 0.4.0 by less than `6e-7 Ha`. The
earlier revision of this note also recorded differences below `6e-7 au` in the
mass-weighted Hessian eigenvalues and of at most `5 cm-1` in frequency; those
figures are not reproduced by the driver's output. The library the driver links
is libxtb 6.6.1, not the 6.7.1 that the earlier revision named:
`libxtb_engine.so` resolves `libxtb.so.6` to
`/usr/lib/x86_64-linux-gnu/libxtb.so.6.6.1` (Ubuntu `libxtb6` and `libxtb-dev`
6.6.1-1), and `/proc/PID/maps` of every running driver in the runs of
`docs/measurements/mhz-precond-2.md` lists that file (`logs/libxtb-proof.txt`).
The driver's energies against the `energy_dxtb` of the archive are
`-5.886383e-7 Ha` at the minimum and `-5.900076e-7 Ha` at the saddle.

The driver rotates coordinates by one fixed proper SO(3) matrix before every
engine call and rotates forces back. This avoids an analytic gradient defect
for out-of-plane displacements of a molecule lying exactly in a coordinate
plane, recorded by the earlier revision against what it named libxtb 6.7.1. The
defect was not re-tested on the 6.6.1 that is linked. The former `4.4e-2
Ha/bohr2` Hessian discrepancy was this coordinate-plane defect, not a
difference between the libxtb and dxtb energy surfaces.

Curvature uses a normalized-direction, four-point Richardson force difference
at `h = 5e-3 bohr`; the scale is fixed before the run and is not adjusted to
the result. The CON component masses are read by `readcon-core`, so the
mass-weighted Hamiltonian uses the archived `O = 15.9994`, `C = 12.0107`, and
`H = 1.00794` dalton values. On the serial OpenBLAS run, energy errors are
`-5.886383e-7 Ha` at the minimum and `-5.900076e-7 Ha` at the saddle. Maximum
gradient magnitudes are `1.020441e-8` and `8.743522e-9 Ha/bohr`; maximum
elementwise dense-Hessian differences are `7.544219e-6` and
`7.861827e-6 Ha/bohr2`. The serial Netlib run prints `7.544218e-6` and
`7.861826e-6` for the Hessian differences and `8.743524e-9` for the saddle
gradient.

That numerical agreement does not make the surfaces identical. The archived
run used Torch autograd Hessians from dxtb 0.4.0. The public libxtb and tblite
C APIs expose energy and force, but no analytic Hessian or HVP, so rgpot
correctly advertises no analytic HVP for either backend. The corrected 100 K
OpenBLAS run reaches the final cold continuation rung and completes its
fixed-beta correction. The sector gap falls to `3.757e-4` at level 5, above
the `1.0e-4` acceptance threshold, then rises to `8.993e-4` at level 6 (an
earlier revision of this note recorded `2.060e-4` and `3.413e-4`). The
solver refuses with `the sector extrapolation stopped converging at level 6`.
It spends 129,942 engine force calls and 32,147 Richardson HVP requests,
versus the archived completed run's 2,302 energy, 1,532 gradient, and 757
analytic-Hessian evaluations. No certified 100 K rate is therefore claimed.
The serial Netlib run also refuses at level 6: its gap falls to `8.239e-4` at
level 5 and rises to `1.269e-3`. Thus neither BLAS arm returns `ln(kappa)` or
an error bar to compare with the referee `6.5879617660`.

The missing canonical component is a generic dxtb engine in rgpot that owns a
persistent dxtb calculator and exports `rgpot_engine_hvp` using Torch
autograd. Until rgpot owns that engine, reproducing the archived rate through
the Rust cold solver is blocked; adding dxtb/Torch calls to
spectral-instanton would create the local PES layer this lane forbids.
