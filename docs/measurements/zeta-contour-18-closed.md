# Zeta contour: MEASURED-CLOSED

This lane is closed without landing the contour implementation. The
machine-readable measurements and their evidence locations are in
`zeta-contour-18-closed.csv`.

## Outcome

The attempt produced no gain over develop. Only the certified proton,
certified CBE and full H + CH4 `CbePes` rows have bit-identical `ln kappa`,
bars, force counts and HVP counts (`certified_*` and `hch4_*` rows). The
uncertified `CoupledWell` candidates retain the same `ln kappa`, but their
develop-to-attempt bars are `0.013220972186195517` to
`0.013220972185088534` at 150 K, `0.021383610192138046` to
`0.021383610190692647` at 100 K, and `0.021849888988052978` to
`0.021849888986430158` at 50 K; these 11th--12th-digit shifts come from the
shooting roundoff integral and do not certify any candidate
(`coupled_bar_*` rows).

The contour determinant was never selected on the `CoupledWell` production
path. The selection scan covered 1000 K through 50 K and returned
`selected=false` at every sampled temperature (`selection_*` rows). Returned
values therefore came from the pre-existing production prefactor, not from
the attempted contour.

On the loaded review box, with the Netlib suite still running, the failed
attempt made the representative toy rate test about 20 times slower in a
relative comparison: 3.0--3.2 seconds on develop versus 61--62 seconds for
the attempt (`slowdown_toy_test`). These are relative loaded-box timings, not
absolute benchmark seconds, and the overhead produced neither a selected
contour nor a certified gain.

## Scope and unresolved temperatures

The implementation was toy-only. It hard-required `d = 2` and a trusted
quartic polynomial witness (`scope_dimension`, `scope_polynomial`). It did
not provide a generic contour method through the `Pes` interface.

The reach limit did not improve:

- proton at 20 K and 10 K still returns a typed index refusal
  (`refusal_proton_20`, `refusal_proton_10`);
- CBE at 50 K and 40 K still returns a typed index refusal
  (`refusal_cbe_50`, `refusal_cbe_40`).

## Why the implementation is not retained

Approximately 5,000 lines of local interval and ball arithmetic duplicated
functionality available from `maryada::ComplexBox`
(`local_interval_code`, `maryada_complex`). The attempted inverse residual
certificate also had a latent NaN hole: a scratch probe returned an apparently
successful zero-error result with an all-NaN inverse (`nan_inverse_probe`).

No library code from the attempt is included in this closure. The durable
result is this measured boundary: no production gain, no contour selection,
substantial toy slowdown, toy-only applicability, and unchanged low-temperature
refusals.

## Reopening prerequisites

Reopen this lane only when all of the following are satisfied:

1. Build the interval and complex arithmetic on `maryada`, including
   `maryada::ComplexBox` with the `complex` feature; do not add another local
   interval or ball implementation.
2. Support generic `d` through the `Pes` interface rather than hard-wiring the
   double-well toy.
3. Add a production selection test on a real system. The test set must include
   H + CH4 through `CbePes` and malonaldehyde.
4. Close the `inverse_residual_data` NaN hole with explicit finite-value
   rejection before norm or contraction folds.
5. Use directed rounding for every radius accumulation and propagation.

Until those prerequisites are met, the zeta-contour lane remains
MEASURED-CLOSED.
