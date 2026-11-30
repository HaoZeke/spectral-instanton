# Local-GP rate on H + CH4: a validated stop, and its cost

## Outcome

`si-gpridge-local` computes the cold rate from a gpridge process refined by
true points along the instanton orbit.  This note records two things: whether
the rate it reports is inside the bar of the direct engine, and what that
costs.

**The stop is validated.**  A settled surrogate rate is no longer reported as
converged on its own.  When the loop settles, the true engine corrects the
settled orbit (`cold_ln_kappa_from_orbit`: a seeded Newton correction at the
same beta on the true surface, then the true determinant) and recomputes
`ln kappa`.  The report is `converged` only if the two rates differ by at most
the bar (1e-4), and then it carries the true engine's rate.  A pass that
disagrees, or that the engine refuses, adds the true points it evaluated on
the orbit to the fit and the loop continues.  After `--max-validations`
passes (default 3) the loop returns `SiError::ValidationRefused`, never a
rate.  A pass that spends the round budget returns
`SiError::BudgetExhausted`.  Every true force and Hessian product of a pass
is counted apart (`validation_true_forces`, `validation_true_products`) and
added in `total_true_forces` and `total_true_products`; a refused run prints
them in its `SPENT` line.

`a_rate_off_by_more_than_the_bar_is_not_reported_converged` reproduces the
failure that was measured (a surrogate rate 3.18e-4 from the true engine's,
for a bar of 1e-4).  At the commit that adds it (`91499190`) it fails, because
the loop reports `converged` with the rate 3.18e-4 away; with the validated
stop it passes and the outcome is the typed refusal.

**What the measurements show** (H + CH4 at 300 K, `final-true`, six runs per
variant on each BLAS, one run after another by the scripts in `run6/`):

- The unvalidated energy-scale criterion (`r6` rows) reports `converged=true`
  with a rate outside the bar on both BLAS: 3.18e-4 from the direct engine's
  with OpenBLAS and 1.87e-4 with Netlib.  The validated stop does not report
  those rates.  With `--acquire energy-scale` the first validation pass finds
  the gap (3.17e-4 with OpenBLAS, 1.88e-4 with Netlib), the pass's true points
  join the fit, and the second pass agrees (1.9e-7, 6.6e-7); the reported rate
  is the true engine's, within 3.3e-7 of the direct engine's.
- With `--acquire conservative` (the default) the surrogate rate is already
  within the bar (9.7e-7 with OpenBLAS, 1.3e-6 with Netlib) and one validation
  pass accepts it; the reported rate is within 2.7e-7 of the direct engine's.
- The validation is not free in true evaluations.  Counted honestly, the
  hybrid uses 227 true forces (OpenBLAS; 224 with Netlib) with the default
  criterion and 453 (331 with Netlib) with the energy-scale criterion, against
  827 for the direct engine, and 10 608 and 30 779 Hessian products (10 558 and 28 038 with Netlib)
  against 5997.  It does fewer forces than the direct engine and more products.
- Each validation pass took at most 0.562 s in the 36 passes logged (one row
  per pass in `gp-local-cost/run6/passes.csv`; the largest `wall_s` is 0.562),
  but the
  hybrid's wall is dominated by training the GP, not by validation.  It stays
  far above the direct engine's: 540 times (OpenBLAS) and 848 times (Netlib)
  for the default criterion, 215 and 203 times for the energy-scale one.
- On H + CH4 at 150 K and 100 K and on the proton well at 150 K and 50 K the
  loop never settles within its rounds (or stops with a typed refusal), so no
  validation pass is ever reached, no rate is reported, and the run exits
  non-zero.  (A) is therefore shown to hold the bar on the 300 K rows and not
  on the others: there is no rate there to validate.  The tables below give
  those outcomes.

Because (A) is not shown on every row, the default acquisition criterion stays
`conservative`; `energy-scale` remains selectable with `--acquire
energy-scale`.  The `old` and `r6` rows in the tables are earlier binaries of
this series, kept as comparison rows; the library has no switch that turns the
validation off.

What the validation does and does not establish.  It compares the surrogate's
rate with the true engine's own rate from a correction of the settled orbit.
It is not an independent continuation from the saddle: if the true surface
disagrees with the surrogate enough to send the corrector to a different
stationary orbit, the rates differ and the pass fails.  The direct engine's
rate is the referee printed in `SCORE` and is never read by the loop.

In every run the hybrid is faster than the direct engine only if one true
force costs more than the break-even column below (forces only: the hybrid
also takes more products than the direct engine in the validated rows, so
the break-even is optimistic there).

## The two acquisition criteria

`conservative` (the default): a node's variance is the larger of its energy
variance and the largest of its gradient-component variances.  It compares
quantities in different units with one number and is kept as the default
because it reached the direct engine's rate on H + CH4 at 300 K on both BLAS.

`energy-scale`: ln kappa moves by beta times an energy error, so a node is
judged against the energy bar `bar / beta`.  The gradient variance is in
energy^2 per length^2 and enters only through the step it acts over: a node's
variance is its energy variance plus the larger, over its two neighbours on
the orbit, of the sum over components of the gradient variance times the
squared step to that neighbour.  This is in energy^2 and does not depend on
the length unit (`the_energy_scale_variance_does_not_depend_on_the_length_unit`).
It treats the diagonal gradient variances as independent and ignores the
effect of a gradient error on the position of the orbit, so it is a
propagation to the energy scale and not a bound on the rate.  The `r6` rows
show that it settles on a rate outside the bar; the validation pass is what
catches that.

## Measured numbers: the validated stop (`run6`)

The raw logs of these runs are not in the tree.  `gp-local-cost/run6/rows.csv`
is the record: one row per (row, BLAS, variant) with the columns `row`, `blas`,
`settled` (runs that settled and reported a rate, out of `n`), `ln_kappa`,
`ln_kappa_gap_to_direct` (the largest gap over the runs of the row to the
direct engine's `ln kappa` of the same system, temperature and BLAS), loop,
validation and total true forces, the same three counts of Hessian-vector
products (`hvps`), the validation passes, rounds, and the mean and sample
standard deviation of the wall.  `run6/make_csv.py` makes it from the raw
logs (`python3 make_csv.py <dir holding openblas/ and netlib/> > rows.csv`).
`run6/passes.csv` has one row per validation pass in those logs (BLAS, log
file, pass, the surrogate's and the true engine's rate, their gap, the true
forces and products and the wall of the pass; 36 rows) and
`run6/make_passes_csv.py` makes it from the raw `VALIDATE` lines
(`python3 make_passes_csv.py <same dir> > passes.csv`).  The pass count and the
largest pass wall quoted above are read from it.  `run6/raw-logs.sha256` lists the sha256 of every raw log that was dropped
(the `.out` of each run, `blas.txt`, `ldd-head.txt`, the earlier `run5`, the
summaries and the gate logs of the previous base).  The scripts that ran the
benchmarks are in `run6/` (see Commands).  The tables below were made from the
same logs.  No log records the CPU model or the number of cores, so neither is
stated.

Where the numbers were taken.  They were measured on binaries built on the
series as it was on develop `a2dcf4df`, before the series was rebuilt as one
linear series directly on develop `4d858813`.  The code the rows exercise is
the code in this series: `gp_local.rs`, `gpridge.rs` and
`si_gpridge_local.rs` are byte for byte the files measured, and the cold
engine they call is develop's of that date.  The rows were not repeated on
`4d858813`, whose cold engine is newer, so the counts and walls are those of
the earlier base.  The commits the rows name are those of the series as
delivered; the binaries were built from the same commits on the earlier base,
where they had other ids.  Earlier-base id, then this series:
`08570ec4` is `30646720` (the tip of the pull request commits), `975bc3b2` is
`66b08ad8`, `cb99bfa2` is `91499190`, and the head `51427454` is `15e5c1c9`.
These ids are those of the patch series as built; applying it with `git am`
gives other ids, so each is also named by its subject in `git log`.

Rows: `old` is the binary of `30646720` (the series before the settle and
acquisition fixes: conservative criterion, no validation), `r6` is the binary
of `66b08ad8` (energy-scale criterion and the settled-round rule, no
validation, the head that was reported as `converged` outside the bar), and
the `(A)` rows are the binary of the head of this series.  `old` and `r6` were
built on the same base as the head.  Loop forces and products are the
`true_gradient` and `true_curvature_products` fields of `LOCALGP`; the
validation columns are the `validation_*` fields and the totals are their
sums.  Every run of a row printed the same counts, so counts are shown as a
single number; wall is mean ± sample standard deviation over the six runs.

#### OpenBLAS: H + CH4 300 K, `final-true`, n=6 per row. Direct engine: 827 forces, 5997 products, wall 0.529 ± 0.001 s (n=6), `ln kappa` 2.273406303615

| variant | converged | `ln kappa` reported | gap to direct | loop forces | validation passes | validation forces | total forces | loop products | validation products | total products | rounds | GP fits | wall (s), mean ± sd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| old: Conservative, no validation (`30646720`) | 6/6 | 2.273407538297 | 1.23e-06 | 103 | none | 0 | 103 | 5997 | 0 | 5997 | 6 | 19 | 285.1 ± 4.5 |
| r6: EnergyScale, no validation (`66b08ad8`) | 6/6 | 2.273724084035 | 3.18e-04 | 85 | none | 0 | 85 | 7987 | 0 | 7987 | 5 | 10 | 102.4 ± 2.9 |
| (A) Conservative (default) | 6/6 | 2.273406572457 | 2.69e-07 | 103 | 1 | 124 | 227 | 5997 | 4611 | 10608 | 6 | 19 | 286.1 ± 4.7 |
| (A) EnergyScale | 6/6 | 2.273406634759 | 3.31e-07 | 85 | 2 | 368 | 453 | 19981 | 10798 | 30779 | 7 | 11 | 113.9 ± 1.2 |

#### Netlib: H + CH4 300 K, `final-true`, n=6 per row. Direct engine: 827 forces, 5997 products, wall 0.533 ± 0.002 s (n=6), `ln kappa` 2.273406303615

| variant | converged | `ln kappa` reported | gap to direct | loop forces | validation passes | validation forces | total forces | loop products | validation products | total products | rounds | GP fits | wall (s), mean ± sd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| old: Conservative, no validation (`30646720`) | 6/6 | 2.273407900567 | 1.60e-06 | 100 | none | 0 | 100 | 5997 | 0 | 5997 | 6 | 18 | 452.1 ± 14.7 |
| r6: EnergyScale, no validation (`66b08ad8`) | 6/6 | 2.273218822287 | 1.87e-04 | 83 | none | 0 | 83 | 6322 | 0 | 6322 | 5 | 9 | 88.3 ± 2.6 |
| (A) Conservative (default) | 6/6 | 2.273406561869 | 2.58e-07 | 100 | 1 | 124 | 224 | 5997 | 4561 | 10558 | 6 | 18 | 452.3 ± 8.2 |
| (A) EnergyScale | 6/6 | 2.273406623411 | 3.20e-07 | 83 | 2 | 248 | 331 | 18316 | 9722 | 28038 | 7 | 10 | 108.4 ± 1.5 |



The ratio of hybrid to direct wall and the forces-only break-even (the extra
wall spent per true force avoided, `(hybrid wall - direct wall) / (827 -
total forces)`, from the means above):

| BLAS | variant | hybrid / direct wall | GP fit share of wall | break-even force cost (s) |
|---|---|---|---|---|
| OpenBLAS | old | 538.8 | 98.0% | 0.393 |
| OpenBLAS | r6 | 193.5 | 95.0% | 0.137 |
| OpenBLAS | (A) Conservative | 540.7 | 97.9% | 0.476 |
| OpenBLAS | (A) EnergyScale | 215.2 | 93.4% | 0.303 |
| Netlib | old | 847.7 | 98.8% | 0.621 |
| Netlib | r6 | 165.6 | 95.5% | 0.118 |
| Netlib | (A) Conservative | 848.1 | 98.7% | 0.749 |
| Netlib | (A) EnergyScale | 203.2 | 94.2% | 0.217 |

The validation passes in the first run of each (A) row (`VALIDATE` lines):

OpenBLAS, (A) Conservative:

```text
VALIDATE 1 hybrid=2.273407538297 validated=2.273406572457 gap=9.658408068879965e-7 true_forces=124 true_products=4611 wall_s=0.418
```

OpenBLAS, (A) EnergyScale:

```text
VALIDATE 1 hybrid=2.273724084035 validated=2.273407459762 gap=3.1662427262402204e-4 true_forces=244 true_products=6187 wall_s=0.561
VALIDATE 2 hybrid=2.273406827642 validated=2.273406634759 gap=1.9288315789012245e-7 true_forces=124 true_products=4611 wall_s=0.418
```

Netlib, (A) Conservative:

```text
VALIDATE 1 hybrid=2.273407900567 validated=2.273406561869 gap=1.338698158104279e-6 true_forces=124 true_products=4561 wall_s=0.418
```

Netlib, (A) EnergyScale:

```text
VALIDATE 1 hybrid=2.273218822287 validated=2.273406620413 gap=1.8779812610114632e-4 true_forces=124 true_products=5136 wall_s=0.462
VALIDATE 2 hybrid=2.273407285819 validated=2.273406623411 gap=6.624085737705343e-7 true_forces=124 true_products=4586 wall_s=0.419
```



### Rows that do not settle

On the proton well the loops with `--curvature true` run their 12 rounds
without settling and exit 1 (`LOCALGP not converged`, no rate); with
`--curvature final-true` they stop with the typed round-budget refusal and
exit 2.  The old and `r6` binaries print no cost for a refused run, so their
`final-true` rows have no counts.  The loops are deterministic: every run of
a row printed the same counts.  The validation count is 0 in every (A) row
because no round settled.

#### OpenBLAS: proton well, `--curvature true`, n=6 per row

| T (K) | variant | exit status | outcome | loop forces | loop products | validation passes | rounds | wall (s), mean ± sd |
|---|---|---|---|---|---|---|---|---|
| 150 | old: Conservative, no validation (`30646720`) | 1 | not converged, no rate | 151 | 113916 | none (old binary) | 12 | 3.6 ± 0.0 |
| 150 | r6: EnergyScale, no validation (`66b08ad8`) | 1 | not converged, no rate | 139 | 128115 | none (old binary) | 12 | 2.0 ± 0.0 |
| 150 | (A) Conservative (default) | 1 | not converged, no rate | 151 | 113916 | 0 | 12 | 3.6 ± 0.0 |
| 150 | (A) EnergyScale | 1 | not converged, no rate | 139 | 128115 | 0 | 12 | 2.0 ± 0.0 |
| 50 | old: Conservative, no validation (`30646720`) | 1 | not converged, no rate | 154 | 162606 | none (old binary) | 12 | 2.8 ± 0.0 |
| 50 | r6: EnergyScale, no validation (`66b08ad8`) | 1 | not converged, no rate | 150 | 229829 | none (old binary) | 12 | 2.6 ± 0.0 |
| 50 | (A) Conservative (default) | 1 | not converged, no rate | 154 | 162606 | 0 | 12 | 2.8 ± 0.0 |
| 50 | (A) EnergyScale | 1 | not converged, no rate | 150 | 229829 | 0 | 12 | 2.6 ± 0.0 |

#### OpenBLAS: proton well, `--curvature final-true`, n=6 per row

| T (K) | variant | exit status | outcome | loop forces | loop products | validation passes | rounds | wall (s), mean ± sd |
|---|---|---|---|---|---|---|---|---|
| 150 | old: Conservative, no validation (`30646720`) | 2 | budget_exhausted:surrogate calls in one round:spent=200001:limit=200000 | n/a | n/a | none (old binary) | n/a | n/a |
| 150 | r6: EnergyScale, no validation (`66b08ad8`) | 2 | budget_exhausted:surrogate calls in one round:spent=200001:limit=200000 | n/a | n/a | none (old binary) | n/a | n/a |
| 150 | (A) Conservative (default) | 2 | budget_exhausted:surrogate calls in one round:spent=200001:limit=200000 | 143 | n/a | 0 | n/a | 13.8 ± 0.1 |
| 150 | (A) EnergyScale | 2 | budget_exhausted:surrogate calls in one round:spent=200001:limit=200000 | 128 | n/a | 0 | n/a | 11.0 ± 0.0 |
| 50 | old: Conservative, no validation (`30646720`) | 2 | budget_exhausted:surrogate calls in one round:spent=200001:limit=200000 | n/a | n/a | none (old binary) | n/a | n/a |
| 50 | r6: EnergyScale, no validation (`66b08ad8`) | 2 | budget_exhausted:surrogate calls in one round:spent=200001:limit=200000 | n/a | n/a | none (old binary) | n/a | n/a |
| 50 | (A) Conservative (default) | 2 | budget_exhausted:surrogate calls in one round:spent=200001:limit=200000 | 121 | n/a | 0 | n/a | 8.5 ± 0.0 |
| 50 | (A) EnergyScale | 2 | budget_exhausted:surrogate calls in one round:spent=200001:limit=200000 | 121 | n/a | 0 | n/a | 8.5 ± 0.0 |

#### Netlib: proton well, `--curvature true`, n=6 per row

| T (K) | variant | exit status | outcome | loop forces | loop products | validation passes | rounds | wall (s), mean ± sd |
|---|---|---|---|---|---|---|---|---|
| 150 | old: Conservative, no validation (`30646720`) | 1 | not converged, no rate | 151 | 112364 | none (old binary) | 12 | 16.1 ± 0.2 |
| 150 | r6: EnergyScale, no validation (`66b08ad8`) | 1 | not converged, no rate | 139 | 186828 | none (old binary) | 12 | 8.2 ± 0.1 |
| 150 | (A) Conservative (default) | 1 | not converged, no rate | 151 | 112364 | 0 | 12 | 16.0 ± 0.1 |
| 150 | (A) EnergyScale | 1 | not converged, no rate | 139 | 186828 | 0 | 12 | 8.3 ± 0.1 |
| 50 | old: Conservative, no validation (`30646720`) | 1 | not converged, no rate | 155 | 239460 | none (old binary) | 12 | 13.2 ± 0.1 |
| 50 | r6: EnergyScale, no validation (`66b08ad8`) | 1 | not converged, no rate | 145 | 352254 | none (old binary) | 12 | 7.0 ± 0.0 |
| 50 | (A) Conservative (default) | 1 | not converged, no rate | 155 | 239460 | 0 | 12 | 13.2 ± 0.1 |
| 50 | (A) EnergyScale | 1 | not converged, no rate | 145 | 352254 | 0 | 12 | 7.0 ± 0.0 |

#### Netlib: proton well, `--curvature final-true`, n=6 per row

| T (K) | variant | exit status | outcome | loop forces | loop products | validation passes | rounds | wall (s), mean ± sd |
|---|---|---|---|---|---|---|---|---|
| 150 | old: Conservative, no validation (`30646720`) | 2 | budget_exhausted:surrogate calls in one round:spent=200001:limit=200000 | n/a | n/a | none (old binary) | n/a | n/a |
| 150 | r6: EnergyScale, no validation (`66b08ad8`) | 2 | budget_exhausted:surrogate calls in one round:spent=200001:limit=200000 | n/a | n/a | none (old binary) | n/a | n/a |
| 150 | (A) Conservative (default) | 2 | budget_exhausted:surrogate calls in one round:spent=200001:limit=200000 | 158 | n/a | 0 | n/a | 54.6 ± 0.4 |
| 150 | (A) EnergyScale | 2 | budget_exhausted:surrogate calls in one round:spent=200001:limit=200000 | 128 | n/a | 0 | n/a | 16.5 ± 0.1 |
| 50 | old: Conservative, no validation (`30646720`) | 2 | budget_exhausted:surrogate calls in one round:spent=200001:limit=200000 | n/a | n/a | none (old binary) | n/a | n/a |
| 50 | r6: EnergyScale, no validation (`66b08ad8`) | 2 | budget_exhausted:surrogate calls in one round:spent=200001:limit=200000 | n/a | n/a | none (old binary) | n/a | n/a |
| 50 | (A) Conservative (default) | 2 | budget_exhausted:surrogate calls in one round:spent=200001:limit=200000 | 121 | n/a | 0 | n/a | 8.7 ± 0.0 |
| 50 | (A) EnergyScale | 2 | budget_exhausted:surrogate calls in one round:spent=200001:limit=200000 | 121 | n/a | 0 | n/a | 8.7 ± 0.0 |



On H + CH4 at 150 K and 100 K only one run per row was made (a run takes
between 2 minutes and over an hour), so these rows are n=1, not n>=6.  Netlib
rows for `old` and `r6` were not run.  A run that reached the 3600 s cap is
shown as `no result` with exit status 124.

#### OpenBLAS: H + CH4, `--curvature true`, n=1 per row

| T (K) | variant | exit status | outcome | loop forces | loop products | validation passes | rounds | wall (s) |
|---|---|---|---|---|---|---|---|---|
| 150 | old: Conservative, no validation (`30646720`) | 1 | not converged, no rate | 134 | 163312 | none (old binary) | 12 | 1103.568 |
| 150 | r6: EnergyScale, no validation (`66b08ad8`) | 1 | not converged, no rate | 133 | 192556 | none (old binary) | 12 | 636.444 |
| 150 | (A) Conservative (default) | 1 | not converged, no rate | 134 | 163312 | 0 | 12 | 1103.262 |
| 150 | (A) EnergyScale | 1 | not converged, no rate | 133 | 192556 | 0 | 12 | 623.476 |
| 100 | old: Conservative, no validation (`30646720`) | 1 | not converged, no rate | 240 | 309190 | none (old binary) | 12 | 1602.203 |
| 100 | r6: EnergyScale, no validation (`66b08ad8`) | 2 | refused: the chirp width 0.000000e0 must produce a finite positive map span | n/a | n/a | none (old binary) | n/a | n/a |
| 100 | (A) Conservative (default) | 1 | not converged, no rate | 240 | 309190 | 0 | 12 | 1606.843 |
| 100 | (A) EnergyScale | 2 | refused: the chirp width 0.000000e0 must produce a finite positive map span | 90 | n/a | 0 | n/a | 15.871 |

#### Netlib: H + CH4, `--curvature true`, n=1 per row

| T (K) | variant | exit status | outcome | loop forces | loop products | validation passes | rounds | wall (s) |
|---|---|---|---|---|---|---|---|---|
| 150 | (A) Conservative (default) | 1 | not converged, no rate | 208 | 364717 | 0 | 12 | 2446.502 |
| 150 | (A) EnergyScale | 1 | not converged, no rate | 117 | 234443 | 0 | 12 | 265.622 |
| 100 | (A) Conservative (default) | 124 | no result | n/a | n/a | n/a | n/a | n/a |
| 100 | (A) EnergyScale | 1 | not converged, no rate | 157 | 256952 | 0 | 12 | 1672.817 |



With `--curvature final-true` (the Hessian products are taken only at the end,
so the loop itself takes none) the 150 K and 100 K loops also run all 14
rounds without settling and exit 1 with no rate, for both criteria (OpenBLAS,
n=1).  No validation pass is reached.  `saddle_true_products` (18 in every
run here) is printed apart from the totals in `LOCALGP` and is not in the
tables.

#### OpenBLAS: H + CH4, `--curvature final-true`, n=1 per row

| T (K) | variant | exit status | outcome | loop forces | loop products | validation passes | rounds | wall (s) |
|---|---|---|---|---|---|---|---|---|
| 150 | (A) Conservative (default) | 1 | not converged, no rate | 165 | 0 | 0 | 14 | 461.386 |
| 150 | (A) EnergyScale | 1 | not converged, no rate | 107 | 0 | 0 | 14 | 131.359 |
| 100 | (A) Conservative (default) | 1 | not converged, no rate | 266 | 0 | 0 | 14 | 1499.794 |
| 100 | (A) EnergyScale | 1 | not converged, no rate | 112 | 0 | 0 | 14 | 772.752 |



## Notes on the 100 K rows

- The H + CH4 100 K `--curvature true` energy-scale rows end in `the chirp
  width 0.000000e0 must produce a finite positive map span`, a refusal from
  the cold solve on the surrogate.  The `r6` binary ends the same way, so it
  predates the validation pass; it was not diagnosed here.
- The Netlib 100 K default-criterion row reached the 3600 s cap.

Exit statuses are the last line of each `.out` file, written by the bench
scripts as `exit N`.

## Commands (`run6`)

The scripts that produced the logs are in `gp-local-cost/run6/`:
`r7-bench.sh` (stages `direct`, `300`, `proton`, `cold`), `r7-bench2.sh`
(`protonft`, `cold4`, `cold2`) and `r7-bench3.sh` (the 150 K and 100 K
`final-true` rows), and `r7-master*.sh` (they switch the BLAS between the
stages with `update-alternatives`).  Their paths are those of the machine that
ran them.  Each run is one process at a time with `OPENBLAS_NUM_THREADS=1`, a
timeout, and `exit N` appended to its `.out`.  `binaries.txt` lists the commit
and sha256 of the three binaries.  For H + CH4 at 300 K the `(A)` row is

```text
si-gpridge-local --system hch4 --temperature 300 --convention codata \
  --cbe ../../build/libcbe.so --saddle testdata/cbe_saddle_x.f64 \
  --capi libgpr_optim.so --sweeps 400 --gp-sigma2 1e-20 --gp-jitter 1e-20 \
  --rounds 14 --curvature final-true --round-budget 2000000 \
  --acquire conservative --referee 2.273406303615
```

(`--acquire energy-scale` for the other row) and the direct row is the same
binary with `--direct`.  The test suites run with `RUST_MIN_STACK=67108864`.

To check a log set against the record, run `sha256sum -c raw-logs.sha256`
in the directory that holds the raw `run5` and `run6` trees, then
`python3 make_csv.py run6 > rows.csv` and compare with `rows.csv`.

## Gates

`gp-local-cost/run6/gates/summary.txt` records the gates for this series, which
is 21 commits on develop `4d858813` with no merge commit, with a one-line
overlay that fills `ColdOptions.determinant` in `workflow.rs` (develop does not
compile without it; the overlay is not in the series): `cargo check --tests` at
every commit, the serial release `--lib` suites on both BLAS (the same 13
failing names on develop and on this series, which adds one passing test), the
regression test failing at `91499190` and passing at `15e5c1c9`, the clippy and
rustfmt counts (0 added), the added-lines scrub, and cargo-mutants on the true
view, the validation pass and `cold_ln_kappa_from_orbit` (no mutant missed;
`mutants-4-cargo-mutants.txt`, `mutants-5-cold-hand.txt`).

# Earlier runs (before the validation pass)

`run1` to `run4` are the earlier measurements of this series, kept with their
logs.  `run5` is described below from the numbers copied out of its logs
before they were dropped from the tree (their sha256 are in
`run6/raw-logs.sha256`); the `r6` rows of `run6/rows.csv` repeat that binary six
times per BLAS.  They were taken with the unvalidated stop, so their `converged=true`
carries no check against the true engine.  `run1` to `run4` used the
`conservative` criterion; `run5` and the `r6` rows used the `energy-scale` criterion, and its
rate is the one the validated stop would not report.

## Measured numbers (`run1` to `run5`)

All numbers are copied from the logs in `gp-local-cost/` (one directory per
run).  `blas.txt` in each run records the BLAS library the run linked
(OpenBLAS pthread, `openblas-pthread/libblas.so.3`).  `HEAD.txt` records the
commit and `binary-sha256.txt` the sha256 of the binary (its path column
was shortened to the file name when the logs were copied here).  No log
records the CPU model or core count, so none is stated.  `run.sh` is the
script that produced all five runs; it sets `OPENBLAS_NUM_THREADS=1`,
builds with `--release`, and shows every flag.  The direct engine is run
three times per set, the hybrid once.

| run | source commit in `HEAD.txt` | direct wall (s), three runs | hybrid wall (s) | GP fit (s) | fit share | hybrid / direct | break-even force cost (s) |
|---|---|---|---|---|---|---|---|
| run1 | `ce703cec` | 0.531, 0.532, 0.531 | 287.616 | 282.056 | 98.07% | 541.3 | 0.3965 |
| run2 | `15ee23a7` | 0.531, 0.537, 0.531 | 292.307 | 286.732 | 98.09% | 548.4 | 0.4030 |
| run3 | `1851c9de` | 0.531, 0.530, 0.531 | 294.382 | 288.793 | 98.10% | 554.7 | 0.4059 |
| run4 | `764bb0a1` | 0.529, 0.530, 0.528 | 286.053 | 280.462 | 98.05% | 540.7 | 0.3944 |
| run5 | `bc483de6` | 0.547, 0.530, 0.532 | 99.402 | 94.347 | 94.91% | 185.3 | 0.1332 |

`run5`'s `HEAD.txt` names `bc483de6`, a commit of the series before it was
rebuilt on develop `4d858813`; it has another id here.  `run4` names
`764bb0a1`, the commit before the settlement and acquisition fixes; it is
`6cc32c8c` in this series.  The commits named by `run1`, `run2` and `run3`
(`ce703cec`, `15ee23a7`, `1851c9de`) are earlier versions of this series from
before it was rebased and are not in this history.  The hybrid wall ran from
286.1 s to 294.4 s across `run1` to `run4`, so read their 290 s as a figure
good to a few percent.  `run5` is a single run with the new criterion.  An
earlier run of the same criterion made during development, with only
`OPENBLAS_NUM_THREADS=1` set, gave 71.0 s, 85 forces, 7613 products and a
`ln kappa` of 2.273730; its log is not kept here and the cause of the
difference from `run5` was not investigated.  A run of the commit before a
behaviour-preserving lint fix gave the same forces, products and `ln kappa`
as `run5` and a wall of 104.2 s (log not kept), so read the `run5` wall as
good to about 5%.

Counts for `run1` to `run4` (identical in all four runs) and for `run5`:

| | true forces | true Hessian products | `ln kappa` |
|---|---|---|---|
| direct (`DIRECT` line, all runs) | 827 | 5997 | 2.273406303615 |
| hybrid `final-true`, `run1` to `run4` (`LOCALGP` line) | 103 (`true_gradient`) | 5997 (`true_curvature_products`), plus 18 `saddle_true_products` | 2.273407538297 |
| hybrid `final-true`, `run5` | 85 (`true_gradient`) | 7987 (`true_curvature_products`), plus 18 `saddle_true_products` | 2.273724084035 |

In `run1` to `run4` the hybrid's gap to the referee 2.273406303615 is
1.2346823989872746e-6, inside the bar of 1e-4, in 6 rounds with 19 GP fits.
In `run5` the gap is 3.1778042e-4, outside the bar of 1e-4, in 5 rounds with
10 GP fits, and `LOCALGP` still prints `converged=true`.

The break-even column is `(hybrid wall - mean direct wall) / (827 - forces)`:
the extra wall time spent per true force that the hybrid avoids.  It assumes
the Hessian products cost the same per product in both routes and that
nothing else differs, which is rougher for `run5` because it takes 7987
products against 5997.

Where the hybrid's wall goes in `run5` (`LOCALGP` timers, seconds):

| fit | predict | variance | curvature | oracle | engine |
|---|---|---|---|---|---|
| 94.347 | 0.091 | 0.997 | 2.874 | 0.602 | 0.477 |

## Other outcomes in the same logs (`run2` to `run5`)

- `--curvature process` (curvature from gpridge Hessians alone) is refused:
  `untrained_curvature:source=process`.  The model is trained on
  energies and gradients only, so its Hessians have no error bar.
- Proton well at 150 K with `--curvature true --round-budget 200000` ends in
  `budget_exhausted:surrogate calls in one round:spent=200001:limit=200000`.
  This is a typed stop at the budget, not a rate.  The stall in the
  underlying cold solve is not diagnosed here.

Exit statuses are the last line of each `.out` file, written by `run.sh`
as `exit N`.  Both failing cases end in `exit 2` (line 120 of
`hch4-300-process.out`, line 2 of `proton-150-true.out`, in `run2` to `run4` and in the dropped `run5`).  The direct and `final-true` logs end in `exit 0`.

## Commands

`run.sh` holds the exact commands.  In outline, from
`crates/spectral-instanton`, with `GPR_CAPI` pointing at a gpridge
`libgpr_optim.so` and the CBE library built under `build/`:

```text
si-gpridge-local --system hch4 --temperature 300 --convention codata \
    --capi $GPR_CAPI --cbe ../../build/libcbe.so \
    --saddle testdata/cbe_saddle_x.f64 --direct
si-gpridge-local --system hch4 --temperature 300 --capi $GPR_CAPI \
    --cbe ../../build/libcbe.so --saddle testdata/cbe_saddle_x.f64 \
    --rounds 14 --sweeps 400 --gp-sigma2 1e-20 --gp-jitter 1e-20 \
    --convention codata --curvature final-true --round-budget 2000000 \
    --referee 2.273406303615
```

`run1` has the direct and `final-true` logs only.  `run2` to `run4`
(and the dropped `run5`) also have `hch4-300-process.out` (`--curvature process`, same flags
otherwise) and `proton-150-true.out` (`--system proton --temperature 150
--rounds 12 --sweeps 400 --gp-sigma2 1e-20 --gp-jitter 1e-20 --curvature
true --round-budget 200000`).
