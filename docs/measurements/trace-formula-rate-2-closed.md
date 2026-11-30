# One-orbit trace formula, measured closed

Status: MEASURED-CLOSED. This commit adds no library code and no rate API.
Develop at the commit is `e22811f1b0324892d5b188007db4dba1e3f03bf5`, which is
later than `c371258ddb7115883b65bb60d121ee660ef05792`.

## Outcome

The one-orbit Gutzwiller sum is the geometric series

```text
sum_{r=1}^{infinity} (-1)^{r-1} exp(-r W0) = 1 / (1 + exp(W0)).
```

That closed form is Kemble's transmission. On the symmetric Eckart barrier the
thermal integral of this factor reproduces the existing Kemble rate. Five of
the six stored temperatures are bit-identical to Kemble, and the sixth
difference sits inside the stored trace bar. There is no gain over Kemble.

The alternating sign is an assumption of the rejected module. The Crossref
abstracts checked for Gutzwiller (1971), Miller (1975), Miller, Schwartz, and
Tromp (1983), and the Richardson papers do not establish that sign as the
flux-side phase. The algebra above is what was checked.

## Off Eckart this is not a trace-formula rate

`b_int = W0(E)` is established only for the symmetric Eckart orbit, and only
at the instanton energy. The rejected entry point
`trace_on_cold_orbit<P: Pes>` took a caller-supplied `w0`, and the measurement
binary passed `ColdRate::b_int`. A type parameter does not make that
identification true for an arbitrary surface.

The stored H+CH4 and proton rows are therefore a cold instanton plus that
one-point hypothesis. They are not a trace-formula rate. On H+CH4 at 300 K the
stored cold ln κ is `2.2734063036154235`, already `3.6154235161234283e-9` from
the i-PI referee `2.2734063`. The stored shift is `-1.08317195e-1`. Adding it
produces the stored field `trace_ln_kappa = 2.1650891086435058`, and the stored
`trace_gap` to the referee is `1.0831719135649420e-1`. The hypothesis moves the
cold rate away from the referee.

Eckart is a one-dimensional symmetric barrier, a toy. The coupled proton well
is a two-dimensional toy. H+CH4 on CbePes, dimension 18, is the real-system
arm that was evaluated, and only under the hypothesis above. Malonaldehyde and
H+H2 were not measured. No 200 K H+CH4 referee is stored, because none was
supplied.

## Reopening prerequisites

The rejected module is not in this tree. It was commit `86fc4dc2` on base
`150ae4f5`, tree `cb8405ab`. A later library surface has to meet all of the
following. Until then the lane stays closed.

1. Do not duplicate `ln_kemble`. In the rejected module,
   `miller_zeta_log_transmission` used the same finiteness check, the same
   sign branch, and the same expressions `-w0 - (-w0).exp().ln_1p()` and
   `-w0.exp().ln_1p()` as private `ln_kemble` in `net_saddle.rs` (still at
   line 1270 on this develop). The bit-identical Eckart rows are duplicated
   arithmetic on the same actions and the same Clenshaw–Curtis map, not an
   independent rate. On Eckart there is nothing new to add.
2. Derive and certify `W(E)` on the surface being integrated, then integrate
   the transmission thermally. Do not publish `trace_on_cold_orbit<P: Pes>`,
   and do not treat `b_int` as `W0`, until that certification exists. The
   H+CH4 numbers in this directory do not become a rate by being stored.
3. Selberg failures must stay typed errors. The rejected code used
   `Err(_) => (None, 0.0)`, and the branch for a hyperbolic count other than
   one returned `(None, 0.0)` as well. A failed weight and a refusal both
   arrived as a successful result with a zero tail.
4. Count every unstable monodromy multiplier before accepting "exactly one
   hyperbolic eigenvalue". `monodromy_spectrum` counted an eigenvalue as
   hyperbolic only when its imaginary part was inside the rounding tolerance
   and its real part was greater than one. A negative-real multiplier outside
   the unit circle was not counted. A loxodromic multiplier, complex and with
   modulus away from one, was not counted. Either can leave extra unstable
   directions in a matrix that the classifier still reported as one hyperbolic
   eigenvalue.

The stored `hyperbolic` fields are that classifier's counts. They are not a
complete unstable-multiplier census.

## Rows and the check script

Machine-readable rows, copied as the first JSON line of each rejected
`si-trace-formula` run:

`docs/measurements/trace-formula-rate-2-closed/rows/`

An independent review reproduced those Eckart and H+CH4 values on a restack of
develop `c371258d`. This commit is later. `cold.rs` changed after `c371258d`
(cosine-tail chirp, beta recycling). These rows were not re-executed on
`e22811f1`.

The standalone check is standard-library Python and does not link the crate:

```text
python3 docs/measurements/trace-formula-rate-2-closed/check_rows.py
```

Run on this commit, it exited 0. The identity section was:

```text
W0=0.001 terms=41446 omitted_term=9.995e-19 abs_gap=2.720e-15
W0=0.100 terms=414 omitted_term=9.479e-19 abs_gap=2.776e-16
W0=0.400 terms=103 omitted_term=8.577e-19 abs_gap=5.551e-17
W0=1.500 terms=27 omitted_term=5.750e-19 abs_gap=2.776e-17
W0=4.000 terms=10 omitted_term=7.781e-20 abs_gap=0.000e+00
W0=12.000 terms=3 omitted_term=1.425e-21 abs_gap=8.470e-22
```

`abs_gap` is the partial alternating sum minus `1/(1+exp(W0))`, with the sum
stopped when the next term drops below `1e-18`. The Eckart section of the same
run read the stored rows. `trace_minus_kemble` is 0 at β/βc = 1.1, 1.2, 1.5,
2, and 4 (128 panels). At β/βc = 8 it is `3.06239484e-05`, inside the stored
trace bar `4.88310919e-05` (256 panels). The collective gap to exact is smaller
than the trace gap at β/βc = 1.5, 2, 4, and 8. At β/βc = 1.2 the stored
instanton gap `1.16602626e-01` is smaller than the trace gap `1.86804012e-01`.
Full digits remain in `rows/eckart.jsonl`.

The same run prints every H+CH4 and proton file with the label
`hypothesis_not_a_trace_formula_rate`. On each of those rows `w0` equals
`b_int`. That equality is the hypothesis, not a certification.
