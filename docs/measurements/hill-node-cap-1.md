# Hill node-cap lane: measured closure

Base: `ec1d859cb0b4b1b42317087f3559fc3d32774420` (the newest
`origin/develop` when the lane started).

Verdict: **closed without a numerical patch**. The reported fixed-cap Hill
path is not the production path on this base. Commit `0ab605d6` removed the
`nq_max = 64` fallback from `si_gpridge_cpmd`, and commit `21d710ea` replaced
the production column propagation with stable cyclic shooting. The current
`production_prefactor` has no node cap: it doubles the uniform grid until two
successive changes lie inside the sums of the adjacent bars. A successful
default call was therefore left bit- and count-identical.

The removed behaviour was the implicit `unwrap_or(64)` default. On
`SiError::Coarse` that default returned a coarse Fourier section. The later
opt-in `--nq-max` is a refusal ceiling, not a cap. `--hill-modes` and
`--hill-tol` stay rejected and do not control the production prefactor.

The Fourier Hill implementation still has the necessary Nyquist condition
`modes < nq / 4`; at `nq = 64`, this is the structural 16-mode ceiling.
`spectral_kappa_seeded` already handles a typed `SiError::Coarse` by doubling
`nq`, while `cbe_ln_kappa` computes a bandwidth-derived grid once. The latter
is a one-shot Hill caller, but none of the measured CBE failures is `Coarse`:
100 K returns a certified rate and 50/40 K fail the Morse-index gate. Adding a
new retry there would therefore be unmeasured dead behavior for this lane, not
a fix for the observed refusals.

## Options evaluated

| option | measured finding | disposition |
|---|---|---|
| Raise the old cap | The cap no longer exists in production. The five-kelvin CBE stress orbit reaches 8192 nodes. | No patch. |
| Adaptive node budget | Already shipped in `converged_prefactor`; an optional `nodes_ceiling` is checked first, before each grid is evaluated, so checked multiplication and the period-rounding guard are not the only limits. Two consecutive nested-grid changes are tested against summed, not maximized, bars. | Keep. |
| Retry one-shot Fourier Hill callers on `Coarse` | `spectral_kappa_seeded` already does this; `cbe_ln_kappa` does not, but it did not return `Coarse` on any measured system. | Defer until a reproducible typed refusal exists. |
| Reuse prior orbit or determinant HVPs | The generic `Pes` API does not expose the orbit solver's Hessian products to the prefactor. The shooting certificate also reevaluates every rung: at 5 K it spends 516096 HVPs, split as 294912 final plus 221184 certificate HVPs. A local cache would change successful default counts, contrary to this lane's compatibility rule. | Reject here; an explicit opt-in cache needs a separate API and measurements. |
| Beta-recycled 10→5 K ladder | The opt-in ladder already exists. It does not repair the deep determinant: proton 10 and 5 K still refuse, and CBE loses HVPs at 100 K before refusing below it. | Keep opt-in; no prefactor change. |
| Richardson/sector extrapolation in node count | A fitted power law would be an estimate, not a certificate, for an arbitrary `Pes`. The existing sector determinant already refuses when its gap stops decreasing. | Reject as a generic certification route. |

## Serial measurements

Every command used one pinned core and
`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=NUMEXPR_NUM_THREADS=RAYON_NUM_THREADS=1`.
OpenBLAS and Netlib full suites ran in the foreground.

### Uncapped five-kelvin stress orbit

The real CBE potential on the analytic narrow-kink stress orbit is the
available deep-temperature test of the generic prefactor. It is not a physical
H+CH4 rate.

| BLAS | T (K) | cosines | nodes | log determinant | doubled-grid gap | summed bar | HVPs | serial prefactor wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenBLAS | 5 | 1688 | 8192 | `-2.68560571e3` | `1.185e-8` | `2.736e-3` | 516096 | 77.292 |
| Netlib | 5 | 1688 | 8192 | `-2.68560571e3` | `1.179e-8` | `2.736e-3` | 516096 | 141.290 |

The result demonstrates that production passes the former cap, but its
roundoff bar is larger than the project `1e-4` rate-certification bar. It
cannot be relabeled as a certified deep rate.

### Proton and H+CH4

The current cold rate route, which supplies the physical action and saddle
normalization, still refuses before a deep Hill result can be reported:

| system | T (K) | OpenBLAS | Netlib |
|---|---:|---|---|
| proton | 10 | sector extrapolation nonconvergent, level 4 | Morse index 0 |
| proton | 5 | sector extrapolation nonconvergent, level 4 | sector extrapolation nonconvergent, level 4 |
| H+CH4 CBE | 100 | `ln κ = 28.54390376774042`, bar `5.833480e-5`, forces 3947, HVPs 51467 | `28.54390376774035`, same counts and bar |
| H+CH4 CBE | 50 | Morse index 3 | Morse index 3 |
| H+CH4 CBE | 40 | Morse index 3 | Morse index 3 |

The complete six-temperature proton process took 25.626 s on OpenBLAS and
27.830 s on Netlib. The complete four-temperature H+CH4 process took
121.104 s and 170.836 s, respectively. Refused rows do not return per-rung
operation counters or wall times; inventing them from partial internal work
would require changing the public error type and the successful default path.

There is consequently no returned proton 10 or 5 K `ln κ`, bar, force count,
HVP count, or wall to compare with `30268.254155744762329` and
`61508.567754766848121`. Treating a refusal as an `Err` sentinel or extracting
a partial value would violate fail-closed behavior. The beta-recycled route
also refuses at both temperatures.

The 100 K CBE value differs from the external referee
`28.543903951198` by `1.834576e-7`, inside its bar. The lower-temperature
failures are index failures, not exhaustion of a Hill node budget.

### Malonaldehyde

The rgpot driver is present on this base, but the generic libxtb/tblite engine
has no analytic HVP. Its recorded 100 K OpenBLAS and Netlib runs both refuse
when sector extrapolation turns upward at level 6 after 33225 Richardson HVP
requests. No certified `ln κ` exists to add to this lane; the limitation is
the missing persistent dxtb/Torch HVP engine in rgpot, not a Hill node cap.

## Suites

| BLAS | library tests | integration tests | status |
|---|---:|---:|---|
| OpenBLAS | 204 | 54 passed, 1 CPMD test ignored | pass |
| Netlib | 204 | 54 passed, 1 CPMD test ignored | pass |

The complete foreground transcripts, including the initial dependency
failures and successful reruns, are in the lane handoff under `logs/`.
