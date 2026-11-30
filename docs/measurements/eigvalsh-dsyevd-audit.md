# Symmetric eigensolver audit (`eigvalsh` / `dsyevd`): measured negative

Base (this deposit): `e5da0de9d4436ab5f4658d5fe854aa9f6a4d88f5` (`origin/develop`).
Matrix capture and §3 referee-rate baseline: `812d06fd4fea6d47d15a3ecf1f132bcfa7f67cf2` (including PR #89 `fix/svd-thin-dgesdd-1`); this commit changes only `docs/measurements` (no code under `crates/`).
Toolchain: `rustc 1.88.0`, Netlib BLAS/LAPACK `3.12.0-3build1.1`, OpenBLAS `0.3.26+ds-1ubuntu0.1` (`OPENBLAS_NUM_THREADS=1`), `python3-mpmath 1.2.1` (`mp.dps = 60`), and `gfortran 13.3.0` (`real(kind=16)` IEEE 754 binary128 quadruple precision, 34 decimal digits).
Docs-only record: §3.1 `cold_ln_kappa` rows cite frozen measurement files (not re-run at deposit base); §3.2 `cbe_ln_kappa_rates.log` was captured at deposit base (`2026-11-20` run in the log). §2 matrix replay cites `summary.tsv` / `domain_metrics.txt`.

---

## Outcome

In PR #89 (`fix/svd-thin-dgesdd-1`), `linalg::svd_thin` (`lapack::dgesdd` with `jobz = b'S'`, bidiagonal divide-and-conquer `dbdsdc('I')`) misreported smallest singular values on strongly graded Störmer-Verlet factors; that defect is documented separately. Here we audit symmetric routes: `linalg::eigvalsh` (`crates/spectral-instanton/src/linalg.rs:155`) is `Ok(eigh(a, n)?.0)` with `lapack::dsyevd(jobz = b'V')` (`dstedc('I')` + `dormtr`).

We inventoried production `eigvalsh`, `eigvalsh_values`, `linalg::eigh`, direct `lapack::dsyevd`, and related divide-and-conquer call sites on current `origin/develop`, and captured **141 symmetric matrices** ($n \in [1, 1728]$) from the subset of sites exercised by the matrix-capture harness at baseline `812d06fd` (Hill `primed_logabs`, cold Morse, `ts_terms`, detprime, shooting, saddle Eckart/imag modes — not every enumerated site). Six LAPACK symmetric eigensolvers are compared on the **same binary64 inputs** on Netlib 3.12.0 and OpenBLAS 0.3.26 against 60-digit `mpmath.eigsy` (and IEEE binary128 from `q_eigsy.f90` for $n \in \{864, 1728\}$). **Toys:** CoupledWell proton ($d = 2$ only in this table). **Real molecules:** every `cbe_*` row is full-dimensional H+CH₄ on `CbePes` ($d = 18$, including `cbe_100K_cold_eigvalsh_values_*` at $n = 1728$ where the global `dsyevd('V')` norm-error ceiling sits); malonaldehyde **`malo_100K_*`** ($d = 27$, 100 K). The `eigh_cbe_saddle_eckart_0` and `eigh_malo_saddle_eckart_0` rows are $3 \times 3$ Eckart **inertia frames** for those molecules, not separate barrier models. Do not generalize solver rankings from proton toy rows alone without reading the `cbe_*` and `malo_*` rows in `summary.tsv`.

- `dsyevd('V')`: `dsytrd` + Cuppen/Gu-Eisenstat symmetric tridiagonal divide-and-conquer `dstedc('I')` + `dormtr`
- `dsyevd('N')`: `dsytrd` + Pal-Walker-Kahan square-root-free QR `dsterf` (not divide-and-conquer)
- `dsyevr('N')`: `dsyevr(jobz='N', range='A')` → `dsytrd` + `dsterf` on the tridiagonal (**not** MRRR `dstemr`; compare column labels $N$ vs $R$ as two tridiagonal reductions)
- `dsyevr('V')`: `dsytrd` + MRRR `dstemr('V')` + `dormtr`
- `dsyev('N')`: `dsytrd` + `dsterf` (bit-for-bit identical to `dsyevd('N')` on every matrix)
- `dsyev('V')`: `dsytrd` + `dorgtr` + implicit QL/QR `dsteqr('V')`

**Result: measured negative** — no LAPACK `dsyevd('V')` divide-and-conquer defect was found; global `max_rel_norm` for `dsyevd('V')` on the replayed corpus is a few $\times 10^{-15}$ (Netlib ceiling $3.33\times 10^{-15}$; see `summary.tsv`). No change under `crates/`.

1. **`dsyevd('V')` eigenvalues vs reference** (global maxima of `max_rel_norm_err_vs_mp`, **recomputed from `summary.tsv`**):
   | Library | `dsyevd('V')` | `dsyevd('N')` (`dsterf`) | `dsyevr('N')` (`dsytrd`+`dsterf`) | ratio $N/V$ | ratio $R/V$ |
   |---|---:|---:|---:|---:|---:|
   | Netlib 3.12.0 | `3.331e-15` (`cbe_100K_cold_eigvalsh_values_3`) | `1.092e-14` | `9.808e-15` | `3.28` | `2.94` |
   | OpenBLAS 0.3.26 | `1.528e-15` (`cbe_100K_cold_eigvalsh_values_1`) | `9.253e-15` | `1.092e-14` | `6.05` | `7.14` |

   Per matrix and library, $\text{max\_rel\_norm}(\texttt{'N'})/\text{max\_rel\_norm}(\texttt{'V'})$ (**recomputed**, 282 library×matrix pairs; **258** with nonzero `max_rel_norm(V)`, **24** with `V = 0`) has **median `1.0`**: **197** below `2×`, **51** in `[2, 6]`, **10** above `6×` (maximum **16.7×**, OpenBLAS `cbe_100K_cold_eigvalsh_values_3`). Column maxima give **3.28×**, **6.05×**, and **7.14×** ($N/V$ and $R/V$ above). `dsyev('N')` is bit-identical to `dsyevd('N')` on every row of `summary.tsv`. Worst Hill `|Δ logabs|` for Netlib `dsyevd('V')` is **`2.815e-10`** on **`proton_100K_hill_primed_logabs_0`** (toy row).

2. **Downstream $\ln|\det|$ and partition sums (§2; Hill `primed_logabs` in `eigvalsh-dsyevd-audit/summary.tsv` §2.1, other scalars in `domain_metrics.txt`):**
   - **Hill `primed_logabs` (5 matrices in §2.1, not 71):** worst $|\Delta\text{logabs}|$ for `dsyevd('V')` is Netlib **`2.815e-10`** on `proton_100K_hill_primed_logabs_0` ($n = 382$); on that row `dsyevd('N')` is **`6.003e-11`** (smaller). OpenBLAS on the same Hill row: `dsyevd('V')` **`3.638e-12`**, `dsyevd('N')` **`1.066e-10`**. **34** library×matrix pairs in the full table have larger `logabs_err_vs_mp` for `dsyevd('V')` than for `dsyevd('N')`.
   - **`spectral::ts_terms`:** **6** captured Hessians (`proton_*`, `cbe_*`, `malo_100K_*`), not 27; `log_2sinh` differences vs `mpmath` are sub-ulp to a few ulps (§2.3).
   - **Malonaldehyde** rows are **`malo_100K_*` at 100 K** (`log_2sinh` reference `1.9094917652621476e+02`, `0x4067de5fa7734725`); not 300 K.
   - **`proton_100K_cold_eigvalsh_values_*` ($n = 192$):** `dsyevd('V')` is closer in $\ln|\det|$ than `dsyevd('N')` on the quoted cold rows (§2.2); that ranking does not reverse the Hill toy row above.

3. **Inertia and Morse index (kept modes only):** Column `n_neg_shift` in `summary.tsv` has **0** mismatches vs `mpmath` across all 141×2×6 rows. **`TsTerms.unstable`** matches on all six `ts_terms` matrices. Raw **`strict_neg`** (`λ < 0` with no drop/shift) can differ when near-zero dropped modes change sign (359 mismatches in the full table); **`cold::projected_morse_index`** uses `count_strictly_negative` on projected chirped Hessians where the `*_cold_eigvalsh_values_1` rows keep `strict_neg = 1` stable for `dsyevd('V')`.

Accordingly, no solver route under `crates/` is changed.

---

## 1. Complete Inventory of `eigvalsh`, `dsyevd`, and Divide-and-Conquer LAPACK Calls

Line numbers are on `origin/develop` at `e5da0de9` (`rgrep 'linalg::eigh|eigvalsh|lapack::dsyevd'` under `crates/spectral-instanton`).

### 1.1 `linalg::eigvalsh` (`crates/spectral-instanton/src/linalg.rs:155`)
`Ok(eigh(a, n)?.0)` → `lapack::dsyevd(jobz = b'V')`. **6 production** call sites at `e5da0de9` (plus unit test `ldl_matches_scipy_sample`, `linalg.rs:902`; the pre-refactor `shooting::vibrational_negative_count` site is gone—`shooting::smallest_singular` is the production `eigvalsh` in `shooting.rs`):

| # | Call site | $n$ at capture | Role |
|---:|---|---|---|
| 1 | `linalg::primed_logabs` (`linalg.rs:674`) | $d(2M{+}1)$: 190, 382 (proton toy); 378 (`cbe_*` real H+CH₄) | `logabs`, kept-mode `n_neg` for Hill $\ln|\det|$ |
| 2 | `detprime::lanczos_from` (`detprime.rs:431`) | Lanczos $n \le d$ | Matsubara spectrum, `path_primed` |
| 3 | `kink_nufft::ritz` (`kink_nufft.rs:1951`) | Ritz $n \le m$ | Krylov fluctuation spectrum |
| 4 | `hill::hill_matrix_audit` (`hill.rs:1184`) | same Hill size | Oracle inertia / smallest $|\lambda|$ |
| 5 | `shooting::smallest_singular` (`shooting.rs:1003`) | Jacobi Gram $n \times n$ | Replaces retired `shooting::vibrational_negative_count`; smallest singular value of a Jacobi block |
| 6 | `spectral::ts_terms` (`spectral.rs:274`) | proton $d = 2$ toy; `cbe_*` $d = 18$ real; `malo_100K` $d = 27$ real | `log_2sinh`, `unstable` |

Bordered Hill paths use `bordered_primed_logabs` (`dsytrf`), not `eigvalsh`.

### 1.2 `linalg::eigvalsh_values` (`linalg.rs:160`, `dsyevd(jobz = b'N')` → `dsterf`)
**3 production** call sites (both run on every `projected_morse_index` invocation):
1. `cold::projected_morse_index` (`cold.rs:1166`): unprojected chirped Hessian → `raw = count_strictly_negative(&raw_values)`.
2. `cold::projected_morse_index` (`cold.rs:1189`): rigid-shifted projected Hessian → `restricted` → `morse_index`.
3. `net_saddle::lowest_zero_point` (`net_saddle.rs:1928`): reactant curvature floor / partition factor.

### 1.3 `linalg::eigh` (`linalg.rs:116`, `dsyevd(jobz = b'V')`)

**Discarding eigenvectors (`(_, _)` or `(evals, _)`, 5 sites):**
`golden::reactant_partition` (`golden.rs:599`), `golden::peak_frequency` (`golden.rs:1280`), `shooting::sector_flow` Neumann branch (`shooting.rs:580`), `shooting::multiple_shooting_log_abs` block-rate scan (`shooting.rs:1325`), `climb::ritz_pair` (`climb.rs:1983`).

**Using eigenvectors (21 production sites):**
`cold::inverse_root` (`cold.rs:175`); `spectral::imaginary_mode` (`spectral.rs:139`); `spectral::eckart_basis` (`spectral.rs:204`); `shooting::jacobi_monodromy` (`shooting.rs:344`); `shooting::cayley_crossings` (`shooting.rs:643`); `shooting::recondition_frame` (`shooting.rs:1121`); `shooting::multiple_shooting_log_abs` (`shooting.rs:1349`); `hill::hill_log_ratio_tol_impl` / `hill::hill_matrix_audit` (`hill.rs:1013`, `1140`); `cbe::saddle_modes` (`cbe.rs:373`); `doublewell::lowest_modes` (`doublewell.rs:715`); `doublewell::coarse_scale` (`doublewell.rs:887`); `galerkin::build_soft_scale` (`galerkin.rs:1440`); `galerkin::bordered_negatives` (`galerkin.rs:1857`); `climb::WarmSession::ritz_inertia` (`climb.rs:1336`); `climb::ActionPreconditioner::refactor` (`climb.rs:2379`); `cold::finish` (`cold.rs:1757`, rigid projector complement); `gamma2::bounded_symmetric_spectrum` (`gamma2.rs:1716`); `gamma2::local_quartic_and_source` (`gamma2.rs:2645`); `gamma2::sunset_deterministic` (`gamma2.rs:3180`); `gamma2::MatsubaraPrecond::build` (`gamma2.rs:3989`); `golden::gauss_legendre` (`golden.rs:1430`, Jacobi construction of quadrature nodes).

`gamma2::stevd` (`gamma2.rs:302`, `dstevd`, `#[cfg(test)]`). `gamma2::tiny_factored_green` (`gamma2.rs:5292`, `#[cfg(test)]`) also calls `linalg::eigh`.

### 1.4 Direct `lapack::dsyevd` and other divide-and-conquer LAPACK outside `linalg.rs`
1. `si_lineb_2018::eigensymmetric` (`src/bin/si_lineb_2018.rs:355`, `dsyevd` at `375`/`397`; callers at `582`, `944` with eigenvectors, `1106` values-only).
2. `linalg::svd_values` (`linalg.rs:352`, `dgesdd(b'N')`) and `linalg::svd_thin` (`linalg.rs:419`, `dgesdd(b'S')` + residual guard); consumer `sector_det::sector_log_det` (`sector_det.rs:1195`).
3. `gamma2::stevd` (`gamma2.rs:302`, `lapack::dstevd(b'V')`, `#[cfg(test)]` only).

---

## 2. Comparison of `dsyevd('V')`, `dsyevd('N')`, `dsyevr`, and `dsyev` Against High-Precision Reference

The **141** symmetric matrices named in `eigvalsh-dsyevd-audit/summary.tsv` were evaluated on the same IEEE 754 binary64 inputs under both **Netlib LAPACK 3.12.0** and **OpenBLAS 0.3.26**, and compared against `mpmath.eigsy` at 60 decimal digits (`mp.dps = 60`) for $n \le 382$ and the deposited `q_eigsy.f90` IEEE binary128 reference for $n \in \{864, 1728\}$. Downstream `log_2sinh` / Morse / detprime scalars in §2.3–§2.4 are cited from `domain_metrics.txt`.

### 2.1 `linalg::primed_logabs` (unbordered Hill matrices, `eigvalsh`)

| Matrix | $n$ | $r$ | Reference $\ln|\det'|$ (`mpmath` hex) | BLAS | `dsyevd('V')` err (`ulp_mp`) | `dsyevd('N')` err (`ulp_mp` / `ulp_V`) | `dsyevr('N')` err (`ulp_mp` / `ulp_V`) | `dsyev('N')` err (`ulp_mp` / `ulp_V`) | `max_rel_norm` (`V` / `N` / `R`) | `n_neg` (`mp:V/N/R/E`) |
|---|---:|---:|---|---|---:|---:|---:|---:|---|---|
| `proton_150K_hill_primed_logabs_0` | 190 | 1 | `-1057.2143517230704` (`0xc09084db7f04a1b7`) | Netlib | `2.96e-12` (`13`) | `1.23e-11` (`54` / `67`) | `1.36e-12` (`6` / `7`) | `1.23e-11` (`54` / `67`) | `1.03e-15` / `3.60e-15` / `3.60e-15` | `1:1/1/1/1` |
| `proton_150K_hill_primed_logabs_0` | 190 | 1 | `-1057.2143517230704` (`0xc09084db7f04a1b7`) | OpenBLAS | `6.82e-13` (`3`) | `2.50e-12` (`11` / `8`) | `6.37e-12` (`28` / `25`) | `2.50e-12` (`11` / `8`) | `1.20e-15` / `2.57e-15` / `2.57e-15` | `1:1/1/1/1` |
| `proton_100K_hill_primed_logabs_0` | 382 | 1 | `-1932.1421826525805` (`0xc09e309198544b91`) | Netlib | `2.81e-10` (`1238`) | `6.00e-11` (`264` / `1502`) | `1.24e-10` (`546` / `1784`) | `6.00e-11` (`264` / `1502`) | `1.52e-15` / `4.95e-15` / `3.52e-15` | `1:1/1/1/1` |
| `proton_100K_hill_primed_logabs_0` | 382 | 1 | `-1932.1421826525805` (`0xc09e309198544b91`) | OpenBLAS | `3.64e-12` (`16`) | `1.07e-10` (`469` / `453`) | `9.05e-11` (`398` / `382`) | `1.07e-10` (`469` / `453`) | `1.14e-15` / `4.00e-15` / `4.19e-15` | `1:1/1/1/1` |
| `cbe_300K_hill_primed_logabs_0` | 378 | 7 | `-2670.5087774431458` (`0xc0a4dd047e7a1e82`) | Netlib | `5.00e-12` (`11`) | `5.00e-12` (`11` / `0`) | `5.00e-12` (`11` / `0`) | `5.00e-12` (`11` / `0`) | `1.15e-15` / `3.22e-15` / `3.45e-15` | `1:1/1/1/1` |
| `cbe_300K_hill_primed_logabs_0` | 378 | 7 | `-2670.5087774431458` (`0xc0a4dd047e7a1e82`) | OpenBLAS | `3.64e-12` (`8`) | `4.09e-12` (`9` / `1`) | `4.09e-12` (`9` / `1`) | `4.09e-12` (`9` / `1`) | `1.26e-15` / `3.22e-15` / `2.64e-15` | `1:1/1/1/1` |
| `cbe_150K_hill_primed_logabs_0` | 378 | 7 | `-3108.2015944597201` (`0xc0a848673763971b`) | Netlib | `2.27e-12` (`5`) | `3.18e-12` (`7` / `2`) | `2.73e-12` (`6` / `1`) | `3.18e-12` (`7` / `2`) | `1.10e-15` / `4.02e-15` / `4.38e-15` | `2:2/2/2/2` |
| `cbe_150K_hill_primed_logabs_0` | 378 | 7 | `-3108.2015944597201` (`0xc0a848673763971b`) | OpenBLAS | `2.27e-12` (`5`) | `2.27e-12` (`5` / `0`) | `1.82e-12` (`4` / `1`) | `2.27e-12` (`5` / `0`) | `1.37e-15` / `5.85e-15` / `4.75e-15` | `2:2/2/2/2` |
| `cbe_100K_hill_primed_logabs_0` | 378 | 7 | `-3347.4382195023363` (`0xc0aa26e05e4e7e02`) | Netlib | `2.73e-12` (`6`) | `3.18e-12` (`7` / `1`) | `2.73e-12` (`6` / `0`) | `3.18e-12` (`7` / `1`) | `1.08e-15` / `4.19e-15` / `3.03e-15` | `2:2/2/2/2` |
| `cbe_100K_hill_primed_logabs_0` | 378 | 7 | `-3347.4382195023363` (`0xc0aa26e05e4e7e02`) | OpenBLAS | `2.73e-12` (`6`) | `3.18e-12` (`7` / `1`) | `3.18e-12` (`7` / `1`) | `3.18e-12` (`7` / `1`) | `6.50e-16` / `5.63e-15` / `4.19e-15` | `2:2/2/2/2` |

### 2.2 `cold::projected_morse_index` (chirped action Hessians, `eigvalsh_values`)

| Matrix | $n$ | $r$ | Reference $\ln|\det'|$ | BLAS | `dsyevd('V')` err (`ulp_mp`) | `dsyevd('N')` err (`ulp_mp` / `ulp_V`) | `dsyevr('N')` err (`ulp_mp` / `ulp_V`) | `dsyev('N')` err (`ulp_mp` / `ulp_V`) | `max_rel_norm` (`V` / `N` / `R`) | Projected Morse index (`mp:V/N/R/E`) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|---|
| `proton_150K_cold_eigvalsh_values_1` | 96 | 0 | `125.50191409831480` | Netlib | `8.38e-13` (`59`) | `4.55e-13` (`32` / `27`) | `2.56e-13` (`18` / `41`) | `4.55e-13` (`32` / `27`) | `1.45e-15` / `1.78e-15` / `1.45e-15` | `1:1/1/1/1` |
| `proton_150K_cold_eigvalsh_values_1` | 96 | 0 | `125.50191409831480` | OpenBLAS | `2.34e-12` (`165`) | `2.30e-12` (`162` / `327`) | `8.04e-12` (`566` / `731`) | `2.30e-12` (`162` / `327`) | `8.08e-16` / `2.75e-15` / `2.91e-15` | `1:1/1/1/1` |
| `proton_100K_cold_eigvalsh_values_1` | 192 | 0 | `435.04407212045339` | Netlib | `7.42e-11` (`1305`) | `2.62e-10` (`4604` / `3299`) | `4.72e-11` (`830` / `475`) | `2.62e-10` (`4604` / `3299`) | `8.42e-16` / `2.74e-15` / `5.05e-15` | `1:1/1/1/1` |
| `proton_100K_cold_eigvalsh_values_1` | 192 | 0 | `435.04407212045339` | OpenBLAS | `2.15e-11` (`379`) | `3.23e-10` (`5690` / `6069`) | `1.25e-10` (`2204` / `1825`) | `3.23e-10` (`5690` / `6069`) | `3.16e-16` / `4.00e-15` / `4.84e-15` | `1:1/1/1/1` |
| `cbe_300K_cold_eigvalsh_values_1` | 216 | 0 | `-167.76329630152242` | Netlib | `8.53e-14` (`3`) | `2.27e-13` (`8` / `11`) | `1.71e-13` (`6` / `3`) | `2.27e-13` (`8` / `11`) | `7.31e-16` / `2.19e-15` / `2.01e-15` | `1:1/1/1/1` |
| `cbe_300K_cold_eigvalsh_values_1` | 216 | 0 | `-167.76329630152242` | OpenBLAS | `1.99e-13` (`7`) | `8.53e-14` (`3` / `4`) | `1.14e-13` (`4` / `3`) | `8.53e-14` (`3` / `4`) | `7.31e-16` / `2.01e-15` / `2.56e-15` | `1:1/1/1/1` |
| `cbe_150K_cold_eigvalsh_values_1` | 864 | 0 | `1028.9103432216602` | Netlib | `2.96e-12` (`13`) | `2.50e-12` (`11` / `2`) | `4.55e-13` (`2` / `11`) | `2.50e-12` (`11` / `2`) | `2.17e-15` / `4.65e-15` / `5.89e-15` | `1:1/1/1/1` |
| `cbe_150K_cold_eigvalsh_values_1` | 864 | 0 | `1028.9103432216602` | OpenBLAS | `4.55e-13` (`2`) | `4.09e-12` (`18` / `16`) | `4.09e-12` (`18` / `16`) | `4.09e-12` (`18` / `16`) | `9.30e-16` / `6.04e-15` / `7.28e-15` | `1:1/1/1/1` |
| `cbe_100K_cold_eigvalsh_values_1` | 1728 | 0 | `3709.0551990020181` | Netlib | `3.14e-11` (`69`) | `2.36e-11` (`52` / `17`) | `1.68e-11` (`37` / `106`) | `2.36e-11` (`52` / `17`) | `2.62e-15` / `6.88e-15` / `6.33e-15` | `1:1/1/1/1` |
| `cbe_100K_cold_eigvalsh_values_1` | 1728 | 0 | `3709.0551990020181` | OpenBLAS | `9.55e-12` (`21`) | `8.64e-12` (`19` / `2`) | `9.55e-12` (`21` / `0`) | `8.64e-12` (`19` / `2`) | `1.53e-15` / `7.75e-15` / `1.09e-14` | `1:1/1/1/1` |

### 2.3 `spectral::ts_terms` (`log_2sinh` and `unstable`) and Malonaldehyde $27 \times 27$ Hessians

| Matrix | $n$ | $r$ | Quantity | `mpmath` reference (`hex`) | BLAS | `dsyevd('V')` (`ulp_mp`) | `dsyevd('N')` (`ulp_mp` / `ulp_V`) | `dsyevr('N')` (`ulp_mp` / `ulp_V`) | `dsyev('N')` (`ulp_mp` / `ulp_V`) | `unstable` / `n_neg` (`mp:V/N/R/E`) |
|---|---:|---:|---|---|---|---:|---:|---:|---:|---|
| `proton_150K_ts_terms_eigvalsh_0` | 2 | 0 | `log_2sinh` | `13.891812474734223` (`0x402bc89ba50a4bf0`) | Both | `0` | `0` / `0` | `0` / `0` | `0` / `0` | `1:1/1/1/1` |
| `proton_100K_ts_terms_eigvalsh_0` | 2 | 0 | `log_2sinh` | `20.837718712102625` (`0x4034d674bbc7ba5f`) | Both | `0` | `0` / `0` | `0` / `0` | `0` / `0` | `1:1/1/1/1` |
| `cbe_300K_ts_terms_eigvalsh_0` | 18 | 6 | `log_2sinh` | `44.278405228001652` (`0x404623a2c852a6b9`) | Netlib | `2` | `2` / `0` | `2` / `0` | `2` / `0` | `1:1/1/1/1` |
| `cbe_300K_ts_terms_eigvalsh_0` | 18 | 6 | `log_2sinh` | `44.278405228001652` (`0x404623a2c852a6b9`) | OpenBLAS | `0` | `0` / `0` | `0` / `0` | `0` / `0` | `1:1/1/1/1` |
| `cbe_150K_ts_terms_eigvalsh_0` | 18 | 6 | `log_2sinh` | `88.887404569644104` (`0x405638cb3c893c50`) | Netlib | `2` | `2` / `0` | `2` / `0` | `2` / `0` | `1:1/1/1/1` |
| `cbe_150K_ts_terms_eigvalsh_0` | 18 | 6 | `log_2sinh` | `88.887404569644104` (`0x405638cb3c893c50`) | OpenBLAS | `1` | `0` / `1` | `0` / `1` | `0` / `1` | `1:1/1/1/1` |
| `cbe_100K_ts_terms_eigvalsh_0` | 18 | 6 | `log_2sinh` | `133.34697434326017` (`0x4060ab1a69f01b50`) | Netlib | `2` | `1` / `1` | `1` / `1` | `1` / `1` | `1:1/1/1/1` |
| `cbe_100K_ts_terms_eigvalsh_0` | 18 | 6 | `log_2sinh` | `133.34697434326017` (`0x4060ab1a69f01b50`) | OpenBLAS | `0` | `0` / `0` | `0` / `0` | `0` / `0` | `1:1/1/1/1` |
| `malo_100K_ts_terms_eigvalsh_0` | 27 | 6 | `log_2sinh` | `190.94917652621476` (`0x4067de5fa7734725`) | Netlib | `1` | `0` / `1` | `0` / `1` | `0` / `1` | `1:1/1/1/1` |
| `malo_100K_ts_terms_eigvalsh_0` | 27 | 6 | `log_2sinh` | `190.94917652621476` (`0x4067de5fa7734725`) | OpenBLAS | `0` | `2` / `2` | `2` / `2` | `2` / `2` | `1:1/1/1/1` |
| `malo_100K_ts_terms_eigvalsh_0` | 27 | 6 | `logabs` | `-221.81688083354541` (`0xc06bba23e34619d1`) | Both | `1` | `1` / `0` | `1` / `0` | `1` / `0` | `1:1/1/1/1` |
| `malo_100K_min_projected_eigvalsh_0` | 27 | 6 | `logabs` | `-223.52860177798752` (`0xc06bf0ea4e46a20b`) | Both | `1` | `1` / `0` | `1` / `0` | `1` / `0` | `0:0/0/0/0` |
| `malo_minimum_mw_hessian` | 27 | 6 | `logabs` | `-223.52860177798752` (`0xc06bf0ea4e46a20b`) | Netlib | `1` | `1` / `2` | `1` / `2` | `1` / `2` | `0:0/0/0/0` |
| `malo_minimum_mw_hessian` | 27 | 6 | `logabs` | `-223.52860177798752` (`0xc06bf0ea4e46a20b`) | OpenBLAS | `0` | `1` / `1` | `1` / `1` | `1` / `1` | `0:0/0/0/0` |

### 2.4 `detprime::mean_spectrum` $\to$ `matsubara_raw` (`raw` and `slope`) and `detprime::path_primed`

| Matrix | $n$ | $r$ | `mpmath` `raw` (`hex`) / `slope` (`hex`) | BLAS | `dsyevd('V')` `raw` / `slope` (`ulp_mp`) | `dsyevd('N')` `raw` / `slope` (`ulp_mp`, `ulp_V`) | `dsyevr('N')` `raw` / `slope` (`ulp_mp`, `ulp_V`) | `dsyev('N')` `raw` / `slope` (`ulp_mp`, `ulp_V`) |
|---|---:|---:|---|---|---:|---:|---:|---:|
| `proton_150K_detprime_mean_eigvalsh_0` | 2 | 1 | `-23.145010286935921` (`0xc037251f64e7f92e`) / `2.3934574845801348e4` (`0x40d75fa4ca460b42`) | Both | `0` / `1` | `0,0` / `1,0` | `0,0` / `1,0` | `0,0` / `1,0` |
| `proton_100K_detprime_mean_eigvalsh_0` | 2 | 1 | `-38.088819717004689` (`0xc0430b5e71c9e337`) / `3.2724129194726236e4` (`0x40dff50844b9f500`) | Both | `1` / `1` | `1,0` / `1,0` | `1,0` / `1,0` | `1,0` / `1,0` |
| `cbe_300K_detprime_mean_eigvalsh_0` | 10 | 7 | `-19.997481682961148` (`0xc033ff5af5a6ad5b`) / `6.4381957375105863e4` (`0x40ef6fbea2d11e36`) | Both | `1` / `2` | `1,0` / `2,0` | `1,0` / `2,0` | `1,0` / `2,0` |
| `cbe_150K_detprime_mean_eigvalsh_0` | 10 | 7 | `-46.229391698475524` (`0xc0471d5cb5097690`) / `1.0804621275796254e5` (`0x40fa60e36774e4b1`) | Both | `0` / `1` | `0,0` / `1,2` | `0,0` / `1,2` | `0,0` / `1,2` |
| `cbe_100K_detprime_mean_eigvalsh_0` | 10 | 7 | `-72.013619083250475` (`0xc05200df22934a63`) / `1.5693564681354718e5` (`0x4103283d2cac94be`) | Both | `1` / `1` | `1,0` / `1,0` | `1,0` / `1,0` | `1,0` / `1,0` |

On all `detprime_path_eigvalsh` matrices ($n = 2$ on proton, $n = 10$ on CBE), `logabs_ulp_vs_mp` in `summary.tsv` is **0, 1, or 2** on every solver and library (300 rows: 224 at 0 ulp, 74 at 1 ulp, **2 at 2 ulp** — `cbe_300K_detprime_path_eigvalsh_1` with `dsyevr('V')` on Netlib and OpenBLAS, `|Δ logabs| = 7.105427e-15`).

---

## 3. Referee rates (cited from deposited files)

This commit does not modify `crates/`. Referee rates are **not** columns of `summary.tsv`; each row names the file that supplies its cells. Derived quantities (e.g. `|ln κ − referee|` when not printed in the source) are recomputed from the cited `ln_kappa` and referee literals.

**Referees:** proton 150/100 K and H+CH₄ certificate literals are in `crates/spectral-instanton/src/cold.rs` (proton `1114.397094521986`, `2150.6218435445658`; CBE 150 K `11.45022621209`, 100 K `28.543903951198`, 300 K `2.27340607912810677`). Measured proton `ln κ` values are in `docs/measurements/newton-ew2-negative.md`.

### 3.1 `cold_ln_kappa` (molecular cold continuation)

Orbit / det HVP splits are the `orbit_hvps` and `det_hvps` columns of `beta-recycle-counts.csv` (proton and CBE 100 K) or `beta-recycle-hch4.csv` (CBE 300/150 K); total `hvps` is orbit + det + saddle HVP counts from those files.

| System | $T$ | Solver | BLAS | `ln_kappa` | `bar` | Referee | `|ln_kappa - referee|` | Forces | `hvps` | Orbit HVPs | Det HVPs | Saddle | $k$ | Newton | Source |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| proton | 150 K | `cold_ln_kappa` | Netlib 3.12.0 | `1114.397094433746` | `5.238651e-5` | `1114.397094521986` | `8.8240e-8` | 2,122 | 9,341 | 7,201 | 2,138 | 2 | 48 | 27 | `docs/measurements/li-pipeline/data/proton-netlib.tsv`; `beta-recycle-counts.csv` |
| proton | 150 K | `cold_ln_kappa` | OpenBLAS 0.3.26 | `1114.397094433745` | `5.238651e-5` | `1114.397094521986` | `8.8241e-8` | 2,122 | 9,341 | 7,201 | 2,138 | 2 | 48 | 27 | `docs/measurements/li-pipeline/data/proton-openblas.tsv`; `beta-recycle-counts.csv` |
| proton | 100 K | `cold_ln_kappa` | Netlib 3.12.0 | `2150.621843573651` | `5.441745e-5` | `2150.6218435445658` | `2.9085e-8` | 4,424 | 35,900 | 32,488 | 3,410 | 2 | 96 | 35 | `docs/measurements/li-pipeline/data/proton-netlib.tsv`; `beta-recycle-counts.csv` |
| proton | 100 K | `cold_ln_kappa` | OpenBLAS 0.3.26 | `2150.621843573652` | `5.441745e-5` | `2150.6218435445658` | `2.9086e-8` | 4,424 | 35,900 | 32,488 | 3,410 | 2 | 96 | 35 | `docs/measurements/li-pipeline/data/proton-openblas.tsv`; `beta-recycle-counts.csv` |
| H+CH₄ `CbePes` | 300 K | `cold_ln_kappa` | Netlib 3.12.0 | `2.273404944901940` | `5.246859e-5` | `2.27340607912810677` | `1.134226e-6` | 827 | 6,272 | 2,036 | 4,224 | 12 | — | 14 | `beta-recycle-hch4.csv` |
| H+CH₄ `CbePes` | 300 K | `cold_ln_kappa` | OpenBLAS 0.3.26 | `2.273404944901925` | `5.246859e-5` | `2.27340607912810677` | `1.134226e-6` | 827 | 6,272 | 2,036 | 4,224 | 12 | — | 14 | `beta-recycle-hch4.csv` |
| H+CH₄ `CbePes` | 150 K | `cold_ln_kappa` | Netlib 3.12.0 | `11.45022618687599` | `5.295948e-5` | `11.45022621209` | `2.521401e-8` | 2,065 | 21,458 | 10,076 | 11,370 | 12 | 48 | 24 | `beta-recycle-hch4.csv`; `beta-recycle-counts.csv` |
| H+CH₄ `CbePes` | 150 K | `cold_ln_kappa` | OpenBLAS 0.3.26 | `11.45022618687749` | `5.295948e-5` | `11.45022621209` | `2.521251e-8` | 2,065 | 21,458 | 10,076 | 11,370 | 12 | 48 | 24 | `beta-recycle-hch4.csv`; `beta-recycle-counts.csv` |
| H+CH₄ `CbePes` | 100 K | `cold_ln_kappa` | Netlib 3.12.0 | `28.54390376774035` | `5.833480e-5` | `28.543903951198` | `1.834576e-7` | 3,947 | 51,467 | 33,407 | 18,048 | 12 | 96 | 34 | `hill-node-cap-1.md` (`ln κ`); `beta-recycle-counts.csv` |
| H+CH₄ `CbePes` | 100 K | `cold_ln_kappa` | OpenBLAS 0.3.26 | `28.54390376774042` | `5.833480e-5` | `28.543903951198` | `1.834576e-7` | 3,947 | 51,467 | 33,407 | 18,048 | 12 | 96 | 34 | `hill-node-cap-1.md` (`ln κ`); `beta-recycle-counts.csv` |

### 3.2 `cbe_ln_kappa` (full CBE Hill-rate assembly)

Source: `eigvalsh-dsyevd-audit/cbe_ln_kappa_rates.log` (`cbe::tests::cbe_rates_keep_the_100_and_150_kelvin_certificates`, `rustc 1.88.0`). The log prints `rate_forces` at 150 K (`CbeLnKappa.forces + 2` in the test) and `orbit/Hill forces` at 100 K (`CbeLnKappa.forces`). Other fields match `CbeLnKappa` (`hvps` inclusive total, `products` = Hill-grid `det_products`).

For 150 K, $|Δ ln κ| = 0$ at 11 d.p. means the certificate line agrees with the referee literal at the eleven decimals printed in the log.

| $T$ | BLAS | `ln_kappa` | `bar` | Referee | `|Δ ln κ|` | Force count (see log) | `hvps` | `products` | Source |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 150 K | Netlib 3.12.0 | `11.45022621209` | `1.244e-7` | `11.45022621209` | 0 at 11 d.p. | 20,426 (`rate_forces`) | 20,407 | 4,626 | `cbe_ln_kappa_rates.log` |
| 150 K | OpenBLAS 0.3.26 | `11.45022621209` | `1.244e-7` | `11.45022621209` | 0 at 11 d.p. | 20,426 (`rate_forces`) | 20,407 | 4,626 | `cbe_ln_kappa_rates.log` |
| 100 K | Netlib 3.12.0 | `28.54390391428` | `1.232e-7` | `28.543903951198` | `3.692e-8` | 46,224 (`forces`) | 39,613 | 9,234 | `cbe_ln_kappa_rates.log` |
| 100 K | OpenBLAS 0.3.26 | `28.54390391429` | `1.232e-7` | `28.543903951198` | `3.691e-8` | 46,224 (`forces`) | 39,613 | 9,234 | `cbe_ln_kappa_rates.log` |

---

## 4. Deposited Scripts and Data

Under `docs/measurements/eigvalsh-dsyevd-audit/` (committed here):
- `q_eigsy.f90`: IEEE 754 binary128 (`real(kind=16)`) symmetric eigensolver for $n \in \{864, 1728\}$.
- `mpmath_compare.py`: 60-digit `mpmath.eigsy` + `q_eigsy` driver for all 141 matrices on both BLAS libraries.
- `domain_metrics.py`: regenerates downstream metrics; frozen output is `domain_metrics.txt`.
- `domain_metrics.txt`: capture-time `log_2sinh`, detprime `raw`/`slope`, and Morse rows cited in §2.3–§2.4 (§2 Hill blocks omitted; use `summary.tsv` §2.1).
- `cbe_ln_kappa_rates.log`: `cbe_ln_kappa` certificate stdout for 150/100 K (§3.2).
- `summary.tsv`: 141-matrix $\times$ 2-BLAS $\times$ 6-solver comparison table (`max_rel_norm_err_vs_mp`, `logabs_*`, `n_neg_shift`, …).

Matrix capture used **unapplied** `#[cfg(test)]` instrumentation only (`lab-hooks.patch` in the **audit handoff**, not in this commit): hooks under `linalg.rs` and `cold.rs` write a scratch directory (`eigvalsh_audit` under the system temporary directory, or `$EIGVALSH_AUDIT_DIR`) and call all six LAPACK routines during instrumented test runs. Production sources under `crates/` on deposit base `e5da0de9` contain no capture hooks.
