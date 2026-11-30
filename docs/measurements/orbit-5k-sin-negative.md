# 5 K corrector stall, adaptive cosine bound, and a-SiN separation-mode verification

## Outcome

Built on top of `beta-tangent-1r2` (rebased onto `cold-shooting`
`ac07197701646e98483d20933c544a384371b8cb`), which adds `cold_ladder` and
`cold_ln_kappa_tangent`. No separation-mode deflation or pre-corrector cosine
trimming/doubling patch is proposed:

1. **Analytic separation-mode treatment on 21-coordinate a-SiN (`rate7`):**
   **Does not hold.** Across 150, 100, 50, 20, 10, and 5 K on the canonical
   21-coordinate `sige_repro` a-SiN proton-transfer surface (`rgpot` +
   `gpridge` C API ABI 1.12, commit `6307825d3e56e0e4cb0c5ad55f106f312bbe2808`),
   the 1D Herring formula $\lambda_{\text{sep}} = 16(dE/d\beta)/B$ disagrees
   with the dense oracle eigenvalue $\lambda_0$ at every temperature (by a
   factor of $1.26\times$ at 150 K, $3.14\times$ at 100 K, $44.2\times$ at
   50 K, $2.02\times$ at 20 K, $2.63\times$ at 10 K, and $4.46\times$ at 5 K).
   Deflating the branch tangent $\partial_\beta q_\beta$ and restoring
   $-\frac{1}{2}\ln|\lambda_{\text{sep}}| - \ln\beta$ introduces $O(1)$ errors
   in $\ln\kappa$ (`+0.316` at 150 K, `+1.175` at 100 K, `+2.184` at 50 K,
   `-0.889` at 20 K, `-0.845` at 10 K, `-0.653` at 5 K against the undeflated
   sector determinant). Meanwhile, the undeflated sector determinant
   `sector_det::sector_ratio` already converges at every temperature from 150 K
   down to 5 K on a-SiN because the asymmetric single-bounce unstable
   eigenvalue $\lambda_0$ approaches a finite negative limit
   ($-1.354 \times 10^{-6}\text{ a.u.}$) rather than underflowing toward zero.
2. **Adaptive cosine count bound $(\beta_1/\beta_0 - \beta_0/\beta_1)\|K(\beta_0)c\|$:**
   Evaluating the unchirped diagonal kinetic bound on chirped coefficients
   underestimates the true chirped kinetic residual by $543\times$ on proton
   `100 -> 50 K` (`6.877e-6` vs `3.735e-3`) and by $481\times$ on CBE
   `100 -> 50 K` (`3.054e-5` vs `1.469e-2`), falsely trimming $k_0 = 96 \to 48$
   and forcing a redundant coarse corrector solve before re-doubling to 96.
   When evaluated with the true chirped kinetic operator $K_{\text{chirp}}(\beta_0)c$
   in the $D(\beta_0)^{-1/2}$-scaled residual norm, the bound on the upper half
   $[k_0/2, k_0)$ exceeds the tolerance on every cooling step, so the minimum
   admissible basis size is always $k_0 = \text{seed.k\_count}$—the exact count
   `cold_ln_kappa_tangent` in `beta-tangent-1r2` already carries. Conversely,
   pre-doubling $k_0 \to 2k_0$ before the fixed-$\beta$ corrector forces all
   Newton steps onto the $2\times$ finer grid and regresses proton 100 K
   (`18,729` $\to$ `26,908` calls), proton 50 K (`46,471` $\to$ `68,819` calls),
   and CBE 100 K (`53,188` $\to$ `60,022` calls, above the cold baseline
   `55,414`).

---

## 1. Reproduction of the 5 K Corrector Stall

### 1.1 Two-coordinate proton transfer (`CoupledWell::new(1.0)`, $d = 2$, 5 K referee `61508.56775476684812116`)

Measurements on Netlib (`pre_codata_kelvin(T)`):

| $T$ (K) | $\beta$ (a.u.) | $k$ | Rungs / Rej | Newton steps | Forces | Orbit HVPs | $B$ (a.u.) | $S/\hbar - \beta E_{\text{ts}}$ | Morse index (HVPs) | $\lambda_{\text{sep}}^{\text{analytic}} = 16(dE/d\beta)/B$ | Dense $\lambda_0$ | `cold_ln_kappa` outcome |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 150 | 2,105.164 | 48 | 8 / 0 | 27 | 2,122 | 7,006 | 948.905390 | -1,122.678589233 | 1 (194) | $-7.368753 \times 10^{-7}$ | $-6.942124 \times 10^{-7}$ | `Ok(1114.3970944027312)` |
| 100 | 3,157.747 | 96 | 8 / 0 | 35 | 4,424 | 32,488 | 987.550469 | -2,167.893165490 | 1 (386) | $-4.041990 \times 10^{-9}$ | $-4.035978 \times 10^{-9}$ | `Ok(2150.6218435736523)` |
| 50 | 6,315.493 | 192 | 8 / 1 | 39 | 5,847 | 43,350 | 988.313198 | -5,327.179036443 | 1 (770) | $-7.071383 \times 10^{-12}$ | $-7.071311 \times 10^{-12}$ | `Ok(5274.948416785643)` |
| 40 | 7,894.367 | 192 | 8 / 1 | 38 | 6,950 | 49,599 | 988.314249 | -6,906.052289713 | 1 (770) | $-9.399844 \times 10^{-14}$ | $-4.834072 \times 10^{-14}$ | `Ok(6837.152523654811)` |
| 20 | 15,788.733 | 192 | 10 / 4 | 53 | 12,476 | 105,940 | 988.314273 | -14,800.418843697 | 0 (770) | $+6.397070 \times 10^{-16}$ | $+1.057155 \times 10^{-12}$ | `Err(Index("the cold orbit has Morse index 0, not 1"))` |
| 10 | 31,577.466 | 384 | 9 / 4 | 57 | 16,271 | 214,097 | 988.314266 | -30,589.151953226 | 1 (1,538) | $-2.384873 \times 10^{-19}$ | $-2.669375 \times 10^{-17}$ | `Err(Runtime("the sector extrapolation stopped converging at level 4: gap 1.613e0 after 1.309e0"))` |
| 5 | 63,154.933 | 384 | 13 / 8 | 79 | 33,157 | 293,585 | 988.314266 | -62,166.618172284 | 1 (1,538) | $-1.209776 \times 10^{-19}$ | $-4.730064 \times 10^{-16}$ | `Err(Runtime("the sector extrapolation stopped converging at level 4: gap 1.599e0 after 3.345e-1"))` |

With `cold_ln_kappa_tangent` (`beta-tangent-1r2`) seeded from the certified 50 K
orbit ($k = 96$):

- **`50 K -> 20 K` ($\Delta\lambda = \ln 2.5 = 0.9163$):** The tangent predictor
  plus fixed-$\beta$ corrector converges directly at $k = 96 \to 192$ and passes
  `projected_morse_index` with `index = 1`, then stalls in
  `sector_det::sector_ratio` at level 6 (`1,512` panels, extrapolant
  `5.454427085669e2`, `Err(Runtime("the sector extrapolation stopped converging at level 6: gap 1.260e0 after 1.231e0"))`).
- **`50 K -> 5 K` ($\Delta\lambda = \ln 10 = 2.3026$):** The full fixed-$\beta$
  step fails to decrease the Newton merit (`shrink_fixed_merit = true` rejects
  the full step) and falls back to `march` from the 50 K orbit. `march` reaches
  $\beta = 63,154.933\text{ a.u.}$ in 3 continuation rungs with 0 rejected steps
  and 3 cosine doublings ($96 \to 192 \to 384 \to 768$, final cosine check
  `768 -> 1536` shift `3.601e-13 <= 1.3e-6`), and is then refused by
  `projected_morse_index` with `Err(SiError::Index("the cold orbit has Morse index 0, not 1"))`
  because the separation eigenvalue $\lambda_{\text{sep}} \propto -\exp(-\omega_0 \beta / 2)$
  sits below the matrix roundoff bar `(k * d) * EPSILON * jacobian_scale`.

### 1.2 21-coordinate a-SiN (`rate7`, `TheochemUI/sige_repro`, $d = 21$)

The 21-coordinate a-SiN system (`rate7` in `TheochemUI/sige_repro`) comprises 7
mobile atoms (`Si65, Si91, Si94, Si108, N227, O252, H253`, $d = 21$) in a
254-atom periodic cell (`saddle_refined.con`, $E_{\text{ts}} = -1761.192262126178\text{ Ha}$,
reactant well `rate7-oh-well.con`, $E_r = -1761.196326719905\text{ Ha}$,
barrier $0.110603\text{ eV}$, $\hbar\omega_b = 0.132079\text{ eV}$,
$T_c = 243.939\text{ K}$). Evaluating the 5 K corrector on `GpCurvaturePes`
(`libgpr_optim.so` ABI 1.12) exposes three distinct stall mechanisms:

1. **Fixed-$\theta$ prolongation stall in `galerkin::newton_cc` (`orbit.rs`):**
   Carrying the converged 50 K cosine series (`k = 64`,
   $\beta_{50} = 6,315.493\text{ a.u.}$) to 20 K ($\beta_{20} = 15,788.733\text{ a.u.}$),
   10 K ($\beta_{10} = 31,577.466\text{ a.u.}$), or 5 K
   ($\beta_5 = 63,154.933\text{ a.u.}$) at fixed reduced angle
   $\theta = 2\pi\tau/\beta$ stretches the physical bounce duration by
   $\beta/\beta_{50} \in \{2.5, 5, 10\}$. Because the Euclidean equation of
   motion $-M\ddot{x}(\tau) + \nabla V(x(\tau)) = 0$ is autonomous in physical
   time $\tau$, stretching $\tau$ by $\beta/\beta_{50}$ scales $\ddot{x}(\tau)$
   by $(\beta_{50}/\beta)^2$ while leaving $\nabla V(x(\theta))$ unchanged,
   creating an $O(1)$ initial residual (`0.3288` at 20 K, `0.7523` at 10 K,
   `1.552` at 5 K). In `galerkin::newton_cc`, the unregularized Bunch–Kaufman
   factorization of $(J, Q; Q^T, 0)$ (where $Q$ borders out only $\dot{x}$)
   inverts near-zero eigenvalues in the soft bounce/cage subspace and proposes
   an oversized step that increases the residual at every backtracking factor
   $\{1, 0.5, 0.25, 0.125\}$:
   - **20 K ($k = 64$, target `7.4e-3`):** Newton steps 1–5 reduce the residual
     from `3.288e-1` to `1.338e-1`; step 6 rejects down to `0.125` (`2.490e-1`),
     forcing a Jacobian refactorization; step 7 with the fresh factor produces
     `step_max = 4.888 Bohr` (`residual 1.338e-1 -> 4.584e1` at `1.0`, `4.481e0`
     at `0.125`) and aborts with
     `Newton step rejected down to one eighth at residual 1.338e-1 with 64 cosines`.
   - **10 K ($k = 64$, target `1.5e-2`):** Step 1 produces `step_max = 9.477e-1 Bohr`
     (`residual 7.523e-1 -> 1.791e1` at `1.0`, `1.237e0` at `0.125`) and aborts
     immediately with
     `Newton step rejected down to one eighth at residual 7.523e-1 with 64 cosines`.
   - **5 K ($k = 64$, target `2.9e-2`):** Step 1 produces `step_max = 3.426e-1 Bohr`
     (`residual 1.552e0 -> 1.670e1` at `1.0`, `1.736e0` at `0.125`) and aborts
     immediately with
     `Newton step rejected down to one eighth at residual 1.552e0 with 64 cosines`.
     On an under-constrained surrogate pass, the same jump from 50 K to 5 K
     collapses the orbit into a loop within $5\ \mu\text{Ha}$ of the reactant
     well ($S/\hbar = 4.39$ vs $8.89$ at 50 K, documented in `sige_repro`
     commit `6f5c870b79`).
2. **Linear $\beta$-tangent kernel-support overshoot in `continue_in_beta` (`orbit.rs`):**
   In `find_instanton_continue`, the linear predictor
   $c_{\text{pred}} = c + (\beta_1 - \beta_0) \, dc/d\beta$ on `150 -> 50 K`,
   `50 -> 20 K`, or `50 -> 5 K` displaces the turning-point geometries outside
   the GP's unit correlation-distance support. `GpCurvaturePes::directional`
   returns `Err(SiError::OutsidePredictionSupport(_))`, which `continue_in_beta`
   (`orbit.rs:482`) does not catch in its step-halving arm (`Err(SiError::Runtime(_))`),
   aborting instead of halving `step`.
3. **Saddle-preconditioned bordered GMRES trust-radius collapse in `cold::march` (`cold.rs`):**
   Starting from the 50 K `rate7` orbit in the chirped basis (`k = 64`),
   `cold::march` toward 20 K rejects every bordered GMRES step because a single
   50-vector GMRES cycle preconditioned by the harmonic saddle Hessian (`Precond`)
   fails to decrease the nonlinear merit in the anharmonic O–H/N–H wells,
   quartering the trust radius 20 times from `step = 4.964e-1` down to
   `1.314e-23` and failing after 40 steps with
   `the continuation step fell below the resolution of the branch`.

---

## 2. Beta-Tangent Predictor (`beta-tangent-1r2`) and Adaptive Cosine Count

### 2.1 Why PR #47 (`beta-recycle-6`) was mixed and how `beta-tangent-1r2` fixes it

In PR #47 (`beta-recycle-6`), the tangent predictor computed $dc/d\lambda$ in
the warm temperature's chirp map $(\theta_0^*, \sigma_0)$ and entered the
fixed-$\beta$ corrector at $\beta_1$ without refitting the chirp map. On CBE
100 K, leaving the chirp map at the 150 K parameters displaced the kink center
relative to the 100 K trajectory, forcing `sector_det::sector_ratio` from
level 5 (`160` panels, `18,048` HVPs) to level 7 (`224` panels, `30,588` HVPs),
while the 1-vector MINRES `solve_guess` recycle added another `+1,062` orbit
HVPs, producing a `+14.4%` regression on CBE 100 K (`55,414` $\to$ `66,790`
calls).

`beta-tangent-1r2` (`cold_ln_kappa_tangent`) drops `solve_guess` and refits the
chirp map (`chirp::fitted_map` + `chirp::reproject`) on the tangent-predicted
coefficients before the fixed-$\beta$ corrector, restoring level-5 sector
convergence (`18,048` det HVPs) on CBE 100 K with zero regressions on any
surface or BLAS backend:

| Surface | $T$ (K) | Method | $\ln\kappa$ (Netlib) | Bar | Forces | Orbit HVPs | Det HVPs | Total calls (`forces + hvps`) | $k$ | Newton steps |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| proton | 150 | `cold_ln_kappa` | `1114.39709440296` | `5.238651e-5` | 2,122 | 7,006 | 2,138 | 11,268 | 48 | 27 |
| proton | 150 | `cold_ln_kappa_tangent` | `1114.39709440296` | `5.238651e-5` | 2,122 | 7,006 | 2,138 | 11,268 | 48 | 27 |
| proton | 100 | `cold_ln_kappa` | `2150.6218435736523` | `5.441745e-5` | 4,424 | 32,488 | 3,410 | 40,324 | 96 | 35 |
| proton | 100 | `cold_ln_kappa_tangent` | `2150.621843580696` | `5.441745e-5` | 1,449 | 13,868 | 3,410 | **18,729** (`-53.56%`) | 96 | 4 |
| proton | 50 | `cold_ln_kappa` | `5274.948416785242` | `7.012065e-5` | 5,847 | 43,350 | 12,114 | 61,313 | 192 | 39 |
| proton | 50 | `cold_ln_kappa_tangent` | `5274.94841578811` | `7.011858e-5` | 1,350 | 33,389 | 11,730 | **46,471** (`-24.21%`) | 96 | 3 |
| CBE | 150 | `cold_ln_kappa` | `11.450226186875987` | `5.295948e-5` | 2,065 | 10,076 | 11,370 | 23,523 | 48 | 24 |
| CBE | 150 | `cold_ln_kappa_tangent` | `11.450226186875987` | `5.295948e-5` | 2,065 | 10,076 | 11,370 | 23,523 | 48 | 24 |
| CBE | 100 | `cold_ln_kappa` | `28.543903767740588` | `5.833480e-5` | 3,947 | 33,407 | 18,048 | 55,414 | 96 | 34 |
| CBE | 100 | `cold_ln_kappa_tangent` | `28.543903767806498` | `5.833481e-5` | 1,739 | 33,389 | 18,048 | **53,188** (`-4.02%`) | 96 | 6 |
| CBE | 50 | `cold_ln_kappa_tangent` | `Err(SiError::Index)` | — | — | — | — | refused (Morse index 3) | — | — |
| CBE | 40 | `cold_ln_kappa_tangent` | `Err(SiError::Index)` | — | — | — | — | refused (Morse index 3) | — | — |

### 2.2 Evaluation of the adaptive cosine bound $(\beta_1/\beta_0 - \beta_0/\beta_1)\|K(\beta_0)c\|$

At a converged warm orbit $\beta_0$ where $R_{\text{kin}}(\beta_0) + R_{\text{pot}}(\beta_0) = 0$,
rescaling $\beta_0 \to \beta_1$ at fixed normalized path leaves a residual
proportional to $(\beta_1/\beta_0 - \beta_0/\beta_1) R_{\text{kin}}(\beta_0)$.
Table of the measured tail bounds for modes $k \in [k_{\text{keep}}, k_0)$:

- `unchirped`: $|\beta_1/\beta_0 - \beta_0/\beta_1| \max_{k \ge k_{\text{keep}}, a} \sqrt{m_a} (k\omega_0)^2 (\beta_0/2) |c_{k,a}|$
- `chirped_m`: $|\beta_1/\beta_0 - \beta_0/\beta_1| \max_{k \ge k_{\text{keep}}, a} \sqrt{m_a} (\beta_0/2) |(K_{\text{chirp}}(\beta_0) c)_{k,a}|$
- `d_scaled`: $|\beta_1/\beta_0 - \beta_0/\beta_1| \max_{k \ge k_{\text{keep}}, a} |D_{k,a}(\beta_0)^{-1/2} (R_{\text{kin}}(\beta_0))_{k,a}|$

| Step | $\beta_0 \to \beta_1$ (a.u.) | $|\beta_1/\beta_0 - \beta_0/\beta_1|$ | $k_{\text{keep}} / k_0$ | `unchirped` | `chirped_m` | `d_scaled` |
|---|---|---:|---:|---:|---:|---:|
| proton $150 \to 100\text{ K}$ | $2105.2 \to 3157.7$ | `0.8333` | `3 / 48` | `2.673e0` | `3.329e3` | `1.146e4` |
| proton $150 \to 100\text{ K}$ | $2105.2 \to 3157.7$ | `0.8333` | `6 / 48` | `1.418e0` | `1.795e3` | `2.648e3` |
| proton $150 \to 100\text{ K}$ | $2105.2 \to 3157.7$ | `0.8333` | `12 / 48` | `1.580e-1` | `2.074e2` | `1.647e2` |
| proton $150 \to 100\text{ K}$ | $2105.2 \to 3157.7$ | `0.8333` | `24 / 48` | `5.667e-4` | `7.593e-1` | `3.137e-1` |
| proton $100 \to 50\text{ K}$ | $3157.7 \to 6315.5$ | `1.5000` | `3 / 96` | `4.419e0` | `8.854e3` | `3.628e4` |
| proton $100 \to 50\text{ K}$ | $3157.7 \to 6315.5$ | `1.5000` | `6 / 96` | `3.773e0` | `7.555e3` | `1.365e4` |
| proton $100 \to 50\text{ K}$ | $3157.7 \to 6315.5$ | `1.5000` | `12 / 96` | `1.178e0` | `2.410e3` | `2.345e3` |
| proton $100 \to 50\text{ K}$ | $3157.7 \to 6315.5$ | `1.5000` | `24 / 96` | `3.285e-2` | `6.864e1` | `3.473e1` |
| proton $100 \to 50\text{ K}$ | $3157.7 \to 6315.5$ | `1.5000` | `48 / 96` | **`6.877e-6`** | `1.447e-2` | **`3.735e-3`** |
| CBE $150 \to 100\text{ K}$ | $2105.2 \to 3157.8$ | `0.8333` | `3 / 48` | `1.607e-1` | `1.730e2` | `5.955e2` |
| CBE $150 \to 100\text{ K}$ | $2105.2 \to 3157.8$ | `0.8333` | `6 / 48` | `6.224e-2` | `7.489e1` | `1.246e2` |
| CBE $150 \to 100\text{ K}$ | $2105.2 \to 3157.8$ | `0.8333` | `12 / 48` | `1.028e-2` | `1.235e1` | `1.063e1` |
| CBE $150 \to 100\text{ K}$ | $2105.2 \to 3157.8$ | `0.8333` | `24 / 48` | `7.009e-5` | `8.459e-2` | `3.458e-2` |
| CBE $100 \to 50\text{ K}$ | $3157.8 \to 6315.5$ | `1.5000` | `3 / 96` | `3.325e-1` | `5.791e2` | `2.442e3` |
| CBE $100 \to 50\text{ K}$ | $3157.8 \to 6315.5$ | `1.5000` | `6 / 96` | `2.056e-1` | `3.837e2` | `6.066e2` |
| CBE $100 \to 50\text{ K}$ | $3157.8 \to 6315.5$ | `1.5000` | `12 / 96` | `5.807e-2` | `1.106e2` | `1.076e2` |
| CBE $100 \to 50\text{ K}$ | $3157.8 \to 6315.5$ | `1.5000` | `24 / 96` | `4.554e-3` | `8.652e0` | `4.560e0` |
| CBE $100 \to 50\text{ K}$ | $3157.8 \to 6315.5$ | `1.5000` | `48 / 96` | **`3.054e-5`** | `5.576e-2` | **`1.469e-2`** |

Two conclusions follow directly from these measurements:

1. **Unchirped kinetic formula on chirped coefficients is invalid:** Because
   the chirped coordinate $\phi(\theta)$ has slope $d\phi/d\theta = 1/g(\phi) \gg 1$
   at the kink, the unchirped diagonal $(k\omega_0)^2(\beta_0/2)$ underestimates
   the chirped kinetic residual by $543\times$ on proton `100 -> 50 K`
   (`6.877e-6` vs `3.735e-3`) and by $481\times$ on CBE `100 -> 50 K`
   (`3.054e-5` vs `1.469e-2`). Using `unchirped <= tol` (`5.0e-5`) falsely
   trims $96 \to 48$ at 50 K, causing the corrector to run at $k = 48$, fail
   the post-corrector doubling check `48 -> 96`, and solve a second time at
   $k = 96$.
2. **True chirped kinetic bound keeps $k_0 = \text{seed.k\_count}$, and
   pre-doubling regresses:** Under the true chirped bound (`d_scaled` or
   `chirped_m`), the upper half $k_{\text{keep}} = k_0 / 2$ exceeds both
   `target` (`tol / sqrt(N)`) and `tol` (`5.0e-5`) on every cooling step
   (`3.137e-1`, `3.735e-3`, `3.458e-2`, `1.469e-2`), so $k_0$ cannot be
   halved. Conversely, using `tail(k_0/2) > target` to pre-double
   $k_0 \to 2k_0$ before the fixed-$\beta$ corrector forces all nonlinear
   Newton steps onto the $2\times$ finer grid (`dealias_m(2k_0)`), regressing
   proton 100 K (`18,729` $\to$ `26,908` calls), proton 50 K (`46,471` $\to$
   `68,819` calls, worse than cold `61,313`), and CBE 100 K (`53,188` $\to$
   `60,022` calls, worse than cold `55,414`). Carrying $k_0 = \text{seed.k\_count}$
   into the coarse-to-fine fixed-$\beta$ corrector in `cold_ln_kappa_tangent`
   is already optimal.

---

## 3. Verification of $\lambda_{\text{sep}} = 16(dE/d\beta)/B$ and Deflation/Restoration on a-SiN (`rate7`)

### 3.1 Eigenvalue and norm comparison across 150, 100, 50, 20, 10, and 5 K

On the 21-coordinate a-SiN (`rate7`) surface, the dense oracle fluctuation
operator is
$$H_{\text{fluc}} = M_{\text{gram}}^{-1/2} M_{\text{mass}}^{-1/2} J_{\text{action}} M_{\text{mass}}^{-1/2} M_{\text{gram}}^{-1/2}$$
in the chirped cosine basis (and at 150 K, also assembled directly from the
64-node true CPMD mass-weighted Hessians `rate7-150K-convergence/hill_w_nq64.f64`).
At each temperature, we measure:

- $B = \int_0^\beta \|\dot{q}(\tau)\|^2 \, d\tau$ (`b_int`) and $dE/d\beta = d^2S/d\beta^2$
- the half-period branch-tangent norm squared
  $\|\partial_\beta q_\beta\|_{\text{half}}^2 = \int_0^{\beta/2} \|M^{1/2}(\partial_\beta x_\beta(\tau) - (\tau/\beta)\dot{x}_\beta(\tau))\|^2 \, d\tau$
  against Herring's 1D rigid-kink value $B/32$ (full-period $B/16$)
- the squared projection $|\langle u_0, \hat{\psi}_{\text{branch}} \rangle|^2$
  of the normalized branch tangent $\hat{\psi}_{\text{branch}}$ onto the dense
  oracle's unstable eigenvector $u_0$
- the analytic Herring eigenvalue $\lambda_{\text{sep}}^{\text{analytic}} = 16(dE/d\beta)/B$,
  the norm-corrected Rayleigh estimate $\lambda_{\text{sep}}^{\text{normed}} = (dE/d\beta)/(2\|\partial_\beta q_\beta\|_{\text{half}}^2)$,
  and the lowest three dense oracle eigenvalues $(\lambda_0, \lambda_1, \lambda_2)$ of $H_{\text{fluc}}$:

| $T$ (K) | $\beta$ (a.u.) | $k$ | $B$ (a.u.) | $S/\hbar - \beta E_{\text{ts}}$ | $dE/d\beta$ (a.u.) | $\|\partial_\beta q_\beta\|_{\text{half}}^2$ | $B/32$ | Norm ratio $\frac{\|\partial_\beta q_\beta\|_{\text{half}}^2}{B/32}$ | Overlap $\|\langle u_0, \hat{\psi}_{\text{branch}}\rangle\|^2$ | $\lambda_{\text{sep}}^{\text{analytic}} = \frac{16\,dE/d\beta}{B}$ | $\lambda_{\text{sep}}^{\text{normed}}$ | Dense oracle $(\lambda_0, \lambda_1, \lambda_2)$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 150 (true CPMD $N_q=64$) | 2,105.164 | 16 | 3.845947 | -1.171487 | — | — | 0.120186 | — | — | — | — | `(-6.927548e-6, +1.169092e-6, +1.390412e-6)` |
| 150 (GP) | 2,105.164 | 16 | 4.225613 | -1.093016 | $-1.432883 \times 10^{-6}$ | `5.363490e-1` | `1.320504e-1` | **`4.0617`** | **`0.678102`** | `-5.425514e-6` | `-1.335775e-6` | `(-4.307759e-6, +1.139923e-6, +1.310211e-6)` |
| 100 (GP) | 3,157.747 | 16 | 5.518161 | -3.973492 | $-4.637810 \times 10^{-7}$ | `6.860586e-1` | `1.724425e-1` | **`3.9785`** | **`0.730292`** | `-1.344741e-6` | `-3.380039e-7` | `(-4.217983e-6, +1.084245e-6, +1.249826e-6)` |
| 50 (GP) | 6,315.493 | 64 | 8.128898 | -16.805837 | $-3.294365 \times 10^{-8}$ | `9.105992e-1` | `2.540281e-1` | **`3.5846`** | **`0.834203`** | `-6.484254e-8` | `-1.808899e-8` | `(-2.865272e-6, +6.944174e-7, +1.133678e-6)` |
| 20 (GP) | 15,788.733 | 64 | 9.178490 | -55.176886 | $-3.830877 \times 10^{-7}$ | `8.139491e-1` | `2.868278e-1` | **`2.8378`** | **`0.528334`** | `-6.678009e-7` | `-2.353266e-7` | `(-1.347450e-6, +5.517352e-7, +6.986095e-7)` |
| 10 (GP) | 31,577.466 | 64 | 8.945093 | -119.779784 | $-2.862204 \times 10^{-7}$ | `6.197005e-1` | `2.795342e-1` | **`2.2169`** | **`0.518979`** | `-5.119596e-7` | `-2.309344e-7` | `(-1.347369e-6, +4.581393e-7, +5.279564e-7)` |
| 5 (GP) | 63,154.933 | 64 | 8.809067 | -248.833879 | $-1.671943 \times 10^{-7}$ | `4.647825e-1` | `2.752833e-1` | **`1.6884`** | **`0.586495`** | `-3.036768e-7` | `-1.798630e-7` | `(-1.353806e-6, +4.316092e-7, +4.923346e-7)` |

### 3.2 Deflation and restoration against the dense and undeflated determinants

Comparison of:
- `dense_hill(m=15)` and `dense_hill(all)`: dense uniform-grid Hill log-determinant ($N_q = 64$)
- `sec_undef`: undeflated sector log-determinant (`removed = 1`, phase mode only)
- `sec_def_raw`: branch-tangent-deflated sector log-determinant (`removed = 2`, phase mode + Neumann branch tangent $\partial_\beta q_\beta$)
- `restored_analytic`: $\text{sec\_def\_raw} - \frac{1}{2}\ln|\lambda_{\text{sep}}^{\text{analytic}}| - \ln\beta$
- `restored_oracle`: $\text{sec\_def\_raw} - \frac{1}{2}\ln|\lambda_0^{\text{oracle}}| - \ln\beta$

| $T$ (K) | `dense_hill` ($N_q=64, m=15$ / all) | `sec_undef` (bar) | `sec_def_raw` (bar) | `restored_analytic` | `restored_oracle` | Gap `restored_analytic - sec_undef` | Gap `restored_oracle - sec_undef` |
|---:|---|---|---|---:|---:|---:|---:|
| 150 | `-56.565207` / `-57.000755` (`-57.500150` true CPMD) | `-57.639369` (`4.560e-5`) | `-55.733171` (`3.914e-5`) | `-57.323122` | `-57.207774` | **`+0.316247`** | **`+0.431595`** |
| 100 | `-88.539887` / `-88.799289` | `-89.181653` (`1.341e-4`) | `-86.709135` (`1.406e-4`) | `-88.007096` | `-88.578674` | **`+1.174557`** | **`+0.602979`** |
| 50 | `-182.936247` / `-183.128420` (`-188.801851` true CPMD element) | `-183.352701` (`4.039e-4`) | `-180.693423` (`4.103e-4`) | `-181.168534` | `-183.062762` | **`+2.184168`** | **`+0.289939`** |
| 20 | `-464.567718` / `Err(Coarse)` | `-463.698018` (`9.026e-4`) | `-462.029271` (`9.096e-4`) | `-464.586686` | `-464.937676` | **`-0.888669`** | **`-1.239658`** |
| 10 | `-940.696119` / `Err(Coarse)` | `-934.045732` (`1.874e-5`) | `-931.773439` (`1.872e-5`) | `-934.891129` | `-935.374961` | **`-0.845397`** | **`-1.329229`** |
| 5 | `-1890.298080` / `Err(Coarse)` | `-1875.398746` (`3.945e-5`) | `-1872.501909` (`3.943e-5`) | `-1876.051606` | `-1876.798961` | **`-0.652860`** | **`-1.400216`** |

### 3.3 Why the analytic separation-mode treatment fails on a-SiN

Three physical and mathematical properties of the 21-coordinate a-SiN (`rate7`)
system break the 1D Herring separation-mode identity:

1. **Asymmetric single bounce vs. symmetric double-well kink–antikink pair:**
   In a symmetric double well (such as 2D `CoupledWell`), the periodic orbit
   spends $\beta/2$ in each degenerate minimum, forming a kink at $\tau \approx \beta/4$
   and an antikink at $\tau \approx 3\beta/4$ whose relative separation is a
   quasi-zero mode with eigenvalue $\lambda_{\text{sep}} \propto -\exp(-\omega_0 \beta / 2) \to 0^-$.
   In the asymmetric a-SiN (`rate7`) system, the trajectory is a single Coleman
   bounce out of the O–H reactant well to the classical turning point in the
   N–H region and back. Its negative fluctuation mode is the bounce breathing
   mode localized on the single bounce core of fixed physical width
   $\Delta\tau \sim \omega_b^{-1}$. As $\beta \to \infty$, $\lambda_0(\beta)$
   approaches a finite, $\beta$-independent negative constant
   ($\lambda_0 \to -1.354 \times 10^{-6}\text{ a.u.}$ from 20 K to 5 K), whereas
   $dE/d\beta \to 0^-$ as the turning point approaches the reactant minimum, so
   $16(dE/d\beta)/B$ underestimates $|\lambda_0|$ by up to $44.2\times$.
2. **Failure of the 1D rigid-kink norm identity $\|\partial_\beta q_\beta\|^2 = B/16$:**
   Because the turning points move in 21-dimensional coordinate space and the
   surrounding Si/N/O cage relaxes with $\beta$, the half-period norm squared
   $\|\partial_\beta q_\beta\|_{\text{half}}^2$ exceeds $B/32$ by factors of
   `4.0617` (150 K), `3.9785` (100 K), `3.5846` (50 K), `2.8378` (20 K),
   `2.2169` (10 K), and `1.6884` (5 K).
3. **Transverse cage-mode mixing violates the Schur-complement deflation identity:**
   For any unit vector $v$, $\det(P_{v^\perp} H_{\text{fluc}} P_{v^\perp}) = \det(H_{\text{fluc}}) \langle v, H_{\text{fluc}}^{-1} v \rangle$,
   which equals $\det(H_{\text{fluc}}) / \lambda_0$ if and only if $v = u_0$ is
   an exact eigenvector of $H_{\text{fluc}}$. On a-SiN, the squared overlap
   $|\langle u_0, \hat{\psi}_{\text{branch}} \rangle|^2$ is only `0.6781` (150 K),
   `0.7303` (100 K), `0.8342` (50 K), `0.5283` (20 K), `0.5190` (10 K), and
   `0.5865` (5 K), while the softest positive cage modes
   $\lambda_1 \in [+4.32 \times 10^{-7}, +1.14 \times 10^{-6}]\text{ a.u.}$ have
   magnitudes comparable to $|\lambda_0|$. Consequently, even restoring with
   the exact dense oracle eigenvalue $\lambda_0$ leaves a determinant error of
   `0.290` to `1.400` in $\ln\kappa$.

---

## 4. Verification

Rust `1.88.0`, release mode (`--release`), and single-threaded BLAS
(`OPENBLAS_NUM_THREADS=1`) were used:

- **Netlib `ldd`:**
  - `liblapack.so.3 => /usr/lib/x86_64-linux-gnu/lapack/liblapack.so.3`
  - `libblas.so.3 => /usr/lib/x86_64-linux-gnu/blas/libblas.so.3` (no `libopenblas`)
- **OpenBLAS `ldd`:**
  - `liblapack.so.3 => /usr/lib/x86_64-linux-gnu/openblas-pthread/liblapack.so.3`
  - `libblas.so.3 => /usr/lib/x86_64-linux-gnu/openblas-pthread/libblas.so.3`
  - `libopenblas.so.0 => /usr/lib/x86_64-linux-gnu/openblas-pthread/libopenblas.so.0`
- **Netlib library suite:** `112 passed; 0 failed` (with only the pre-existing
  `crossover_roundoff_refuses_the_instanton` skipped).
- **OpenBLAS library suite:** `112 passed; 0 failed` (with only the pre-existing
  `crossover_roundoff_refuses_the_instanton` skipped).
- **Integration suites (`parity`, `resurgence_cells`, `resurgence_hvp`, `spectator`, `spectral_fft`, `stack`):**
  all passed on both Netlib and OpenBLAS.
- **Clippy:** `cargo +1.88.0 clippy --release --all-targets -- -A clippy::erasing_op`
  exited with status `0` and zero new warnings.

