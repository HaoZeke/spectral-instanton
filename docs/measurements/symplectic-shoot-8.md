# Verified quarter-orbit determinant shooting

Base: `9751b9cd543f924333ed7260e701de880cc24b45` (`origin/develop` at the
requested cut; the tip later gained the docs-only merge `14d17fb9`).
That commit does not compile on Rust 1.89: `maryada` 0.2 moved interval
methods onto `EnclosureOps` and `IntervalOps`, and
`crates/generic-pes-rate/Cargo.toml` has a duplicated dependency table.
The first commit on this branch repairs those two defects and does not
touch the cold rate. The rows below were measured on
`d95eae0dfcda86aadc5c97c0aff5d595a3cfd945`.

Rust 1.89.0, release mode, one thread
(`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=RAYON_NUM_THREADS=BLIS_NUM_THREADS=VECLIB_MAXIMUM_THREADS=NUMEXPR_NUM_THREADS=GOTO_NUM_THREADS=1`).
The binary is `examples/symplectic_shoot_counts`. OpenBLAS is
`LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/openblas-pthread`
(`libopenblasp-r0.3.26.so`). Netlib is
`LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/blas:/usr/lib/x86_64-linux-gnu/lapack`
(`libblas.so.3.12.0`, `liblapack.so.3.12.0`, no `libopenblas`).

Default half-period Störmer rows were also run through
`examples/chirp_tau_cold_row` on this tree and on the build-fix parent.
The printed `ln_kappa`, `bar`, `forces`, and `hvps` match on both
libraries for proton 150/100/50 K and H+CH4 300/150 K.

`Auto` builds the reflection from the converged orbit and admits it only
after the mass-metric, orbit, energy, gradient, and Hessian checks. The
Hessian check uses every collocation node. An admitted reflection adds
its dimensionless parity tolerance to `det.bar + tol` and adds its
gradient evaluations to `forces`. Half-period rows do not.

## Proton, Störmer half period

| BLAS | K | ln κ | gap | bar | forces | det_hvps |
|---|---:|---:|---:|---:|---:|---:|
| OpenBLAS | 150 | 1114.397094433745451 | 8.824054021e-8 | 5.238650882e-5 | 2122 | 2138 |
| OpenBLAS | 100 | 2150.621843574266677 | 2.970091373e-8 | 5.441744780e-5 | 3007 | 3410 |
| OpenBLAS | 50 | 5274.948416798045400 | 1.307509592e-6 | 7.013491980e-5 | 5847 | 12114 |
| Netlib | 150 | 1114.397094433745906 | 8.824008546e-8 | 5.238650881e-5 | 2122 | 2138 |
| Netlib | 100 | 2150.621843574265768 | 2.970000423e-8 | 5.441744727e-5 | 3007 | 3410 |
| Netlib | 50 | 5274.948416792260105 | 1.301724296e-6 | 7.013069937e-5 | 5847 | 12114 |

Referees, printed by the example: 150 K `1114.397094521985991`, 100 K
`2150.621843544565763`, 50 K `5274.948415490535808`.

## Proton, Störmer Auto

| BLAS | K | ln κ | gap | bar | forces | det_hvps |
|---|---:|---:|---:|---:|---:|---:|
| OpenBLAS | 150 | 1114.397094429190474 | 9.279551705e-8 | 8.900165681e-5 | 2316 | 1554 |
| OpenBLAS | 100 | 2150.621843575579533 | 3.101376933e-8 | 5.442682778e-5 | 3393 | 2670 |
| OpenBLAS | 50 | 5274.948415932553871 | 4.420180630e-7 | 6.121746002e-5 | 6617 | 5382 |
| Netlib | 150 | 1114.397094429197068 | 9.278892321e-8 | 8.900165556e-5 | 2316 | 1554 |
| Netlib | 100 | 2150.621843575579533 | 3.101376933e-8 | 5.442682723e-5 | 3393 | 2670 |
| Netlib | 50 | 5274.948415932406533 | 4.418707249e-7 | 6.122065271e-5 | 6617 | 5382 |

Determinant products fall from 2138 to 1554, 3410 to 2670, and 12114 to
5382 on both libraries. The extra forces are the reflection checks
(2122 to 2316, 3007 to 3393, 5847 to 6617).

## Other integrators, half period

Yoshida4 proton determinant products are 8262, 12990, and 26478 at
150/100/50 K on both libraries. OpenBLAS ln κ values are
`1114.397094417186736`, `2150.621843542375700`, and
`5274.948415485997430`.

Processed P3S4 refuses before a determinant count, on both libraries, at
the same angles: `-3.678274e-2` (150 K), `-2.354095e-2` (100 K),
`-1.153968e-2` (50 K).

## H+CH4

Half-period Störmer, both libraries, 300 K: ln κ `2.273404944901883`,
gap `1.134226224e-6`, bar `5.246858787e-5`, 827 forces, 4224
determinant products. Referee `2.273406079128107`.

150 K OpenBLAS: ln κ `11.450226186877490`, gap `2.521250941e-8`, bar
`5.295947904e-5`, 2065 forces, 11370 determinant products. Netlib:
ln κ `11.450226186876023`, gap `2.521397668e-8`, bar `5.295947923e-5`,
the same counts. Referee `11.450226212090000`.

Auto refuses both temperatures on both libraries:
`quarter_symmetry_refusal:underdetermined:rank=4:dimensions=15`.

Yoshida4 half period uses 15594 determinant products at 300 K and 43350
at 150 K on both libraries.

The malonaldehyde xtb row was not re-run for this cut.
