# Low-temperature scaling negative result

## Outcome

No solver patch is proposed.  A barrier-width chirp and a frozen
near-reactant curvature prefix were measured on top of the default
chirped-cosine cold path and are not landed.  Neither one makes the cold
Hessian-vector-product count grow sublinearly in `β` at the fixed `1e-4`
reporting bar.  The measured growth is superlinear rather than linear.

The endpoint exponent is `ln(HVP_cold / HVP_warm) / ln(β_cold / β_warm)`.
Every fitted endpoint below is greater than one.  Once a width choice holds
the cosine count fixed, Krylov iteration growth dominates the remaining
orbit cost.  The frozen-tail route accepted no physical prefix (`bound=0`).
Proton 20 K and 10 K have no rate in this kit.

The base is `14d17fb95c49c283cfcceee4eb3a340f6f328f94`.  Counts below are
copied from the sealed logs named in the last section.  Default orbit JSON
on that base and on the measured prototype tree was byte-identical for all
six rows (proton 150/100/50 K and H+CH4 300/150/100 K).

## HVP versus β

Warm and cold ends are the certified rows.  Proton `β` is `2.105164e3` at
150 K and `6.315493e3` at 50 K.  CBE `β` is `1.052582e3` at 300 K and
`3.157747e3` at 100 K.  The sealed endpoint fit records proton `β ×3.000000`
and CBE `β ×3.000001`.

| surface | route | HVPs | HVP ratio | endpoint exponent |
|---|---|---:|---:|---:|
| proton | default | 9,341 → 55,466 | 5.937908 | 1.62 |
| proton | width = 1 | 8,614 → 42,052 | 4.881820 | 1.44 |
| proton | width = 0.5 | 10,847 → 34,388 | 3.170277 | 1.05 |
| CBE | default | 6,272 → 51,467 | 8.205835 | 1.92 |
| CBE | width = 1 | 6,447 → 48,142 | 7.467349 | 1.83 |

The two-decimal exponents are the sealed fit rounded from 1.621461,
1.443201, 1.050251, 1.915912, and 1.830072.  Width = 0.5 is the flattest
proton exponent and is still superlinear.  Its 150 K row already costs
10,847 products against the default 9,341, with the cosine count still 48.

Default cosine counts keep doubling as `T` falls: proton `k` is 48/96/192
at 150/100/50 K, and CBE `k` is 12/48/96 at 300/150/100 K.  Width = 1 cuts
the proton 150 K basis to `k = 24` (8,614 products) but the 50 K row is
still 42,052 products at `k = 48`.  On CBE, width = 1 never flattens the
basis (`k` stays 12/48/96) and the 300 K row is worse than the default
(6,447 against 6,272).

Certified default gaps on OpenBLAS are proton 150 K `8.824054e-8`, 100 K
`2.970091e-8`, 50 K `1.307510e-6`, and H+CH4 300 K `1.134226e-6`.  Each of
those rows has Morse index 1 and a reporting bar below `1e-4`.  CBE 150 K
and 100 K have no external referee in this comparison; their solver bars
are `5.295948e-5` and `5.833480e-5`, again at index 1.

## Krylov growth after the cosine count plateaus

On proton width = 1 the cosine count stops rising between 100 K and 50 K.
The Netlib rows, which match the OpenBLAS `k`, force, and HVP counts, are:

| T | β | k | Krylov iterations | orbit HVPs | det HVPs | HVPs |
|---:|---:|---:|---:|---:|---:|---:|
| 150 K | 2.105164e3 | 24 | 123 | 6,570 | 2,042 | 8,614 |
| 100 K | 3.157747e3 | 48 | 168 | 13,833 | 3,218 | 17,053 |
| 50 K | 6.315493e3 | 48 | 273 | 30,512 | 11,538 | 42,052 |

`β` doubles from 100 K to 50 K while `k` stays 48.  Krylov iterations rise
from 168 to 273 and the orbit products rise from 13,833 to 30,512.  That
orbit term is most of the 50 K total.  The determinant products also rise,
from 3,218 to 11,538, because the panel count still tracks `β`.  The
growth that remains after the basis has plateaued is the iteration growth.

Width = 0.5 holds proton `k = 48` at 150, 100, and 50 K, with 10,847,
15,183, and 34,388 products.  CBE width = 1 does not plateau: `k` is
12/48/96 and the Krylov counts are 71/169/288.

## Frozen tail

Every successful physical frozen-tail row prints `bound 0.000e0` on every
harmonic sector level.  The step next to each turning point already missed
the budget, so the prefix length is zero and the whole leg falls back to
the uniform determinant.  The extra curvature probes raise the product
count: proton 150/100/50 K goes from 9,341/26,193/55,466 to
9,367/26,223/55,516, and CBE 300/150/100 K goes from 6,272/21,458/51,467
to 6,527/21,743/51,812.  An earlier split that kept sampling through the
kink refused proton 150, 100, and 50 K with `the harmonic tail used 20001
curvature samples without meeting its freezing budget`.

## Proton 20 K and 10 K

Neither temperature has a rate.

At 20 K the default path and width = 1 both stop with `Morse index 0
(expected 1)`.  The external referee `14647.750782643439461` is not claimed.

At 10 K the default path stops with `the sector extrapolation stopped
converging at level 4: gap 1.593e0 after 1.309e0`.  Width = 1 stops with
`Morse index 0 (expected 1)`.

## Sources

The logs named below were kept with the review of this measurement and are
not deposited in this repository.  They are listed by file name so the
rows above can be matched to them.

Default and width = 1 proton 150 K, the default 100 K and 50 K rows, the
20 K index refusal, and the 20,001-sample tail refusal:

`lowt-scaling-algo-1/logs/counts-proton-openblas.log`

Proton width = 0.5 at 150/100/50 K, width = 1 at 100 K and 50 K, and the
width = 1 20 K index refusal:

`lowt-scaling-algo-1/logs/counts-proton-width-openblas.log`

Successful frozen-tail rows and their `bound 0.000e0` sector lines:

`lowt-scaling-algo-1/logs/counts-proton-150-tail-openblas.log`

`lowt-scaling-algo-1/logs/counts-proton-tail-openblas.log`

`lowt-scaling-algo-1/logs/counts-cbe-openblas.log`

CBE default, width = 1, and width = 0.5 rows are in that same CBE log.
Netlib repeats of the width = 1 Krylov counts, with the same `k` and HVP
counts, are in:

`lowt-scaling-algo-1/logs/counts-netlib.log`

The endpoint ratios and the unrounded exponents are in:

`lowt-scaling-algo-1/review/scaling-analysis.log`

Proton 10 K, and the paired 20 K refusals, are in:

`lowt-scaling-algo-1/review/patch-default-rates-and-lowt.log`

The six byte-identical default orbit digests are in:

`lowt-scaling-algo-1/review/default-bit-identical.log`

Each pair shares one SHA-256: proton 150 K
`35f23e0d6970475debe7e0b2bcdd3c5c5a64ddf61d600302a6fcedfeea1ba1ab`,
100 K `3e76fd1bb2a8d00613a417a04d6487073025e486acf7f70f32d6748a802bb52c`,
50 K `8fff4bdc67f0454f61ab340d2b344b326b1cd3a3c3a97da2950070a122e36f28`,
H+CH4 300 K `e82afd4c9d006222972c6d64e4edd720d196580e98bc4f2076727f72d6a1d261`,
150 K `dbd26f4a04c49b35979a5fb073ba0a5af5ec91305491315b2cc44bc3acd6c02b`,
100 K `b3301927c223adf8d86bca9540c465d1b3bfe8c392c0ee75121608c47d249d24`.
