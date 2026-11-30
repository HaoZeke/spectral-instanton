# rgpot: validated Taylor jets along a line

Owner: rgpot (`rgpot-core`). Consumer: `spectral-instanton`
(`Pes::taylor_jet`, the beyond-leading-order fluctuation series).
Base: rgpot `develop` at `424629e5ba9c0948b8d6224f5b49c014ffb4ac7c`.
Patch: `rgpot-taylor-jet-1.mbox`, three commits, see Delivery.

## Problem

The fluctuation series needs `J_k = D^k V(x)[v, ..., v]` for `k` up to
`2n + 2` at every node of an instanton orbit, with an enclosure that is
proved rather than estimated. rgpot exposes energy and forces only. A
consumer can difference forces, but a difference stencil has a truncation
error that depends on unknown higher derivatives and a roundoff that grows
as `h^-k`; neither yields a bound. Every rgpot potential whose energy is an
explicit composition of arithmetic and elementary functions can instead
carry its own Taylor series along the line `t -> x + t v` exactly, in
interval arithmetic, with no remainder term at all.

## Semantics

For a potential `V`, a geometry `x` and a direction `v` (both `[n_atoms, 3]`
in the potential's length unit) and an order `N`, the jet is the list of
intervals `[lo_k, hi_k]`, `k = 0..=N`, such that

    lo_k <= D^k V(x)[v^k] / k! <= hi_k

where `V` is the real function the potential's source defines when every
literal is read as the binary64 (or, for a default-real Fortran literal,
binary32) value the compiler assigns it and every operation is exact. The
statement is about that real function, not about the binary64 program, so a
consumer can cite it as a theorem about the surface.

A potential that cannot provide such an enclosure does not implement the
jet. It never returns a differenced or sampled jet in its place.

Branches in the source (`if (r < rcut)`, saturation guards, handedness
swaps) are decided on the interval enclosure of the tested quantity. If the
enclosure is strictly on one side of the threshold that side is taken; if
it contains the threshold the call fails with `RGPOT_JET_BRANCH`. A
function evaluated outside its domain, or at a point where the Taylor
recurrence divides by an enclosure of zero (`sqrt` at 0, `acos` at +-1,
division by an interval containing 0), fails with `RGPOT_JET_DOMAIN`.
Neither failure is retried with a different method.

## Rust API

```rust
/// One coefficient enclosure, `lo <= c_k <= hi`.
#[repr(C)]
pub struct rgpot_interval_t { pub lo: f64, pub hi: f64 }

pub enum JetError {
    /// The potential has no exact jet.
    NoJet,
    /// A branch test's enclosure contains its threshold.
    Branch { test: &'static str, lo: f64, hi: f64 },
    /// An elementary function or division left its domain.
    Domain { function: &'static str, lo: f64, hi: f64 },
    /// Positions, direction or order do not fit the potential.
    Shape(&'static str),
}

pub trait TaylorJet {
    fn taylor_jet(
        &self,
        positions: &[f64],
        direction: &[f64],
        order: usize,
    ) -> Result<Vec<rgpot_interval_t>, JetError>;
}
```

The handle `rgpot_potential_t` gains `set_taylor_jet`, `has_taylor_jet`
and `unsafe fn taylor_jet(&self, input, direction, order) ->
Result<Vec<rgpot_interval_t>, JetFailure>`, which calls the registered jet
callback. A callback reports through a status and `rgpot_last_error`, so the
handle's failure is `JetFailure { status, message }`; with no callback it is
`RGPOT_NO_JET`. `serve_taylor_jet(&impl TaylorJet, ..)` answers a callback
from a Rust `TaylorJet`, mapping `JetError` onto the statuses below
(`Shape` is `RGPOT_INVALID_PARAMETER`).

## C API

```c
typedef rgpot_status_t (*rgpot_taylor_jet_fn)(
    void *user_data,
    const rgpot_force_input_t *input,   /* x, types, cell */
    const double *direction,            /* [n_atoms * 3] */
    size_t order,
    double *lower,                      /* [order + 1] */
    double *upper);                     /* [order + 1] */

rgpot_status_t rgpot_potential_set_taylor_jet(
    rgpot_potential_t *pot, rgpot_taylor_jet_fn jet);

rgpot_status_t rgpot_potential_taylor_jet(
    const rgpot_potential_t *pot,
    const rgpot_force_input_t *input,
    const double *direction,
    size_t order,
    double *lower,
    double *upper);
```

New statuses, appended to `rgpot_status_t`: `RGPOT_NO_JET`,
`RGPOT_JET_BRANCH`, `RGPOT_JET_DOMAIN`. The failing test or function and its
enclosure go to the thread-local `rgpot_last_error` slot. The jet pointer
lives in a boxed side slot after `fused_cache`, so the C view of
`rgpot_potential_t` keeps its existing prefix; the ABI stamp's minor version
is bumped. The RPC capability set gains a `taylorJet` bit, and a client that
requests a jet from a server without it gets `RGPOT_NO_JET`, not a
fallback.

## Arithmetic

Coefficients are IEEE 1788 intervals with directed rounding (`maryada`
0.1.2, the release the consumer pins). With `u = sum u_k t^k`, the
recurrences are those of Griewank and Walther, *Evaluating Derivatives*,
2nd ed., section 13.2, evaluated in intervals:

| operation | recurrence for `w_k`, `k >= 1` |
|---|---|
| `u * v` | `sum_{j=0..k} u_j v_{k-j}` |
| `u / v` | `(u_k - sum_{j=0..k-1} w_j v_{k-j}) / v_0`, refuse if `0 in v_0` |
| `sqrt u` | `(u_k - sum_{j=1..k-1} w_j w_{k-j}) / (2 w_0)`, refuse if `u_0` touches `(-inf, 0]` |
| `exp u` | `(1/k) sum_{j=1..k} j u_j w_{k-j}` |
| `tanh u` | `w' = (1 - w^2) u'` |
| `acos u` | `sqrt(1 - u^2) w' = -u'`, refuse unless `u_0` is inside `(-1, 1)` |
| `pow(u, n)` | repeated products |

Each `w_0` is the interval elementary function at `u_0`. Each recurrence
is an identity between exact series, so the enclosures contain the exact
coefficients and no remainder term arises. Width grows with order and with
the depth of the expression; it is reported, never truncated.

## Placement

The rgpot owner placed the interval Taylor arithmetic in `rgpot-core` as
the module `rgpot_core::taylor`, next to `rgpot_core::jet`, not in a new
crate. `Taylor`, `side` and `Side` report refusals as `JetError`, so a
potential's jet is its energy evaluated on `Taylor::line` coordinates with
`?` on every refusal. `spectral-instanton` keeps no copy: its analytic
surfaces and CBE use `rgpot_core::taylor` and the CH5 backend once a release
carrying them is pinned, and until then `Pes::taylor_jet` refuses with
`TaylorRefusal::NoJet` on every surface.

## Implementations in scope

1. Analytic potentials whose energy is an explicit formula: the CH5 2008
   surface (this patch), then Lennard-Jones, Morse, the Müller-Brown and
   LEPS model surfaces (later patches, each against its C++ source).
   Pair sums are sums of pair jets; the cell's minimum image is chosen per
   pair by the branch rule above, so a pair whose image choice is undecided
   on the enclosure refuses with `RGPOT_JET_BRANCH`.
2. Every other potential (RPC peers without the capability, tabulated or
   learned surfaces, electronic structure) registers no jet and returns
   `RGPOT_NO_JET`.

## Tests

- Arithmetic: `exp`, `sqrt(1 + t)`, `1/(1 - t)`, `tanh`, `acos` and a
  polynomial against their exact series, every coefficient enclosing the
  rational or closed form; the three domain refusals and a straddling
  branch.
- Lennard-Jones dimer stretched along the bond: the jet against
  `4 eps (sigma^12 binom(-12, k) r^(-12-k) - sigma^6 binom(-6, k) r^(-6-k))`
  in intervals.
- Morse dimer: against `D (1 - e^{-a(r - r0)})^2` expanded with the
  interval series of `exp`.
- CH5 2008: `c_0` within the compiled source's declared roundoff of its
  energy at the saddle and at displaced points, and the odd and even parts
  of the jet against `E(h) - E(-h)` and `E(h) + E(-h) - 2E(0)` from the
  compiled energy, within the same bar.
- A potential with no jet: `RGPOT_NO_JET` from both the Rust and the C
  entry points; an RPC peer without the bit: `RGPOT_NO_JET`.
- The C entry point with an `order` whose `order + 1` overflows:
  `RGPOT_BUFFER_SIZE_ERROR`. The bound buffers are raw pointers with no
  length, as in `rgpot_potential_hvp`, so a short buffer cannot be
  detected.

## Consumer

`spectral-instanton` defines `Pes::taylor_jet` with these semantics and a
`TaylorRefusal` that mirrors `JetError`. It carries no Taylor arithmetic and
no surface jet until an rgpot release with this patch is pinned; it does not
pin an unmerged rgpot head. Then `CbePes::taylor_jet` calls
`rgpot_core::ch5_2008::Ch52008`, the double well, coupled well and Eckart
evaluate their energies on `rgpot_core::taylor::Taylor`, and
`RgpotPes::taylor_jet` forwards to `rgpot_potential_taylor_jet`, mapping the
three statuses onto `TaylorRefusal::{NoJet, Branch, Domain}`.

## Delivery

`rgpot-taylor-jet-1.mbox` is `git format-patch` against `develop` at
`424629e5`; HEAD `c5867c501b77d6644ea3277a048f7009a2501118`, tree
`1fbad1cb28fdcb8d7ca7185f870a092cec9f53b4`.

1. `feat(core): validated Taylor jets of a potential handle`: the types,
   trait, callback slot, the two C entry points and the three statuses,
   with the header, ABI baseline, reference pages and C++ error mapping.
2. `feat(core): interval Taylor series for exact jets`: `rgpot_core::taylor`.
3. `feat(core): exact Taylor jet of the CH5 2008 surface`:
   `rgpot_core::ch5_2008::Ch52008` and `rgpot_ch5_2008_taylor_jet`.

Where the patch differs from the text above:

- The callback is stored inside the boxed `rgpot_fused_cache_t` beside the
  Hessian-vector callback, not in a new slot after it, so
  `rgpot_potential_t` keeps its layout. The ABI minor is 3 and the layout
  revision stays 1. The statuses are 5, 6 and 7.
- `order` is `uintptr_t` in the header and `pot` is `const`, as for every
  other `usize` and handle argument cbindgen emits for rgpot-core.
- The RPC `taylorJet` capability bit is not in this patch. An RPC client
  handle registers no jet and answers `RGPOT_NO_JET`, which is the
  behaviour the bit would select for a peer without it.
- The CH5 jet takes six atoms in the order of the source's `BLOCK DATA`
  (fourth methane hydrogen, carbon, the first three methane hydrogens, the
  attacking hydrogen), Bohr in and Hartree out, and refuses other atomic
  numbers. Its test compares against energies of the compiled source at the
  saddle and two displaced points, recorded with their declared roundoff.

Tests run serially (`--test-threads=1`) on rustc 1.88: 121 passed in
`rgpot-core`; clippy warnings unchanged from `develop`; `docs/doccheck.py
all` clean; the regenerated `rgpot.h` matches the committed one at each
commit.
