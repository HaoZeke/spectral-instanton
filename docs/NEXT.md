# Remaining Chebyshev certificate units

This branch carries the uncertified-quantity error together with the MPFR Chebyshev sample in `mpfr_cheb.rs`. Degree and remainder sizing lives in `hvp_cheb.rs`. Together they sample a closed-form CoupledWell Hessian-vector product and size a polynomial degree. The determinant stays in a later unit.

`pr27-rnext` and `cheb-hessian-cert` are this same certificate. Ship them as one kit.

## Sector determinant

Rebuild onto current `develop`. The source tip is `b9762f993b96e78673a2d2471d7f28b2ab77b1b4` on `feat/rnext-r9`, merge-base `000cf88f2bb00a1cf155438eb11beaf07df23e1b`. Apply the edits by hand. `cold.rs` has diverged from that source, and the error enum has moved with it. The surface types have moved as well.

- `crates/spectral-instanton/src/mpfr_sector.rs`
- The Lobatto path in `cold.rs`, including `cold_ln_kappa_hill`, plus the source edits in `cold/fixed_orbit_tests.rs`, `cold/jacobi.rs`, `cbe.rs`, `doublewell.rs`, `forcegate.rs`, `pes.rs`, `spectral.rs`, `surface.rs`, `test_json.rs`, `lib.rs`, and `examples/chirp_tau_cold_row.rs`
- The test `cbe_lobatto_refuses_an_unproved_ellipse`. It calls `cold_ln_kappa_hill` and expects `MissingBound::CbeBernsteinHvp`.
- `MpfrSectorError` and `SectorKind` are already in `mpfr_error.rs`.

Extend `CertifiedQuantity` and `Uncertified`, and add `MissingBound`, with the source variants still missing from this branch. Both enums are `#[non_exhaustive]`. A match outside this crate names the variants it knows and keeps a wildcard arm.

- `Uncertified`: `FeatureDisabled`, `MissingBound`, `SampledRadius`, `RemainderAboveEta`, `DeterminantRadius`, `CertificationBar`, `Sector`
- `MissingBound`: `CoupledWellMpfrHvp`, `OrbitEllipseHvpOrHessian`, `RealSegmentHessian`, `RgpotBernsteinHvp`, `CbeBernsteinHvp`
- `CertifiedQuantity`: `SizingBudget`, `SampledHvpRadius`, `SampledHvpRadiusSet`, `LobattoSystem`, `MatchingPoint`, `PanelSchedule`, `PanelCount`, `PairedPanelCount`, `OperationCount`, `BarycentricPrecision`, `PrecisionCount`, `CoupledRealOrbit`, `CoupledEnergyScale`, `CoupledRealHessianBound`, `CoupledBernsteinOrbit`, `ChirpBranchPoint`, `ChirpSpan`, `CoupledOrbitMajorant`, `CoupledHessianMajorant`

`BernsteinEllipse` keeps `rho` private. `LobattoCurvature` keeps its ellipse and tolerance private. Call `BernsteinEllipse::new` or `HillHessian::lobatto`. Read `rho` with `BernsteinEllipse::rho`, and read the Lobatto fields with `LobattoCurvature::ellipse` and `LobattoCurvature::tolerance`.

Keep the same rules: every new public function refuses a non-finite input or output with a specific `SiError`; no `.max(1.0)` floor; no `#[allow]`; no `Instant` and no timing claim; bars are summed; nothing is certified past `1e-4` in `ln kappa`. Tests match specific variants and exact values.

## CoupledWell majorants and the Python certifiers

- `crates/spectral-instanton/src/doublewell/majorant_tests.rs`
- `certify/certify_hessian_majorants.py`, `certify/data/hessian-majorant-cases.json`, `certify/data/hessian-majorants.out`
- `certify/certify_coupled_well_determinant.py`
- `certify/data/coupled-well-425k-orbit-netlib.json`
- `certify/data/coupled-well-425k-orbit-openblas.json`
- `certify/data/coupled-well-425k-reference-f64mass.out`
- `certify/data/coupled-well-425k-reference.out`
- `certify/data/coupled-well-dump-inputs.patch`

## Stays deleted

`feat/rnext-r9` `cold.rs:10290` parses `"-4.06263827043792679553175"` and calls it a continuum referee. That literal is a regression pin. The only independent referees are the proton GY values at 20 K (`14647.750782643439461`) and at 10 K (`30268.254155744762329`). Leave that literal out of the tree. A replacement number is a regression pin and must be named as one.

## Docs, with the certificate

- `docs/measurements/cold-450k-regression.md`
- `docs/related/chebyshev-hvp.md`
- `docs/related/rgpot-complex-tau-hvp.md`
- `docs/specs/cheb-hessian-full-cert-spec.md`
- `newsfragments/+chebyshev-hvp.feature.md` (`newsfragments/+mpfr-chebyshev-hvp.feature.md` is already on this branch)
- the README passage that describes the determinant certificate

No measurement record on `develop` closes or rejects the Chebyshev HVP module. `docs/measurements/zeta-contour-18-closed.md` is a contour determinant that was never selected on CoupledWell.

`develop` already has `SiError::Acc1x`, `AmbiguousCrossing`, `InstantonCertificate`, `MorseDrift`, and `IndexDisagreement`. Later units add their variants beside those. The variants already on `develop` stay.
