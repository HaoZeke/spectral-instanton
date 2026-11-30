# Evidence and source ledger

This ledger is the audit trail for equations and numbers used in the survey.
DOI links resolve to the version of record; open repositories are listed when
they enabled equation-level inspection. A number absent from this ledger must
be treated as **unverified**, even if it appears in an abstract snippet.

## Method

Searches used title/author/year combinations, DOI metadata, the Richardson
group's research and publication pages, ETH Research Collection, journal
full text, Crossref-facing metadata, and the reference lists of the 2018 and
2024 reviews. The 50 DOI records were checked against DOI metadata; the 41
records absent from `refs.bib` were added without changing existing entries.
The requested bulk deep-research command-line tool was
not installed in this environment, so targeted web search and primary
full-text inspection replaced it. The corpus is not a bibliometric proof that
no workshop paper, thesis chapter, preprint, or paper using different
terminology exists.

Repository claims were checked directly on the `cold-shooting` branch. Paths
and symbols are recorded in `gap-matrix.md`; repository result locators are
listed below.

## Primary theory locators

| Claim | DOI and exact locator | Verification |
|---|---|---|
| Euclidean path/action and orbit equation | [10.1080/0144235X.2018.1472353](https://doi.org/10.1080/0144235X.2018.1472353), Eqs. (1), (2), and (6) | Full text inspected. |
| Semiclassical propagator, bead action, bead Hessian/Jacobian | Same DOI, Eqs. (3), (12)–(17) | Full text inspected. |
| Exact flux-correlation starting point and time/coordinate saddles for the thermal rate | Same DOI, Eqs. (18), (27), and (28) | Full text inspected. |
| Continuous golden-rule sum-over-states, energy integral, and Green-function form | [10.1063/1.4932361](https://doi.org/10.1063/1.4932361), Eqs. (3), (8), and (11) | Version-of-record/arXiv equation text inspected during survey. |
| Two-surface bead action, hopping-time saddle, and GR-RPI rate | [10.1063/1.4932362](https://doi.org/10.1063/1.4932362), Eqs. (12), (24), and (25) | Full text inspected. |
| Microcanonical \(P(E)\), thermal transform, SC1, Kemble SC3, and all-\(T\) quadrature | [10.1039/C6FD00119J](https://doi.org/10.1039/C6FD00119J), Eqs. (3), (5), (11), (17), and (19) | Full text inspected. |
| \(dS/d\beta=\hbar E_I\) and \(W=S-\beta\hbar E_I\) | [10.1039/D2FD00063F](https://doi.org/10.1039/D2FD00063F), Eqs. (22)–(23), with \(\tau=\beta\hbar\) | Full text inspected. |
| Inverted-regime negative-time contour and spin-boson formula | [10.1063/1.5137823](https://doi.org/10.1063/1.5137823), Eqs. (20), (32), and (33) | Full text inspected. |
| Splitting RPI+PC expansion, collective coordinate, and final correction | [10.1063/5.0155579](https://doi.org/10.1063/5.0155579), Eqs. (19), (35)–(37), and (42) | Full text inspected. |
| Thermal-rate RPI+PC correction decomposition | [10.1063/5.0300435](https://doi.org/10.1063/5.0300435), Eqs. (7)–(12); spatial contractions Eqs. (28a–c) | Full text inspected. The temporal/collective term is essential; `gamma2.rs` alone is not this formula. |
| Arbitrary-coupling n-ImF effective ring-polymer potential | [10.1063/5.0294049](https://doi.org/10.1063/5.0294049), Eqs. (19)–(20) | Publisher full text inspected. |
| Uniform crossover formula | [10.1063/5.0237368](https://doi.org/10.1063/5.0237368), Eqs. (47) and (51) | Full text inspected. Eq. (51), not a hand-chosen logistic blend, is the implementation target. |
| Recursive divide-and-conquer determinant | [10.1021/acs.jctc.8b01267](https://doi.org/10.1021/acs.jctc.8b01267), Eq. (14) | Author manuscript/full text inspected. |

## Literature numerical claims

| Number used in this survey | DOI and locator | Meaning and caveat |
|---|---|---|
| Quartic splitting errors 6%, 13%, 35%, 91% | [10.1080/0144235X.2018.1472353](https://doi.org/10.1080/0144235X.2018.1472353), Table IV | Leading RPI versus exact for the four tabulated quartic barriers; increasing error as the barrier becomes less semiclassical. |
| Malonaldehyde 25 versus 23.4/23.8 cm\(^{-1}\); D-malonaldehyde 3.4 versus 2.9 cm\(^{-1}\); formic-acid dimer 0.014 versus 0.016 cm\(^{-1}\) | Same DOI, Table V | RPI compared respectively with MCTDH/experiment as labelled in the table. This is a review summary, not a single uniform exact-QM data set. |
| DaC error well below 1% at 600 K; DaC4 and DaC8 converge at 100 K | [10.1021/acs.jctc.8b01267](https://doi.org/10.1021/acs.jctc.8b01267), Results discussion of Fig. 4 | Agreement with the benchmark prefactor implementation, not exact quantum rate error. |
| 0.1% maximum relative error for the anharmonic predissociation model | [10.1063/1.5137823](https://doi.org/10.1063/1.5137823), Sec. V B and Fig. 7 | Inverted-regime golden-rule instanton against the exact model rate. |
| RPI+PC splitting: 0.3% highest-barrier quartic error | [10.1063/5.0155579](https://doi.org/10.1063/5.0155579), Table I and the paragraph immediately below | One asymptotic quartic data point; not a global accuracy claim. |
| Malonaldehyde H splitting error changes from −11% to 2% | Same DOI, Abstract and Sec. IV C | Leading versus perturbatively corrected RPI against the paper's high-level reference. |
| Full-dimensional formic-acid dimer splitting within about 20% of experiment | [10.1039/C6CP07808G](https://doi.org/10.1039/C6CP07808G), Abstract and Conclusions | Experimental, not exact-QM, referee. |
| H+CH\(_4\) 250-K CBE-MCTDH rate about 20% below WWM result | [10.1021/acs.jpclett.6b02115](https://doi.org/10.1021/acs.jpclett.6b02115), text immediately preceding Table 3 | Different PES fits are involved; not attributable solely to instanton theory. |
| Water-dimer tunnelling exchange below 40 K on Pd(111) | [10.1038/S41467-020-15377-8](https://doi.org/10.1038/S41467-020-15377-8), Results discussion of Fig. 4 | Mechanism/crossover statement for a surface application, not exact-QM accuracy. |
| Thiophosgene room-temperature tunnelling factor about 600 and predicted \(^{12}\)C/\(^{13}\)C KIE 2.3 | [10.1021/acs.jpclett.4c01098](https://doi.org/10.1021/acs.jpclett.4c01098), discussion around Fig. 7 and Table 1, summarizing [10.1021/JACS.1C10088](https://doi.org/10.1021/JACS.1C10088) | Application mechanism and isotope effect, not exact-QM error. |
| Conical-intersection tunnelling enhancement near one order of magnitude; geometric phase factors 2 at room temperature and 4 at 150 K | [10.1039/D3SC03706A](https://doi.org/10.1039/D3SC03706A), Table 2 and its discussion | Mechanism ratios for the application. |
| Singlet-oxygen pathway 27 orders faster than classical and H\(_2\)O/D\(_2\)O KIE about 20 | [10.1038/S41467-024-48463-2](https://doi.org/10.1038/S41467-024-48463-2), Abstract, p. 1 | Application/experiment comparison, not exact-QM error. |

## Repository numerical claims

Repository result documents are not DOI-bearing publications. They are kept
separate so no local number is mistaken for a literature claim.

| Number | Repository locator | Interpretation |
|---|---|---|
| Relative log-rate errors \(2.431\times10^{-2}\), \(1.111\times10^{-2}\), \(3.089\times10^{-3}\), \(1.522\times10^{-4}\), \(7.635\times10^{-4}\), \(7.791\times10^{-4}\) at 150, 100, 50, 20, 10, 5 K | `docs/measurements/exact-eckart-rate.md`, exact-vs-instanton table | Leading spectral canonical instanton versus analytic exact quantum Eckart rate. |
| Shooting/cold agreement within \(1.1\times10^{-12}\) and speedups 6.82, 6.03, 5.95 at 20, 10, 5 K | `docs/measurements/cold-eckart-rate.md`, benchmark tables | Agreement of two numerical representations of the same leading theory; not an accuracy gain versus quantum mechanics. |
| Finite-bead exact-flux log gap \(-0.198\) at the documented 64-bead Eckart case and \(P^{-2}\) convergence | `crates/generic-pes-rate/THEORY.md`, “Executable Eckart benchmark” | Discretized leading RPI versus the package's exact-flux referee. |

## DOI corrections discovered during the audit

- Water octamer is
  [10.1021/jp311306a](https://doi.org/10.1021/jp311306a), not the unrelated
  placeholder-like `10.1063/1.4800000`.
- Asymmetric isotope splitting is
  [10.1063/5.0021831](https://doi.org/10.1063/5.0021831), not
  `10.1063/5.0060000`.
- Nonadiabatic Im-\(F\), JCP 164, 084119 (2026), is
  [10.1063/5.0294049](https://doi.org/10.1063/5.0294049).
- The 2019 electron-transfer interpolation is
  [10.1063/1.5116800](https://doi.org/10.1063/1.5116800).

## Deliberately unverified material

The bibliography marks a value or locator **unverified** when only an abstract,
search result, secondary summary, inaccessible supplementary file, or
qualitative plot was available. Such entries establish regime coverage but
must not be used as numerical acceptance thresholds. Before implementation,
archive the cited publisher PDF and supporting information, transcribe each
model parameter set, and independently reproduce the paper's exact curve.
