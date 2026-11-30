//! S-fraction enclosures of fluctuation series with known sums.
//!
//! Every series is built here from its closed form in rationals, never
//! from the crate. The sums are bounded by Sollya
//! (`certify/resurgence_hvp.sollya`) and checked by mpmath in closed form
//! and by quadrature (`code/test_resurgence_hvp.py`).

use maryada::{EnclosureOps, Interval, IntervalOps};
use spectral_instanton::{
    fluctuation_jet, BorelBracket, Bracket, CoupledWell, DoubleWell, Eckart, FluctuationJet,
    Hypothesis, JetField, Pes, PesDeriv, Refusal, Series, SeriesEnd, StieltjesWitness,
    TaylorRefusal,
};

/// `sqrt(π c) e^c erfc(sqrt(c))` at `c = 2`, rounded down and up.
const ECKART_2: (f64, f64) = (0.8427384585761089, 0.842738458576109);
/// The same at `c = 12`.
const ECKART_12: (f64, f64) = (0.9626903168780379, 0.962690316878038);
/// `E exp(-s⁴ / 32)` for a standard normal `s`: the top of the `V0 = 2`
/// double well at `ε = 1`.
const QUARTIC_TOP: (f64, f64) = (0.9342207726037888, 0.9342207726037889);

fn exact(value: f64) -> Interval {
    Interval::new(value, value)
}

fn reference(bounds: (f64, f64)) -> Interval {
    Interval::new(bounds.0, bounds.1)
}

/// `(-1)^n (2n - 1)!! / (2c)^n`, `n = 0..count`.
fn eckart_series(c: f64, count: usize) -> Vec<Interval> {
    let mut out = vec![Interval::ONE];
    for n in 1..count {
        let last = out[n - 1];
        out.push(-last * exact(2.0 * n as f64 - 1.0) / exact(2.0 * c));
    }
    out
}

/// `(-1)^n (4n - 1)!! z^n / n!`, `n = 0..count`.
fn quartic_series(z: Interval, count: usize) -> Vec<Interval> {
    let mut out = vec![Interval::ONE];
    for n in 1..count {
        let k = n as f64;
        let last = out[n - 1];
        out.push(-last * exact(4.0 * k - 1.0) * exact(4.0 * k - 3.0) * z / exact(k));
    }
    out
}

fn show(label: &str, bracket: &Bracket) {
    let enclosure = bracket.enclosure();
    eprintln!(
        "{label}: F in [{:.17e}, {:.17e}] width {:.3e} from [{}/{}] and [{}/{}]",
        enclosure.factor.inf(),
        enclosure.factor.sup(),
        enclosure.factor.wid(),
        enclosure.lower.numerator,
        enclosure.lower.denominator,
        enclosure.upper.numerator,
        enclosure.upper.denominator,
    );
}

#[test]
fn the_eckart_series_is_proven_and_encloses_its_sum() {
    for (c, sum) in [(2.0, ECKART_2), (12.0, ECKART_12)] {
        let witness = StieltjesWitness::SechSquaredTop { c: exact(c) };
        for count in 2..=12 {
            let series = Series::from_coefficients(eckart_series(c, count));
            assert!(matches!(series.end, SeriesEnd::Supplied));
            let bracket = series.prove(witness).expect("proven bracket");
            show(&format!("Eckart c = {c}, {count} terms"), &bracket);
            assert!(matches!(bracket, Bracket::Proven { .. }));
            let factor = bracket.enclosure().factor;
            assert!(!factor.disjoint(reference(sum)), "c = {c}, {count} terms");
            let log = bracket.log_factor().expect("proven logarithm");
            assert!(!log.disjoint(reference(sum).log()));
        }
    }
}

#[test]
fn the_quartic_series_is_proven_and_encloses_its_sum() {
    let z = exact(1.0) / exact(32.0);
    let series = Series::from_coefficients(quartic_series(z, 10));
    let bracket = series
        .prove(StieltjesWitness::QuarticTop { z })
        .expect("proven bracket");
    show("quartic top", &bracket);
    assert!(!bracket.enclosure().factor.disjoint(reference(QUARTIC_TOP)));
}

fn show_borel(label: &str, bracket: &BorelBracket) {
    let enclosure = bracket.enclosure();
    eprintln!(
        "{label}: F in [{:.17e}, {:.17e}] width {:.3e} from {} + {} Borel terms, {} panels",
        enclosure.factor.inf(),
        enclosure.factor.sup(),
        enclosure.factor.wid(),
        enclosure.terms.0,
        enclosure.terms.1,
        enclosure.panels,
    );
}

#[test]
fn the_borel_laplace_enclosure_is_proven_and_tighter_than_the_s_fraction() {
    let z = exact(1.0) / exact(32.0);
    let cases = [
        (
            "Eckart c = 2",
            eckart_series(2.0, 12),
            StieltjesWitness::SechSquaredTop { c: exact(2.0) },
            ECKART_2,
            100.0,
        ),
        (
            "Eckart c = 12",
            eckart_series(12.0, 12),
            StieltjesWitness::SechSquaredTop { c: exact(12.0) },
            ECKART_12,
            4.0,
        ),
        (
            "quartic top",
            quartic_series(z, 12),
            StieltjesWitness::QuarticTop { z },
            QUARTIC_TOP,
            100.0,
        ),
    ];
    for (label, coefficients, witness, sum, gain) in cases {
        let series = Series::from_coefficients(coefficients);
        let direct = series.prove(witness).expect("proven S-fraction");
        let borel = series.prove_borel(witness).expect("proven Borel enclosure");
        show(label, &direct);
        show_borel(label, &borel);
        assert!(matches!(borel, BorelBracket::Proven { .. }));
        let factor = borel.enclosure().factor;
        assert!(!factor.disjoint(reference(sum)), "{label}");
        assert!(
            factor.wid() * gain < direct.enclosure().factor.wid(),
            "{label}"
        );
        assert!(!borel
            .log_factor()
            .expect("proven logarithm")
            .disjoint(reference(sum).log()));
    }
}

#[test]
fn the_borel_laplace_enclosure_tightens_with_every_coefficient() {
    let c = 2.0;
    let witness = StieltjesWitness::SechSquaredTop { c: exact(c) };
    let mut last = f64::INFINITY;
    for count in [4, 6, 8, 10, 12] {
        let series = Series::from_coefficients(eckart_series(c, count));
        let borel = series.prove_borel(witness).expect("proven Borel enclosure");
        let factor = borel.enclosure().factor;
        assert!(!factor.disjoint(reference(ECKART_2)), "{count} terms");
        assert!(factor.wid() < last, "{count} terms did not tighten");
        last = factor.wid();
    }
}

#[test]
fn without_a_witness_the_borel_enclosure_is_conditional() {
    let series = Series::from_coefficients(eckart_series(2.0, 10));
    let bracket = series.borel_bracket().expect("conditional Borel enclosure");
    match &bracket {
        BorelBracket::Conditional { hypothesis, .. } => {
            assert_eq!(*hypothesis, Hypothesis::BorelStieltjes)
        }
        BorelBracket::Proven { .. } => panic!("no witness was given"),
    }
    assert!(!bracket.enclosure().factor.disjoint(reference(ECKART_2)));
    match bracket.log_factor() {
        Err(Refusal::Conditional {
            hypothesis: Hypothesis::BorelStieltjes,
        }) => {}
        other => panic!("a conditional enclosure became a logarithm: {other:?}"),
    }
}

#[test]
fn a_series_whose_borel_transform_is_not_stieltjes_is_refused() {
    let series =
        Series::from_coefficients(vec![Interval::ONE, exact(0.5), exact(0.25), exact(0.125)]);
    match series.borel_bracket() {
        Err(Refusal::NotStieltjes { .. }) => {}
        other => panic!("a positive-sign series was enclosed: {other:?}"),
    }
}

#[test]
fn the_borel_enclosure_refuses_a_foreign_witness_and_too_few_terms() {
    let series = Series::from_coefficients(eckart_series(2.0, 8));
    match series.prove_borel(StieltjesWitness::SechSquaredTop { c: exact(7.0) }) {
        Err(Refusal::WitnessMismatch { index: 1, .. }) => {}
        other => panic!("a foreign witness was accepted: {other:?}"),
    }
    match Series::from_coefficients(vec![Interval::ONE]).borel_bracket() {
        Err(Refusal::Order { coefficients: 1 }) => {}
        other => panic!("one coefficient: {other:?}"),
    }
}

/// `Γ_0, Γ_1, Γ_2` of the quartic top at `z`: `1, -3z, 52.5 z²`.
fn short_quartic(z: f64) -> Vec<Interval> {
    quartic_series(exact(z), 3)
}

#[test]
fn a_witness_parameter_must_explain_every_coefficient_at_once() {
    let witness = StieltjesWitness::QuarticTop {
        z: Interval::new(0.1, 0.2),
    };
    let series = Series {
        coefficients: vec![Interval::ONE, exact(-0.3), exact(2.1)],
        end: SeriesEnd::Supplied,
    };
    match series.prove_borel(witness) {
        Err(Refusal::WitnessMismatch { index: 2, .. }) => {}
        other => panic!("Gamma_1 needs z = 0.1 and Gamma_2 needs z = 0.2: {other:?}"),
    }
    match series.prove(witness) {
        Err(Refusal::WitnessMismatch { index: 2, .. }) => {}
        other => panic!("the S-fraction proof shares the parameter: {other:?}"),
    }
    let sech = StieltjesWitness::SechSquaredTop {
        c: Interval::new(1.0, 5.0),
    };
    let series = Series {
        coefficients: vec![Interval::ONE, exact(-0.25), exact(3.0 / 36.0)],
        end: SeriesEnd::Supplied,
    };
    match series.prove_borel(sech) {
        Err(Refusal::WitnessMismatch { index: 2, .. }) => {}
        other => panic!("Gamma_1 needs c = 2 and Gamma_2 needs c = 3: {other:?}"),
    }
}

#[test]
fn an_interval_parameter_is_narrowed_to_the_one_the_series_has() {
    let z = exact(1.0) / exact(32.0);
    let wide = Interval::new(0.02, 0.05);
    let series = Series::from_coefficients(quartic_series(z, 12));
    let witness = StieltjesWitness::QuarticTop { z: wide };
    let narrow = series
        .prove_borel(StieltjesWitness::QuarticTop { z })
        .expect("singleton parameter");
    match series.prove_borel(witness).expect("shared parameter") {
        BorelBracket::Proven {
            witness: StieltjesWitness::QuarticTop { z: carried },
            enclosure,
        } => {
            assert!(carried.wid() < wide.wid() * 1e-6, "{carried:?}");
            assert!(!carried.disjoint(z));
            assert!(!enclosure.factor.disjoint(reference(QUARTIC_TOP)));
            assert!(enclosure.factor.wid() < 10.0 * narrow.enclosure().factor.wid());
        }
        other => panic!("a consistent interval parameter was refused: {other:?}"),
    }
}

#[test]
fn a_witness_parameter_must_be_finite_and_strictly_positive() {
    let series = Series::from_coefficients(eckart_series(2.0, 6));
    let bad = [
        Interval::new(-1.0, 3.0),
        Interval::new(0.0, 3.0),
        Interval::new(-3.0, -1.0),
        Interval::new(1.0, f64::INFINITY),
        Interval::new(f64::NAN, f64::NAN),
        Interval::EMPTY,
    ];
    for c in bad {
        let witness = StieltjesWitness::SechSquaredTop { c };
        assert!(!witness.borel_stieltjes(), "{c:?}");
        match series.prove_borel(witness) {
            Err(Refusal::WitnessParameter { .. }) => {}
            other => panic!("c = {c:?}: {other:?}"),
        }
        match series.prove(witness) {
            Err(Refusal::WitnessParameter { .. }) => {}
            other => panic!("c = {c:?}: {other:?}"),
        }
        let quartic = StieltjesWitness::QuarticTop { z: c };
        match Series::from_coefficients(short_quartic(0.03125)).prove_borel(quartic) {
            Err(Refusal::WitnessParameter { .. }) => {}
            other => panic!("z = {c:?}: {other:?}"),
        }
    }
    assert!(StieltjesWitness::SechSquaredTop { c: exact(2.0) }.borel_stieltjes());
}

#[test]
fn an_empty_or_non_finite_coefficient_is_a_typed_refusal() {
    let tail = [exact(-0.25), exact(0.1875)];
    for bad in [
        Interval::EMPTY,
        Interval::new(f64::NAN, f64::NAN),
        Interval::new(1.0, f64::INFINITY),
        Interval::new(f64::NEG_INFINITY, -1.0),
    ] {
        let ended = Series::from_coefficients(vec![bad, tail[0], tail[1]]);
        assert!(ended.coefficients.is_empty());
        match ended.end {
            SeriesEnd::NotFinite { index: 0, .. } => {}
            other => panic!("{bad:?}: {other:?}"),
        }
        let middle = Series::from_coefficients(vec![Interval::ONE, bad, tail[1]]);
        assert_eq!(middle.coefficients.len(), 1);
        assert!(matches!(middle.end, SeriesEnd::NotFinite { index: 1, .. }));

        let built = Series {
            coefficients: vec![bad, tail[0], tail[1]],
            end: SeriesEnd::Supplied,
        };
        match built.bracket() {
            Err(Refusal::NotFinite { index: 0, .. }) => {}
            other => panic!("{bad:?}: {other:?}"),
        }
        match built.borel_bracket() {
            Err(Refusal::NotFinite { index: 0, .. }) => {}
            other => panic!("{bad:?}: {other:?}"),
        }
        let witness = StieltjesWitness::SechSquaredTop { c: exact(2.0) };
        match built.prove(witness) {
            Err(Refusal::NotFinite { index: 0, .. }) => {}
            other => panic!("{bad:?}: {other:?}"),
        }
        match built.prove_borel(witness) {
            Err(Refusal::NotFinite { index: 0, .. }) => {}
            other => panic!("{bad:?}: {other:?}"),
        }
        let inner = Series {
            coefficients: vec![Interval::ONE, bad, tail[1]],
            end: SeriesEnd::Supplied,
        };
        match inner.prove_borel(witness) {
            Err(Refusal::NotFinite { index: 1, .. }) => {}
            other => panic!("{bad:?}: {other:?}"),
        }
    }
}

#[test]
fn without_a_witness_the_bracket_is_conditional() {
    let series = Series::from_coefficients(eckart_series(2.0, 8));
    let bracket = series.bracket().expect("conditional bracket");
    match &bracket {
        Bracket::Conditional { hypothesis, .. } => assert_eq!(*hypothesis, Hypothesis::Stieltjes),
        Bracket::Proven { .. } => panic!("no witness was given"),
    }
    assert!(!bracket.enclosure().factor.disjoint(reference(ECKART_2)));
    match bracket.log_factor() {
        Err(Refusal::Conditional {
            hypothesis: Hypothesis::Stieltjes,
        }) => {}
        other => panic!("a conditional enclosure became a logarithm: {other:?}"),
    }
}

#[test]
fn one_correction_is_bracketed_by_its_first_two_convergents() {
    let gamma = -exact(1.0) / exact(4.0);
    let bracket = Series::from_coefficients(vec![Interval::ONE, gamma])
        .bracket()
        .expect("one-term bracket");
    let enclosure = bracket.enclosure();
    let lower = Interval::ONE / (Interval::ONE - gamma);
    assert!(!enclosure.lower.value.disjoint(lower));
    assert_eq!(enclosure.upper.value.bounds(), (1.0, 1.0));
    assert_eq!(
        (enclosure.lower.numerator, enclosure.lower.denominator),
        (0, 1)
    );
    assert_eq!(
        (enclosure.upper.numerator, enclosure.upper.denominator),
        (0, 0)
    );
}

#[test]
fn too_few_coefficients_are_refused() {
    for coefficients in [vec![], vec![Interval::ONE]] {
        let count = coefficients.len();
        match Series::from_coefficients(coefficients).bracket() {
            Err(Refusal::Order { coefficients }) => assert_eq!(coefficients, count),
            other => panic!("{count} coefficients: {other:?}"),
        }
    }
}

#[test]
fn a_coefficient_that_contains_zero_ends_the_series() {
    let series = Series::from_coefficients(vec![
        Interval::ONE,
        -exact(0.25),
        Interval::new(-1e-3, 1e-3),
        exact(0.1),
    ]);
    assert_eq!(series.coefficients.len(), 2);
    assert!(matches!(series.end, SeriesEnd::GammaSign { index: 2, .. }));
}

/// For `1 - z + c_2 z²`, `a_1 = 1` and `a_2 = c_2 - 1`.
#[test]
fn the_sign_of_each_fraction_coefficient_is_read_from_its_enclosure() {
    let straddles = vec![Interval::ONE, -Interval::ONE, Interval::new(0.9, 1.1)];
    match Series::from_coefficients(straddles).bracket() {
        Err(Refusal::Undetermined { index: 2, value }) => {
            assert!(!value.disjoint(Interval::new(-0.1, 0.1)))
        }
        other => panic!("a_2 straddles zero: {other:?}"),
    }
    let negative = vec![Interval::ONE, -Interval::ONE, exact(0.5)];
    match Series::from_coefficients(negative).bracket() {
        Err(Refusal::NotStieltjes { index: 2, value }) => {
            assert!(!value.disjoint(exact(-0.5)))
        }
        other => panic!("a_2 is -1/2: {other:?}"),
    }
    let growing = vec![Interval::ONE, exact(0.5)];
    assert!(matches!(
        Series::from_coefficients(growing).bracket(),
        Err(Refusal::NotStieltjes { index: 1, .. })
    ));
}

#[test]
fn a_witness_for_another_model_is_refused() {
    let series = Series::from_coefficients(eckart_series(2.0, 4));
    match series.prove(StieltjesWitness::SechSquaredTop { c: exact(3.0) }) {
        Err(Refusal::WitnessMismatch { index: 1, .. }) => {}
        other => panic!("c = 3 is not the c = 2 series: {other:?}"),
    }
}

fn static_jet<P: Pes>(pes: &mut P, x: f64, order: usize) -> Result<FluctuationJet, Refusal> {
    let field = JetField {
        points: &[x],
        directions: &[1.0],
        weights: &[1.0],
        d: 1,
    };
    fluctuation_jet(pes, &field, Interval::ZERO, 1.0, order)
}

fn manual(derivatives: Vec<Interval>) -> FluctuationJet {
    FluctuationJet {
        derivatives,
        epsilon: 1.0,
    }
}

fn rational(p: f64, q: f64) -> Interval {
    exact(p) / exact(q)
}

/// `J_k = k! c_k` with `J_0 = V0`, `J_2 = -4 V0 / x0²`, `J_4 = 24 V0 / x0⁴` at
/// the top of `V0 ((x / x0)² - 1)²`, `V0 = 2`, `x0² = 50`, through `order`.
fn quartic_top_jet(order: usize) -> FluctuationJet {
    let mut derivatives = vec![Interval::ZERO; order + 1];
    derivatives[0] = exact(2.0);
    derivatives[2] = rational(-4.0, 25.0);
    derivatives[4] = rational(12.0, 625.0);
    manual(derivatives)
}

/// `B_{2n}`, `n = 1..=12`, as numerator and denominator.
const BERNOULLI: [(f64, f64); 12] = [
    (1.0, 6.0),
    (-1.0, 30.0),
    (1.0, 42.0),
    (-1.0, 30.0),
    (5.0, 66.0),
    (-691.0, 2730.0),
    (7.0, 6.0),
    (-3617.0, 510.0),
    (43867.0, 798.0),
    (-174611.0, 330.0),
    (854513.0, 138.0),
    (-236364091.0, 2730.0),
];

/// `J_k = k! V0 s_k / a^k` at the top of `V0 sech²(x / a)`, from
/// `sech² u = d tanh u / du = Σ_n (2n - 1) 2^{2n} (2^{2n} - 1) B_{2n} u^{2n-2} / (2n)!`.
fn sech_squared_top_jet(barrier: f64, width: f64, order: usize) -> FluctuationJet {
    let mut derivatives = vec![Interval::ZERO; order + 1];
    for (index, (p, q)) in BERNOULLI.iter().enumerate() {
        let n = index + 1;
        let k = 2 * n - 2;
        if k > order {
            break;
        }
        let power = 2.0_f64.powi(2 * n as i32);
        let mut over = Interval::ONE;
        for m in (k + 1)..=(2 * n) {
            over *= exact(m as f64);
        }
        let s =
            exact((2 * n - 1) as f64) * exact(power) * exact(power - 1.0) * rational(*p, *q) / over;
        derivatives[k] = exact(barrier) * s / exact(width).pown(k as i32);
    }
    manual(derivatives)
}

#[test]
fn the_double_well_top_jet_is_proven_by_its_quartic() {
    let series = Series::from_jet(&quartic_top_jet(20)).expect("top series");
    assert!(
        matches!(series.end, SeriesEnd::Jet { order: 21 }),
        "{:?}",
        series.end
    );
    let closed = quartic_series(rational(1.0, 32.0), series.coefficients.len());
    assert_eq!(series.coefficients.len(), 10);
    for (n, (got, want)) in series.coefficients.iter().zip(&closed).enumerate() {
        assert!(!got.disjoint(*want), "Gamma_{n} misses its rational");
    }
    let witness = DoubleWell::new(2.0)
        .top_witness(1.0)
        .expect("quartic witness");
    let bracket = series.prove(witness).expect("proven bracket");
    show("double well top jet", &bracket);
    assert!(!bracket.enclosure().factor.disjoint(reference(QUARTIC_TOP)));
    let borel = series.prove_borel(witness).expect("proven Borel enclosure");
    show_borel("double well top jet", &borel);
    let factor = borel.enclosure().factor;
    assert!(!factor.disjoint(reference(QUARTIC_TOP)));
    assert!(factor.wid() * 50.0 < bracket.enclosure().factor.wid());
}

/// At `x = x0` the well is `V0 (4 s² + 4 s³ + s⁴)` with `s = t / x0`.
#[test]
fn the_double_well_minimum_is_not_stieltjes() {
    let x0 = exact(50.0).sqrt();
    let mut derivatives = vec![Interval::ZERO; 13];
    derivatives[2] = rational(8.0, 25.0);
    derivatives[3] = exact(48.0) / (exact(50.0) * x0);
    derivatives[4] = rational(12.0, 625.0);
    let series = Series::from_jet(&manual(derivatives)).expect("well series");
    match series.bracket() {
        Err(Refusal::NotStieltjes { index: 1, value }) => assert!(value.sup() < 0.0),
        other => panic!("Gamma_1 > 0 at a quartic minimum: {other:?}"),
    }
}

#[test]
fn the_eckart_top_jets_are_proven_by_their_sech_squared() {
    for (barrier, width, sum) in [(2.0, 1.3, ECKART_2), (12.0, 0.7, ECKART_12)] {
        let pes = Eckart {
            barrier,
            width,
            mass: 1.0,
        };
        let series =
            Series::from_jet(&sech_squared_top_jet(barrier, width, 22)).expect("top series");
        assert!(
            matches!(series.end, SeriesEnd::Jet { order: 23 }),
            "{:?}",
            series.end
        );
        let closed = eckart_series(barrier, series.coefficients.len());
        for (n, (got, want)) in series.coefficients.iter().zip(&closed).enumerate() {
            assert!(
                !got.disjoint(*want),
                "c = {barrier}: Gamma_{n} misses its rational"
            );
        }
        let bracket = series
            .prove(pes.top_witness(1.0).expect("sech² witness"))
            .expect("proven bracket");
        show(&format!("Eckart top jet c = {barrier}"), &bracket);
        assert!(!bracket.enclosure().factor.disjoint(reference(sum)));
        let borel = series
            .prove_borel(pes.top_witness(1.0).expect("sech² witness"))
            .expect("proven Borel enclosure");
        show_borel(&format!("Eckart top jet c = {barrier}"), &borel);
        let factor = borel.enclosure().factor;
        assert!(!factor.disjoint(reference(sum)));
        assert!(factor.wid() < bracket.enclosure().factor.wid());
    }
}

/// The analytic surfaces carry no Taylor arithmetic of their own; their
/// jets come from `rgpot_core::taylor` once a release with it is pinned.
#[test]
fn the_analytic_surfaces_refuse_their_jets() {
    let no_jet = |got: Result<FluctuationJet, Refusal>| {
        matches!(got, Err(Refusal::Jet(TaylorRefusal::NoJet)))
    };
    assert!(no_jet(static_jet(&mut DoubleWell::new(2.0), 0.0, 4)));
    let mut eckart = Eckart {
        barrier: 2.0,
        width: 1.3,
        mass: 1.0,
    };
    assert!(no_jet(static_jet(&mut eckart, 0.0, 4)));
    let field = JetField {
        points: &[0.0, 0.0],
        directions: &[1.0, 0.0],
        weights: &[1.0],
        d: 2,
    };
    let coupled = fluctuation_jet(&mut CoupledWell::new(1.0), &field, Interval::ZERO, 1.0, 4);
    assert!(no_jet(coupled));
}

/// `Γ_1, Γ_2, Γ_3` of the six-jet in closed form, with `J_7 = J_8 = 0`.
#[test]
fn the_gaussian_moments_give_the_closed_rationals() {
    let (lam, nu, mu, p5, p6) = (
        rational(3.0, 2.0),
        rational(2.0, 5.0),
        rational(7.0, 3.0),
        rational(-1.0, 4.0),
        rational(5.0, 7.0),
    );
    let jet = manual(vec![
        Interval::ZERO,
        Interval::ZERO,
        lam,
        nu,
        mu,
        p5,
        p6,
        Interval::ZERO,
        Interval::ZERO,
    ]);
    let series = Series::from_jet(&jet).expect("series");
    assert!(
        matches!(series.end, SeriesEnd::Jet { order: 9 }),
        "{:?}",
        series.end
    );
    let c = |v: f64| exact(v);
    let g1 = (c(5.0) * nu.sqr() - c(3.0) * lam * mu) / (c(24.0) * lam.pown(3));
    let g2 = (-c(24.0) * lam.pown(3) * p6
        + c(105.0) * lam.sqr() * mu.sqr()
        + c(168.0) * lam.sqr() * nu * p5
        - c(630.0) * lam * mu * nu.sqr()
        + c(385.0) * nu.pown(4))
        / (c(1152.0) * lam.pown(6));
    let g3 = c(7.0)
        * (c(3240.0) * lam.pown(4) * mu * p6 + c(1944.0) * lam.pown(4) * p5.sqr()
            - c(7425.0) * lam.pown(3) * mu.pown(3)
            - c(35640.0) * lam.pown(3) * mu * nu * p5
            - c(11880.0) * lam.pown(3) * nu.sqr() * p6
            + c(96525.0) * lam.sqr() * mu.sqr() * nu.sqr()
            + c(51480.0) * lam.sqr() * nu.pown(3) * p5
            - c(160875.0) * lam * mu * nu.pown(4)
            + c(60775.0) * nu.pown(6))
        / (c(414720.0) * lam.pown(9));
    assert_eq!(series.coefficients.len(), 4);
    for (n, want) in [(1, g1), (2, g2), (3, g3)] {
        assert!(
            !series.coefficients[n].disjoint(want),
            "Gamma_{n} misses its closed form"
        );
    }
}

#[test]
fn an_order_whose_enclosure_contains_zero_ends_the_series() {
    let straddle = Interval::new(-1e-3, 1e-3);
    let jet = manual(vec![
        Interval::ZERO,
        Interval::ZERO,
        -Interval::ONE,
        straddle,
    ]);
    let series = Series::from_jet(&jet).expect("series");
    assert_eq!(series.coefficients.len(), 1);
    assert!(matches!(series.end, SeriesEnd::JetSign { order: 3, .. }));

    let jet = manual(vec![
        Interval::ZERO,
        Interval::ZERO,
        -Interval::ONE,
        Interval::ZERO,
        Interval::ONE,
        straddle,
        Interval::ONE,
    ]);
    let series = Series::from_jet(&jet).expect("series");
    assert_eq!(series.coefficients.len(), 2);
    assert!(matches!(series.end, SeriesEnd::JetSign { order: 5, .. }));

    let harmonic = manual(vec![
        Interval::ZERO,
        Interval::ZERO,
        Interval::ONE,
        Interval::ZERO,
        Interval::ZERO,
    ]);
    let series = Series::from_jet(&harmonic).expect("series");
    match series.end {
        SeriesEnd::GammaSign { index: 1, value } => assert_eq!(value.bounds(), (0.0, 0.0)),
        other => panic!("a harmonic jet has Gamma_1 = 0: {other:?}"),
    }
    assert!(matches!(
        series.bracket(),
        Err(Refusal::Order { coefficients: 1 })
    ));
}

/// `V = q⁴`: no curvature at the origin.
struct Flat;

/// A surface with energies and nothing else.
struct Opaque;

impl Pes for Flat {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
        PesDeriv {
            energy: xs.iter().take(n_geom).map(|x| x.powi(4)).collect(),
            gradient: None,
            hessian: None,
        }
    }

    fn taylor_jet(
        &mut self,
        x: &[f64],
        v: &[f64],
        order: usize,
    ) -> Result<Vec<Interval>, TaylorRefusal> {
        let (x, v) = (exact(x[0]), exact(v[0]));
        let mut c = vec![Interval::ZERO; order + 1];
        for (k, binomial) in [1.0, 4.0, 6.0, 4.0, 1.0].iter().enumerate().take(order + 1) {
            c[k] = exact(*binomial) * x.pown(4 - k as i32) * v.pown(k as i32);
        }
        Ok(c)
    }
}

impl Pes for Opaque {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
        PesDeriv {
            energy: xs.iter().take(n_geom).map(|x| x * x).collect(),
            gradient: None,
            hessian: None,
        }
    }
}

#[test]
fn no_curvature_and_no_jet_are_typed_refusals() {
    let jet = static_jet(&mut Flat, 0.0, 8).expect("flat jet");
    assert!(matches!(
        Series::from_jet(&jet),
        Err(Refusal::Curvature { .. })
    ));
    assert!(matches!(
        static_jet(&mut Opaque, 0.0, 8),
        Err(Refusal::Jet(TaylorRefusal::NoJet))
    ));
}
