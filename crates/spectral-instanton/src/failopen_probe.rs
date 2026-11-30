//! Counterexamples that used to come back as `Ok` with a non-finite value.

use crate::error::SiError;
use crate::factorized::{Factorization, FactorizationRefusal, FactorizedRing};
use crate::pes::{Pes, PesDeriv};

struct Flat {
    energy: f64,
}

impl Pes for Flat {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, _n_dof: usize, deriv: u8) -> PesDeriv {
        PesDeriv {
            energy: vec![self.energy; n_geom],
            gradient: if deriv >= 1 {
                Some(vec![f64::NAN; xs.len()])
            } else {
                None
            },
            hessian: None,
        }
    }
}

fn ring(beta: f64, positions: Vec<f64>) -> FactorizedRing {
    FactorizedRing {
        beads: 1,
        dof: 1,
        beta,
        masses: vec![1.0],
        positions,
        factorization: Factorization::Primitive,
    }
}

fn refusal(result: Result<impl std::fmt::Debug, SiError>) -> String {
    match result {
        Ok(value) => panic!("expected a refusal, got {value:?}"),
        Err(SiError::Runtime(message) | SiError::Value(message)) => message,
        Err(other) => panic!("expected a typed refusal, got {other}"),
    }
}

#[test]
fn counterexamples_refuse_a_non_finite_rate() {
    let (mild_raw, mild_slope) =
        crate::detprime::matsubara_raw(&[1.0], 2.0, 0).expect("mild Matsubara");
    assert_eq!(mild_raw.to_bits(), 0xbfeb_58c5_e041_c25e);
    assert_eq!(mild_slope.to_bits(), 0x3fe5_0231_499b_6b1d);
    let (stiff_raw, stiff_slope) =
        crate::detprime::matsubara_raw(&[1.0], 2000.0, 0).expect("stiff Matsubara");
    assert_eq!(stiff_raw.to_bits(), 0xc08f_4000_0000_0001);
    assert_eq!(stiff_slope.to_bits(), 0x407f_4000_0000_0000);
    let (wide_raw, wide_slope) =
        crate::detprime::matsubara_raw(&[f64::MAX], 2.0, 0).expect("widest eigenvalue");
    assert_eq!(wide_raw.to_bits(), 0xdfefffff_ffffffff);
    assert_eq!(wide_slope.to_bits(), 0x1fe0_0000_0000_0001);
    let (empty_raw, empty_slope) =
        crate::detprime::matsubara_raw(&[], 2.0, 0).expect("empty spectrum");
    assert_eq!(empty_raw.to_bits(), (-0.0_f64).to_bits());
    assert_eq!(empty_slope.to_bits(), 0.0_f64.to_bits());

    let refused = [
        ("infinite period", vec![1.0], f64::INFINITY),
        ("empty period", vec![], 0.0),
        ("infinite eigenvalue", vec![f64::INFINITY], 2.0),
    ];
    for (label, eigenvalues, beta) in refused {
        let message = refusal(crate::detprime::matsubara_raw(&eigenvalues, beta, 0));
        assert!(
            message.contains("not finite") || message.contains("not positive"),
            "{label}: {message}"
        );
    }

    let penetration = crate::eckart_penetration(1.0, 1.0, 1.0, 2.0).expect("penetration");
    assert_eq!(penetration.to_bits(), 0x3fe1_c583_1add_62e4);
    let max_b = crate::eckart_penetration(1.0, 1.0, 1.0, f64::MAX).expect("large b");
    assert_eq!(max_b.to_bits(), 0xc076_2560_3d6c_cb3e);
    let message = refusal(crate::eckart_penetration(1.0, 1.0, 1.0, f64::INFINITY));
    assert!(message.contains("not finite"), "{message}");

    for (label, b, action_bits, kinetic_bits, rate_bits) in [
        (
            "b = 1.5",
            1.5,
            0xbfe7_b204_23d1_d930_u64,
            0x4007_b204_23d1_d930,
            0x4001_9e63_7e6b_3882,
        ),
        (
            "b = 3",
            3.0,
            0xc017_b204_23d1_d930,
            0x4017_b204_23d1_d930,
            0x401e_edd9_8e7c_ddea,
        ),
        (
            "b = 1e10",
            1.0e10,
            0xc224_b054_4579_6553,
            0x4021_c583_1ad5_c0e4,
            0x4224_b054_457d_6b0a,
        ),
        (
            "b = 1e200",
            1.0e200,
            0xe997_3793_0e6a_8d35,
            0x4021_c583_1add_62e4,
            0x6997_3793_0e6a_8d35,
        ),
    ] {
        let (action, kinetic) = crate::gamma2::eckart_orbit(1.0, 1.0, 1.0, b).expect(label);
        assert_eq!(action.to_bits(), action_bits, "{label} action {action:?}");
        assert_eq!(
            kinetic.to_bits(),
            kinetic_bits,
            "{label} kinetic {kinetic:?}"
        );
        let rate = crate::gamma2::eckart_semiclassical(1.0, 1.0, 1.0, b).expect(label);
        assert_eq!(rate.to_bits(), rate_bits, "{label} rate {rate:?}");
    }
    for (label, b) in [("infinite b", f64::INFINITY), ("maximum b", f64::MAX)] {
        let message = refusal(crate::gamma2::eckart_orbit(1.0, 1.0, 1.0, b).map(|_| ()));
        assert!(message.contains("not finite"), "{label}: {message}");
        let message = refusal(crate::gamma2::eckart_semiclassical(1.0, 1.0, 1.0, b));
        assert!(message.contains("not finite"), "{label}: {message}");
    }

    let mut flat = Flat { energy: 0.0 };
    let finite_action = ring(1.0, vec![0.0]).action(&mut flat, 0.0).expect("action");
    assert_eq!(finite_action.to_bits(), 0.0_f64.to_bits());
    flat.energy = 2.0;
    let scaled = ring(f64::MAX, vec![0.0])
        .action(&mut Flat { energy: 0.0 }, 0.0)
        .expect("cancelled potential");
    assert_eq!(scaled.to_bits(), 0.0_f64.to_bits());
    let trace =
        crate::harmonic_factorized_log_q(1.0, 1.0, 4, Factorization::Primitive).expect("trace");
    assert_eq!(trace.to_bits(), 0xbfa3_b962_9d5b_9a00);
    let extrapolated = crate::richardson_in_beads(1.0, 1.25, 2).expect("richardson");
    assert_eq!(extrapolated.to_bits(), 0x3ff5_5555_5555_5555);

    let mut nan_energy = Flat { energy: f64::NAN };
    let cases: [(&str, Result<f64, FactorizationRefusal>); 7] = [
        (
            "NaN energy",
            ring(1.0, vec![0.0]).action(&mut nan_energy, 0.0),
        ),
        (
            "overflowing period",
            ring(f64::MAX, vec![0.0]).action(&mut flat, 0.0),
        ),
        (
            "NaN coordinate",
            ring(1.0, vec![f64::NAN]).action(&mut flat, 0.0),
        ),
        (
            "NaN Richardson",
            crate::richardson_in_beads(f64::NAN, 1.0, 2),
        ),
        (
            "infinite Richardson",
            crate::richardson_in_beads(f64::INFINITY, 1.0, 2),
        ),
        (
            "zero period trace",
            crate::harmonic_factorized_log_q(1.0, 0.0, 4, Factorization::Primitive),
        ),
        (
            "zero frequency",
            crate::harmonic_factorized_log_q(0.0, 1.0, 4, Factorization::Primitive),
        ),
    ];
    for (label, result) in cases {
        assert!(
            matches!(result, Err(FactorizationRefusal::NonFinite)),
            "{label}: {result:?}"
        );
    }
    assert!(matches!(
        ring(1.0, vec![0.0]).gradient(&mut flat),
        Err(FactorizationRefusal::NonFinite)
    ));
}
