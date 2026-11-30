use std::f64::consts::PI;
use std::process::Command;

const GAMMA: f64 = 12.0;

/// Exact ln κ at γ = 12, β = 1.2 β_c from `certify/certify_anharm.py`
/// (`exact_row`, mpmath, 40 digits).
const EXACT_LN_KAPPA: f64 = 2.700202036766653;

fn field(row: &serde_json::Value, name: &str) -> f64 {
    row[name]
        .as_f64()
        .unwrap_or_else(|| panic!("row has no numeric field {name}: {row}"))
}

/// The printed order-ħ numbers against independent mpmath literals (40 digits,
/// the referee's working precision). `gamma1` is π²/(4γ). `ln_instanton` is
/// ln(2 sqrt(π γ/b)) + γ(b−1)²/b. The cumulant and linear columns add Γ₁ and
/// ln(1+Γ₁). Each absolute bar and each relative bar is explicit. The gap
/// bars are that estimate's distance to [`EXACT_LN_KAPPA`].
#[test]
fn eckart_rows_match_the_mpmath_referee() {
    let output = Command::new(env!("CARGO_BIN_EXE_si-anharm-table"))
        .args(["--case", "eckart", "--gamma", "12", "--b", "1.2"])
        .output()
        .expect("run si-anharm-table");
    assert!(
        output.status.success(),
        "si-anharm-table failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).expect("utf-8 rows");
    let rows: Vec<serde_json::Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).expect("each line is one JSON row"))
        .collect();
    assert_eq!(rows.len(), 1, "one row per period ratio, got:\n{text}");

    let beta_c = 2.0 * PI * PI / GAMMA;
    for (row, b) in rows.iter().zip([1.2]) {
        assert_eq!(row["case"], "eckart");
        assert_eq!(field(row, "b"), b);
        let beta = b * beta_c;
        assert_eq!(field(row, "beta"), beta);
        assert!(row["seed_b_orbit"].is_null() && row["seed_b_family"].is_null());

        // name, mpmath estimate, abs bar, rel bar, gap abs, gap rel
        let estimates = [
            (
                "ln_instanton",
                2.8168046699816682e0,
                1e-8,
                1e-8,
                1.1660265e-1,
                4.3183e-2,
            ),
            (
                "ln_cumulant",
                3.0224214283376965e0,
                2e-8,
                1e-8,
                3.2221942e-1,
                1.193317e-1,
            ),
            (
                "ln_linear",
                3.003795938643233e0,
                2e-8,
                1e-8,
                3.0359393e-1,
                1.124339e-1,
            ),
        ];
        for (name, estimate, abs_bar, rel_bar, gap_abs, gap_rel) in estimates {
            let got = field(row, name);
            let err = (got - estimate).abs();
            assert!(
                err <= abs_bar,
                "{name} at b = {b}: row {got:e}, mpmath {estimate:e}, abs {err:e} bar {abs_bar:e}"
            );
            assert!(
                err <= rel_bar * estimate.abs(),
                "{name} at b = {b}: row {got:e}, mpmath {estimate:e}, rel {err:e}"
            );
            let gap = (got - EXACT_LN_KAPPA).abs();
            assert!(
                gap <= gap_abs,
                "{name} at b = {b}: gap {gap:e} to certify/certify_anharm.py exceeds {gap_abs:e}"
            );
            assert!(
                gap <= gap_rel * EXACT_LN_KAPPA.abs(),
                "{name} at b = {b}: relative gap {gap:e} to certify/certify_anharm.py"
            );
        }

        let gamma1 = field(row, "gamma1");
        let gamma1_exact = 2.056_167_583_560_283e-1;
        let gamma1_err = (gamma1 - gamma1_exact).abs();
        assert!(
            gamma1_err <= 1e-8,
            "gamma1 at b = {b}: row {gamma1:e}, mpmath {gamma1_exact:e}"
        );
        assert!(
            gamma1_err <= 5e-8 * gamma1_exact.abs(),
            "gamma1 at b = {b}: relative err {gamma1_err:e}"
        );

        // `LN_KAPPA_CERTIFICATION_BAR` in certify/certify_anharm.py.
        let bar_numeric = field(row, "bar_numeric");
        let certification_bar = 1e-4;
        assert!(
            bar_numeric.is_finite() && bar_numeric >= 0.0 && bar_numeric <= certification_bar,
            "bar_numeric at b = {b}: {bar_numeric:e}"
        );
        assert!(row["uniform"].is_object());
    }
}

/// A NaN or infinite argument is refused with a typed value error before any
/// row is written, so no bare `NaN` or `inf` reaches the JSON lines.
#[test]
fn a_non_finite_number_argument_is_refused_before_any_row() {
    for (flag, text) in [
        ("--gamma", "NaN"),
        ("--gamma", "inf"),
        ("--b", "1.2,-inf"),
        ("--b", "nan"),
        ("--seed-b", "infinity"),
    ] {
        let mut args = vec!["--case", "eckart", "--gamma", "12", "--b", "1.2"];
        match args.iter().position(|a| *a == flag) {
            Some(i) => args[i + 1] = text,
            None => args.extend([flag, text]),
        }
        let output = Command::new(env!("CARGO_BIN_EXE_si-anharm-table"))
            .args(&args)
            .output()
            .expect("run si-anharm-table");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{flag} {text} accepted");
        assert!(output.stdout.is_empty(), "{flag} {text} wrote rows");
        assert!(
            stderr.contains(&format!("Value(\"{flag} is not finite")),
            "{flag} {text}: {stderr}"
        );
    }
}
