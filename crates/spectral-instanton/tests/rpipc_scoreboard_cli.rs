//! End-to-end CLI coverage for `si-rpipc-scoreboard`: argument validation,
//! the full eckart/proton success paths, and the asymmetric refusal path.
//! These exercise the CLI driver functions (`argument`, `required`,
//! `parse_list`, `run_ladder`, `rungs_text`, `eckart`, `asymmetric`,
//! `proton`, `write`, `run`) that the binary's own unit tests cannot reach
//! without spawning it.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(name: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "si-rpipc-scoreboard-cli-{name}-{}-{nonce}",
        std::process::id()
    ))
}

const SYMMETRIC_HEADER: &str =
    "# T/Tc\tb\texact_ln_kappa\tquadrature_gap\tanalytic_rpi\tanalytic_rpipc\tanalytic_rpipc_cumulant\n";

/// A minimal, real exact log: the committed 50-digit row for `T/Tc = 0.8`
/// from `certify/rpipc_eckart_exact.py`'s own output, plus the asymmetric
/// rate it also certifies.
fn write_exact_fixture(out_dir: &Path) -> PathBuf {
    let text = format!(
        "# symmetric Eckart gamma=12\n{SYMMETRIC_HEADER}0.8\t1.25\t2.956450045676326394877898\t0.0\t2.9963936727215406737\t3.1833849413831054028\t3.2020104310775689783\nasymmetric_exact_rate\t4.0561066349143682534e-8\trelative_quadrature_gap\t8.55e-14\n"
    );
    let path = out_dir.join("exact.log");
    fs::write(&path, text).expect("write exact fixture");
    path
}

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_si-rpipc-scoreboard"))
        .args(args)
        .env("RUST_MIN_STACK", "268435456")
        .env("OPENBLAS_NUM_THREADS", "1")
        .output()
        .expect("run si-rpipc-scoreboard")
}

fn field(row: &str, index: usize) -> &str {
    row.split('\t')
        .nth(index)
        .unwrap_or_else(|| panic!("row has no field {index}: {row}"))
}

fn assert_close(label: &str, text: &str, expected: f64, tol: f64) {
    let actual: f64 = text
        .parse()
        .unwrap_or_else(|_| panic!("{label}: not a float: {text}"));
    assert!(
        (actual - expected).abs() < tol,
        "{label}: {actual} vs expected {expected} (tol {tol})"
    );
}

// --- argument / required / parse_list / target validation -----------------

#[test]
fn missing_out_dir_is_refused() {
    let output = run(&["--exact", "/nonexistent", "--ratios", "0.8"]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("--out-dir is required"), "stderr: {stderr}");
}

#[test]
fn missing_exact_is_refused() {
    let dir = temp_dir("missing-exact");
    let output = run(&["--out-dir", dir.to_str().unwrap()]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("--exact is required"), "stderr: {stderr}");
}

#[test]
fn malformed_ratios_entry_is_refused() {
    let dir = temp_dir("bad-ratios");
    fs::create_dir_all(&dir).expect("mkdir");
    let exact = write_exact_fixture(&dir);
    let output = run(&[
        "--out-dir",
        dir.to_str().unwrap(),
        "--exact",
        exact.to_str().unwrap(),
        "--ratios",
        "0.8,xyzzy",
        "--planes",
        "0.5",
        "--proton-temperatures",
        "150",
        "--eckart-target",
        "1e-2",
        "--asymmetric-target",
        "1e-2",
        "--proton-target",
        "1e-2",
        "--max-dense",
        "256",
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--ratios has a malformed entry"),
        "stderr: {stderr}"
    );
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn non_finite_ratios_entry_is_refused() {
    let dir = temp_dir("nonfinite-ratios");
    fs::create_dir_all(&dir).expect("mkdir");
    let exact = write_exact_fixture(&dir);
    let output = run(&[
        "--out-dir",
        dir.to_str().unwrap(),
        "--exact",
        exact.to_str().unwrap(),
        "--ratios",
        "nan",
        "--planes",
        "0.5",
        "--proton-temperatures",
        "150",
        "--eckart-target",
        "1e-2",
        "--asymmetric-target",
        "1e-2",
        "--proton-target",
        "1e-2",
        "--max-dense",
        "256",
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--ratios has a non-finite entry"),
        "stderr: {stderr}"
    );
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn non_positive_eckart_target_is_refused() {
    let dir = temp_dir("bad-target");
    fs::create_dir_all(&dir).expect("mkdir");
    let exact = write_exact_fixture(&dir);
    for bad in ["0", "-1", "nan"] {
        let output = run(&[
            "--out-dir",
            dir.to_str().unwrap(),
            "--exact",
            exact.to_str().unwrap(),
            "--ratios",
            "0.8",
            "--planes",
            "0.5",
            "--proton-temperatures",
            "150",
            "--eckart-target",
            bad,
            "--asymmetric-target",
            "1e-2",
            "--proton-target",
            "1e-2",
            "--max-dense",
            "256",
        ]);
        assert!(!output.status.success(), "target={bad}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("--eckart-target must be positive"),
            "target={bad} stderr: {stderr}"
        );
    }
    fs::remove_dir_all(&dir).ok();
}

// --- full success / refusal paths through eckart/asymmetric/proton --------

/// The shared fast fixture: a single eckart ratio that reaches `ok` in
/// milliseconds, a single asymmetric plane that is genuinely and
/// deterministically refused (its hardcoded barrier/asymptote/width never
/// let any plane converge, matching the production run's own behaviour
/// across every plane it uses), and a single proton temperature that
/// reaches `ok` once given enough `--max-dense` headroom.
fn fast_args<'a>(dir: &'a str, exact: &'a str) -> Vec<&'a str> {
    vec![
        "--out-dir",
        dir,
        "--exact",
        exact,
        "--ratios",
        "0.8",
        "--planes",
        "0.5",
        "--proton-temperatures",
        "150",
        "--eckart-target",
        "1e-2",
        "--asymmetric-target",
        "1e-2",
        "--proton-target",
        "2e-4",
        "--max-dense",
        "2048",
    ]
}

#[test]
fn eckart_row_reaches_ok_with_exact_output_values() {
    let dir = temp_dir("eckart-ok");
    fs::create_dir_all(&dir).expect("mkdir");
    let exact = write_exact_fixture(&dir);
    let dir_s = dir.to_str().unwrap().to_string();
    let exact_s = exact.to_str().unwrap().to_string();
    let output = run(&fast_args(&dir_s, &exact_s));
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let table = fs::read_to_string(dir.join("eckart_table.tsv")).expect("eckart table");
    let row = table
        .lines()
        .find(|l| l.starts_with("0.8\t"))
        .expect("eckart row");
    assert_eq!(field(row, 16), "ok");
    assert_close("RPI", field(row, 2), 2.9963797999, 1.0e-9);
    assert_close("RPI_analytic", field(row, 4), 2.9963936727, 1.0e-9);
    assert_close("RPIPC_linear", field(row, 5), 3.1834162417, 1.0e-9);
    assert_close("RPIPC_cumulant", field(row, 7), 3.2020510210, 1.0e-9);
    assert_close("hbar_gamma1", field(row, 9), 0.2056712211, 1.0e-9);
    assert_eq!(field(row, 14), "8,16,32,64");

    let ladder = fs::read_to_string(dir.join("eckart_ladder.tsv")).expect("eckart ladder");
    assert!(
        ladder.lines().count() >= 5,
        "ladder has a header plus 4 rungs"
    );
    assert!(ladder.contains("eckart_0.8\t64\t32\t"));

    fs::remove_dir_all(&dir).ok();
}

#[test]
fn asymmetric_plane_is_refused_with_exact_diagnostics() {
    let dir = temp_dir("asym-refused");
    fs::create_dir_all(&dir).expect("mkdir");
    let exact = write_exact_fixture(&dir);
    let dir_s = dir.to_str().unwrap().to_string();
    let exact_s = exact.to_str().unwrap().to_string();
    let output = run(&fast_args(&dir_s, &exact_s));
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let table = fs::read_to_string(dir.join("asymmetric_table.tsv")).expect("asymmetric table");
    let row = table
        .lines()
        .find(|l| l.starts_with("0.5\t"))
        .expect("asymmetric row");
    assert_eq!(field(row, 1), "refused");
    assert_eq!(
        field(row, 14),
        "rpipc_refusal:ladder_unconverged:beads=1664:lead_ratio=2.575e-1:gamma_ratio=2.159e0"
    );

    let ladder = fs::read_to_string(dir.join("asymmetric_ladder.tsv")).expect("asymmetric ladder");
    // The refusal is reached only after doubling through every rung up to
    // 1664 beads, so every intermediate rung's own arithmetic (plane,
    // beta = 4 pi, the dividing-surface setup) is exercised on the way.
    for beads in ["26", "52", "104", "208", "416", "832", "1664"] {
        assert!(
            ladder.contains(&format!("asym_0.5\t{beads}\t")),
            "missing rung {beads} in:\n{ladder}"
        );
    }

    // `lead` (field 4) is `terms.ln_flux + lead_offset`, with
    // `lead_offset = 0.5 * ln(2 pi beta)` at beta = 4 pi; pin its value at
    // the final rung to exercise that offset arithmetic directly, not just
    // the rung count.
    let final_row = ladder
        .lines()
        .find(|l| l.starts_with("asym_0.5\t1664\t"))
        .expect("final asymmetric rung");
    assert_close(
        "asym lead(1664)",
        field(final_row, 4),
        -17.119312600253,
        1.0e-6,
    );

    fs::remove_dir_all(&dir).ok();
}

#[test]
fn proton_row_reaches_ok_with_exact_output_values() {
    let dir = temp_dir("proton-ok");
    fs::create_dir_all(&dir).expect("mkdir");
    let exact = write_exact_fixture(&dir);
    let dir_s = dir.to_str().unwrap().to_string();
    let exact_s = exact.to_str().unwrap().to_string();
    let output = run(&fast_args(&dir_s, &exact_s));
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let table = fs::read_to_string(dir.join("proton_table.tsv")).expect("proton table");
    let row = table
        .lines()
        .find(|l| l.starts_with("150\t"))
        .expect("proton row");
    assert_eq!(field(row, 15), "ok");
    assert_close("referee", field(row, 1), 1114.3970945220, 1.0e-6);
    assert_close("cold_spectral", field(row, 2), 1114.3970944027, 1.0e-6);
    assert_close("RPI", field(row, 3), 1114.3970963979, 1.0e-6);
    assert_close("RPI_minus_referee", field(row, 5), 1.876e-6, 1.0e-8);
    assert_close("RPIPC_linear", field(row, 6), 1114.4111694171, 1.0e-6);
    assert_close("RPIPC_cumulant", field(row, 8), 1114.4112689082, 1.0e-6);
    assert_close("hbar_gamma1", field(row, 10), 0.01417251, 1.0e-6);
    assert_close("Gr_sum", field(row, 12), 3.378729e-2, 1.0e-6);
    assert_eq!(field(row, 13), "68,136,272,544");

    let ladder = fs::read_to_string(dir.join("proton_ladder.tsv")).expect("proton ladder");
    for beads in ["68", "136", "272", "544"] {
        assert!(
            ladder.contains(&format!("proton_150\t{beads}\t")),
            "missing rung {beads} in:\n{ladder}"
        );
    }

    // `lead` (field 4) is `terms.ln_flux + lead_offset` with
    // `lead_offset = -tst`; pin its value at the final rung so the sign of
    // that offset is exercised, not just the rung count.
    let final_row = ladder
        .lines()
        .find(|l| l.starts_with("proton_150\t544\t"))
        .expect("final proton rung");
    assert_close(
        "proton lead(544)",
        field(final_row, 4),
        1114.441196242603,
        1.0e-6,
    );

    fs::remove_dir_all(&dir).ok();
}

#[test]
fn unknown_proton_referee_temperature_is_refused() {
    let dir = temp_dir("proton-bad-temp");
    fs::create_dir_all(&dir).expect("mkdir");
    let exact = write_exact_fixture(&dir);
    let output = run(&[
        "--out-dir",
        dir.to_str().unwrap(),
        "--exact",
        exact.to_str().unwrap(),
        "--ratios",
        "0.8",
        "--planes",
        "0.5",
        "--proton-temperatures",
        "151",
        "--eckart-target",
        "1e-2",
        "--asymmetric-target",
        "1e-2",
        "--proton-target",
        "1e-2",
        "--max-dense",
        "256",
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("no proton referee at 151 K"),
        "stderr: {stderr}"
    );
    fs::remove_dir_all(&dir).ok();
}
