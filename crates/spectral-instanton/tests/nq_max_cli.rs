//! `si-gpridge-cpmd --nq-max` is read before any work starts.
//!
//! A node ceiling of zero admits no shooting grid. The binary refuses it at
//! parse time with exit code 2, before it creates the output directory, reads
//! the saddle or opens an engine.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn scratch(name: &str) -> PathBuf {
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("nq_max_cli_{name}"));
    let _ = std::fs::remove_dir_all(&root);
    root
}

fn run_with_nq_max(ceiling: &str, out: &Path) -> Output {
    let missing = out.parent().expect("scratch parent").join("absent");
    Command::new(env!("CARGO_BIN_EXE_si-gpridge-cpmd"))
        .args(["--nq-max", ceiling])
        .arg("--capi")
        .arg(missing.join("libgpr_optim.so"))
        .arg("--saddle")
        .arg(missing.join("saddle.con"))
        .arg("--out")
        .arg(out)
        .output()
        .expect("spawn si-gpridge-cpmd")
}

#[test]
fn zero_node_ceiling_is_refused_at_parse_time() {
    let out = scratch("zero").join("out");
    let output = run_with_nq_max("0", &out);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "stderr: {stderr}");
    assert_eq!(
        stderr,
        "--nq-max must be at least 1: a zero node ceiling admits no grid\n"
    );
    assert!(
        !out.exists(),
        "the refusal came after the output directory was created"
    );
}

#[test]
fn positive_node_ceiling_passes_the_parse() {
    let out = scratch("one").join("out");
    let output = run_with_nq_max("1", &out);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains("--nq-max"),
        "a positive ceiling was refused by the parse: {stderr}"
    );
    assert!(
        out.exists(),
        "a positive ceiling stopped before the output directory: {stderr}"
    );
}

#[test]
fn missing_nq_max_value_prints_the_parse_message() {
    let output = Command::new(env!("CARGO_BIN_EXE_si-gpridge-cpmd"))
        .arg("--nq-max")
        .output()
        .expect("spawn si-gpridge-cpmd");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "{stderr}");
    assert_eq!(stderr, "--nq-max requires a whole-number node ceiling\n");
}

#[test]
#[cfg_attr(
    not(feature = "cbe-surface"),
    ignore = "needs the H + CH4 surface: build with --features cbe-surface"
)]
fn cbe_with_nq_max_one_is_the_ceiling_refusal() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let output = Command::new(env!("CARGO_BIN_EXE_si-gpridge-cpmd"))
        .arg("--cbe")
        .arg(spectral_instanton::locate_cbe_library().expect("libcbe"))
        .arg("--saddle")
        .arg(root.join("testdata/cbe_saddle_x.f64"))
        .args(["--nq-max", "1"])
        .output()
        .expect("spawn si-gpridge-cpmd --cbe");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_ne!(output.status.code(), Some(101), "{stderr}");
    assert!(
        !stderr.contains("panicked"),
        "the ceiling refusal panicked: {stderr}"
    );
    assert_eq!(output.status.code(), Some(2), "{stderr}");
    let line = stderr
        .lines()
        .find(|line| line.starts_with("hill_grid_ceiling:requested="))
        .unwrap_or_else(|| panic!("missing ceiling refusal: {stderr}"));
    let requested: usize = line
        .strip_prefix("hill_grid_ceiling:requested=")
        .and_then(|rest| rest.strip_suffix(":ceiling=1"))
        .and_then(|count| count.parse().ok())
        .unwrap_or_else(|| panic!("unparsed ceiling refusal: {line}"));
    assert!(requested > 1, "{line}");
}

#[test]
fn non_numeric_node_ceiling_is_refused_at_parse_time() {
    let out = scratch("text").join("out");
    let output = run_with_nq_max("many", &out);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "stderr: {stderr}");
    assert_eq!(stderr, "--nq-max is not a whole number\n");
    assert!(!out.exists());
}
