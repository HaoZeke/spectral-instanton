//! A hand-parsed binary refuses a flag it does not read, with exit status 2,
//! before it does any work. A misspelt flag used to run the default instead.

use std::process::{Command, Output};

fn run(binary: &str, args: &[&str]) -> Output {
    Command::new(binary)
        .args(args)
        .output()
        .unwrap_or_else(|error| panic!("run {binary}: {error}"))
}

fn assert_refused(output: &Output, flag: &str) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "stderr: {stderr}");
    assert!(output.stdout.is_empty(), "stdout was written");
    assert!(
        stderr.contains(&format!("unknown flag {flag}")),
        "stderr: {stderr}"
    );
}

#[test]
fn quantum_eckart_refuses_a_misspelt_flag() {
    let output = run(
        env!("CARGO_BIN_EXE_si-quantum-eckart"),
        &["--temperature", "300"],
    );
    assert_refused(&output, "--temperature");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("--temperatures"), "stderr: {stderr}");
}

#[test]
fn uniform_crossover_takes_no_flags() {
    let output = run(
        env!("CARGO_BIN_EXE_si-uniform-crossover"),
        &["--ratio", "0.9"],
    );
    assert_refused(&output, "--ratio");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("takes no flags"), "stderr: {stderr}");
}

#[test]
fn prefactor_hill_refuses_a_flag_beside_its_positionals() {
    let output = run(
        env!("CARGO_BIN_EXE_si-prefactor-hill"),
        &["solve", "orbit.f64", "--nodes", "64"],
    );
    assert_refused(&output, "--nodes");
}

#[test]
fn a_valued_flag_without_its_value_is_refused() {
    let output = run(env!("CARGO_BIN_EXE_si-quantum-eckart"), &["--samples"]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "stderr: {stderr}");
    assert!(
        stderr.contains("--samples needs a value"),
        "stderr: {stderr}"
    );
}
