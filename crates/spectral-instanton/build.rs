//! Build script.
//!
//! A default build needs a Rust toolchain and a system LAPACK and BLAS. It
//! runs no compiler other than `rustc` and writes only under `OUT_DIR`.
//! Outside the package it only asks `git` for the commit of the checkout,
//! which is recorded as `unknown` when there is none.
//!
//! The `cbe-surface` feature additionally builds the H + CH4 potential
//! library with `python3` and `gfortran`, into `OUT_DIR`, from the Fortran
//! sources in `cbe-surface/` of this crate.

use std::path::PathBuf;
use std::process::Command;

fn git_path(name: &str) -> Option<PathBuf> {
    let output = Command::new("git")
        .args(["rev-parse", "--git-path", name])
        .output()
        .ok()
        .filter(|output| output.status.success())?;
    let path = PathBuf::from(String::from_utf8(output.stdout).ok()?.trim());
    Some(if path.is_absolute() {
        path
    } else {
        std::env::current_dir().ok()?.join(path)
    })
}

/// Record the commit for run provenance. Without `git` or outside a
/// checkout the value is `unknown`; the build does not fail.
fn emit_git_sha() {
    let git_sha = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .map(|sha| sha.trim().to_string())
        .unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=SPECTRAL_INSTANTON_GIT_SHA={git_sha}");
    if let Some(head) = git_path("HEAD").filter(|path| path.exists()) {
        println!("cargo:rerun-if-changed={}", head.display());
    }
    if let Some(reference) = Command::new("git")
        .args(["symbolic-ref", "-q", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .and_then(|reference| git_path(reference.trim()))
        .filter(|path| path.exists())
    {
        println!("cargo:rerun-if-changed={}", reference.display());
    }
}

/// Build the H + CH4 surface into `OUT_DIR` and tell the crate where it is.
fn build_cbe_surface(out_dir: &std::path::Path) {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let pes = manifest.join("cbe-surface");
    let pot = pes.join("pot");
    let script = pes.join("complex_step.py");
    if !script.is_file() {
        panic!(
            "the cbe-surface feature needs the potential sources at {}",
            pes.display()
        );
    }
    let work = out_dir.join("cbe-complex");
    let library = out_dir.join("libcbe.so");
    for path in [
        script.clone(),
        pes.join("dual_mod.f90"),
        pes.join("cbe_batch.f90"),
        pes.join("cbe_hvp.f90"),
        pot.join("ch52008.f"),
        pot.join("utility.f"),
    ] {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    let python = std::env::var("PYTHON").unwrap_or_else(|_| "python3".to_string());
    println!("cargo:rerun-if-env-changed=PYTHON");
    let status = Command::new(&python)
        .arg(&script)
        .arg(&pot)
        .arg(&work)
        .arg(&library)
        .status()
        .unwrap_or_else(|error| {
            panic!("the cbe-surface feature needs `{python}` on PATH: {error}")
        });
    if !status.success() {
        panic!("the cbe-surface feature could not build the H + CH4 surface; it needs python3 and gfortran");
    }
    println!(
        "cargo:rustc-env=SPECTRAL_INSTANTON_CBE_BUILT={}",
        library.display()
    );
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    emit_git_sha();
    println!("cargo:rustc-link-lib=lapack");
    println!("cargo:rustc-link-lib=blas");
    if std::env::var_os("CARGO_FEATURE_CBE_SURFACE").is_some() {
        let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
        build_cbe_surface(&out_dir);
    }
}
