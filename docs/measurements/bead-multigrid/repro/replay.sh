#!/usr/bin/env bash
set -euo pipefail

BASE_SHA="${1:-3060c2cee5a2dd7a389d319e6f0c1cdfbb39127b}"
OUT_DIR="${2:-docs/measurements/bead-multigrid/logs/repro}"
REPO_ROOT="$(git rev-parse --show-toplevel)"
OUT_ABS="${REPO_ROOT}/${OUT_DIR}"
NETLIB_LD_LIBRARY_PATH="${NETLIB_LD_LIBRARY_PATH:-/usr/lib/x86_64-linux-gnu/blas:/usr/lib/x86_64-linux-gnu/lapack}"
OPENBLAS_LD_LIBRARY_PATH="${OPENBLAS_LD_LIBRARY_PATH:-/usr/lib/x86_64-linux-gnu/openblas-pthread}"

PATCH_UNMERGED="${REPO_ROOT}/docs/measurements/bead-multigrid/bead-multigrid-1-unmerged.patch"
PATCH_SCRATCH="${REPO_ROOT}/docs/measurements/bead-multigrid/bead-multigrid-scratch-instrumentation.patch"
FIXTURE_DIR="${REPO_ROOT}/docs/measurements/bead-multigrid/repro"

assert_linkage() {
    local bin_path="$1"
    local ld_path="$2"
    local must_contain="$3"
    local mode="$4"
    local got
    got="$(LD_LIBRARY_PATH="${ld_path}" ldd "${bin_path}" | grep -E 'blas|lapack' || true)"
    if [[ "${got}" != *"${must_contain}"* ]]; then
        echo "Expected ${mode} linkage containing '${must_contain}', got:" >&2
        echo "${got}" >&2
        return 1
    fi
}

test_bin() {
    local target_dir="$1"
    local stem="$2"
    local bin_path
    bin_path="$(ls "${target_dir}/release/deps/${stem}-"* 2>/dev/null | head -n 1)"
    if [[ -z "${bin_path}" ]]; then
        echo "Could not find built test binary for ${stem} in ${target_dir}" >&2
        return 1
    fi
    printf '%s\n' "${bin_path}"
}

mkdir -p "${OUT_ABS}"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/bead-multigrid-replay.XXXXXX")"
trap 'git -C "${REPO_ROOT}" worktree remove -f "${WORK}/base" 2>/dev/null || true; git -C "${REPO_ROOT}" worktree remove -f "${WORK}/head" 2>/dev/null || true; git -C "${REPO_ROOT}" worktree remove -f "${WORK}/scratch" 2>/dev/null || true; rm -rf "${WORK}"' EXIT

git -C "${REPO_ROOT}" worktree add --detach "${WORK}/base" "${BASE_SHA}"
git -C "${REPO_ROOT}" worktree add --detach "${WORK}/head" "${BASE_SHA}"
git -C "${REPO_ROOT}" worktree add --detach "${WORK}/scratch" "${BASE_SHA}"

cp "${FIXTURE_DIR}/zz_review_rows_base.rs" "${WORK}/base/crates/spectral-instanton/tests/zz_review_rows_base.rs"
cp "${FIXTURE_DIR}/zz_review_rows_head.rs" "${WORK}/head/crates/spectral-instanton/tests/zz_review_rows_head.rs"
cp "${FIXTURE_DIR}/zz_review_rows_scratch_with_hvp_split.rs" "${WORK}/scratch/crates/spectral-instanton/tests/zz_review_rows_scratch_with_hvp_split.rs"

git -c user.name='Rohit Goswami' -c user.email='rgoswami@ieee.org' -C "${WORK}/head" am --3way "${PATCH_UNMERGED}"
git -c user.name='Rohit Goswami' -c user.email='rgoswami@ieee.org' -C "${WORK}/scratch" am --3way "${PATCH_UNMERGED}"
git -C "${WORK}/scratch" apply "${PATCH_SCRATCH}"

(
    cd "${WORK}/base/crates/spectral-instanton"
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LD_LIBRARY_PATH="${NETLIB_LD_LIBRARY_PATH}" CARGO_TARGET_DIR="${WORK}/target-base" cargo test --release --test zz_review_rows_base -- --nocapture --test-threads=1 \
        > "${OUT_ABS}/rows-base-netlib.log" 2>&1
    assert_linkage "$(test_bin "${WORK}/target-base" "zz_review_rows_base")" "${NETLIB_LD_LIBRARY_PATH}" "blas/libblas.so.3" "netlib"
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LD_LIBRARY_PATH="${OPENBLAS_LD_LIBRARY_PATH}" CARGO_TARGET_DIR="${WORK}/target-base" cargo test --release --test zz_review_rows_base -- --nocapture --test-threads=1 \
        > "${OUT_ABS}/rows-base-openblas.log" 2>&1
    assert_linkage "$(test_bin "${WORK}/target-base" "zz_review_rows_base")" "${OPENBLAS_LD_LIBRARY_PATH}" "openblas-pthread/libopenblas.so.0" "openblas"
)

(
    cd "${WORK}/head/crates/spectral-instanton"
    WITH_MG=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LD_LIBRARY_PATH="${NETLIB_LD_LIBRARY_PATH}" CARGO_TARGET_DIR="${WORK}/target-head" cargo test --release --test zz_review_rows_head -- --nocapture --test-threads=1 \
        > "${OUT_ABS}/rows-head-netlib.log" 2>&1
    assert_linkage "$(test_bin "${WORK}/target-head" "zz_review_rows_head")" "${NETLIB_LD_LIBRARY_PATH}" "blas/libblas.so.3" "netlib"
    WITH_MG=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LD_LIBRARY_PATH="${OPENBLAS_LD_LIBRARY_PATH}" CARGO_TARGET_DIR="${WORK}/target-head" cargo test --release --test zz_review_rows_head -- --nocapture --test-threads=1 \
        > "${OUT_ABS}/rows-head-openblas.log" 2>&1
    assert_linkage "$(test_bin "${WORK}/target-head" "zz_review_rows_head")" "${OPENBLAS_LD_LIBRARY_PATH}" "openblas-pthread/libopenblas.so.0" "openblas"
)

(
    cd "${WORK}/scratch/crates/spectral-instanton"
    WITH_MG=1 MG_MIN_LEVEL=24 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LD_LIBRARY_PATH="${NETLIB_LD_LIBRARY_PATH}" CARGO_TARGET_DIR="${WORK}/target-scratch" cargo test --release --test zz_review_rows_scratch_with_hvp_split -- --nocapture --test-threads=1 \
        > "${OUT_ABS}/rows-scratch-min24-netlib.log" 2>&1
    assert_linkage "$(test_bin "${WORK}/target-scratch" "zz_review_rows_scratch_with_hvp_split")" "${NETLIB_LD_LIBRARY_PATH}" "blas/libblas.so.3" "netlib"
    WITH_MG=1 MG_MIN_LEVEL=24 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LD_LIBRARY_PATH="${OPENBLAS_LD_LIBRARY_PATH}" CARGO_TARGET_DIR="${WORK}/target-scratch" cargo test --release --test zz_review_rows_scratch_with_hvp_split -- --nocapture --test-threads=1 \
        > "${OUT_ABS}/rows-scratch-min24-openblas.log" 2>&1
    assert_linkage "$(test_bin "${WORK}/target-scratch" "zz_review_rows_scratch_with_hvp_split")" "${OPENBLAS_LD_LIBRARY_PATH}" "openblas-pthread/libopenblas.so.0" "openblas"
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LD_LIBRARY_PATH="${NETLIB_LD_LIBRARY_PATH}" CARGO_TARGET_DIR="${WORK}/target-scratch" cargo test --release review_prolong_equals_lift --lib -- --nocapture --test-threads=1 \
        > "${OUT_ABS}/prolong-vs-lift-netlib.log" 2>&1
)

echo "Reproduction complete."
echo "Base SHA: ${BASE_SHA}"
echo "Logs: ${OUT_ABS}"
