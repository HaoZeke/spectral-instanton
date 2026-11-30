#!/bin/bash
SCRATCH=${TMPDIR:-/tmp}
set -u
export RUSTUP_TOOLCHAIN=1.89.0-x86_64-unknown-linux-gnu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BLAS_NUM_THREADS=1 GPR_CAPI=$SCRATCH/work/gp-build/libgpr_optim.so
LOG=$SCRATCH/work/logs/r7
sw() {
  if [ "$1" = netlib ]; then
    sudo update-alternatives --set libblas.so.3-x86_64-linux-gnu /usr/lib/x86_64-linux-gnu/blas/libblas.so.3 >/dev/null
    sudo update-alternatives --set liblapack.so.3-x86_64-linux-gnu /usr/lib/x86_64-linux-gnu/lapack/liblapack.so.3 >/dev/null
    unset RUST_MIN_STACK
  else
    sudo update-alternatives --set libblas.so.3-x86_64-linux-gnu /usr/lib/x86_64-linux-gnu/openblas-pthread/libblas.so.3 >/dev/null
    sudo update-alternatives --set liblapack.so.3-x86_64-linux-gnu /usr/lib/x86_64-linux-gnu/openblas-pthread/liblapack.so.3 >/dev/null
    export RUST_MIN_STACK=67108864
  fi
  echo "SWITCH $(date +%T) $1 BLAS $(readlink -f /usr/lib/x86_64-linux-gnu/libblas.so.3) LAPACK $(readlink -f /usr/lib/x86_64-linux-gnu/liblapack.so.3)"
}
sw openblas
echo "== per-commit check $(date +%T)"; $SCRATCH/work/r7-check.sh
echo "== bench binaries $(date +%T)"
for w in head:$SCRATCH/si-r7-head b1:$SCRATCH/si-r7-b1 b2:$SCRATCH/si-r7-b2; do
  n=${w%%:*}; d=${w##*:}
  ( cd $d/crates/spectral-instanton && CARGO_TARGET_DIR=$SCRATCH/si-r7b-$n cargo build --release --locked --features gpridge --bin si-gpridge-local > $LOG/build-$n.txt 2>&1; echo "BUILD_STATUS=$?" >> $LOG/build-$n.txt )
  echo "$n $(git -C $d rev-parse HEAD) $(sha256sum $SCRATCH/si-r7b-$n/release/si-gpridge-local | cut -d' ' -f1)" >> $LOG/binaries.txt
done
echo "== final head suites $(date +%T)"
OUT=$LOG/suites-final; mkdir -p $OUT
for blas in openblas netlib; do
  sw $blas
  W=$SCRATCH/si-r7-head; M=$W/crates/spectral-instanton/Cargo.toml; T=$SCRATCH/si-r7s-head-$blas
  echo "HEAD $(git -C $W rev-parse HEAD) RUST_MIN_STACK=${RUST_MIN_STACK:-unset}" > $OUT/suite-head-$blas.txt
  CARGO_TARGET_DIR=$T cargo test --release --locked --no-fail-fast --lib --manifest-path $M -- --test-threads=1 >> $OUT/suite-head-$blas.txt 2>&1
  echo "SUITE_STATUS=$?" >> $OUT/suite-head-$blas.txt
  echo "HEAD $(git -C $W rev-parse HEAD)" > $OUT/clippy-head-$blas.txt
  CARGO_TARGET_DIR=$T cargo clippy --release --locked --all-targets --features gpridge --manifest-path $M --message-format short >> $OUT/clippy-head-$blas.txt 2>&1
  echo "CLIPPY_STATUS=$?" >> $OUT/clippy-head-$blas.txt
  echo "HEAD $(git -C $W rev-parse HEAD)" > $OUT/gp-local-tests-head-$blas.txt
  CARGO_TARGET_DIR=$T cargo test --release --locked --features gpridge --manifest-path $M --lib gp_local -- --test-threads=1 >> $OUT/gp-local-tests-head-$blas.txt 2>&1
  echo "GP_TEST_STATUS=$?" >> $OUT/gp-local-tests-head-$blas.txt
  : > $OUT/ldd-head-$blas.txt
  for b in $(ls -t $T/release/deps/spectral_instanton-* 2>/dev/null | grep -v '\.d$' | head -1); do echo "LIB $b" >> $OUT/ldd-head-$blas.txt; ldd $b >> $OUT/ldd-head-$blas.txt; done
  echo "BLAS_READLINK $(readlink -f /usr/lib/x86_64-linux-gnu/libblas.so.3)" >> $OUT/ldd-head-$blas.txt
  echo "LAPACK_READLINK $(readlink -f /usr/lib/x86_64-linux-gnu/liblapack.so.3)" >> $OUT/ldd-head-$blas.txt
  echo "done $blas $(date +%T)"
done
for blas in openblas netlib; do
  sw $blas
  D=$LOG/bench-$blas; mkdir -p $D
  readlink -f /usr/lib/x86_64-linux-gnu/libblas.so.3 > $D/blas.txt
  ldd $SCRATCH/si-r7b-head/release/si-gpridge-local > $D/ldd-head.txt
  for st in direct proton 300; do echo "== bench $blas $st $(date +%T)"; $SCRATCH/work/r7-bench.sh $blas $D $st; done
done
for blas in openblas netlib; do
  sw $blas; D=$LOG/bench-$blas
  echo "== bench $blas cold $(date +%T)"; $SCRATCH/work/r7-bench.sh $blas $D cold
done
sw openblas
echo MASTERDONE $(date +%T)
