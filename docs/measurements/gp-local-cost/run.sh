#!/bin/bash
# usage: r4-run.sh <logdir> <worktree> <full|cost>
SCRATCH=${TMPDIR:-/tmp}
REPO=${REPO:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
set -u
L=$1; W=$2; MODE=$3
export RUSTUP_TOOLCHAIN=1.89.0-x86_64-unknown-linux-gnu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BLAS_NUM_THREADS=1 GPR_CAPI=$SCRATCH/work/gp-build/libgpr_optim.so
mkdir -p $L
readlink -f /usr/lib/x86_64-linux-gnu/libblas.so.3 > $L/blas.txt
echo "HEAD $(git -C $W rev-parse HEAD)" > $L/HEAD.txt
cd $W/crates/spectral-instanton
CARGO_TARGET_DIR=$SCRATCH/si-r4-bin cargo build --release --locked --features gpridge --bin si-gpridge-local > $L/build.txt 2>&1 || { echo BUILDFAIL; exit 1; }
B=$SCRATCH/si-r4-bin/release/si-gpridge-local
sha256sum $B > $L/binary-sha256.txt
cd $REPO/crates/spectral-instanton
CBE="--cbe ../../build/libcbe.so --saddle testdata/cbe_saddle_x.f64"
CAPI="--capi $GPR_CAPI"
for i in 1 2 3; do
  $B --system hch4 --temperature 300 --convention codata $CAPI $CBE --direct > $L/direct-hch4-300-r$i.out 2> $L/direct-hch4-300-r$i.err; echo "exit $?" >> $L/direct-hch4-300-r$i.out
done
if [ $MODE = full ]; then
timeout 1800 $B --system hch4 --temperature 300 $CAPI $CBE --rounds 14 --sweeps 400 --gp-sigma2 1e-20 --gp-jitter 1e-20 --convention codata --curvature process --round-budget 2000000 --referee 2.273406303615 > $L/hch4-300-process.out 2> $L/hch4-300-process.err; echo "exit $?" >> $L/hch4-300-process.out
timeout 600 $B --system proton --temperature 150 $CAPI --rounds 12 --sweeps 400 --gp-sigma2 1e-20 --gp-jitter 1e-20 --curvature true --round-budget 200000 --referee 1114.3970945219859 > $L/proton-150-true.out 2> $L/proton-150-true.err; echo "exit $?" >> $L/proton-150-true.out
fi
timeout 1800 $B --system hch4 --temperature 300 $CAPI $CBE --rounds 14 --sweeps 400 --gp-sigma2 1e-20 --gp-jitter 1e-20 --convention codata --curvature final-true --round-budget 2000000 --referee 2.273406303615 > $L/hch4-300-finaltrue.out 2> $L/hch4-300-finaltrue.err; echo "exit $?" >> $L/hch4-300-finaltrue.out
echo RUNDONE > $L/RUNDONE
