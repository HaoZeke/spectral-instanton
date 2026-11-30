#!/bin/bash
SCRATCH=${TMPDIR:-/tmp}
REPO=${REPO:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
set -u
L=$1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BLAS_NUM_THREADS=1
cd $REPO/crates/spectral-instanton
mkdir -p $L
CAPI=$SCRATCH/work/gp-build/libgpr_optim.so
CBE="--cbe ../../build/libcbe.so --saddle testdata/cbe_saddle_x.f64"
HEADBIN=$SCRATCH/si-r7b-head/release/si-gpridge-local
run() { local tag=$1 bin=$2 cap=$3; shift 3; timeout $cap $bin "$@" > $L/$tag.out 2> $L/$tag.err; echo "exit $?" >> $L/$tag.out; }
common="--capi $CAPI --sweeps 400 --gp-sigma2 1e-20 --gp-jitter 1e-20"
for k in 150 100; do
  ref=11.4502261; [ $k = 100 ] && ref=28.5439039
  run hchft-$k-Acons-r1 $HEADBIN 5400 --system hch4 --temperature $k $CBE $common --rounds 14 --curvature final-true --round-budget 2000000 --acquire conservative --referee $ref
  run hchft-$k-Aes-r1 $HEADBIN 5400 --system hch4 --temperature $k $CBE $common --rounds 14 --curvature final-true --round-budget 2000000 --acquire energy-scale --referee $ref
done
echo done-cold3 > $L/cold3.done
