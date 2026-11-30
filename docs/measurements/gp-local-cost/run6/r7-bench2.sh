#!/bin/bash
# usage: r7-bench2.sh <logdir> <stage>   stages: protonft cold4 cold2
SCRATCH=${TMPDIR:-/tmp}
REPO=${REPO:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
set -u
L=$2; STAGE=$1
[ $# -eq 2 ] || { echo usage; exit 2; }
L=$2; STAGE=$1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BLAS_NUM_THREADS=1
cd $REPO/crates/spectral-instanton
mkdir -p $L
CAPI=$SCRATCH/work/gp-build/libgpr_optim.so
CBE="--cbe ../../build/libcbe.so --saddle testdata/cbe_saddle_x.f64"
HEADBIN=$SCRATCH/si-r7b-head/release/si-gpridge-local
OLD=$SCRATCH/si-r7b-b1/release/si-gpridge-local
R6=$SCRATCH/si-r7b-b2/release/si-gpridge-local
run() { local tag=$1 bin=$2 cap=$3; shift 3; timeout $cap $bin "$@" > $L/$tag.out 2> $L/$tag.err; echo "exit $?" >> $L/$tag.out; }
common="--capi $CAPI --sweeps 400 --gp-sigma2 1e-20 --gp-jitter 1e-20"
case $STAGE in
protonft)
  for i in 1 2 3 4 5 6; do
    for k in 150 50; do
      ref=1114.3970945219859; [ $k = 50 ] && ref=5274.948415490536
      run protonft-$k-old-r$i $OLD 900 --system proton --temperature $k $common --rounds 14 --curvature final-true --round-budget 200000 --referee $ref
      run protonft-$k-r6-r$i $R6 900 --system proton --temperature $k $common --rounds 14 --curvature final-true --round-budget 200000 --referee $ref
      run protonft-$k-Acons-r$i $HEADBIN 900 --system proton --temperature $k $common --rounds 14 --curvature final-true --round-budget 200000 --acquire conservative --referee $ref
      run protonft-$k-Aes-r$i $HEADBIN 900 --system proton --temperature $k $common --rounds 14 --curvature final-true --round-budget 200000 --acquire energy-scale --referee $ref
    done
  done;;
cold4|cold2)
  for k in 150 100; do
    ref=11.4502261; [ $k = 100 ] && ref=28.5439039
    run hch4-$k-Acons-r1 $HEADBIN 3600 --system hch4 --temperature $k $CBE $common --rounds 12 --curvature true --round-budget 2000000 --acquire conservative --referee $ref
    run hch4-$k-Aes-r1 $HEADBIN 3600 --system hch4 --temperature $k $CBE $common --rounds 12 --curvature true --round-budget 2000000 --acquire energy-scale --referee $ref
    if [ $STAGE = cold4 ]; then
      run hch4-$k-old-r1 $OLD 3600 --system hch4 --temperature $k $CBE $common --rounds 12 --curvature true --round-budget 2000000 --referee $ref
      run hch4-$k-r6-r1 $R6 3600 --system hch4 --temperature $k $CBE $common --rounds 12 --curvature true --round-budget 2000000 --referee $ref
    fi
  done;;
esac
echo done-$STAGE > $L/$STAGE.done
