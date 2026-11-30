#!/bin/bash
SCRATCH=${TMPDIR:-/tmp}
set -u
export RUSTUP_TOOLCHAIN=1.89.0-x86_64-unknown-linux-gnu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BLAS_NUM_THREADS=1 GPR_CAPI=$SCRATCH/work/gp-build/libgpr_optim.so
LOG=$SCRATCH/work/logs/r7
sw() {
  if [ "$1" = netlib ]; then
    sudo update-alternatives --set libblas.so.3-x86_64-linux-gnu /usr/lib/x86_64-linux-gnu/blas/libblas.so.3 >/dev/null
    sudo update-alternatives --set liblapack.so.3-x86_64-linux-gnu /usr/lib/x86_64-linux-gnu/lapack/liblapack.so.3 >/dev/null
  else
    sudo update-alternatives --set libblas.so.3-x86_64-linux-gnu /usr/lib/x86_64-linux-gnu/openblas-pthread/libblas.so.3 >/dev/null
    sudo update-alternatives --set liblapack.so.3-x86_64-linux-gnu /usr/lib/x86_64-linux-gnu/openblas-pthread/liblapack.so.3 >/dev/null
  fi
  echo "SWITCH $(date +%T) $1 BLAS $(readlink -f /usr/lib/x86_64-linux-gnu/libblas.so.3)"
}
for blas in netlib openblas; do sw $blas; echo "== protonft $blas $(date +%T)"; $SCRATCH/work/r7-bench2.sh protonft $LOG/bench-$blas; done
sw openblas; echo "== cold4 openblas $(date +%T)"; $SCRATCH/work/r7-bench2.sh cold4 $LOG/bench-openblas
sw netlib; echo "== cold2 netlib $(date +%T)"; $SCRATCH/work/r7-bench2.sh cold2 $LOG/bench-netlib
sw openblas; echo MASTER2DONE $(date +%T)
