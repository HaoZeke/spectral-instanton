#!/bin/bash
SCRATCH=${TMPDIR:-/tmp}
while ! grep -q MASTER2DONE $SCRATCH/work/logs/r7/master2.log; do sleep 30; done
sudo update-alternatives --set libblas.so.3-x86_64-linux-gnu /usr/lib/x86_64-linux-gnu/openblas-pthread/libblas.so.3 >/dev/null
sudo update-alternatives --set liblapack.so.3-x86_64-linux-gnu /usr/lib/x86_64-linux-gnu/openblas-pthread/liblapack.so.3 >/dev/null
echo "== cold3 openblas $(date +%T)"
$SCRATCH/work/r7-bench3.sh $SCRATCH/work/logs/r7/bench-openblas
echo MASTER3DONE $(date +%T)
