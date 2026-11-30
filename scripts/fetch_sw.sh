#!/bin/sh
# Fetch the published Stark-Werner Fortran into build/pes and check its checksums.
# Stark and Werner, J. Chem. Phys. 104, 6515 (1996).
# The archive attaches no licence, so the sources are not stored in the tree.
set -eu
root=$(CDPATH= cd "$(dirname "$0")/.." && pwd)
out=$root/build/pes
mkdir -p "$out"
base='http://www.nhn.ou.edu/~parker/downloads/Potentials_November2017/Triatomic_Potentials/FH2/FH2_SW_PES/src'
sw_sum=9686ad68cc965a495e2a514761e55d60b097b66b522c6554fd8552fcacb7b572
pre_sum=ec550d5841dedcb4e9e0b5e2a4b12440dadbde89622dfbf2e83838a4d44a8829

fetch_one() {
  url=$1
  dest=$2
  if [ -f "$dest" ]; then
    return 0
  fi
  curl -fsSL -o "$dest.partial" "$url"
  mv "$dest.partial" "$dest"
}

fetch_one "$base/sw.f" "$out/sw.f"
fetch_one "$base/prepot.f" "$out/prepot.f"
got_sw=$(sha256sum "$out/sw.f" | awk 'NR==1 { print $1 }')
got_pre=$(sha256sum "$out/prepot.f" | awk 'NR==1 { print $1 }')
if [ "$got_sw" != "$sw_sum" ] || [ "$got_pre" != "$pre_sum" ]; then
  echo "Stark-Werner checksum mismatch" >&2
  exit 1
fi
printf '%s\n' "$out"
