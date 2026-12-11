#!/bin/sh
set -eu
# Requires gfortran (tested GCC 14.2.0), gcc, curl, python: numpy>=2.3 scipy>=1.17 sympy>=1.14 mpmath
curl --fail --location --output cci.f https://comp.chem.umn.edu/potlib/src/H3/cci.f
echo '63c7b99ff21a4245168c2121d35d8fc0e4ae97f6cd4dace790ed0080dfd122ba  cci.f' | sha256sum -c -
gfortran -O2 -fPIC -ffixed-line-length-none -fallow-argument-mismatch -c cci.f -o cci.o
gfortran -shared cci.o -o libcci.so
