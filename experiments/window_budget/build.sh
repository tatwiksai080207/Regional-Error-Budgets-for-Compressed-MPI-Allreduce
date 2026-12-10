#!/bin/bash
# Run on Ganana's build host after staging the checksum-verified SC24 ZIP.
set -eo pipefail
cd /home/student4/BT2024200/audit_20261209_windows
root=/home/student4/BT2024200
source "$root/scripts/env.sh"
export I_MPI_CC=gcc
wave="$root/src/DirectHC-Wave"
zccl="$root/install/zccl-baseline"
mpicc -O3 -march=broadwell -fopenmp -std=gnu99 -I"$wave" compare.c "$wave/directhc_wave_coll.c" "$wave/directhc_wave_avx2.c" -L"$zccl/lib" -lZCCL -lm -o compare
cp compare.c compare_large.c
mpicc -DBUDGET_WINDOWS=64 -O3 -march=broadwell -fopenmp -std=gnu99 -I"$wave" compare_large.c "$wave/directhc_wave_coll.c" "$wave/directhc_wave_avx2.c" -L"$zccl/lib" -lZCCL -lm -o compare_64m
echo '18c385fc1610b903ecec1991e394e994  sc24-artifact.zip' | md5sum -c -
mkdir -p frozen_build
cd frozen_build
unzip -oq ../sc24-artifact.zip
src="$PWD/hZCCL-Artifact"
mpicc -std=gnu99 -O3 -fopenmp -I"$src/hZ-dynamic/include" "$src/hZCCL/compression_allreduce.c" "$src"/hZ-dynamic/src/*.c -lm -o sc24
sha256sum sc24 ../compare
