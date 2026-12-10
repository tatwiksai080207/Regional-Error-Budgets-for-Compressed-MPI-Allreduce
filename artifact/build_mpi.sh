#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
: "${ZCCL_LIBDIR:?Set ZCCL_LIBDIR to the absolute path containing libZCCL}"
wave=src/wavecs
exp=experiments/window_budget
out=build/mpi
mkdir -p "$out"

python "$exp/instrument_wave.py" "$wave/directhc_wave_coll.c" "$out/profile_wave_coll.c"

build() {
    local binary=$1 windows=$2 driver=$3 collective=$4
    shift 4
    "${MPICC:-mpicc}" -O3 -march=broadwell -fopenmp -std=gnu99 \
        -DBUDGET_WINDOWS="$windows" "$@" -I"$wave" -I"$exp" \
        "$exp/$driver" "$collective" "$wave/directhc_wave_avx2.c" \
        -L"$ZCCL_LIBDIR" -Wl,-rpath,"$ZCCL_LIBDIR" -lZCCL -lm -o "$out/$binary"
}

build compare_8m 8 compare.c "$wave/directhc_wave_coll.c"
build compare_64m 64 compare.c "$wave/directhc_wave_coll.c"
build adaptive_32m 32 compare.c "$wave/directhc_wave_coll.c" -DBUDGET_ADAPTIVE
build adaptive_64m 64 compare.c "$wave/directhc_wave_coll.c" -DBUDGET_ADAPTIVE
build attribution 32 attribution.c "$wave/directhc_wave_coll.c" -DBUDGET_ADAPTIVE
build profile_steps 32 profile_steps.c "$out/profile_wave_coll.c" -DBUDGET_ADAPTIVE
build replay_steps 32 replay_steps.c "$wave/directhc_wave_coll.c" -DBUDGET_ADAPTIVE
