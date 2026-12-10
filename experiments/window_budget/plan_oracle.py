"""Offline byte-optimal contiguous grouping for the same two input slices.

Uses the real WaveCS encoder to price every candidate interval at its minimum
budget. This is a planning upper bound on byte savings, not a timed MPI policy.
Usage: python plan_oracle.py path/to/codec.dll path/to/data
"""
import csv
import ctypes as ct
import sys
from pathlib import Path

import numpy as np


def pareto(lib, field, writer):
    x = np.fromfile(field, dtype="<f4", count=2*8*262144).reshape(2, 8, 262144)
    limits = (x.max(axis=(0, 2)) - x.min(axis=(0, 2))) * np.float32(1e-4)
    out = ct.create_string_buffer(32768)
    cache = {}
    def price(w, eps):
        key = (w, float(eps))
        if key not in cache:
            if eps == 0:
                cache[key] = x[:, w].nbytes
            else:
                delta = (1 - float(np.float32(0.20))) * float(eps)
                cache[key] = sum(lib.wcs_cpr_superblock_avx2(x[r,w,j:].ctypes.data,
                    out, delta, (-0.25, 0.25)[r], float(eps)/2*(1-1e-5))
                    for r in range(2) for j in range(0, x.shape[2], 2048))
        return cache[key]

    intervals = {}
    for start in range(8):
        for end in range(start + 1, 9):
            eps = limits[start:end].min()
            intervals[start,end] = sum(price(w, eps) for w in range(start,end))
    best = {(0, 0): (0, ())}
    for groups in range(1, 9):
        for end in range(groups, 9):
            best[groups,end] = min((best[groups-1,k][0] + intervals[k,end],
                best[groups-1,k][1] + (end,)) for k in range(groups-1, end) if (groups-1,k) in best)
        cost, ends = best[groups,8]
        # Exhaustive independent check for this eight-window fixture.
        from itertools import combinations
        brute = min(sum(intervals[a,b] for a,b in zip((0,)+cuts,cuts+(8,)))
                    for cuts in combinations(range(1,8),groups-1))
        assert brute == cost
        writer.writerow([field.stem, groups, cost, "|".join(map(str,ends))])


if __name__ == "__main__":
    lib = ct.CDLL(str(Path(sys.argv[1]).resolve()))
    lib.wcs_cpr_superblock_avx2.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_double,ct.c_float,ct.c_float]
    lib.wcs_cpr_superblock_avx2.restype = ct.c_size_t
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["field", "groups", "min_input_codec_bytes", "end_windows"])
    for name in ("baryon_density", "dark_matter_density", "CLDHGH_1_1800_3600"):
        pareto(lib, Path(sys.argv[2]) / (name + ".f32"), writer)
