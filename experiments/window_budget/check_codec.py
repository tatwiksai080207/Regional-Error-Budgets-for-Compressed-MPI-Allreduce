"""Run from project root with Python, NumPy and a WaveCS codec DLL on Windows.

gcc -O3 -mavx2 -mfma -mbmi -mbmi2 -std=gnu99 -Wno-implicit-function-declaration -shared src/wavecs/directhc_wave_avx2.c -o tmp/budget/codec.dll
python experiments/window_budget/check_codec.py tmp/budget/codec.dll tmp/budget
Each .f32 starts with two consecutive 8 MiB rank inputs. Only codec bytes are counted.
"""
import csv
import ctypes as ct
import hashlib
import sys
from pathlib import Path

import numpy as np


def encode_field(lib, field, writer, feature_writer=None):
    data = np.fromfile(field, dtype="<f4", count=2 * 8 * 262144).reshape(2, 8, 262144)
    assert np.isfinite(data).all()
    digest = hashlib.sha256(data.tobytes()).hexdigest()
    ref = data.sum(axis=0, dtype=np.float64)
    # Freeze reference thresholds before decoding any candidate. Strict ">"
    # handles duplicate values identically for the reference and reconstruction.
    thresholds = np.quantile(ref, [0.90, 0.99], axis=1)
    limits = (data.max(axis=(0, 2)) - data.min(axis=(0, 2))) * np.float32(1e-4)
    global_limit = (data.max() - data.min()) * np.float32(1e-4)
    for policy in ("global", "tight", "window", "merged"):
        scales = limits.copy()
        groups = 1
        if policy == "global":
            scales.fill(global_limit)
        elif policy == "tight":
            scales.fill(limits.min())
        elif policy == "window":
            groups = len(limits)
        else:
            begin = 0
            for end in range(1, len(limits) + 1):
                block = limits[begin:end + 1]
                if end == len(limits) or block.max() > 2 * block.min():
                    scales[begin:end] = limits[begin:end].min()
                    begin = end
                    groups += end < len(limits)
        streams = [ct.create_string_buffer(32768) for _ in range(3)]
        sizes = [ct.c_size_t(), ct.c_size_t()]
        decoded = np.empty_like(data[0])
        encoded = 0
        for w, eps in enumerate(scales):
            if eps == 0:
                decoded[w] = data[:, w].sum(axis=0)
                encoded += data[:, w].nbytes
                continue
            delta = (1 - float(np.float32(0.20))) * float(eps)
            for start in range(0, data.shape[2], 2048):
                for rank in range(2):
                    source = data[rank, w, start:start+2048]
                    encoded += lib.wcs_cpr_superblock_avx2(source.ctypes.data, streams[rank],
                        delta, (-0.25, 0.25)[rank], float(eps) / 2 * (1 - 1e-5))
                lib.wcs_hpr_superblock_avx2(*streams, ct.byref(sizes[0]), ct.byref(sizes[1]))
                lib.wcs_dpr_superblock_avx2(streams[2], decoded[w, start:].ctypes.data, delta, 0)
        error = np.abs(decoded.astype(np.float64) - ref)
        error[~np.isfinite(error)] = np.inf
        writer.writerow([field.stem, digest, policy, groups, encoded, int((error > global_limit).sum()),
                         int((error > limits[:, None]).sum()), float(error.max()), float(global_limit)])
        if feature_writer is not None:
            for quantile, cutoff in zip((0.90, 0.99), thresholds):
                reference_mask = ref > cutoff[:, None]
                recovered_mask = decoded > cutoff[:, None]
                feature_writer.writerow([field.stem, policy, quantile, int(reference_mask.sum()),
                    int((reference_mask & ~recovered_mask).sum()),
                    int((~reference_mask & recovered_mask).sum())])


if __name__ == "__main__":
    lib = ct.CDLL(str(Path(sys.argv[1]).resolve()))
    ptr = ct.c_void_p
    lib.wcs_cpr_superblock_avx2.argtypes = [ptr, ptr, ct.c_double, ct.c_float, ct.c_float]
    lib.wcs_cpr_superblock_avx2.restype = ct.c_size_t
    lib.wcs_hpr_superblock_avx2.argtypes = [ptr] * 5
    lib.wcs_hpr_superblock_avx2.restype = ct.c_size_t
    lib.wcs_dpr_superblock_avx2.argtypes = [ptr, ptr, ct.c_double, ct.c_int]
    lib.wcs_dpr_superblock_avx2.restype = None
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["field", "slice_sha256", "policy", "groups", "input_codec_bytes",
                     "global_violations", "window_violations", "max_abs_error", "global_budget"])
    from contextlib import nullcontext
    feature_file = open(sys.argv[3], "w", newline="") if len(sys.argv) > 3 else nullcontext()
    with feature_file as stream:
        feature_writer = csv.writer(stream) if stream else None
        if feature_writer:
            feature_writer.writerow(["field", "policy", "quantile", "reference_selected", "false_negative", "false_positive"])
        for name in ("baryon_density", "dark_matter_density", "CLDHGH_1_1800_3600"):
            encode_field(lib, Path(sys.argv[2]) / (name + ".f32"), writer, feature_writer)
