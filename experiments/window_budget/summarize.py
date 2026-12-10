"""Verify complete experimental blocks and summarize their raw max-rank times."""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = {"mpi", "hzccl", "global", "tight", "window", "merged"}
EXTENDED = METHODS | {"hzccl_tight", "split_pow2", "fused_pow2"}


def summarize(file):
    offset = 0
    payload = 8
    expected_ranks = 2
    blocks = defaultdict(dict)
    lines = file.read_text().splitlines()
    if lines[-1] != "COMPLETE":
        raise ValueError(f"Incomplete job log: {file}")
    for line in lines:
        if line.startswith("RANKS "):
            expected_ranks = int(line.split()[1])
        if line.startswith("PAYLOAD_MIB "):
            payload = int(line.split()[1])
        if line.startswith("OFFSET_MIB "):
            offset = int(line.split()[1])
        if not line.startswith("ROW,"):
            continue
        _, field, ranks, method, rep, calls, ms, eps, global_bad, local_bad, err = line.split(",")
        key = field, offset, method
        if int(rep) in blocks[key] or int(ranks) != expected_ranks:
            raise ValueError(f"Duplicate trial or unexpected rank count: {line}")
        blocks[key][int(rep)] = (float(ms), int(calls), float(eps), int(global_bad), int(local_bad), float(err))
    methods = {k[2] for k in blocks}
    if methods not in (METHODS, EXTENDED):
        raise ValueError(f"Unexpected methods in {file}")
    cases = {(f + ".f32", 0) for f in ["baryon_density", "dark_matter_density", "CLDHGH_1_1800_3600"]}
    if methods == EXTENDED:
        second_offset = 256 if expected_ranks == 4 else 128
        cases.update((f + ".f32", second_offset) for f in ["baryon_density", "dark_matter_density"])
    if payload == 64:
        cases.remove(("CLDHGH_1_1800_3600.f32", 0))
    assert set(blocks) == {(f,o,m) for f,o in cases for m in methods}
    for (field, offset, method), rows in sorted(blocks.items()):
        assert set(rows) == set(range(len(methods)))
        times = [r[0] for r in rows.values()]
        stats = {r[1:] for r in rows.values()}
        if len(stats) != 1 or min(times) <= 0:
            raise ValueError(f"Invalid timings or inconsistent validation: {field}/{offset}/{method}")
        yield [file.name.split("_")[0],field,offset,payload,expected_ranks,method,len(times),round(statistics.median(times),6),
               min(times),max(times),*stats.pop()]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["job","field","offset_mib","payload_mib","ranks","method","repeats","median_ms","min_ms","max_ms",
                     "kernel_calls","global_eps","global_violations","regional_violations","max_abs_error"])
    for file in sorted((HERE/"evidence").glob("*.log")):
        if file.name.endswith(("_matched.log","_pilot.log","_large.log")):
            writer.writerows(summarize(file))
