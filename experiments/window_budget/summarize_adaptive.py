"""Compare Adaptive with the fastest fixed method meeting every regional check."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

METHODS = {"mpi", "hzccl", "global", "tight", "window", "merged",
           "hzccl_tight", "split_pow2", "fused_pow2", "adaptive"}
CASES = {
    "hurricane_pf_01": (32, 0), "hurricane_pf_24": (32, 0),
    "hurricane_pf_48": (32, 0), "baryon_density_transfer_region": (64, 384),
    "dark_matter_density_transfer_region": (64, 384),
}


def parse(path):
    lines = path.read_text().splitlines()
    if not lines or lines[-1] != "COMPLETE":
        raise ValueError(f"{path}: job did not complete")
    timings = defaultdict(dict)
    plans = defaultdict(dict)
    case = None
    for line in lines:
        if line.startswith("CASE "):
            _, case, payload, offset = line.split()
            if CASES.get(case) != (int(payload), int(offset)):
                raise ValueError(line)
        elif line.startswith("ROW,"):
            _, _, ranks, method, rep, calls, ms, _, _, misses, _ = line.split(",")
            key = case, method
            rep = int(rep)
            if ranks != "2" or rep in timings[key] or float(ms) <= 0:
                raise ValueError(line)
            timings[key][rep] = float(ms), int(misses), int(calls)
        elif line.startswith("PLAN,"):
            _, rep, ms = line.split(",")
            if int(rep) in plans[case]:
                raise ValueError(line)
            plans[case][int(rep)] = float(ms)
    assert set(timings) == {(c, m) for c in CASES for m in METHODS}
    assert set(plans) == set(CASES)
    for samples in [*timings.values(), *plans.values()]:
        assert set(samples) == set(range(len(METHODS)))
    return timings, plans


if __name__ == "__main__":
    with Path(sys.argv[1]).open("w", newline="") as detail:
        methods = csv.writer(detail, lineterminator="\n")
        methods.writerow(["job", "case", "method", "median_ms", "min_ms", "max_ms",
                          "max_violations", "min_calls", "max_calls"])
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["job", "case", "best_fixed", "best_fixed_ms", "adaptive_ms",
                         "adaptive_overhead_ms", "adaptive_slowdown_pct",
                         "adaptive_violations", "adaptive_groups"])
        for name in sys.argv[2:]:
            path = Path(name)
            job = path.stem.split("_")[0]
            timings, plans = parse(path)
            for case in CASES:
                results = {}
                for method in sorted(METHODS):
                    elapsed, misses, calls = zip(*timings[case, method].values())
                    middle = median(elapsed)
                    results[method] = middle, max(misses), min(calls), max(calls)
                    methods.writerow([job, case, method, middle, min(elapsed), max(elapsed),
                                      max(misses), min(calls), max(calls)])
                best_time, best = min((v[0], m) for m, v in results.items()
                                      if m != "adaptive" and v[1] == 0)
                adaptive, misses, min_groups, max_groups = results["adaptive"]
                assert min_groups == max_groups
                writer.writerow([job, case, best, best_time, adaptive, median(plans[case].values()),
                                 round(100 * (adaptive / best_time - 1), 3), misses, min_groups])
