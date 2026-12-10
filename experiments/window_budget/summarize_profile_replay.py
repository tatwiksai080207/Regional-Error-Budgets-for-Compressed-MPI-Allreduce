"""Combine per-allocation step-48 paired contrasts and validate network replays."""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

def profile_row(path):
    lines = path.read_text().splitlines()
    assert lines[-1] == "COMPLETE"
    host = "+".join(lines[:2])
    step = None
    trials = defaultdict(dict)
    for line in lines:
        if line.startswith("CASE "):
            step = line.split()[1]
        if step == "48" and line.startswith("PROFILE,"):
            _, label, rep, *values = line.split(",")
            trials[label][int(rep)] = [float(x) for x in values]
    assert set(trials) == {"tight_off", "regional_off", "tight_on", "regional_on"}
    reps = range(20)
    assert all(set(t) == set(reps) for t in trials.values())
    def contrast(metric, suffix):
        a, b = trials["tight_" + suffix], trials["regional_" + suffix]
        return median(metric(b[i]) - metric(a[i]) for i in reps)
    def work(v):
        return sum(v[4:7]) + sum(v[8:11])
    def wait(v):
        return max(v[7], v[11])
    def wall(v):
        return v[0]
    med = {label: median(wall(x) for x in t.values()) for label, t in trials.items()}
    return [path.stem.split("_")[0], host,
            med["tight_off"], med["regional_off"], contrast(wall, "off"),
            med["tight_on"], med["regional_on"], contrast(wall, "on"),
            contrast(work, "on"), contrast(wait, "on")]


def replay_row(path, expected_bytes):
    lines = path.read_text().splitlines()
    assert lines[-1] == "COMPLETE"
    traces, times = {}, defaultdict(dict)
    for line in lines:
        if line.startswith("TRACE,"):
            _, regional, count, payload = line.split(",")
            assert int(count) == 64
            traces[int(regional)] = int(payload)
        elif line.startswith("REPLAY,"):
            _, regional, rep, ms = line.split(",")
            assert int(rep) not in times[int(regional)] and float(ms) > 0
            times[int(regional)][int(rep)] = float(ms)
    assert traces == expected_bytes
    assert set(times) == {0, 1} and all(set(t) == set(range(30)) for t in times.values())
    a, b = (median(times[k].values()) for k in (0, 1))
    return [path.stem.split("_")[0], "+".join(lines[:2]), a, b, 100*(b/a-1)]


if __name__ == "__main__":
    root = Path(sys.argv[1])
    logs = root / "evidence"
    profiles = sorted(logs.glob("*_profile.log"))
    with (root / "step48_profile_contrasts.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["job","hosts","tight_off_ms","regional_off_ms","paired_off_delta_ms",
                         "tight_on_ms","regional_on_ms","paired_on_delta_ms",
                         "paired_codec_sum_cpu_delta_ms","paired_max_wait_delta_ms"])
        for path in profiles:
            writer.writerow(profile_row(path))
    expected = {}
    for line in profiles[0].read_text().split("CASE 48\n")[1].splitlines():
        if line.startswith("PROFILE,"):
            fields = line.split(",")
            expected[int(fields[1].startswith("regional"))] = int(fields[4])
    with (root / "step48_network_replay.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["job","hosts","tight_ms","regional_ms","regional_change_pct"])
        for path in sorted(logs.glob("*_replay.log")):
            writer.writerow(replay_row(path, expected))
