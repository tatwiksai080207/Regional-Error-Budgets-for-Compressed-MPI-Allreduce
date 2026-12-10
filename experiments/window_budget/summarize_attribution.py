"""Validate matched ablation logs and emit per-allocation summaries."""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

METHODS = ("mpi", "one_tight", "split_tight", "split_regional", "online")
STEPS = ("01", "24", "48")
TRIALS = 15
WINDOWS = 32


def read_job(path):
    lines = path.read_text().splitlines()
    assert lines[-1] == "COMPLETE", path
    hashes = [line for line in lines if re.match(r"^[0-9a-f]{64}  ", line)]
    assert len(hashes) >= 8
    step = None
    cuts, trials = {}, defaultdict(dict)
    for line in lines:
        if line.startswith("CASE "):
            _, step = line.split()
            assert step in STEPS and step not in cuts
        elif line.startswith("CUTS,"):
            cuts[step] = list(map(int, line.split(",")[1:]))
        elif line.startswith("OBS,"):
            _, method, rep, ms, payload, sends, bad = line.split(",")
            assert method in METHODS and int(rep) not in trials[step, method]
            trials[step, method][int(rep)] = float(ms), int(payload), int(sends), int(bad)
    assert set(cuts) == set(STEPS)
    assert set(trials) == {(s, m) for s in STEPS for m in METHODS}
    rows = {}
    for step in STEPS:
        ends = cuts[step]
        assert ends == sorted(set(ends)) and ends[-1] == WINDOWS and ends[0] > 0
        expected_split_sends = 4 * sum((b-a+1)//2 for a,b in zip([0]+ends, ends))
        for method in METHODS:
            rep = trials[step, method]
            assert set(rep) == set(range(TRIALS))
            ms, bytes_, messages, bad = zip(*rep.values())
            assert min(ms) > 0 and len(set(bytes_)) == 1 and len(set(messages)) == 1
            expected = 0 if method == "mpi" else 2*WINDOWS if method == "one_tight" else expected_split_sends
            assert messages[0] == expected, (path, step, method, messages[0], expected)
            assert bool(bytes_[0]) == bool(expected)
            rows[step, method] = (median(ms), min(ms), max(ms),
                                  None if method == "mpi" else bytes_[0],
                                  None if method == "mpi" else messages[0], max(bad))
        assert rows[step,"split_regional"][3:] == rows[step,"online"][3:]
    return hashes, cuts, rows


def main(paths):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["job", "step", "policy", "cuts_mib", "median_ms", "min_ms", "max_ms",
                     "explicit_wavecs_send_bytes", "explicit_wavecs_sends", "max_regional_violations"])
    identity = None
    for name in paths:
        path = Path(name)
        hashes, cuts, rows = read_job(path)
        invariants = hashes, cuts, {key: value[3:] for key, value in rows.items()}
        if identity is None:
            identity = invariants
        assert identity == invariants, f"Different artifact or counters in {path}"
        job = path.stem.split("_")[0]
        for step in STEPS:
            for method in METHODS:
                boundaries = [WINDOWS] if method in ("mpi", "one_tight") else cuts[step]
                writer.writerow([job, step, method, "|".join(map(str, boundaries)), *rows[step, method]])


if __name__ == "__main__":
    main(sys.argv[1:])
