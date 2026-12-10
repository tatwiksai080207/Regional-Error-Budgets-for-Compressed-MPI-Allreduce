"""Validate complete Ganana profile logs and emit per-job summaries to stdout."""

import argparse
import csv
import math
import re
import sys
from pathlib import Path
from statistics import median


STEPS = ("01", "24", "48")
METHODS = ("tight", "regional")
MODES = ("off", "on")
LABELS = tuple(f"{method}_{mode}" for method in METHODS for mode in MODES)
REPS = set(range(20))
EXPECTED_CUTS = (18, 32)
HASH_LINE = re.compile(r"^([0-9a-f]{64}) [ *](.+)$")
METRIC_COLUMNS = [
    f"rank{rank}_{metric}_median_{unit}_ms"
    for rank in range(2)
    for metric, unit in (
        ("cpr", "cpu"), ("dpr", "cpu"), ("hpr", "cpu"), ("wait", "wall")
    )
]


def read_job(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[-1] != "COMPLETE" or lines.count("COMPLETE") != 1:
        raise ValueError(f"{path}: expected one final COMPLETE marker")
    hashes, cuts, trials = {}, {}, {}
    step = None
    for number, line in enumerate(lines, start=1):
        try:
            match = HASH_LINE.fullmatch(line)
            if match:
                digest, filename = match.groups()
                if filename in hashes:
                    raise ValueError(f"duplicate artifact hash for {filename}")
                hashes[filename] = digest
            elif line.startswith("CASE "):
                _, step = line.split()
                if step not in STEPS or step in trials:
                    raise ValueError(f"unexpected or duplicate case {step}")
                trials[step] = {label: {} for label in LABELS}
            elif line.startswith("CUTS,"):
                if step not in trials or step in cuts:
                    raise ValueError("CUTS requires a case without a previous CUTS record")
                cuts[step] = tuple(map(int, line.split(",")[1:]))
                if cuts[step] != EXPECTED_CUTS:
                    raise ValueError(f"unexpected cuts {cuts[step]}")
            elif line.startswith("PROFILE,"):
                _, label, rep, wall, payload, sends, violations, *metrics = line.split(",")
                rep = int(rep)
                if step not in cuts or label not in LABELS or rep not in REPS:
                    raise ValueError(f"unexpected profile record for {step}/{label}/{rep}")
                if rep in trials[step][label]:
                    raise ValueError(f"duplicate profile record for {step}/{label}/{rep}")
                wall = float(wall)
                counters = (int(payload), int(sends), int(violations))
                metrics = tuple(map(float, metrics))
                if not math.isfinite(wall) or wall <= 0:
                    raise ValueError("expected a finite, positive wall time")
                if counters[0] <= 0 or counters[1] <= 0 or counters[2] != 0:
                    raise ValueError("expected positive send counters and zero violations")
                if len(metrics) != len(METRIC_COLUMNS) or not all(map(math.isfinite, metrics)):
                    raise ValueError("expected eight finite profile metrics")
                if label.endswith("_on") and any(value <= 0 for value in metrics):
                    raise ValueError("expected positive work and wait times with profiling on")
                if label.endswith("_off") and any(value != 0 for value in metrics):
                    raise ValueError("expected zero work and wait times with profiling off")
                trials[step][label][rep] = wall, counters, metrics
        except ValueError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
    if not hashes or set(cuts) != set(STEPS):
        raise ValueError(f"{path}: missing artifact hashes or cases")

    rows, job_counters = [], {}
    for step in STEPS:
        for method in METHODS:
            mode_counters = set()
            for mode in MODES:
                label = f"{method}_{mode}"
                repetitions = trials[step][label]
                if set(repetitions) != REPS:
                    missing = sorted(REPS - repetitions.keys())
                    raise ValueError(f"{path}: missing repetitions {missing} for {step}/{label}")
                wall, counters, metrics = zip(*repetitions.values())
                if len(set(counters)) != 1:
                    raise ValueError(f"{path}: inconsistent counters across repetitions for {step}/{label}")
                mode_counters.add(counters[0])
                rows.append([
                    step, label, "|".join(map(str, cuts[step])),
                    median(wall), min(wall), max(wall), *counters[0],
                    *map(median, zip(*metrics)),
                ])
            if len(mode_counters) != 1:
                raise ValueError(f"{path}: counters differ between profiling modes for {step}/{method}")
            job_counters[step, method] = mode_counters.pop()
    return (hashes, cuts, job_counters), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+", help="complete Ganana job logs")
    args = parser.parse_args()
    identity, output, jobs = None, [], set()
    for path in args.logs:
        try:
            invariants, rows = read_job(path)
            if identity is not None and invariants != identity:
                raise ValueError(f"{path}: artifact hashes, cuts or send counters differ from the first job")
            identity = invariants
            job = path.parent.name if path.name == "output.log" else path.stem.split("_", 1)[0]
            if not job or job in jobs:
                raise ValueError(f"{path}: missing or duplicate job identifier {job!r}")
            jobs.add(job)
            output.extend([job, *row] for row in rows)
        except (OSError, ValueError) as error:
            parser.error(str(error))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow([
        "job", "step", "label", "cuts_mib", "median_ms", "min_ms", "max_ms",
        "explicit_wavecs_send_bytes", "explicit_wavecs_sends", "max_regional_violations",
        *METRIC_COLUMNS,
    ])
    writer.writerows(output)


if __name__ == "__main__":
    main()
