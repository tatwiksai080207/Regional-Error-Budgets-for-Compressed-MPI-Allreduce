"""Regenerate and verify the recorded cluster summaries using Python 3.10+."""

import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "window_budget"
RUNS = {
    "cluster": ("35454_pilot", "35455_matched", "35456_matched",
                "35457_large", "35459_large", "35460_large"),
    "adaptive": ("35557_adaptive", "35558_adaptive", "35559_adaptive"),
    "attribution": ("35565_attribution", "35566_attribution"),
    "profile_original_pair": ("35575_profile", "35576_profile"),
    "profile_second_pair": ("35569_profile", "35570_profile", "35571_profile"),
    "replay": ("35573_replay", "35574_replay"),
}
EXPECTED_ROWS = {
    "cluster_summary.csv": 216,
    "adaptive_methods.csv": 150,
    "adaptive_comparison.csv": 15,
    "attribution_summary.csv": 30,
    "profile_original_pair.csv": 24,
    "profile_second_pair.csv": 36,
    "step48_profile_contrasts.csv": 5,
    "step48_network_replay.csv": 2,
}


def run_parser(work, parser, *args, output=None):
    env = {**os.environ, "PYTHONOPTIMIZE": "", "PYTHONUTF8": "1"}
    command = [sys.executable, str(work / parser), *map(str, args)]
    if output is None:
        subprocess.run(command, cwd=work, env=env, check=True)
    else:
        with (work / output).open("wb") as stream:
            subprocess.run(command, cwd=work, env=env, stdout=stream, check=True)


def regenerate(work):
    evidence = work / "evidence"
    evidence.mkdir()
    for parser in EXPERIMENT.glob("summarize*.py"):
        shutil.copyfile(parser, work / parser.name)
    logs = {}
    for group, runs in RUNS.items():
        logs[group] = [evidence / f"{job}.log" for job in runs]
        for log in logs[group]:
            shutil.copyfile(EXPERIMENT / "evidence" / log.name, log)

    run_parser(work, "summarize.py", output="cluster_summary.csv")
    run_parser(work, "summarize_adaptive.py", work / "adaptive_methods.csv",
               *logs["adaptive"], output="adaptive_comparison.csv")
    run_parser(work, "summarize_attribution.py", *logs["attribution"],
               output="attribution_summary.csv")
    for group in ("profile_original_pair", "profile_second_pair"):
        run_parser(work, "summarize_profile_steps.py", *logs[group],
                   output=f"{group}.csv")
    run_parser(work, "summarize_profile_replay.py", work)


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.reader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, metavar="NEW_DIRECTORY",
                        help="save verified CSVs to a directory that does not exist yet")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="nhpc-evidence-") as temp:
        work = Path(temp)
        regenerate(work)
        for name, count in EXPECTED_ROWS.items():
            actual = csv_rows(work / name)
            expected = csv_rows(EXPERIMENT / name)
            if len(actual) != count + 1 or actual != expected:
                raise ValueError(f"{name} differs from the checked-in table or row count")
            print(f"Verified {name} ({count} data rows)")
        if args.output is not None:
            args.output.mkdir(parents=True)
            for name in EXPECTED_ROWS:
                shutil.copyfile(work / name, args.output / name)


if __name__ == "__main__":
    main()
