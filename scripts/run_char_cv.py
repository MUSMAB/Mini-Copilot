"""Evaluate the character n-gram model on the five DEVELOPMENT folds.

Run from repo root:
    .venv/bin/python scripts/run_char_cv.py

Options: --orders 1 2 3 ... (default 1..10), --smoothing {add-k,backoff}
(default backoff), --k-smoothing 1.0, --max-samples 20, --overwrite.

Keep --max-samples at 20 for real runs: the same questions are asked in the
word n-gram and AST results, so the numbers are only comparable at 20. Smaller
values are for smoke tests only.

Writes to experiments/results/char/ and never to experiments/results/ itself:
    char-{n}gram_{smoothing}_cv.json     one per order (skipped if it exists,
                                         unless --overwrite is passed)
    char_cv_summary_{smoothing}.csv      one row per order JSON found in the
                                         folder, rebuilt from those JSONs after
                                         every order this process runs and once
                                         more at the end

The CSV is only a view of the JSONs, so several processes can each run some of
the orders (e.g. --orders 4, --orders 5, ...) in the same folder. Whichever
process finishes last rebuilds the whole table. If two processes finish within
milliseconds of each other a row can be missing; running this script again
(every order is skipped) rebuilds the CSV.

seconds is the wall-clock time of the order in the process that ran it, so it
is larger when several processes share the machine. It is taken from this
process if it ran the order, otherwise from the existing CSV row, otherwise
from a "saved ... (Ns)" line in a run*.log file in the same folder.
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from mini_copilot.data.loader import load_splits
from mini_copilot.evaluation.cross_validation import run_cv
from mini_copilot.models.ngram import NGramModel

METRICS = ("top1", "top5", "edit_distance", "valid")


def read_previous_seconds(csv_path: Path) -> dict[str, str]:
    """Seconds already recorded in the CSV, keyed by model name."""
    if not csv_path.exists():
        return {}
    with csv_path.open(newline="", encoding="utf-8") as f:
        return {row["model"]: row.get("seconds", "") for row in csv.DictReader(f)}


def read_logged_seconds(folder: Path, smoothing: str) -> dict[int, str]:
    """Seconds from "char-Ngram: saved <...>_{smoothing}_cv.json (Ns)" lines in folder/run*.log.

    If an order appears more than once, the line in the most recently written log wins.
    """
    pattern = re.compile(rf"^char-(\d+)gram: saved .*_{re.escape(smoothing)}_cv\.json \(([\d.]+)s\)\s*$")
    seconds: dict[int, str] = {}
    for log in sorted(folder.glob("run*.log"), key=lambda p: p.stat().st_mtime):
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            match = pattern.match(line)
            if match:
                seconds[int(match.group(1))] = match.group(2)
    return seconds


def write_rows(csv_path: Path, rows: list[dict]) -> None:
    # The temp name includes the PID so two processes never write to the same temp file.
    temp = csv_path.with_name(f"{csv_path.name}.{os.getpid()}.tmp")
    try:
        with temp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp, csv_path)
    finally:
        temp.unlink(missing_ok=True)  # only still there if something failed before the replace


def rebuild_summary(folder: Path, smoothing: str, measured: dict[int, float] | None = None) -> list[dict]:
    """Rebuild char_cv_summary_{smoothing}.csv from every char-*gram_{smoothing}_cv.json in folder.

    measured holds seconds timed by this process (order -> seconds). Returns the rows written, by order.
    """
    measured = measured or {}
    csv_path = folder / f"char_cv_summary_{smoothing}.csv"
    recorded = read_previous_seconds(csv_path)
    logged = read_logged_seconds(folder, smoothing)
    name_pattern = re.compile(rf"char-(\d+)gram_{re.escape(smoothing)}_cv\.json")

    summaries: dict[int, dict] = {}
    for path in folder.glob(f"char-*gram_{smoothing}_cv.json"):
        match = name_pattern.fullmatch(path.name)
        if not match:
            continue
        try:
            summaries[int(match.group(1))] = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            # Another process is part-way through writing it; that process rebuilds the CSV when it is done.
            print(f"WARNING: {path.name} is not valid JSON yet, left out of the CSV", flush=True)

    rows = []
    for n in sorted(summaries):
        name = f"char-{n}gram"
        row = {"model": name, "smoothing": smoothing}
        for metric in METRICS:
            row[f"{metric}_mean"] = summaries[n][metric]["mean"]
            row[f"{metric}_std"] = summaries[n][metric]["std"]
        row["seconds"] = measured[n] if n in measured else (recorded.get(name) or logged.get(n, ""))
        rows.append(row)
    if rows:
        write_rows(csv_path, rows)
    return rows


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--orders", type=int, nargs="+", choices=range(1, 11), metavar="N",
        default=list(range(1, 11)), help="n-gram orders to run, 1 to 10 (default: all)",
    )
    cli.add_argument("--smoothing", choices=("add-k", "backoff"), default="backoff")
    cli.add_argument("--k-smoothing", type=float, default=1.0)
    cli.add_argument("--max-samples", type=int, default=20)
    cli.add_argument("--overwrite", action="store_true", help="re-run orders whose JSON already exists")
    args = cli.parse_args()

    splits = load_splits()
    folds = splits["folds"]
    train = set(splits["train"])
    test = set(splits["test"])
    fold_files = [f for fold in folds for f in fold]
    if len(folds) != 5:
        raise ValueError("Expected exactly five CV folds")
    if train & test or test & set(fold_files) or train != set(fold_files):
        raise ValueError(
            "Invalid data splits: folds must cover only the 70% development "
            "set and be disjoint from the final 30% test set. "
            "Correct scripts/make_splits.py and regenerate splits.json first."
        )
    if len(fold_files) != len(set(fold_files)):
        raise ValueError("A source file appears in more than one fold")
    if any(not fold for fold in folds):
        raise ValueError("All five folds must have at least one file")

    if args.max_samples != 20:
        print(f"WARNING: --max-samples is {args.max_samples}, not 20; do not use these results.", flush=True)

    output = ROOT / "experiments" / "results" / "char"
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / f"char_cv_summary_{args.smoothing}.csv"

    measured: dict[int, float] = {}  # orders this process ran, with their seconds
    for n in sorted(set(args.orders)):
        name = f"char-{n}gram"
        destination = output / f"{name}_{args.smoothing}_cv.json"
        if destination.exists() and not args.overwrite:
            print(f"{name}: {destination.name} exists, skipping (use --overwrite to redo)", flush=True)
            continue
        factory = lambda n=n: NGramModel(n=n, level="char", smoothing=args.smoothing, k=args.k_smoothing)
        started = time.perf_counter()
        summary = run_cv(factory, folds, max_samples=args.max_samples, save=False)
        measured[n] = round(time.perf_counter() - started, 1)
        destination.write_text(json.dumps(summary, indent=1))
        print(f"{name}: saved {destination} ({measured[n]}s)", flush=True)
        rebuild_summary(output, args.smoothing, measured)

    rows = rebuild_summary(output, args.smoothing, measured)
    print(f"Saved {len(rows)} configuration summaries to {csv_path}")


if __name__ == "__main__":
    main()
