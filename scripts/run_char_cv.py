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
    char_cv_summary_{smoothing}.csv      one row per finished order, rewritten
                                         after every order
"""
import argparse
import csv
import json
import os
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
    """Seconds recorded by an earlier run, so a resumed run keeps them."""
    if not csv_path.exists():
        return {}
    with csv_path.open(newline="", encoding="utf-8") as f:
        return {row["model"]: row.get("seconds", "") for row in csv.DictReader(f)}


def write_rows(csv_path: Path, rows: list[dict]) -> None:
    temp = csv_path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, csv_path)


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
    previous_seconds = read_previous_seconds(csv_path)

    finished: dict[int, dict] = {}
    for n in sorted(set(args.orders)):
        name = f"char-{n}gram"
        destination = output / f"{name}_{args.smoothing}_cv.json"
        if destination.exists() and not args.overwrite:
            print(f"{name}: {destination.name} exists, skipping (use --overwrite to redo)", flush=True)
            summary = json.loads(destination.read_text())
            seconds = previous_seconds.get(name, "")
        else:
            factory = lambda n=n: NGramModel(n=n, level="char", smoothing=args.smoothing, k=args.k_smoothing)
            started = time.perf_counter()
            summary = run_cv(factory, folds, max_samples=args.max_samples, save=False)
            seconds = round(time.perf_counter() - started, 1)
            destination.write_text(json.dumps(summary, indent=1))
            print(f"{name}: saved {destination} ({seconds}s)", flush=True)

        row = {"model": name, "smoothing": args.smoothing}
        for metric in METRICS:
            row[f"{metric}_mean"] = summary[metric]["mean"]
            row[f"{metric}_std"] = summary[metric]["std"]
        row["seconds"] = seconds
        finished[n] = row
        write_rows(csv_path, [finished[i] for i in sorted(finished)])

    print(f"Saved {len(finished)} configuration summaries to {csv_path}")


if __name__ == "__main__":
    main()
