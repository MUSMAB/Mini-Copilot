"""Evaluate 20 n-gram configurations on the five DEVELOPMENT folds.

Run from repo root: python3 scripts/run_ngram_cv.py --max-samples 20
Requires backend/mini_copilot/models/ngram.py and data/processed/splits.json.
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from mini_copilot.data.loader import load_splits
from mini_copilot.evaluation.cross_validation import run_cv
from mini_copilot.models.ngram import NGramModel


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--max-samples", type=int, default=20)
    cli.add_argument("--smoothing", choices=("add-k", "backoff"), default="backoff")
    cli.add_argument("--k-smoothing", type=float, default=1.0)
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

    output = ROOT / "experiments" / "results"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for level in ("word", "char"):
        for n in range(1, 11):
            factory = lambda n=n, level=level: NGramModel(
                n=n, level=level, smoothing=args.smoothing, k=args.k_smoothing
            )
            summary = run_cv(factory, folds, max_samples=args.max_samples, save=True)
            row = {"model": f"{level}-{n}gram", "smoothing": args.smoothing}
            for metric in ("top1", "top5", "edit_distance", "valid"):
                row[f"{metric}_mean"] = summary[metric]["mean"]
                row[f"{metric}_std"] = summary[metric]["std"]
            rows.append(row)

    destination = output / "ngram_cv_summary.csv"
    with destination.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} configuration summaries to {destination}")


if __name__ == "__main__":
    main()
