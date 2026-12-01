"""Create reproducible 70/30 train/test splits and five CV folds.

Cross-validation folds contain ONLY training files. The held-out test files
must not influence model selection. This script overwrites splits.json: only
run it after agreeing with teammates to regenerate the committed splits.

Usage: python3 scripts/make_splits.py
Output: data/processed/splits.json
"""

import argparse
import ast
import json
import random
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"


def check_file(rel: str) -> str:
    """Return 'ok', 'empty', or 'unparsable' for a file under data/raw."""
    text = (RAW / rel).read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        return "empty"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ast.parse(text)
    except (SyntaxError, ValueError):
        return "unparsable"
    return "ok"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=329)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--test-ratio", type=float, default=0.3)
    parser.add_argument("--max-files-per-project", type=int, default=300)
    args = parser.parse_args()

    if args.folds < 2:
        parser.error("--folds must be at least 2")
    if not 0 < args.test_ratio < 1:
        parser.error("--test-ratio must be between 0 and 1")
    if args.max_files_per_project < 0:
        parser.error("--max-files-per-project must be >= 0")

    rng = random.Random(args.seed)
    train, test = [], []
    folds = [[] for _ in range(args.folds)]
    skipped_empty = 0
    skipped_unparsable = []

    for project in sorted(p for p in RAW.iterdir() if p.is_dir()):
        all_files = sorted(f.relative_to(RAW).as_posix() for f in project.rglob("*.py"))
        files = []
        for rel in all_files:
            status = check_file(rel)
            if status == "ok":
                files.append(rel)
            elif status == "empty":
                skipped_empty += 1
            else:
                skipped_unparsable.append(rel)

        rng.shuffle(files)
        if args.max_files_per_project:
            files = files[: args.max_files_per_project]

        cut = int(len(files) * (1 - args.test_ratio))
        project_train = files[:cut]
        project_test = files[cut:]
        train.extend(project_train)
        test.extend(project_test)

        # Crucial fix: use only the development/training files for CV.
        for i, file_path in enumerate(project_train):
            folds[i % args.folds].append(file_path)

    # Fail before writing if the partitions overlap or omit train files.
    train_set, test_set = set(train), set(test)
    fold_files = [file_path for fold in folds for file_path in fold]
    assert train_set.isdisjoint(test_set), "Train/test overlap"
    assert test_set.isdisjoint(fold_files), "Final test files appear in CV folds"
    assert len(fold_files) == len(set(fold_files)), "A CV file appears more than once"
    assert set(fold_files) == train_set, "CV folds must cover exactly the training set"
    assert all(folds), "A CV fold is empty: collect more training files or reduce folds"

    out = ROOT / "data" / "processed" / "splits.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "seed": args.seed,
                "test_ratio": args.test_ratio,
                "max_files_per_project": args.max_files_per_project,
                "skipped_empty": skipped_empty,
                "skipped_unparsable": skipped_unparsable,
                "train": train,
                "test": test,
                "folds": folds,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"train={len(train)} test={len(test)} folds={[len(f) for f in folds]} -> {out}")
    print(f"skipped: {skipped_empty} empty, {len(skipped_unparsable)} unparsable")


if __name__ == "__main__":
    main()

