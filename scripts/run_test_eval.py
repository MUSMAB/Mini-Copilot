"""Score the chosen models once on the held-out TEST set.

Run from repo root, after the models and settings were picked with
cross-validation on the development folds:
    .venv/bin/python scripts/run_test_eval.py --char-n 5 --hybrid-weight 0.55 --hybrid-filtered

Options: --char-n N (char n-gram is skipped without it), --char-smoothing,
--word-n (default 10), --word-smoothing (default backoff), --hybrid-weight W
(the hybrid is skipped without it), --hybrid-smoothing (default backoff),
--hybrid-filtered, --limit-files N (debug only), --overwrite.

Every model is trained on all of splits["train"] and scored on splits["test"],
with the same questions (make_samples(..., 20)) and the same four metrics as
cross_validation.run_cv. Results go to experiments/results/test_set/
test_set.json and test_set.csv. With --limit-files they go to
experiments/results/test_set/debug/ instead, and only the first N train files
and the first N test files are used. Existing files are never overwritten
unless --overwrite is passed.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from mini_copilot.data.loader import load_splits, read_source
from mini_copilot.evaluation.metrics import normalized_edit_distance, top1_accuracy, topk_accuracy
from mini_copilot.evaluation.simulate import make_samples
from mini_copilot.models.ast_model import ASTModel
from mini_copilot.models.base import Predictor
from mini_copilot.models.hybrid import HybridModel
from mini_copilot.models.hybrid_filtered import FilteredHybridModel
from mini_copilot.models.ngram import NGramModel
from mini_copilot.parsing.tolerant_parser import completes_to_valid_python

MAX_SAMPLES = 20
METRICS = ("top1", "top5", "edit_distance", "valid")
OUTPUT = ROOT / "experiments" / "results" / "test_set"

WARNING = """\
==============================================================================
WARNING: the test set must be scored ONCE, after the models and their settings
were chosen with cross-validation on the development folds. Do not tune
anything on these numbers, and do not re-run this to compare settings.
=============================================================================="""


def evaluate(model: Predictor, contexts: list[str], targets: list[str]) -> dict[str, float]:
    """The four metrics, computed the way cross_validation.run_cv does for one fold."""
    predictions = [model.predict(context, 5) for context in contexts]
    valid = [completes_to_valid_python(c, p[0]) for c, p in zip(contexts, predictions) if p]
    return {
        "top1": top1_accuracy(predictions, targets),
        "top5": topk_accuracy(predictions, targets, 5),
        "edit_distance": mean(
            normalized_edit_distance(p[0] if p else "", t) for p, t in zip(predictions, targets)
        ),
        "valid": mean(valid) if valid else 0.0,
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--char-n", type=int, choices=range(1, 11), metavar="N", help="char n-gram order")
    cli.add_argument("--char-smoothing", choices=("add-k", "backoff"), default="backoff")
    cli.add_argument("--word-n", type=int, choices=range(1, 11), metavar="N", default=10)
    cli.add_argument("--word-smoothing", choices=("add-k", "backoff"), default="backoff")
    cli.add_argument("--hybrid-weight", type=float, help="n-gram weight of the hybrid")
    cli.add_argument("--hybrid-smoothing", choices=("add-k", "backoff"), default="backoff")
    cli.add_argument("--hybrid-filtered", action="store_true", help="also score the syntax-filtered hybrid")
    cli.add_argument("--limit-files", type=int, help="debug only: use the first N train and N test files")
    cli.add_argument("--overwrite", action="store_true", help="replace existing result files")
    args = cli.parse_args()
    if args.hybrid_filtered and args.hybrid_weight is None:
        cli.error("--hybrid-filtered needs --hybrid-weight")
    if args.limit_files is not None and args.limit_files < 1:
        cli.error("--limit-files must be at least 1")

    print(WARNING, flush=True)

    output = OUTPUT / "debug" if args.limit_files else OUTPUT
    json_path, csv_path = output / "test_set.json", output / "test_set.csv"
    existing = [p for p in (json_path, csv_path) if p.exists()]
    if existing and not args.overwrite:
        names = "\n  ".join(str(p) for p in existing)
        sys.exit(f"Refusing to overwrite existing files (pass --overwrite to replace them):\n  {names}")

    splits = load_splits()
    train_files, test_files = list(splits["train"]), list(splits["test"])
    if set(train_files) & set(test_files):
        raise ValueError("splits['train'] and splits['test'] must be disjoint")
    if args.limit_files:
        train_files, test_files = train_files[: args.limit_files], test_files[: args.limit_files]
        print(f"DEBUG RUN: only {len(train_files)} train and {len(test_files)} test files.", flush=True)

    # name -> (model, config). The filtered model reuses the hybrid's trained state.
    models: dict[str, tuple[Predictor, dict]] = {}
    if args.char_n is not None:
        model = NGramModel(args.char_n, "char", args.char_smoothing)
        models[model.name] = (model, {"level": "char", "n": args.char_n, "smoothing": args.char_smoothing})
    model = NGramModel(args.word_n, "word", args.word_smoothing)
    models[model.name] = (model, {"level": "word", "n": args.word_n, "smoothing": args.word_smoothing})
    models["ast"] = (ASTModel(), {})
    if args.hybrid_weight is not None:
        hybrid = HybridModel(NGramModel(10, "word", args.hybrid_smoothing), ASTModel(), args.hybrid_weight)
        config = {"ngram": "word-10gram", "smoothing": args.hybrid_smoothing, "ngram_weight": args.hybrid_weight}
        models[hybrid.name] = (hybrid, config)
        if args.hybrid_filtered:
            filtered = FilteredHybridModel(hybrid)
            models[filtered.name] = (filtered, {**config, "filtered": True})

    sources = [read_source(f) for f in train_files]
    contexts, targets = [], []
    for f in test_files:
        for context, word in make_samples(read_source(f), MAX_SAMPLES):
            contexts.append(context)
            targets.append(word)
    print(f"{len(sources)} train files, {len(test_files)} test files, {len(contexts)} test samples", flush=True)

    results = {}
    for name, (model, config) in models.items():
        started = time.perf_counter()
        if not isinstance(model, FilteredHybridModel):  # it shares the hybrid, which is already trained
            model.train(sources)
        trained = time.perf_counter() - started
        metrics = evaluate(model, contexts, targets)
        results[name] = {
            "config": config,
            "n_train_files": len(sources),
            "n_test_files": len(test_files),
            "n_samples": len(contexts),
            **metrics,
        }
        print(
            f"{name}: " + "  ".join(f"{m}={metrics[m]:.4f}" for m in METRICS)
            + f"  (train {trained:.0f}s, total {time.perf_counter() - started:.0f}s)",
            flush=True,
        )

    output.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(results, indent=1))
    fields = ["model", "config", "n_train_files", "n_test_files", "n_samples", *METRICS]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for name, entry in results.items():
            row = {k: entry[k] for k in fields if k in entry}
            row["model"] = name
            row["config"] = " ".join(f"{k}={v}" for k, v in entry["config"].items())
            writer.writerow(row)
    print(f"Saved {len(results)} model results to {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
