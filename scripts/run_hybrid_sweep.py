"""Sweep the hybrid's n-gram weight on the five DEVELOPMENT folds.

Run from repo root:
    .venv/bin/python scripts/run_hybrid_sweep.py

Options: --weights 0.3 0.4 ... (default 0.3 0.4 0.5 0.55 0.6 0.7 0.8),
--filtered-weight 0.55, --max-samples 20, --overwrite, --exact-k.

Each fold trains the word 10-gram (add-k and backoff) and the AST model once
and caches their predictions for every test sample. Every weight is then scored
by the real HybridModel from hybrid.py, fed by predictors that replay the cache,
so the fusion code is not copied here. With backoff, the weight given by
--filtered-weight is also scored through FilteredHybridModel.

Keep --max-samples at 20 for real runs: the same questions are asked in the
word n-gram, char n-gram and AST results, so the numbers are only comparable at
20. At 20 the add-k, w=0.55 result must equal experiments/results/hybrid_cv.json
(checked after every fold, so a mismatch stops the run early). If it does not,
the likely cause is that the top 15 of a top-30 list differs from a top-15 list;
re-run with --exact-k, which also caches predict(context, 15).

Writes to experiments/results/hybrid_sweep/ and never to experiments/results/
itself. It refuses to overwrite existing files unless --overwrite is passed:
    hybrid_{smoothing}_w{weight}.json
    hybrid_backoff_w{weight}_filtered.json
    hybrid_sweep_summary.csv
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from mini_copilot.data.loader import fold_split, load_splits, read_source
from mini_copilot.evaluation.metrics import normalized_edit_distance, top1_accuracy, topk_accuracy
from mini_copilot.evaluation.simulate import make_samples
from mini_copilot.models.ast_model import ASTModel
from mini_copilot.models.base import Predictor
from mini_copilot.models.hybrid import HybridModel
from mini_copilot.models.hybrid_filtered import FilteredHybridModel
from mini_copilot.models.ngram import NGramModel
from mini_copilot.parsing.tolerant_parser import completes_to_valid_python

SMOOTHINGS = ("add-k", "backoff")
METRICS = ("top1", "top5", "edit_distance", "valid")
DEEP = 30  # FilteredHybridModel asks the hybrid for 30, and the hybrid then asks each model for 30
SHALLOW = 15  # HybridModel asks each model for max(15, k) = 15 when k = 5
REFERENCE = ROOT / "experiments" / "results" / "hybrid_cv.json"
OUTPUT = ROOT / "experiments" / "results" / "hybrid_sweep"
TOLERANCE = 1e-9
SPOT_CHECK = 100  # samples per fold used to test that top-30[:15] equals top-15


class ReplayPredictor(Predictor):
    """Plays back predictions computed once per context; nothing is trained or re-run."""

    name = "replay"

    def __init__(self, deep: dict[str, list[str]], shallow: dict[str, list[str]] | None = None):
        self.deep = deep  # context -> predict(context, 30)
        self.shallow = shallow  # context -> predict(context, 15), only with --exact-k

    def train(self, sources: list[str]) -> None:
        pass

    def predict(self, context: str, k: int = 5) -> list[str]:
        if self.shallow is not None and k == SHALLOW:
            return self.shallow[context]
        return self.deep[context][:k]


def config_name(smoothing: str, weight: float, filtered: bool) -> str:
    return f"hybrid_{smoothing}_w{weight:g}" + ("_filtered" if filtered else "")


def score(model: Predictor, contexts: list[str], targets: list[str], valid_memo: dict) -> dict[str, float]:
    """The four metrics for one fold, computed the way cross_validation.run_cv does."""
    predictions = [model.predict(context, 5) for context in contexts]
    valid = []
    for i, p in enumerate(predictions):
        if p:
            if (i, p[0]) not in valid_memo:
                valid_memo[(i, p[0])] = completes_to_valid_python(contexts[i], p[0])
            valid.append(valid_memo[(i, p[0])])
    return {
        "top1": top1_accuracy(predictions, targets),
        "top5": topk_accuracy(predictions, targets, 5),
        "edit_distance": mean(
            normalized_edit_distance(p[0] if p else "", t) for p, t in zip(predictions, targets)
        ),
        "valid": mean(valid) if valid else 0.0,
    }


def check_fold_against_reference(per_fold: dict[str, list[float]], done: int) -> None:
    reference = json.loads(REFERENCE.read_text())
    for metric in METRICS:
        for k in range(done):
            got, want = per_fold[metric][k], reference[metric]["folds"][k]
            if abs(got - want) > TOLERANCE:
                raise AssertionError(
                    f"add-k w=0.55 does not reproduce {REFERENCE.name}: {metric} fold {k} "
                    f"is {got!r}, expected {want!r}. The likely cause is that the top 15 of a "
                    f"top-30 list is not the same as a top-15 list; re-run with --exact-k."
                )


def summarise(per_fold: dict[str, list[float]]) -> dict:
    return {m: {"mean": mean(v), "std": pstdev(v), "folds": v} for m, v in per_fold.items()}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--weights", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.55, 0.6, 0.7, 0.8])
    cli.add_argument("--filtered-weight", type=float, default=0.55)
    cli.add_argument("--max-samples", type=int, default=20)
    cli.add_argument("--overwrite", action="store_true", help="replace existing result files")
    cli.add_argument("--exact-k", action="store_true", help="also cache predict(context, 15)")
    args = cli.parse_args()

    weights = list(dict.fromkeys(args.weights))
    configs = [(s, w, False) for s in SMOOTHINGS for w in weights] + [("backoff", args.filtered_weight, True)]
    paths = {cfg: OUTPUT / f"{config_name(*cfg)}.json" for cfg in configs}
    summary_path = OUTPUT / "hybrid_sweep_summary.csv"
    existing = [p for p in (*paths.values(), summary_path) if p.exists()]
    if existing and not args.overwrite:
        names = "\n  ".join(str(p) for p in existing)
        sys.exit(f"Refusing to overwrite existing files (pass --overwrite to replace them):\n  {names}")

    reproduction = ("add-k", 0.55, False)
    check_reproduction = args.max_samples == 20
    scored = configs + ([reproduction] if check_reproduction and reproduction not in configs else [])
    if args.max_samples != 20:
        print(f"WARNING: --max-samples is {args.max_samples}, not 20; do not use these results.", flush=True)

    folds = load_splits()["folds"]
    per_fold = {cfg: {m: [] for m in METRICS} for cfg in scored}
    for k in range(len(folds)):
        started = time.perf_counter()
        train_files, test_files = fold_split(folds, k)
        sources = [read_source(f) for f in train_files]
        models = {
            "add-k": NGramModel(10, "word", "add-k"),
            "backoff": NGramModel(10, "word", "backoff"),
            "ast": ASTModel(),
        }
        for model in models.values():
            model.train(sources)

        contexts, targets = [], []
        for f in test_files:
            for context, word in make_samples(read_source(f), args.max_samples):
                contexts.append(context)
                targets.append(word)

        deep = {name: {c: model.predict(c, DEEP) for c in contexts} for name, model in models.items()}
        shallow = {name: None for name in models}
        if args.exact_k:
            shallow = {name: {c: model.predict(c, SHALLOW) for c in contexts} for name, model in models.items()}
        else:
            for name, model in models.items():
                differing = sum(deep[name][c][:SHALLOW] != model.predict(c, SHALLOW) for c in contexts[:SPOT_CHECK])
                if differing:
                    print(
                        f"WARNING: fold {k}: top-30[:15] differs from top-15 for {differing} of "
                        f"{min(SPOT_CHECK, len(contexts))} {name} samples; re-run with --exact-k.",
                        flush=True,
                    )

        valid_memo: dict = {}
        for cfg in scored:
            smoothing, weight, filtered = cfg
            hybrid = HybridModel(
                ReplayPredictor(deep[smoothing], shallow[smoothing]),
                ReplayPredictor(deep["ast"], shallow["ast"]),
                weight,
            )
            model = FilteredHybridModel(hybrid) if filtered else hybrid
            for metric, value in score(model, contexts, targets, valid_memo).items():
                per_fold[cfg][metric].append(value)
        print(
            f"fold {k}: {len(contexts)} samples, {len(scored)} configs, "
            f"{time.perf_counter() - started:.0f}s",
            flush=True,
        )
        if check_reproduction:
            check_fold_against_reference(per_fold[reproduction], k + 1)

    summaries = {cfg: summarise(per_fold[cfg]) for cfg in scored}
    if check_reproduction:
        check_fold_against_reference(per_fold[reproduction], len(folds))
        reference = json.loads(REFERENCE.read_text())
        for metric in METRICS:
            for stat in ("mean", "std"):
                if abs(summaries[reproduction][metric][stat] - reference[metric][stat]) > TOLERANCE:
                    raise AssertionError(f"{metric} {stat} does not reproduce {REFERENCE.name}")
        print(f"REPRODUCED {REFERENCE.name}")
    else:
        print(f"Reproduction check skipped: it only runs with --max-samples 20 (got {args.max_samples}).")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for cfg in configs:
        smoothing, weight, filtered = cfg
        paths[cfg].write_text(json.dumps(summaries[cfg], indent=1))
        row = {"config": config_name(*cfg), "smoothing": smoothing, "weight": weight, "filtered": filtered}
        for metric in METRICS:
            row[f"{metric}_mean"] = summaries[cfg][metric]["mean"]
            row[f"{metric}_std"] = summaries[cfg][metric]["std"]
        rows.append(row)
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} configuration summaries to {summary_path}")


if __name__ == "__main__":
    main()
