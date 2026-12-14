"""Golden-prediction check: did a change alter what the models predict?

Run from the repo root (use -I so nothing from the environment leaks in):
    .venv/bin/python -I scripts/golden_check.py --compare
    .venv/bin/python -I scripts/golden_check.py --out /some/folder/golden_after.json

The script trains six models on the first 60 files of folds[1], asks each for its
top 5 on 100 fixed questions (10 per file, from the first 10 files of folds[0]),
and writes every prediction to a JSON file. The models are the word 3-gram and
10-gram with add-k and with backoff, the AST model, and the hybrid (word 10-gram
add-k + AST, w = 0.55). Nothing in the output depends on time, hash order or the
environment, so two runs on the same code give the same bytes.

experiments/golden/golden_before.json was recorded from the code on main, before
the changes of this branch. After any refactor, record a new file and compare it
byte for byte with that one: no difference means the predictions did not change.

    --out FILE        write the predictions to FILE
    --compare [FILE]  also compare the result with FILE (default
                      experiments/golden/golden_before.json); prints GOLDEN OK or
                      GOLDEN CHANGED and exits with 1 if the bytes differ. Without
                      --out the new file goes to a temporary folder and is deleted
    --repo PATH       the repo to check (default: the repo this script is in)

It trains on 60 files only, so it runs in seconds. Do not use it as a quality
measure; it only detects change.
"""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILES = 60
TEST_FILES = 10
SAMPLES_PER_FILE = 10
TOP_K = 5


def record(repo: Path, out_path: Path) -> int:
    """Train on the fixed slice, write the predictions to out_path, return the number of samples."""
    sys.path.insert(0, str(repo / "backend"))
    from mini_copilot.data.loader import load_splits, read_source
    from mini_copilot.evaluation.simulate import make_samples
    from mini_copilot.models.ast_model import ASTModel
    from mini_copilot.models.hybrid import HybridModel
    from mini_copilot.models.ngram import NGramModel

    folds = load_splits()["folds"]
    train_files = folds[1][:TRAIN_FILES]
    test_files = folds[0][:TEST_FILES]
    train_sources = [read_source(f) for f in train_files]

    # The hybrid is trained through its own train(), which trains its two parts.
    models = {
        "word3_add-k": NGramModel(3, "word", "add-k"),
        "word10_add-k": NGramModel(10, "word", "add-k"),
        "word3_backoff": NGramModel(3, "word", "backoff"),
        "word10_backoff": NGramModel(10, "word", "backoff"),
        "ast": ASTModel(),
        "hybrid_word10_add-k_ast_0.55": HybridModel(NGramModel(10, "word", "add-k"), ASTModel(), 0.55),
    }
    for model in models.values():
        model.train(train_sources)

    samples = []
    for rel_path in test_files:
        for context, target in make_samples(read_source(rel_path), SAMPLES_PER_FILE):
            samples.append(
                {
                    "file": rel_path,
                    "context_len": len(context),
                    "context_sha256": hashlib.sha256(context.encode("utf-8")).hexdigest(),
                    "target": target,
                    "predictions": {name: model.predict(context, TOP_K) for name, model in models.items()},
                }
            )

    result = {
        "train_files": train_files,
        "test_files": test_files,
        "top_k": TOP_K,
        "n_samples": len(samples),
        "samples": samples,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, sort_keys=True, indent=1, ensure_ascii=True) + "\n")
    print(f"wrote {out_path} ({len(samples)} samples, {len(models)} models)")
    return len(samples)


def main() -> int:
    cli = argparse.ArgumentParser(description="Record the top-5 predictions of every model on a fixed slice of the data.")
    cli.add_argument("--repo", type=Path, default=ROOT, help="repo to check (default: the repo this script is in)")
    cli.add_argument("--out", type=Path, help="write the predictions to this file")
    cli.add_argument(
        "--compare",
        nargs="?",
        const=True,
        metavar="FILE",
        help="compare the result byte for byte with FILE (default: experiments/golden/golden_before.json)",
    )
    args = cli.parse_args()
    if args.out is None and not args.compare:
        cli.error("give --out FILE, --compare, or both")

    repo = args.repo.resolve()
    if args.compare is True:
        before = repo / "experiments" / "golden" / "golden_before.json"
    elif args.compare:
        before = Path(args.compare).expanduser().resolve()
    else:
        before = None
    if before is not None and not before.is_file():
        sys.exit(f"{before} is missing, so there is nothing to compare with.")

    with tempfile.TemporaryDirectory() as tmp:
        out_path = args.out.expanduser().resolve() if args.out else Path(tmp) / "golden_after.json"
        record(repo, out_path)
        if before is None:
            return 0
        if before.read_bytes() == out_path.read_bytes():
            print("GOLDEN OK")
            return 0
        print(f"GOLDEN CHANGED: {out_path} differs from {before}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
