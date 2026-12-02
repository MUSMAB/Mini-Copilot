
"""Evaluate the word 10-gram + AST hybrid using 5-fold CV."""

from mini_copilot.data.loader import load_splits
from mini_copilot.evaluation.cross_validation import run_cv
from mini_copilot.models.ngram import NGramModel
from mini_copilot.models.ast_model import ASTModel
from mini_copilot.models.hybrid import HybridModel


def make_hybrid():
    # Our best completed word n-gram configuration.
    ngram = NGramModel(
        n=10,
        level="word",
        smoothing="add-k",
        k=1.0,
    )

    # Partner's existing AST implementation.
    ast = ASTModel()

    return HybridModel(
        ngram=ngram,
        ast_model=ast,
        ngram_weight=0.55,
    )


def main():
    folds = load_splits()["folds"]

    print("Running hybrid 5-fold CV...", flush=True)

    summary = run_cv(
        model_factory=make_hybrid,
        folds=folds,
        max_samples=20,
        save=True,
    )

    print("\nHybrid results (mean ± SD):")
    for metric, stats in summary.items():
        print(
            f"{metric}: "
            f"{stats['mean']:.4f} ± {stats['std']:.4f}"
        )


if __name__ == "__main__":
    main()
