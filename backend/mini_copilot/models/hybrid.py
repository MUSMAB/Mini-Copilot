
"""Hybrid model: combine n-gram and AST predictions using weighted ranks."""

from .base import Predictor


class HybridModel(Predictor):
    name = "hybrid"

    def __init__(
        self,
        ngram: Predictor,
        ast_model: Predictor,
        ngram_weight: float = 0.55,
    ):
        if not 0 <= ngram_weight <= 1:
            raise ValueError("ngram_weight must be between 0 and 1")

        self.ngram = ngram
        self.ast_model = ast_model
        self.ngram_weight = ngram_weight

    def train(self, sources: list[str]) -> None:
        """Train both models on the same source files."""
        self.ngram.train(sources)
        self.ast_model.train(sources)

    def predict(self, context: str, k: int = 5) -> list[str]:
        """Return top-k suggestions by combining model rankings."""
        if k <= 0:
            return []

        # Get up to 15 predictions from each model.
        candidate_limit = max(15, k)

        ngram_predictions = self.ngram.predict(context, candidate_limit)
        ast_predictions = self.ast_model.predict(context, candidate_limit)

        scores = {}

        # Score the n-gram suggestions.
        for rank, token in enumerate(ngram_predictions, start=1):
            if token:
                scores[token] = (
                    scores.get(token, 0.0)
                    + self.ngram_weight / rank
                )

        # Score the AST suggestions.
        for rank, token in enumerate(ast_predictions, start=1):
            if token:
                scores[token] = (
                    scores.get(token, 0.0)
                    + (1 - self.ngram_weight) / rank
                )

        # Sort by highest combined score.
        ranked = sorted(
            scores,
            key=lambda token: (-scores[token], token)
        )

        return ranked[:k]

