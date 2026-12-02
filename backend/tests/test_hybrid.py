
"""Tests for the hybrid model."""

import pytest

from mini_copilot.models.base import Predictor
from mini_copilot.models.hybrid import HybridModel


class DummyPredictor(Predictor):
    """Simple predictor with fixed suggestions for testing."""

    def __init__(self, predictions):
        self.predictions = predictions
        self.trained_sources = None

    def train(self, sources):
        self.trained_sources = sources

    def predict(self, context, k=5):
        return self.predictions[:k]


def test_both_models_are_trained():
    ngram = DummyPredictor(["range"])
    ast = DummyPredictor(["range"])

    hybrid = HybridModel(ngram, ast)
    sources = ["x = 1", "print(x)"]

    hybrid.train(sources)

    assert ngram.trained_sources == sources
    assert ast.trained_sources == sources


def test_hybrid_combines_rankings():
    ngram = DummyPredictor(["range", "items", "enumerate"])
    ast = DummyPredictor(["range", "enumerate", "items"])

    hybrid = HybridModel(ngram, ast)
    result = hybrid.predict("for i in ", k=3)

    assert result == ["range", "items", "enumerate"]


def test_hybrid_returns_top_five():
    ngram = DummyPredictor(["a", "b", "c", "d", "e"])
    ast = DummyPredictor(["b", "c", "d", "e", "f"])

    hybrid = HybridModel(ngram, ast)

    result = hybrid.predict("x = ", k=5)

    assert len(result) == 5
    assert len(set(result)) == 5


def test_invalid_weight():
    ngram = DummyPredictor([])
    ast = DummyPredictor([])

    with pytest.raises(ValueError):
        HybridModel(ngram, ast, ngram_weight=1.5)
