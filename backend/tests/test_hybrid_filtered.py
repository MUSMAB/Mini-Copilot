"""Tests for the syntax-filtered hybrid model."""

from mini_copilot.models.base import Predictor
from mini_copilot.models.hybrid import HybridModel
from mini_copilot.models.hybrid_filtered import FilteredHybridModel


class DummyPredictor(Predictor):
    """Simple predictor with fixed suggestions for testing."""

    def __init__(self, predictions):
        self.predictions = predictions
        self.trained_sources = None

    def train(self, sources):
        self.trained_sources = sources

    def predict(self, context, k=5):
        return self.predictions[:k]


def make_filtered(ngram_predictions, ast_predictions=()):
    """A real HybridModel over two dummies; with an empty AST list its order is the n-gram order."""
    hybrid = HybridModel(DummyPredictor(list(ngram_predictions)), DummyPredictor(list(ast_predictions)))
    return FilteredHybridModel(hybrid)


# After "x = ", ")" ":" "," "else" and "in" break the syntax; "1", "foo", "bar" and "None" do not.


def test_candidate_that_breaks_syntax_is_dropped():
    model = make_filtered([")", "1"])
    assert model.predict("x = ", 5) == ["1"]


def test_order_of_valid_candidates_is_preserved():
    model = make_filtered(["foo", ")", "1", ":", "bar", "None"])
    assert model.predict("x = ", 5) == ["foo", "1", "bar", "None"]


def test_returns_empty_when_nothing_is_valid():
    model = make_filtered([")", ":", ",", "else", "in"])
    assert model.predict("x = ", 5) == []


def test_returns_at_most_k():
    model = make_filtered(["foo", "1", "bar", "None"])
    assert model.predict("x = ", 2) == ["foo", "1"]
    assert model.predict("x = ", 10) == ["foo", "1", "bar", "None"]


def test_non_positive_k_returns_nothing():
    model = make_filtered(["foo", "1"])
    assert model.predict("x = ", 0) == []
    assert model.predict("x = ", -1) == []


def test_looks_past_the_first_k_candidates():
    # Six invalid suggestions come first, so a plain top-2 would be empty.
    model = make_filtered([")", ":", ",", "else", "in", "]", "foo", "1", "bar"])
    assert model.predict("x = ", 2) == ["foo", "1"]


def test_both_inner_models_are_trained():
    ngram = DummyPredictor(["1"])
    ast = DummyPredictor(["1"])
    model = FilteredHybridModel(HybridModel(ngram, ast))
    sources = ["x = 1", "print(x)"]

    model.train(sources)

    assert ngram.trained_sources == sources
    assert ast.trained_sources == sources


def test_name():
    assert FilteredHybridModel.name == "hybrid-filtered"
