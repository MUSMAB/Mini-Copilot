"""The editor's hybrid is the syntax-filtered one: build_models() wiring and the label (frontend/server.py)."""

import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mini_copilot.models.base import Predictor
from mini_copilot.models.hybrid import HybridModel
from mini_copilot.models.hybrid_filtered import FilteredHybridModel
from mini_copilot.parsing.tolerant_parser import completes_to_valid_python

SERVER = Path(__file__).resolve().parents[2] / "frontend" / "server.py"
SNIPPETS = [
    "for i in range(10):\n    print(i)\n",
    "total = 0\nfor x in items:\n    total += x\nprint(total)\n",
    "def add(a, b):\n    return a + b\n",
] * 20
# 40 attributes that are all more common than "items", so "items" ranks about 47th after "counts."
# (outside the filter's pool of 30, inside the 200 the editor asks for when completing a word).
DEEP_CORPUS = [f"counts = {{}}\ncounts.m{i:02d}()\n" for i in range(40) for _ in range(45 - i)] + [
    "counts = {}\ncounts.items()\n"
]


class Fixed(Predictor):
    """Always answers with the same words, best first."""

    name = "fixed"

    def __init__(self, words):
        self.words = words

    def train(self, sources):
        pass

    def predict(self, context, k=5):
        return self.words[:k]


@pytest.fixture(scope="module")
def server():
    spec = importlib.util.spec_from_file_location("editor_server_hybrid", SERVER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.load_training_sources = lambda: SNIPPETS  # no data/raw needed, and fast
    return module


@pytest.fixture(scope="module")
def built(server):
    return server.build_models()


def test_build_models_wraps_the_hybrid_in_the_syntax_filter(built):
    models, available = built
    hybrid = models["hybrid"]
    assert isinstance(hybrid, FilteredHybridModel)
    assert isinstance(hybrid.hybrid, HybridModel)
    assert hybrid.hybrid.ngram is models["ngram"]
    assert hybrid.hybrid.ast_model is models["ast"]
    assert hybrid.hybrid.ngram_weight == 0.55  # the weight picked by the sweep
    assert available == {"ngram": True, "ast": True, "hybrid": True}


def test_the_ngram_and_ast_models_are_not_wrapped(built):
    models, _ = built
    assert type(models["ngram"]).__name__ == "NGramModel"
    assert type(models["ast"]).__name__ == "ASTModel"


def test_the_hybrid_keeps_its_id_and_has_the_filtered_label(server, built, tmp_path):
    server.LOG_DIR = tmp_path
    models, available = built
    entries = TestClient(server.create_app(models, available)).get("/api/models").json()
    assert [(e["id"], e["label"]) for e in entries] == [
        ("ngram", "Word 10-gram"),
        ("ast", "AST"),
        ("hybrid", "Hybrid (filtered)"),
    ]


def test_every_hybrid_suggestion_from_the_server_keeps_the_code_valid(server, built, tmp_path):
    server.LOG_DIR = tmp_path
    models, available = built
    client = TestClient(server.create_app(models, available))
    for code in ["for i in range(", "total = 0\nfor x in items:\n    total +=", "def add(a, b):\n    return"]:
        body = {"code": code, "cursor": len(code), "models": ["hybrid"]}
        rows = client.post("/api/suggest", json=body).json()["results"]["hybrid"]
        assert rows, code
        for row in rows:
            assert completes_to_valid_python(code, row["text"]), (code, row["text"])


def test_mid_word_completion_can_return_a_word_the_filter_pool_would_miss(server, monkeypatch, tmp_path):
    monkeypatch.setattr(server, "load_training_sources", lambda: DEEP_CORPUS)
    monkeypatch.setattr(server, "LOG_DIR", tmp_path)
    models, available = server.build_models()
    hybrid = models["hybrid"]
    # The scenario is real: the filtered hybrid's pool of 30 does not contain "items" after "counts.",
    # but the 200 candidates the editor asks for when completing a word do.
    assert "items" not in hybrid.predict("counts.", 30)
    assert "items" in hybrid.hybrid.predict("counts.", 200)

    code = "counts.ite"
    body = {"code": code, "cursor": len(code), "models": ["hybrid"]}
    rows = TestClient(server.create_app(models, available)).post("/api/suggest", json=body).json()["results"]["hybrid"]
    assert rows[0]["text"] == "items"
    assert (rows[0]["insert"], rows[0]["replace"]) == ("items", 3)


def test_the_direct_suggestions_stay_filtered(server):
    filtered = FilteredHybridModel(HybridModel(Fixed([")", "foo", "+", "bar"]), Fixed([])))
    assert server.top_five(filtered, "x = ", "") == ["foo", "+", "bar"]  # only ")" would break the syntax
    # With a half-typed word the completion "foo" comes from the unfiltered list, but the direct list
    # (what may follow "fo") is still filtered, so ")" does not come back through it.
    assert server.top_five(filtered, "x = fo", "fo") == ["foo", "+"]


def test_a_model_that_is_not_filtered_is_asked_both_times(server):
    plain = HybridModel(Fixed([")", "foo", "+", "bar"]), Fixed([]))
    assert server.top_five(plain, "x = ", "") == [")", "foo", "+", "bar"]
    assert server.top_five(plain, "x = fo", "fo") == ["foo", ")", "+", "bar"]
