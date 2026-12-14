"""Tests for POST /api/analyze in frontend/server.py."""

import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mini_copilot.models.ast_model import ASTModel
from mini_copilot.models.hybrid import HybridModel
from mini_copilot.models.ngram import NGramModel

SERVER = Path(__file__).resolve().parents[2] / "frontend" / "server.py"
SNIPPETS = ["x = 1\nprint(x)\n", "def add(a, b):\n    return a + b\n"]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("editor_server_analyze", SERVER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.LOG_DIR = tmp_path_factory.mktemp("logs")
    ngram, ast = NGramModel(3, "word"), ASTModel()
    ngram.train(SNIPPETS)
    ast.train(SNIPPETS)
    models = {"ngram": ngram, "ast": ast, "hybrid": HybridModel(ngram, ast)}
    return TestClient(module.create_app(models, {"ngram": True, "ast": True, "hybrid": True}))


def analyze(client, code):
    response = client.post("/api/analyze", json={"code": code})
    assert response.status_code == 200
    return response.json()


def test_analyze_returns_findings_with_all_fields(client):
    code = "names = ['a']\nfor i in range(len(names)):\n    print(names[i])\n"
    data = analyze(client, code)
    assert list(data) == ["findings"]
    assert len(data["findings"]) == 1
    finding = data["findings"][0]
    assert set(finding) == {"rule", "line", "message", "suggestion"}
    assert finding["rule"] == "range_len"
    assert finding["line"] == 2


def test_analyze_returns_an_empty_list_for_clean_code(client):
    assert analyze(client, "for i, n in enumerate(names):\n    print(i, n)\n") == {"findings": []}
    assert analyze(client, "") == {"findings": []}


def test_analyze_still_works_while_the_code_is_unfinished(client):
    # Unfinished code does not parse, so the server completes it first (line numbers stay the same).
    code = "for a in xs:\n    for b in xs:\n        print(a, b)\ny = "
    findings = analyze(client, code)["findings"]
    assert [(f["rule"], f["line"]) for f in findings] == [("nested_same_iterable", 2)]


def test_analyze_does_not_fail_on_code_that_cannot_be_repaired(client):
    assert analyze(client, "def ):\n  ]]] ((")["findings"] == []
