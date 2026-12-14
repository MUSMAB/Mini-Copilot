"""Tests for the editor server (frontend/server.py), using small models trained on a few snippets."""

import csv
import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mini_copilot.models.ast_model import ASTModel
from mini_copilot.models.hybrid import HybridModel
from mini_copilot.models.ngram import NGramModel

SERVER = Path(__file__).resolve().parents[2] / "frontend" / "server.py"

SNIPPETS = [
    "for i in range(10):\n    print(i)\n",
    "total = 0\nfor x in items:\n    total += x\nprint(total)\n",
    "def add(a, b):\n    return a + b\n",
]


def load_server():
    spec = importlib.util.spec_from_file_location("editor_server", SERVER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def server():
    return load_server()


@pytest.fixture(scope="module")
def models():
    ngram = NGramModel(3, "word")
    ast = ASTModel()
    ngram.train(SNIPPETS)
    ast.train(SNIPPETS)
    return {"ngram": ngram, "ast": ast, "hybrid": HybridModel(ngram, ast)}


@pytest.fixture
def client(server, models, tmp_path):
    server.LOG_DIR = tmp_path
    app = server.create_app(models, {"ngram": True, "ast": True, "hybrid": True})
    return TestClient(app)


def test_importing_the_module_builds_nothing(server):
    assert not hasattr(server, "app")
    assert not hasattr(server, "MODELS")
    assert callable(server.create_app)


def test_models_lists_three_entries(client):
    response = client.get("/api/models")
    assert response.status_code == 200
    entries = response.json()
    assert [e["id"] for e in entries] == ["ngram", "ast", "hybrid"]
    assert all(e["available"] for e in entries)
    assert all(e["label"] for e in entries)


def test_suggest_returns_at_most_five_rows_per_model(client):
    code = "for i in ra"
    response = client.post("/api/suggest", json={"code": code, "cursor": len(code), "models": ["ngram", "ast", "hybrid"]})
    assert response.status_code == 200
    data = response.json()
    assert data["errors"] == {}
    assert set(data["results"]) == {"ngram", "ast", "hybrid"}
    for key, rows in data["results"].items():
        assert 0 < len(rows) <= 5, key
        for row in rows:
            assert set(row) == {"text", "insert", "replace", "valid"}
            assert isinstance(row["text"], str)
            assert isinstance(row["insert"], str)
            assert isinstance(row["replace"], int)
            assert isinstance(row["valid"], bool)


def test_suggest_reports_an_unavailable_model(server, models, tmp_path):
    server.LOG_DIR = tmp_path
    app = server.create_app(models, {"ngram": True, "ast": True, "hybrid": False})
    data = TestClient(app).post("/api/suggest", json={"code": "x = ", "cursor": 4, "models": ["hybrid"]}).json()
    assert data["errors"] == {"hybrid": "not available"}
    assert data["results"] == {}


def test_log_creates_a_csv_with_a_header_and_one_row(client, tmp_path):
    body = {"session": "2026-12-11T10-00-00-000Z", "model": "ngram", "event": "accepted", "rank": 2, "text": "range", "prefix": "ra"}
    response = client.post("/api/log", json=body)
    assert response.status_code == 200
    assert response.json() == {"ok": True}

    path = tmp_path / "2026-12-11T10-00-00-000Z.csv"
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["timestamp", "session", "model", "event", "rank", "text", "prefix"]
    assert len(rows) == 2
    timestamp, session, model, event, rank, text, prefix = rows[1]
    assert "T" in timestamp  # ISO timestamp comes first
    assert (session, model, event, rank, text, prefix) == ("2026-12-11T10-00-00-000Z", "ngram", "accepted", "2", "range", "ra")


def test_log_appends_without_a_second_header_and_allows_empty_fields(client, tmp_path):
    for event in ("shown", "dismissed"):
        client.post("/api/log", json={"session": "s1", "model": "ast", "event": event, "prefix": "pr"})
    with (tmp_path / "s1.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 3
    assert [r[3] for r in rows[1:]] == ["shown", "dismissed"]
    assert rows[1][4] == "" and rows[1][5] == ""  # no rank and no text


def test_log_sanitises_the_session_name(client, tmp_path):
    client.post("/api/log", json={"session": "../evil name", "model": "ngram", "event": "shown", "prefix": ""})
    assert [p.name for p in tmp_path.iterdir()] == ["___evil_name.csv"]


def test_log_rejects_an_unknown_event(client, tmp_path):
    response = client.post("/api/log", json={"session": "s", "model": "ngram", "event": "clicked", "prefix": ""})
    assert response.status_code == 422
    assert list(tmp_path.iterdir()) == []
