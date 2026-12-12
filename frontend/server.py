"""Local server for the Mini Copilot editor.

Run from the repo root:   python frontend/server.py
Then open in a browser:   http://127.0.0.1:8000

It trains the word 10-gram and AST models once on the training split
(the hybrid combines the two and filters out suggestions that break the
syntax), then answers the editor's requests for the top 5 suggestions and for the
common-pattern findings (POST /api/analyze).
The editor also reports what it showed and what was accepted or dismissed;
those events are appended to experiments/editor_logs/{session}.csv.
Nothing else outside the frontend/ folder is changed.
"""

import csv
import re
import sys
import threading
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Literal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "backend"))

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from mini_copilot.analysis.patterns import find_patterns
from mini_copilot.data.loader import load_splits, read_source
from mini_copilot.models.ast_model import ASTModel
from mini_copilot.models.hybrid import HybridModel
from mini_copilot.models.hybrid_filtered import FilteredHybridModel
from mini_copilot.models.ngram import NGramModel
from mini_copilot.parsing.tolerant_parser import analyze_context, is_valid_python, repair_partial

PREFIX = re.compile(r"[A-Za-z_]\w*$")
LABELS = {"ngram": "Word 10-gram", "ast": "AST", "hybrid": "Hybrid (filtered)"}
LOG_DIR = ROOT / "experiments" / "editor_logs"  # tests override this
LOG_FIELDS = ["timestamp", "session", "model", "event", "rank", "text", "prefix"]
_LOG_LOCK = threading.Lock()


def load_training_sources() -> list[str]:
    if not (ROOT / "data" / "raw").exists():
        sys.exit("data/raw is missing. Run this first from the repo root:  python scripts/download_dataset.py")
    paths = load_splits()["train"]
    print(f"Reading {len(paths)} training files...")
    return [read_source(p) for p in paths]


def build_models() -> tuple[dict, dict]:
    sources = load_training_sources()
    models = {}
    for key, model in (("ngram", NGramModel(n=10, level="word", smoothing="backoff")), ("ast", ASTModel())):
        start = time.perf_counter()
        model.train(sources)
        print(f"Trained {LABELS[key]} in {time.perf_counter() - start:.1f}s")
        models[key] = model
    available = {"ngram": True, "ast": True, "hybrid": False}
    # The editor's hybrid drops suggestions that would break the syntax (see FilteredHybridModel).
    hybrid = FilteredHybridModel(HybridModel(models["ngram"], models["ast"]))
    try:
        hybrid.predict("x = ", 5)
        models["hybrid"] = hybrid
        available["hybrid"] = True
    except NotImplementedError:
        print("Hybrid model is not implemented yet, so it is disabled in the editor.")
    return models, available


class SuggestRequest(BaseModel):
    code: str
    cursor: int
    models: list[str]


class AnalyzeRequest(BaseModel):
    code: str


class LogEvent(BaseModel):
    session: str
    model: str
    event: Literal["shown", "accepted", "dismissed"]
    rank: int | None = None
    text: str | None = None
    prefix: str


def plan_insert(context: str, suggestion: str) -> tuple[str, int]:
    """Returns (text to insert at the cursor, number of characters before the cursor it replaces)."""
    match = PREFIX.search(context)
    prefix = match.group() if match else ""
    if prefix and suggestion.startswith(prefix) and len(suggestion) > len(prefix):
        return suggestion, len(prefix)
    word_before = bool(context) and (context[-1].isalnum() or context[-1] == "_")
    word_after = suggestion[0].isalnum() or suggestion[0] == "_"
    return (" " + suggestion if word_before and word_after else suggestion), 0


def top_five(model, context: str, prefix: str) -> list[str]:
    """Top 5 from the model. One editor rule on top, the models are not changed:
    when the cursor is in the middle of a word (prefix "pri"), also ask the model what it
    predicts at the start of that word and keep the candidates that begin with the prefix
    ("print", "private", ...), in the model's order. Those come first, then whatever the
    model predicts for the full context ("(", ",", ...)."""
    direct = [s for s in model.predict(context, 20) if s.strip()]
    if not prefix:
        return direct[:5]
    # Completing a half-typed word: identifiers rarely break the syntax, and the syntax filter only looks
    # at the top 30, which cut mid-word recall from 84% to 71%. So use the unfiltered hybrid inside the
    # filtered one for this call. The direct call above stays filtered.
    word_model = model.hybrid if isinstance(model, FilteredHybridModel) else model
    at_word_start = word_model.predict(context[: -len(prefix)], 200)
    completes = [s for s in at_word_start if s.startswith(prefix) and len(s) > len(prefix)]
    completes += [s for s in direct if s.startswith(prefix) and len(s) > len(prefix) and s not in completes]
    others = [s for s in direct if s not in completes]
    return (completes + others)[:5]


def check(context: str, insert: str, replace: int) -> bool:
    new_context = (context[: len(context) - replace] if replace else context) + insert
    try:
        return is_valid_python(repair_partial(new_context))
    except Exception:
        return False


def clean_session(session: str) -> str:
    """Keeps only [A-Za-z0-9_-] so the session id is safe to use as a file name."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", session)[:64] or "unknown"


def append_log(event: LogEvent) -> None:
    """Appends one row to LOG_DIR/{session}.csv, writing the header on the first write."""
    session = clean_session(event.session)
    path = LOG_DIR / f"{session}.csv"
    row = [
        datetime.now().astimezone().isoformat(timespec="milliseconds"),
        session,
        event.model,
        event.event,
        "" if event.rank is None else event.rank,
        "" if event.text is None else event.text,
        event.prefix,
    ]
    with _LOG_LOCK:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        first_write = not path.exists() or path.stat().st_size == 0
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if first_write:
                writer.writerow(LOG_FIELDS)
            writer.writerow(row)


def create_app(models: dict | None = None, available: dict | None = None) -> FastAPI:
    """Builds the FastAPI app. With no models given, trains them with build_models()."""
    if models is None:
        models, built_available = build_models()
        if available is None:
            available = built_available
    elif available is None:
        available = {key: key in models for key in LABELS}
    app = FastAPI(title="Mini Copilot editor")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(HERE / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/models")
    def list_models() -> list[dict]:
        return [{"id": key, "label": LABELS[key], "available": available[key]} for key in LABELS]

    @app.post("/api/suggest")
    def suggest(req: SuggestRequest) -> dict:
        context = req.code[: max(0, min(req.cursor, len(req.code)))]
        parsed = analyze_context(context)
        match = PREFIX.search(context)
        out = {
            "prefix": match.group() if match else "",
            "in_string_or_comment": parsed.in_string_or_comment,
            "filled": parsed.text[len(context):],
            "results": {},
            "latency_ms": {},
            "errors": {},
        }
        for key in req.models:
            if not available.get(key):
                out["errors"][key] = "not available"
                continue
            start = time.perf_counter()
            try:
                raw = top_five(models[key], context, out["prefix"])
            except Exception as exc:
                out["errors"][key] = f"{type(exc).__name__}: {exc}"
                continue
            out["latency_ms"][key] = round((time.perf_counter() - start) * 1000, 1)
            rows = []
            for text in raw:
                insert, replace = plan_insert(context, text)
                rows.append({"text": text, "insert": insert, "replace": replace, "valid": check(context, insert, replace)})
            out["results"][key] = rows
        return out

    @app.post("/api/analyze")
    def analyze(req: AnalyzeRequest) -> dict:
        # Code that is still being typed does not parse, so complete it first (it only adds to the end,
        # so line numbers stay the same). Code that already parses is analysed as it is.
        code = req.code if is_valid_python(req.code) else repair_partial(req.code)
        return {"findings": [asdict(f) for f in find_patterns(code)]}

    @app.post("/api/log")
    def log_event(event: LogEvent) -> dict:
        append_log(event)
        return {"ok": True}

    return app


if __name__ == "__main__":
    app = create_app()
    print("Open http://127.0.0.1:8000 in your browser (Ctrl+C to stop).")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
