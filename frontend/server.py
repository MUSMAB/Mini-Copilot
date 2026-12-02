"""Local server for the Mini Copilot editor.

Run from the repo root:   python frontend/server.py
Then open in a browser:   http://127.0.0.1:8000

It trains the word 10-gram and AST models once on the training split,
then answers the editor's requests for the top 5 suggestions.
Nothing outside the frontend/ folder is changed.
"""

import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "backend"))

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from mini_copilot.data.loader import load_splits, read_source
from mini_copilot.models.ast_model import ASTModel
from mini_copilot.models.hybrid import HybridModel
from mini_copilot.models.ngram import NGramModel
from mini_copilot.parsing.tolerant_parser import analyze_context, is_valid_python, repair_partial

PREFIX = re.compile(r"[A-Za-z_]\w*$")
LABELS = {"ngram": "Word 10-gram", "ast": "AST", "hybrid": "Hybrid"}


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
    hybrid = HybridModel(models["ngram"], models["ast"])
    try:
        hybrid.predict("x = ", 5)
        models["hybrid"] = hybrid
        available["hybrid"] = True
    except NotImplementedError:
        print("Hybrid model is not implemented yet, so it is disabled in the editor.")
    return models, available


MODELS, AVAILABLE = build_models()
app = FastAPI(title="Mini Copilot editor")


class SuggestRequest(BaseModel):
    code: str
    cursor: int
    models: list[str]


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
    at_word_start = model.predict(context[: -len(prefix)], 200)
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


@app.get("/")
def index() -> FileResponse:
    return FileResponse(HERE / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/models")
def list_models() -> list[dict]:
    return [{"id": key, "label": LABELS[key], "available": AVAILABLE[key]} for key in LABELS]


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
        if not AVAILABLE.get(key):
            out["errors"][key] = "not available"
            continue
        start = time.perf_counter()
        try:
            raw = top_five(MODELS[key], context, out["prefix"])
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


if __name__ == "__main__":
    print("Open http://127.0.0.1:8000 in your browser (Ctrl+C to stop).")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
