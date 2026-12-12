"""Summarise the editor's suggestion logs, one table row per model.

Run from the repo root:
    .venv/bin/python scripts/summarize_editor_logs.py
    .venv/bin/python scripts/summarize_editor_logs.py --dir some/other/folder
    .venv/bin/python scripts/summarize_editor_logs.py --markdown
    .venv/bin/python scripts/summarize_editor_logs.py --markdown --exclude-model ngram

The editor (frontend/server.py) appends one row per event to
experiments/editor_logs/{session}.csv with the header
    timestamp,session,model,event,rank,text,prefix
where event is "shown", "accepted" or "dismissed". This script reads every
*.csv file in the folder and prints, for each model:

    sessions         how many browser sessions produced at least one event
    shown            popups opened
    accepted         suggestions accepted
    dismissed        popups closed with Esc or by typing a symbol
    accept rate      accepted / shown
    mean rank        average rank (1 to 5) of the accepted suggestions
    at rank 1        share of accepted suggestions that were the top one

A popup can also close without being counted as dismissed (a click elsewhere,
a scroll, pressing Enter for a newline), so shown is usually larger than
accepted plus dismissed. Uses only the standard library.

The editor opens on its default model (the word 10-gram), so every session
starts with one "shown" row for that model before the person picks the model
they want to try. --exclude-model ngram leaves those rows out (the option can be
repeated and takes the ids used in the log, not the labels).
"""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "experiments" / "editor_logs"

EVENTS = ("shown", "accepted", "dismissed")
# Models the editor knows today (the labels are the ones frontend/server.py shows), in the order we want
# them listed. Any other id is listed after these. In the editor, the id "hybrid" is the filtered hybrid.
KNOWN_MODELS = {"ngram": "Word 10-gram", "ast": "AST", "hybrid": "Hybrid (filtered)"}
COLUMNS = ("model", "sessions", "shown", "accepted", "dismissed", "accept rate", "mean rank", "at rank 1")


def read_events(directory: Path, exclude_models: frozenset[str] | set[str] = frozenset()) -> tuple[list[dict], int]:
    """Every valid event row in directory/*.csv, plus how many rows were skipped as unusable.

    Rows of the models in exclude_models are left out and are not counted as skipped."""
    events: list[dict] = []
    skipped = 0
    for path in sorted(directory.glob("*.csv")):
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                model = (row.get("model") or "").strip()
                event = (row.get("event") or "").strip()
                if not model or event not in EVENTS:
                    skipped += 1
                    continue
                if model in exclude_models:
                    continue
                rank_text = (row.get("rank") or "").strip()
                events.append(
                    {
                        "session": (row.get("session") or "").strip() or path.stem,
                        "model": model,
                        "event": event,
                        "rank": int(rank_text) if rank_text.isdigit() else None,
                    }
                )
    return events, skipped


def summarize(events: list[dict]) -> dict[str, dict]:
    """Per-model counts and rates. A rate with nothing to divide by is None."""
    per_model: dict[str, dict] = {}
    for e in events:
        stats = per_model.setdefault(
            e["model"], {"sessions": set(), "shown": 0, "accepted": 0, "dismissed": 0, "ranks": []}
        )
        stats["sessions"].add(e["session"])
        stats[e["event"]] += 1
        if e["event"] == "accepted" and e["rank"] is not None:
            stats["ranks"].append(e["rank"])

    summary = {}
    for model, s in per_model.items():
        ranks = s["ranks"]
        summary[model] = {
            "sessions": len(s["sessions"]),
            "shown": s["shown"],
            "accepted": s["accepted"],
            "dismissed": s["dismissed"],
            "accept_rate": s["accepted"] / s["shown"] if s["shown"] else None,
            "mean_rank": sum(ranks) / len(ranks) if ranks else None,
            "share_rank1": sum(r == 1 for r in ranks) / len(ranks) if ranks else None,
        }
    return summary


def model_order(model: str) -> tuple[int, str]:
    known = list(KNOWN_MODELS)
    return (known.index(model), model) if model in known else (len(known), model)


def table_rows(summary: dict[str, dict]) -> list[list[str]]:
    def pct(x):
        return "n/a" if x is None else f"{100 * x:.1f}%"

    rows = []
    for model in sorted(summary, key=model_order):
        s = summary[model]
        rows.append(
            [
                KNOWN_MODELS.get(model, model),
                str(s["sessions"]),
                str(s["shown"]),
                str(s["accepted"]),
                str(s["dismissed"]),
                pct(s["accept_rate"]),
                "n/a" if s["mean_rank"] is None else f"{s['mean_rank']:.2f}",
                pct(s["share_rank1"]),
            ]
        )
    return rows


def format_table(summary: dict[str, dict], markdown: bool = False) -> str:
    rows = table_rows(summary)
    if markdown:
        lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "|".join(["---"] + ["---:"] * (len(COLUMNS) - 1)) + "|"]
        lines += ["| " + " | ".join(r) + " |" for r in rows]
        return "\n".join(lines)
    widths = [max(len(COLUMNS[i]), *(len(r[i]) for r in rows)) for i in range(len(COLUMNS))]

    def line(cells):
        return "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(cells, widths)))

    return "\n".join([line(COLUMNS), line(["-" * w for w in widths]), *(line(r) for r in rows)])


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    cli.add_argument("--dir", type=Path, default=DEFAULT_DIR, help=f"folder of session CSVs (default: {DEFAULT_DIR})")
    cli.add_argument("--markdown", action="store_true", help="print a Markdown table, ready to paste into the report")
    cli.add_argument(
        "--exclude-model",
        action="append",
        default=[],
        metavar="ID",
        help="leave out the rows of this model id, e.g. ngram for the page-load row of the default model (repeatable)",
    )
    args = cli.parse_args(argv)

    if not args.dir.is_dir() or not any(args.dir.glob("*.csv")):
        print(f"No session CSV files found in {args.dir}", file=sys.stderr)
        return 1

    events, skipped = read_events(args.dir, frozenset(args.exclude_model))
    files = len(list(args.dir.glob("*.csv")))
    note = f", excluding model(s): {', '.join(args.exclude_model)}" if args.exclude_model else ""
    print(
        f"{len(events)} events from {files} file(s) in {args.dir}{note}"
        + (f" ({skipped} unusable rows skipped)" if skipped else "")
    )
    if not events:
        return 0
    print()
    print(format_table(summarize(events), markdown=args.markdown))
    print()
    print("accept rate = accepted / shown. Popups closed by a click, a scroll or Enter are in shown only.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
