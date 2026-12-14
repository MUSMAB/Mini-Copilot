"""Tests for scripts/summarize_editor_logs.py, using two tiny session logs written to a temporary folder."""

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "summarize_editor_logs.py"
HEADER = ["timestamp", "session", "model", "event", "rank", "text", "prefix"]


def load_script():
    spec = importlib.util.spec_from_file_location("summarize_editor_logs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_log(path: Path, session: str, rows: list[tuple]) -> None:
    """rows are (model, event, rank, text); the other columns are filled with fixed values."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for model, event, rank, text in rows:
            writer.writerow(["2026-01-01T00:00:00.000+00:00", session, model, event, "" if rank is None else rank, text, ""])


@pytest.fixture(scope="module")
def script():
    return load_script()


@pytest.fixture
def log_dir(tmp_path):
    # Session A: the n-gram shows 4 popups, accepts rank 1 and rank 3, dismisses one.
    write_log(
        tmp_path / "a.csv",
        "A",
        [
            ("ngram", "shown", None, ""),
            ("ngram", "accepted", 1, "range"),
            ("ngram", "shown", None, ""),
            ("ngram", "accepted", 3, "items"),
            ("ngram", "shown", None, ""),
            ("ngram", "dismissed", None, ""),
            ("ngram", "shown", None, ""),
        ],
    )
    # Session B: the n-gram shows 2 popups and accepts rank 2; the hybrid shows 2 and accepts rank 1 twice.
    write_log(
        tmp_path / "b.csv",
        "B",
        [
            ("ngram", "shown", None, ""),
            ("ngram", "accepted", 2, "len"),
            ("ngram", "shown", None, ""),
            ("hybrid", "shown", None, ""),
            ("hybrid", "accepted", 1, "range"),
            ("hybrid", "shown", None, ""),
            ("hybrid", "accepted", 1, "print"),
        ],
    )
    return tmp_path


def test_counts_per_model(script, log_dir):
    events, skipped = script.read_events(log_dir)
    summary = script.summarize(events)
    assert skipped == 0
    assert set(summary) == {"ngram", "hybrid"}
    ngram, hybrid = summary["ngram"], summary["hybrid"]
    assert (ngram["sessions"], ngram["shown"], ngram["accepted"], ngram["dismissed"]) == (2, 6, 3, 1)
    assert (hybrid["sessions"], hybrid["shown"], hybrid["accepted"], hybrid["dismissed"]) == (1, 2, 2, 0)


def test_rates_and_ranks(script, log_dir):
    events, _ = script.read_events(log_dir)
    summary = script.summarize(events)
    ngram, hybrid = summary["ngram"], summary["hybrid"]
    assert ngram["accept_rate"] == pytest.approx(3 / 6)
    assert ngram["mean_rank"] == pytest.approx((1 + 3 + 2) / 3)
    assert ngram["share_rank1"] == pytest.approx(1 / 3)
    assert hybrid["accept_rate"] == pytest.approx(1.0)
    assert hybrid["mean_rank"] == pytest.approx(1.0)
    assert hybrid["share_rank1"] == pytest.approx(1.0)


def test_a_model_with_nothing_accepted_has_no_rank(script, tmp_path):
    write_log(tmp_path / "c.csv", "C", [("ast", "shown", None, ""), ("ast", "dismissed", None, "")])
    events, _ = script.read_events(tmp_path)
    ast = script.summarize(events)["ast"]
    assert ast["accept_rate"] == 0
    assert ast["mean_rank"] is None
    assert ast["share_rank1"] is None


def test_unusable_rows_are_skipped_and_counted(script, tmp_path):
    write_log(tmp_path / "d.csv", "D", [("ngram", "shown", None, ""), ("ngram", "scrolled", None, ""), ("", "shown", None, "")])
    events, skipped = script.read_events(tmp_path)
    assert len(events) == 1
    assert skipped == 2


def test_table_lists_known_models_in_a_fixed_order(script, log_dir):
    events, _ = script.read_events(log_dir)
    rows = script.table_rows(script.summarize(events))
    assert [r[0] for r in rows] == ["Word 10-gram", "Hybrid (filtered)"]
    assert rows[0][1:] == ["2", "6", "3", "1", "50.0%", "2.00", "33.3%"]
    assert rows[1][1:] == ["1", "2", "2", "0", "100.0%", "1.00", "100.0%"]


def test_main_prints_a_table_and_returns_zero(script, log_dir, capsys):
    assert script.main(["--dir", str(log_dir)]) == 0
    out = capsys.readouterr().out
    assert "Word 10-gram" in out and "Hybrid (filtered)" in out and "50.0%" in out


def test_main_markdown_output(script, log_dir, capsys):
    assert script.main(["--dir", str(log_dir), "--markdown"]) == 0
    out = capsys.readouterr().out
    assert "| model | sessions |" in out
    assert "| Word 10-gram | 2 | 6 | 3 | 1 | 50.0% | 2.00 | 33.3% |" in out


def test_excluded_model_is_left_out_and_not_counted_as_skipped(script, log_dir):
    events, skipped = script.read_events(log_dir, {"ngram"})
    summary = script.summarize(events)
    assert set(summary) == {"hybrid"}
    assert skipped == 0
    assert summary["hybrid"]["shown"] == 2


def test_excluding_the_page_load_row_changes_the_other_models_only_by_that_row(script, tmp_path):
    # A session that opens on the default model (one stray "shown" row), then switches to the AST model.
    write_log(
        tmp_path / "e.csv",
        "E",
        [
            ("ngram", "shown", None, ""),
            ("ast", "shown", None, ""),
            ("ast", "accepted", 1, "items"),
            ("ast", "shown", None, ""),
            ("ast", "dismissed", None, ""),
        ],
    )
    with_all, _ = script.read_events(tmp_path)
    without, _ = script.read_events(tmp_path, {"ngram"})
    assert len(with_all) == 5 and len(without) == 4
    assert script.summarize(with_all)["ast"] == script.summarize(without)["ast"]
    assert "ngram" not in script.summarize(without)


def test_exclude_model_can_be_repeated(script, log_dir):
    events, _ = script.read_events(log_dir, {"ngram", "hybrid"})
    assert events == []


def test_main_exclude_model_option(script, log_dir, capsys):
    assert script.main(["--dir", str(log_dir), "--markdown", "--exclude-model", "ngram"]) == 0
    out = capsys.readouterr().out
    assert "Word 10-gram" not in out
    assert "| Hybrid (filtered) | 1 | 2 | 2 | 0 | 100.0% | 1.00 | 100.0% |" in out
    assert "excluding model(s): ngram" in out


def test_main_with_everything_excluded_prints_no_table(script, log_dir, capsys):
    assert script.main(["--dir", str(log_dir), "--exclude-model", "ngram", "--exclude-model", "hybrid"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("0 events")
    assert "accept rate" not in out


def test_main_reports_a_folder_without_logs(script, tmp_path, capsys):
    assert script.main(["--dir", str(tmp_path)]) == 1
    assert "No session CSV files" in capsys.readouterr().err
