"""The char sweep summary CSV is rebuilt from the JSONs on disk (scripts/run_char_cv.py)."""

import csv
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_char_cv.py"
METRICS = ("top1", "top5", "edit_distance", "valid")


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("run_char_cv_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def summary(base: float) -> dict:
    """A fake CV summary whose numbers all depend on base, so rows can be told apart."""
    return {
        metric: {"mean": base + i / 10, "std": base / 100 + i / 1000, "folds": [base] * 5}
        for i, metric in enumerate(METRICS)
    }


def put_json(folder: Path, n: int, smoothing: str = "backoff") -> None:
    (folder / f"char-{n}gram_{smoothing}_cv.json").write_text(json.dumps(summary(n), indent=1))


def put_log(folder: Path, name: str, n: int, seconds: str, smoothing: str = "backoff") -> None:
    line = f"char-{n}gram: saved {folder}/char-{n}gram_{smoothing}_cv.json ({seconds}s)\n"
    (folder / name).write_text(f"char-{n}gram fold 0: top1=0.1000\n{line}Saved 1 configuration summaries to x.csv\n")


def read_csv(folder: Path, smoothing: str = "backoff") -> list[dict]:
    with (folder / f"char_cv_summary_{smoothing}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def test_every_json_on_disk_becomes_a_row_in_order(script, tmp_path):
    for n in (10, 2, 7, 1):
        put_json(tmp_path, n)
    rows = script.rebuild_summary(tmp_path, "backoff")
    assert [r["model"] for r in rows] == ["char-1gram", "char-2gram", "char-7gram", "char-10gram"]
    assert [r["model"] for r in read_csv(tmp_path)] == [r["model"] for r in rows]


def test_values_come_from_the_json_exactly(script, tmp_path):
    put_json(tmp_path, 4)
    script.rebuild_summary(tmp_path, "backoff")
    (row,) = read_csv(tmp_path)
    expected = summary(4)
    for metric in METRICS:
        assert float(row[f"{metric}_mean"]) == expected[metric]["mean"]
        assert float(row[f"{metric}_std"]) == expected[metric]["std"]
    assert row["smoothing"] == "backoff"


def test_a_row_dropped_by_another_process_comes_back(script, tmp_path):
    for n in (1, 2, 3):
        put_json(tmp_path, n)
    # What the old code left behind: a CSV holding only the last writer's row.
    (tmp_path / "char_cv_summary_backoff.csv").write_text(
        "model,smoothing,top1_mean,top1_std,top5_mean,top5_std,edit_distance_mean,edit_distance_std,"
        "valid_mean,valid_std,seconds\nchar-3gram,backoff,0,0,0,0,0,0,0,0,99.9\n"
    )
    script.rebuild_summary(tmp_path, "backoff")
    assert [r["model"] for r in read_csv(tmp_path)] == ["char-1gram", "char-2gram", "char-3gram"]


def test_seconds_prefer_this_process_then_the_csv_then_the_logs(script, tmp_path):
    for n in (1, 2, 3, 4, 5):
        put_json(tmp_path, n)
    (tmp_path / "char_cv_summary_backoff.csv").write_text(
        "model,smoothing,top1_mean,top1_std,top5_mean,top5_std,edit_distance_mean,edit_distance_std,"
        "valid_mean,valid_std,seconds\n"
        "char-1gram,backoff,0,0,0,0,0,0,0,0,11.1\n"
        "char-2gram,backoff,0,0,0,0,0,0,0,0,\n"
        "char-5gram,backoff,0,0,0,0,0,0,0,0,55.5\n"
    )
    put_log(tmp_path, "run.log", 1, "1000.0")  # the CSV already has 11.1, which wins over the log
    put_log(tmp_path, "run_n2.log", 2, "22.2")  # the CSV cell is blank, so the log is used
    put_log(tmp_path, "run_n3.log", 3, "33.3")  # not in the CSV at all
    # order 4: nowhere, but this process timed it. Order 5: in the CSV, but this process re-ran it.
    script.rebuild_summary(tmp_path, "backoff", measured={4: 44.4, 5: 5.5})
    seconds = {r["model"]: r["seconds"] for r in read_csv(tmp_path)}
    assert seconds == {
        "char-1gram": "11.1",
        "char-2gram": "22.2",
        "char-3gram": "33.3",
        "char-4gram": "44.4",
        "char-5gram": "5.5",
    }


def test_seconds_are_left_blank_when_nothing_records_them(script, tmp_path):
    put_json(tmp_path, 5)
    script.rebuild_summary(tmp_path, "backoff")
    assert read_csv(tmp_path)[0]["seconds"] == ""


def test_the_latest_log_wins_when_an_order_was_run_twice(script, tmp_path):
    put_json(tmp_path, 6)
    put_log(tmp_path, "run_old.log", 6, "100.0")
    os.utime(tmp_path / "run_old.log", (1_000_000, 1_000_000))
    put_log(tmp_path, "run_new.log", 6, "200.0")
    script.rebuild_summary(tmp_path, "backoff")
    assert read_csv(tmp_path)[0]["seconds"] == "200.0"


def test_other_smoothing_files_and_unrelated_files_are_ignored(script, tmp_path):
    put_json(tmp_path, 3)
    put_json(tmp_path, 4, smoothing="add-k")
    put_log(tmp_path, "run_addk.log", 3, "777.0", smoothing="add-k")
    (tmp_path / "char-xgram_backoff_cv.json").write_text("{}")
    (tmp_path / "notes.log").write_text("char-3gram: saved /x/char-3gram_backoff_cv.json (888.0s)\n")
    script.rebuild_summary(tmp_path, "backoff")
    rows = read_csv(tmp_path)
    assert [(r["model"], r["seconds"]) for r in rows] == [("char-3gram", "")]
    assert not (tmp_path / "char_cv_summary_add-k.csv").exists()


def test_a_json_that_is_still_being_written_is_left_out_with_a_warning(script, tmp_path, capsys):
    put_json(tmp_path, 1)
    (tmp_path / "char-2gram_backoff_cv.json").write_text('{\n "top1": {\n  "mean": 0.1')
    rows = script.rebuild_summary(tmp_path, "backoff")
    assert [r["model"] for r in rows] == ["char-1gram"]
    assert "char-2gram_backoff_cv.json" in capsys.readouterr().out


def test_no_jsons_means_no_csv(script, tmp_path):
    assert script.rebuild_summary(tmp_path, "backoff") == []
    assert not (tmp_path / "char_cv_summary_backoff.csv").exists()


def test_rebuilding_twice_gives_identical_bytes(script, tmp_path):
    for n in (1, 2):
        put_json(tmp_path, n)
    put_log(tmp_path, "run.log", 1, "12.3")
    script.rebuild_summary(tmp_path, "backoff")
    first = (tmp_path / "char_cv_summary_backoff.csv").read_bytes()
    script.rebuild_summary(tmp_path, "backoff")
    assert (tmp_path / "char_cv_summary_backoff.csv").read_bytes() == first


def test_the_temp_file_name_includes_the_pid_and_nothing_is_left_behind(script, tmp_path, monkeypatch):
    seen = []
    real_replace = os.replace

    def spy(src, dst):
        seen.append(Path(src).name)
        real_replace(src, dst)

    monkeypatch.setattr(script.os, "replace", spy)
    put_json(tmp_path, 1)
    script.rebuild_summary(tmp_path, "backoff")
    assert seen == [f"char_cv_summary_backoff.csv.{os.getpid()}.tmp"]
    assert sorted(p.name for p in tmp_path.glob("*.tmp")) == []


def test_a_failed_write_leaves_the_old_csv_and_no_temp_file(script, tmp_path, monkeypatch):
    put_json(tmp_path, 1)
    script.rebuild_summary(tmp_path, "backoff")
    before = (tmp_path / "char_cv_summary_backoff.csv").read_bytes()
    put_json(tmp_path, 2)

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(script.os, "replace", boom)
    with pytest.raises(OSError):
        script.rebuild_summary(tmp_path, "backoff")
    assert (tmp_path / "char_cv_summary_backoff.csv").read_bytes() == before
    assert sorted(p.name for p in tmp_path.glob("*.tmp")) == []
