"""Each labelled snippet must produce exactly its own rule; clean snippets must produce nothing."""

import re
from pathlib import Path

import pytest

from mini_copilot.analysis.patterns import find_patterns

SNIPPET_DIR = Path(__file__).parent / "data" / "analysis_snippets"
FILES = sorted(SNIPPET_DIR.glob("*.py"))
RULES = ["if_chain", "list_membership_in_loop", "nested_same_iterable", "range_len"]


def expected_rule(path: Path) -> str | None:
    if path.stem.startswith("clean_"):
        return None
    return re.sub(r"_\d+$", "", path.stem)


def test_snippet_set_is_complete():
    names = [p.stem for p in FILES]
    for rule in RULES:
        assert [n for n in names if re.fullmatch(rf"{rule}_\d+", n)] == [f"{rule}_{i}" for i in (1, 2, 3)]
    assert [n for n in names if n.startswith("clean_")] == [f"clean_{i}" for i in (1, 2, 3, 4)]
    assert len(FILES) == 16


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_snippet_produces_exactly_its_rule(path):
    findings = find_patterns(path.read_text(encoding="utf-8"))
    expected = expected_rule(path)
    assert [f.rule for f in findings] == ([] if expected is None else [expected]), findings
    for finding in findings:
        assert finding.line >= 1
        assert finding.message
        assert finding.suggestion
