"""Score the AST pattern rules on the labelled snippets.

Run from repo root:
    .venv/bin/python scripts/eval_analysis.py

Snippets live in backend/tests/data/analysis_snippets/. A file named <rule>_<n>.py
contains exactly one issue of that rule; clean_<n>.py contains none.

  caught        a rule snippet where the expected rule was reported
  missed        a rule snippet where it was not
  false alarms  every finding that is not the expected one: any finding on a clean
                snippet, and any other rule (or a repeat) on a rule snippet
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from mini_copilot.analysis.patterns import find_patterns

SNIPPETS = ROOT / "backend" / "tests" / "data" / "analysis_snippets"


def expected_rule(path: Path) -> str | None:
    """The rule a snippet is built to trigger, or None for a clean snippet."""
    if path.stem.startswith("clean_"):
        return None
    return re.sub(r"_\d+$", "", path.stem)


def main():
    files = sorted(SNIPPETS.glob("*.py"))
    if not files:
        sys.exit(f"No snippets found in {SNIPPETS}")

    caught = missed = false_alarms = 0
    per_rule: dict[str, list[int]] = {}  # rule -> [caught, total]
    for path in files:
        expected = expected_rule(path)
        findings = find_patterns(path.read_text(encoding="utf-8"))
        rules = [f.rule for f in findings]
        if expected is None:
            status, extra = ("ok", 0) if not rules else ("FALSE ALARM", len(rules))
        else:
            hit = expected in rules
            extra = len(rules) - (1 if hit else 0)
            per_rule.setdefault(expected, [0, 0])[1] += 1
            per_rule[expected][0] += hit
            caught += hit
            missed += not hit
            status = ("caught" if hit else "MISSED") + (" + FALSE ALARM" if extra else "")
        false_alarms += extra
        detail = ", ".join(f"{f.rule}@{f.line}" for f in findings) or "-"
        print(f"{path.name:36s} {status:22s} {detail}")

    rule_files = sum(total for _, total in per_rule.values())
    clean_files = len(files) - rule_files
    print()
    for rule, (hit, total) in sorted(per_rule.items()):
        print(f"  {rule:26s} caught {hit}/{total}")
    print()
    print(f"{len(files)} snippets ({rule_files} with one issue, {clean_files} clean)")
    print(f"caught: {caught}/{rule_files}   missed: {missed}   false alarms: {false_alarms}")


if __name__ == "__main__":
    main()
