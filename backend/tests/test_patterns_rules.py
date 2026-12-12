"""Edge cases for the AST pattern rules, on small inline sources."""

import warnings

from mini_copilot.analysis.patterns import Finding, find_patterns


def rules(source: str) -> list[str]:
    return [f.rule for f in find_patterns(source)]


def lines(source: str, rule: str) -> list[int]:
    return [f.line for f in find_patterns(source) if f.rule == rule]


# --- general ---------------------------------------------------------------


def test_returns_nothing_on_a_syntax_error_or_empty_source():
    assert find_patterns("for i in range(len(x)) print(i)") == []
    assert find_patterns("") == []


def test_parser_warnings_about_the_analysed_code_are_not_raised():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # A plain (non-raw) string with an invalid escape sequence: ast.parse would warn about it, and
        # with warnings turned into errors that becomes a SyntaxError and the finding below would be lost.
        source = 'pattern = "\\d+"\nfor i in range(len(xs)):\n    pass\n'
        assert rules(source) == ["range_len"]


def test_findings_have_all_four_fields_and_are_sorted_by_line():
    source = (
        "for i in range(len(xs)):\n"
        "    print(xs[i])\n"
        "for a in xs:\n"
        "    for b in xs:\n"
        "        print(a, b)\n"
    )
    findings = find_patterns(source)
    assert all(isinstance(f, Finding) and f.rule and f.line and f.message and f.suggestion for f in findings)
    assert [f.line for f in findings] == sorted(f.line for f in findings)
    assert [f.rule for f in findings] == ["range_len", "nested_same_iterable"]


# --- if_chain --------------------------------------------------------------

def chain(n: int) -> str:
    return "if x == 0:\n    pass\n" + "".join(f"elif x == {i}:\n    pass\n" for i in range(1, n))


def test_if_chain_needs_four_branches():
    assert rules(chain(3)) == []
    assert rules(chain(4)) == ["if_chain"]


def test_long_chain_is_reported_once_at_the_first_if():
    source = "y = 1\n" + chain(7)
    assert lines(source, "if_chain") == [2]


def test_if_chain_accepts_reversed_and_negative_constants_and_an_else():
    source = "if 1 == x:\n    pass\nelif x == -1:\n    pass\nelif x == 'a':\n    pass\nelif x == 2.5:\n    pass\nelse:\n    pass\n"
    assert rules(source) == ["if_chain"]


def test_if_chain_must_compare_the_same_name_to_constants():
    different_names = "if a == 1:\n    pass\nelif b == 2:\n    pass\nelif a == 3:\n    pass\nelif b == 4:\n    pass\n"
    not_constants = "if x == a:\n    pass\nelif x == b:\n    pass\nelif x == c:\n    pass\nelif x == d:\n    pass\n"
    other_operators = "if x > 1:\n    pass\nelif x > 2:\n    pass\nelif x > 3:\n    pass\nelif x > 4:\n    pass\n"
    assert rules(different_names) == []
    assert rules(not_constants) == []
    assert rules(other_operators) == []


def test_if_chain_breaks_at_the_first_different_name():
    source = "if x == 1:\n    pass\nelif x == 2:\n    pass\nelif x == 3:\n    pass\nelif y == 4:\n    pass\n"
    assert rules(source) == []


def test_if_chain_inside_a_function_and_nested_chains():
    source = (
        "def f(x, y):\n"
        "    if x:\n"
        "        if y == 0:\n"
        "            pass\n"
        "        elif y == 1:\n"
        "            pass\n"
        "        elif y == 2:\n"
        "            pass\n"
        "        elif y == 3:\n"
        "            pass\n"
        "    return 1\n"
    )
    assert rules(source) == ["if_chain"]
    assert lines(source, "if_chain") == [3]


# --- range_len ---------------------------------------------------------------


def test_range_len_is_flagged_at_the_for_line():
    assert lines("x = 1\nfor i in range(len(xs)):\n    pass\n", "range_len") == [2]


def test_range_len_ignores_other_ranges():
    assert rules("for i in range(n):\n    pass\n") == []
    assert rules("for i in range(len(xs), 0, -1):\n    pass\n") == []
    assert rules("for i in range(1, len(xs)):\n    pass\n") == []
    assert rules("for x in xs:\n    pass\n") == []
    assert rules("for i in range(len(xs) - 1):\n    pass\n") == []


# --- list_membership_in_loop ---------------------------------------------------


def test_membership_in_a_for_loop_while_loop_and_comprehension():
    for_loop = "seen = []\nfor x in xs:\n    if x in seen:\n        pass\n"
    while_loop = "seen = []\nwhile True:\n    if x in seen:\n        break\n"
    comprehension = "seen = [1, 2]\nys = [x for x in xs if x in seen]\n"
    assert rules(for_loop) == ["list_membership_in_loop"]
    assert rules(while_loop) == ["list_membership_in_loop"]
    assert rules(comprehension) == ["list_membership_in_loop"]


def test_membership_in_the_while_condition_counts_as_in_the_loop():
    assert rules("taken = [1]\nn = 1\nwhile n in taken:\n    n += 1\n") == ["list_membership_in_loop"]


def test_not_in_and_inline_list_literal_are_flagged():
    assert rules("for x in xs:\n    if x not in [1, 2, 3]:\n        pass\n") == ["list_membership_in_loop"]


def test_membership_outside_a_loop_is_fine():
    assert rules("seen = []\nif 3 in seen:\n    pass\n") == []
    assert rules("ok = 3 in [1, 2, 3]\n") == []


def test_the_iterable_of_a_loop_is_not_inside_the_loop():
    assert rules("seen = [1]\nfor ok in [x in seen for x in range(3)]:\n    pass\n") == ["list_membership_in_loop"]
    assert rules("seen = [1]\nfor x in range(3):\n    pass\nprint(1 in seen)\n") == []


def test_membership_against_sets_dicts_and_unknown_names_is_fine():
    assert rules("seen = set()\nfor x in xs:\n    if x in seen:\n        pass\n") == []
    assert rules("seen = {1, 2}\nfor x in xs:\n    if x in seen:\n        pass\n") == []
    assert rules("for x in xs:\n    if x in {1, 2}:\n        pass\n") == []
    assert rules("for x in xs:\n    if x in other:\n        pass\n") == []


def test_a_name_that_is_not_only_a_list_literal_is_left_alone():
    reassigned = "seen = []\nseen = set(xs)\nfor x in xs:\n    if x in seen:\n        pass\n"
    parameter = "def f(xs, seen):\n    for x in xs:\n        if x in seen:\n            pass\n"
    loop_variable = "seen = []\nfor seen in groups:\n    for x in xs:\n        if x in seen:\n            pass\n"
    assert rules(reassigned) == []
    assert rules(parameter) == []
    assert rules(loop_variable) == []


def test_a_function_defined_in_a_loop_is_not_in_the_loop():
    source = "seen = []\nfor x in xs:\n    def check(v):\n        return v in seen\n"
    assert rules(source) == []


# --- nested_same_iterable ---------------------------------------------------------


def test_nested_same_iterable_is_reported_at_the_inner_loop():
    source = "for a in xs:\n    for b in xs:\n        pass\n"
    assert lines(source, "nested_same_iterable") == [2]


def test_nested_same_iterable_through_other_statements_and_loops():
    through_if = "for a in xs:\n    if a:\n        for b in xs:\n            pass\n"
    through_while = "for a in xs:\n    while go:\n        for b in xs:\n            pass\n"
    three_deep = "for a in xs:\n    for b in ys:\n        for c in xs:\n            pass\n"
    assert rules(through_if) == ["nested_same_iterable"]
    assert rules(through_while) == ["nested_same_iterable"]
    assert rules(three_deep) == ["nested_same_iterable"]


def test_nested_loops_over_different_iterables_or_in_sequence_are_fine():
    assert rules("for a in xs:\n    for b in ys:\n        pass\n") == []
    assert rules("for a in xs:\n    pass\nfor b in xs:\n    pass\n") == []
    assert rules("for row in grid:\n    for cell in row:\n        pass\n") == []
    assert rules("for a in f(xs):\n    for b in f(xs):\n        pass\n") == []


def test_a_function_defined_inside_a_loop_starts_fresh():
    source = "for a in xs:\n    def g():\n        for b in xs:\n            pass\n"
    assert rules(source) == []
