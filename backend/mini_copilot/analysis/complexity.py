"""Rough Big-O estimate from loop nesting (e.g. nested loops over the same list → likely O(n^2)).

Out of scope for this project: not implemented. The nested_same_iterable rule in patterns.py
covers the one case we handle.
"""


def estimate_complexity(source: str) -> dict[str, str]:
    """Map each function name to a guessed complexity like 'O(n^2)'.

    Out of scope for this project: always raises NotImplementedError.
    """
    raise NotImplementedError
