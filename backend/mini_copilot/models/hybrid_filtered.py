"""Rank-fusion hybrid plus a syntax filter."""

from ..parsing.tolerant_parser import completes_to_valid_python
from .base import Predictor
from .hybrid import HybridModel

# How many suggestions to ask the wrapped hybrid for before filtering.
CANDIDATE_POOL = 30


class FilteredHybridModel(Predictor):
    """Drop suggestions that break the syntax, on top of the rank-fusion hybrid.

    This is the "drop suggestions that break the syntax" combination from the
    original plan. It wraps an existing HybridModel, asks it for a deeper list
    than needed, and keeps only the suggestions that still leave the code
    parseable once the missing syntax is filled in. The order of the survivors
    is the hybrid's order. If none survive it returns nothing rather than
    falling back to an invalid suggestion.
    """

    name = "hybrid-filtered"

    def __init__(self, hybrid: HybridModel):
        self.hybrid = hybrid

    def train(self, sources: list[str]) -> None:
        self.hybrid.train(sources)

    def predict(self, context: str, k: int = 5) -> list[str]:
        if k <= 0:
            return []
        valid = []
        for candidate in self.hybrid.predict(context, CANDIDATE_POOL):
            if completes_to_valid_python(context, candidate):
                valid.append(candidate)
                if len(valid) == k:
                    break
        return valid
