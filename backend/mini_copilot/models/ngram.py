"""Character and Python-token n-gram models with add-k smoothing and backoff.

Compatible with Predictor.train(sources) and Predictor.predict(context, k).
"""
from collections import Counter, defaultdict
import math
import re

from .base import Predictor
from ..parsing.tokenizer import char_tokens, word_tokens

_IDENTIFIER = re.compile(r"[A-Za-z_]\w*$")
_WORD = re.compile(r"[A-Za-z_]\w*|\d+(?:\.\d+)?")


class NGramModel(Predictor):
    def __init__(self, n: int, level: str = "word", smoothing: str = "add-k", k: float = 1.0):
        if not 1 <= n <= 10:
            raise ValueError("n must be between 1 and 10")
        if level not in ("word", "char"):
            raise ValueError("level must be 'word' or 'char'")
        if smoothing not in ("add-k", "backoff"):
            raise ValueError("smoothing must be 'add-k' or 'backoff'")
        if k <= 0:
            raise ValueError("smoothing parameter k must be positive")
        self.n, self.level, self.smoothing, self.k = n, level, smoothing, k
        self.name = f"{level}-{n}gram"
        self.counts: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
        self.vocabulary: set[str] = set()
        self.total_tokens = 0

    def _tokenize(self, source: str) -> list[str]:
        if self.level == "char":
            return char_tokens(source)
        # tokenizer.py returns empty-string values for certain structural tokens.
        # Ignore them, but preserve meaningful newline/indentation strings.
        return [t for t in word_tokens(source) if t]

    def train(self, sources: list[str]) -> None:
        """Count next-token occurrences for every context length 0..n-1."""
        self.counts.clear()
        self.vocabulary.clear()
        self.total_tokens = 0
        for source in sources:
            tokens = self._tokenize(source)
            self.vocabulary.update(tokens)
            self.total_tokens += len(tokens)
            for i, next_token in enumerate(tokens):
                # Reset sequence boundaries at each file; do not connect files.
                for length in range(min(self.n - 1, i) + 1):
                    history = tuple(tokens[i - length:i]) if length else ()
                    self.counts[history][next_token] += 1

    def _probability(self, history: list[str], token: str) -> float:
        """Smoothed probability, backing off to shorter contexts as needed.

        'add-k' uses add-k for observed contexts and shorter contexts when the
        history is unseen; 'backoff' interpolates with shorter-context evidence.
        """
        vocab_size = max(1, len(self.vocabulary) + 1)  # +1 unknown-token bucket
        history = history[-(self.n - 1):] if self.n > 1 else []
        unigram = self.counts.get((), Counter())
        base = (unigram[token] + self.k) / (sum(unigram.values()) + self.k * vocab_size)
        score = base
        for length in range(1, len(history) + 1):
            counts = self.counts.get(tuple(history[-length:]))
            if not counts:  # use the previous shorter-context estimate
                continue
            total = sum(counts.values())
            if self.smoothing == "add-k":
                score = (counts[token] + self.k) / (total + self.k * vocab_size)
            else:
                # Interpolated backoff: lower-order scores act as a prior.
                score = (counts[token] + self.k * score) / (total + self.k)
        return score

    def _candidates(self, history: list[str], limit: int = 80) -> set[str]:
        """Collect plausible next tokens from all available backoff levels."""
        found: set[str] = set()
        history = history[-(self.n - 1):] if self.n > 1 else []
        for length in range(len(history), -1, -1):
            key = tuple(history[-length:]) if length else ()
            found.update(w for w, _ in self.counts.get(key, Counter()).most_common(limit))
        return found

    def _word_predict(self, context: str, k: int) -> list[str]:
        # Two possibilities when context ends in an identifier:
        # (1) complete the partially typed identifier; (2) predict a new token
        # immediately after an already complete identifier (e.g. print -> '(').
        history = self._tokenize(context)
        scores = {w: self._probability(history, w) for w in self._candidates(history) if w.strip()}
        match = _IDENTIFIER.search(context)
        if match:
            prefix = match.group()
            earlier = self._tokenize(context[:-len(prefix)])
            candidates = {w for w in self._candidates(earlier) if w.startswith(prefix) and w != prefix}
            if len(candidates) < k:
                candidates.update(w for w in self.vocabulary if w.startswith(prefix) and w != prefix)
            for w in candidates:
                scores[w] = max(scores.get(w, 0.0), self._probability(earlier, w))
        return sorted(scores, key=lambda w: (-scores[w], w))[:k]

    def _char_predict(self, context: str, k: int) -> list[str]:
        """Beam-search continuation until the first complete token boundary."""
        beam_width = max(16, k * 6)
        max_new_chars = 28
        prefix_match = _IDENTIFIER.search(context)
        prefix = prefix_match.group() if prefix_match else ""
        # (generated suffix, accumulated log probability)
        beam = [("", 0.0)]
        completed: dict[str, float] = {}
        for _ in range(max_new_chars):
            expanded = []
            for suffix, score in beam:
                history = list((context + suffix)[-(self.n - 1):]) if self.n > 1 else []
                chars = self._candidates(history, limit=18)
                for char in chars:
                    if len(char) != 1:
                        continue
                    new_suffix = suffix + char
                    new_score = score + math.log(max(self._probability(history, char), 1e-300))
                    word = prefix + new_suffix
                    # For identifiers/numbers, a whitespace or punctuation char
                    # ends the suggested token (the delimiter is not included).
                    if (prefix or (word and (word[0].isalnum() or word[0] == "_"))):
                        if not (char.isalnum() or char == "_"):
                            candidate = word[:-1]
                            if candidate:
                                completed[candidate] = max(completed.get(candidate, -math.inf), new_score)
                            continue
                    else:
                        # A punctuation character is a complete code token.
                        if char.strip():
                            completed[word] = max(completed.get(word, -math.inf), new_score)
                        continue
                    expanded.append((new_suffix, new_score))
            if not expanded:
                break
            beam = sorted(expanded, key=lambda v: v[1], reverse=True)[:beam_width]
        # Return most likely *complete* tokens, not partial beam states.
        ranked = sorted(completed, key=lambda w: (-completed[w], w))
        return ranked[:k]

    def predict(self, context: str, k: int = 5) -> list[str]:
        if k <= 0 or not self.vocabulary:
            return []
        if self.level == "word":
            return self._word_predict(context, k)
        return self._char_predict(context, k)

