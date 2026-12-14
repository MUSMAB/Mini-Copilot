"""Character and Python-token n-gram models with add-k smoothing and backoff.

Compatible with Predictor.train(sources) and Predictor.predict(context, k).
"""
from collections import Counter, defaultdict
import math
import re
from token import EXACT_TOKEN_TYPES as _EXACT_TOKEN_TYPES

from .base import Predictor
from ..parsing.tokenizer import char_tokens, word_tokens

_IDENTIFIER = re.compile(r"[A-Za-z_]\w*$")
_WORD = re.compile(r"[A-Za-z_]\w*|\d+(?:\.\d+)?")

# Operators the character model may emit (==, ->, **, //, +=, ...), and every
# prefix of them, so a path can keep growing while it can still become one.
_OPERATORS = frozenset(_EXACT_TOKEN_TYPES)
_OPERATOR_PREFIXES = frozenset(op[:i] for op in _OPERATORS for i in range(1, len(op) + 1))
_STRING_PREFIXES = frozenset({"r", "u", "b", "f", "br", "rb", "fr", "rf"})
_QUOTES = "'\""


def _is_word_char(char: str) -> bool:
    return char == "_" or (char.isascii() and char.isalnum())


def _char_step(kind: str, text: str, quote: str, escaped: bool, char: str):
    """Advance one character-level path by one generated character.

    kind is "start" (the context ends in an identifier and nothing has been
    generated yet), "lead" (spaces or tabs before a token), "word", "op" or
    "str". Returns (state, token): state is the new (kind, text, quote,
    escaped) while the path keeps growing, token is the finished token when
    this character ends it, and (None, None) is a dead end.
    """
    if kind == "start":
        if _is_word_char(char):
            return ("word", text + char, "", False), None
        # The typed word is finished; this character begins whatever follows.
        kind, text = "lead", ""
    if kind == "lead":
        if char in " \t":
            return ("lead", "", "", False), None
        if char.isspace():  # a newline before any token is a dead end
            return None, None
        if char in _QUOTES:
            return ("str", char, char, False), None
        if _is_word_char(char):
            return ("word", char, "", False), None
        return ("op", char, "", False), None
    if kind == "word":
        if _is_word_char(char):
            return ("word", text + char, "", False), None
        if char in _QUOTES and text.lower() in _STRING_PREFIXES:
            return ("str", text + char, char, False), None
        return None, text  # the delimiter ends the word and is not part of it
    if kind == "str":
        # Known limitation: triple-quoted strings are not handled ("""x""" comes back as "").
        if char in "\r\n":  # a token never spans lines
            return None, None
        if escaped:
            return ("str", text + char, quote, False), None
        if char == quote:
            return None, text + char  # the closing quote ends the string
        return ("str", text + char, quote, char == "\\"), None
    # Operator or other symbol: grow while the text can still become an operator.
    if text + char in _OPERATOR_PREFIXES:
        return ("op", text + char, "", False), None
    if text in _OPERATORS or text not in _OPERATOR_PREFIXES:
        return None, text
    return None, None  # e.g. ".." is neither an operator nor a symbol on its own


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
        self._totals: dict[tuple[str, ...], int] = {}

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
        # Total count per context, so _probability does not re-sum a Counter on every call.
        self._totals = {history: sum(counter.values()) for history, counter in self.counts.items()}

    def _probability(self, history: list[str], token: str) -> float:
        """Smoothed probability, backing off to shorter contexts as needed.

        'add-k' uses add-k for observed contexts and shorter contexts when the
        history is unseen; 'backoff' interpolates with shorter-context evidence.
        """
        vocab_size = max(1, len(self.vocabulary) + 1)  # +1 unknown-token bucket
        history = history[-(self.n - 1):] if self.n > 1 else []
        unigram = self.counts.get((), Counter())
        base = (unigram[token] + self.k) / (self._totals.get((), 0) + self.k * vocab_size)
        score = base
        for length in range(1, len(history) + 1):
            counts = self.counts.get(tuple(history[-length:]))
            if not counts:  # use the previous shorter-context estimate
                continue
            total = self._totals[tuple(history[-length:])]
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
        """Beam-search continuation until the first complete token boundary.

        Each path is a run of generated characters that is also a state of
        _char_step. A path finishes a token on the character that ends it
        (a delimiter, or the closing quote of a string). Tokens are ranked by
        total log probability, including that end-of-token character.
        """
        beam_width = max(16, k * 6)
        max_new_chars = 28
        prefix_match = _IDENTIFIER.search(context)
        prefix = prefix_match.group() if prefix_match else ""
        # (generated suffix, accumulated log probability, kind, text, quote, escaped)
        beam = [("", 0.0, "start" if prefix else "lead", prefix, "", False)]
        completed: dict[str, float] = {}  # token -> best total log probability, end character included
        for _ in range(max_new_chars):
            expanded = []
            for suffix, score, kind, text, quote, escaped in beam:
                history = list((context + suffix)[-(self.n - 1):]) if self.n > 1 else []
                for char in sorted(self._candidates(history, limit=18)):
                    if len(char) != 1:
                        continue
                    state, token = _char_step(kind, text, quote, escaped, char)
                    if state is None and token is None:
                        continue
                    new_score = score + math.log(max(self._probability(history, char), 1e-300))
                    if token is not None:
                        completed[token] = max(completed.get(token, -math.inf), new_score)
                    else:
                        expanded.append((suffix + char, new_score, *state))
            if not expanded:
                break
            beam = sorted(expanded, key=lambda v: (-v[1], v[0]))[:beam_width]
        # Return most likely *complete* tokens, not partial beam states.
        ranked = sorted(completed, key=lambda w: (-completed[w], w))
        return ranked[:k]

    def predict(self, context: str, k: int = 5) -> list[str]:
        if k <= 0 or not self.vocabulary:
            return []
        if self.level == "word":
            return self._word_predict(context, k)
        return self._char_predict(context, k)

