# Tests the tokenizer: word tokens, comments and blank lines, half-typed code and characters.
# Covers parsing/tokenizer.py and the is_valid_python check in parsing/tolerant_parser.py.

from mini_copilot.parsing.tokenizer import char_tokens, word_tokens
from mini_copilot.parsing.tolerant_parser import is_valid_python


# Checks that a simple line becomes its words and a final newline token.
def test_word_tokens():
    assert word_tokens("x = 1\n") == ["x", "=", "1", "\n"]


# Checks that code cut off in the middle of a line keeps the tokens read so far.
def test_truncated_code_does_not_crash():
    assert word_tokens("def f(a,")[:3] == ["def", "f", "("]


# Checks that Python's INDENT and DEDENT tokens are kept, which models/ngram.py relies on.
def test_indent_tokens_are_kept():
    assert word_tokens("if a:\n    b = 1\n") == ["if", "a", ":", "\n", "    ", "b", "=", "1", "\n", ""]


# Checks that comments and blank lines add no tokens.
def test_comments_and_blank_lines_are_dropped():
    assert word_tokens("x = 1  # note\n\n\n# alone\ny = 2\n") == ["x", "=", "1", "\n", "y", "=", "2", "\n"]


# Checks that junk and empty input do not raise.
def test_junk_input_does_not_crash():
    for junk in ["", "   ", "\x00", ")))((({{", "def (:\n\t\t", "x = '"]:
        assert isinstance(word_tokens(junk), list)


# Checks that characters come back one by one, spaces and newlines included.
def test_char_tokens():
    assert char_tokens("a b\n") == ["a", " ", "b", "\n"]


# Checks that Python's own parser accepts complete code and rejects broken code.
def test_is_valid_python():
    assert is_valid_python("x = 1")
    assert not is_valid_python("def f(:")
