# Splits Python source into word tokens or single characters so the n-gram model can count them.
# Used by models/ngram.py and tests/test_tokenizer.py; half-typed code is fine, it keeps the tokens it managed to read.

import io
import tokenize


# Returns Python's own tokens with comments and blank-line markers dropped.
# NEWLINE, INDENT and DEDENT tokens are kept as they come from tokenize.
def word_tokens(source: str) -> list[str]:
    skip = {tokenize.COMMENT, tokenize.NL, tokenize.ENCODING, tokenize.ENDMARKER}
    out = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type not in skip:
                out.append(tok.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass  # half-typed code: keep what we got so far
    return out


# Returns the source as a list of single characters.
def char_tokens(source: str) -> list[str]:
    return list(source)
