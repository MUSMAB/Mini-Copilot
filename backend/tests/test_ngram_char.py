from mini_copilot.models.ngram import NGramModel

SNIPPETS = [
    'def f(x):\n    print(x)\n',
    "def f(x) -> int:\n    return x\n",
    "if x == 1:\n    pass\n",
    'x = "hello"\n',
    "total += 1\n",
    's = "a\\"b"\n',
    'y = f"hi"\n',
]


def trained_model() -> NGramModel:
    model = NGramModel(5, "char")
    # Tokens are ranked by total log probability, so a long token only beats a
    # short one when its characters are well supported: 10 repeats is too few.
    model.train(SNIPPETS * 50)
    return model


def test_finished_word_is_followed_by_a_new_token():
    model = trained_model()
    assert model.predict("def f(x):\n    print", 5)[0] == "("


def test_typed_word_is_not_suggested_back():
    model = trained_model()
    preds = model.predict("total", 5)
    assert preds[0] == "+="
    assert "total" not in preds


def test_operator_after_a_space():
    model = trained_model()
    assert "==" in model.predict("if x ", 5)


def test_leading_space_before_a_token_is_allowed():
    model = trained_model()
    # The context ends in a finished word; the space is skipped, not returned.
    assert "==" in model.predict("if x", 5)


def test_whole_string_literal_is_returned():
    model = trained_model()
    assert '"hello"' in model.predict("x = ", 5)


def test_string_with_escaped_quote_is_not_cut_short():
    model = trained_model()
    assert '"a\\"b"' in model.predict("s = ", 5)


def test_string_prefix_stays_in_the_token():
    model = trained_model()
    assert 'f"hi"' in model.predict("y = ", 5)


def test_multi_character_operators():
    model = trained_model()
    assert "->" in model.predict("def f(x) ", 5)
    assert "+=" in model.predict("total ", 5)


def test_no_empty_whitespace_or_multiline_tokens():
    model = trained_model()
    contexts = [
        "",
        "ret",
        "if x",
        "if x ",
        "x = ",
        "def f(x) ",
        "def f(x):\n",
        "def f(x):\n    ",
        "def f(x):\n    print",
        "total",
        "total ",
        "y = f",
    ]
    for context in contexts:
        for token in model.predict(context, 5):
            assert token, context
            assert not token[0].isspace(), (context, token)
            assert "\n" not in token, (context, token)


def test_prefix_completion():
    model = trained_model()
    assert "return" in model.predict("ret", 5)
