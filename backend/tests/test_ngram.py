from mini_copilot.models.ngram import NGramModel


def test_word_counts():
    model = NGramModel(n=2, level="word")
    model.train(["for x in items:\n    pass\n", "for y in items:\n    pass\n"])
    assert model.counts[("in",)]["items"] == 2
    assert model.counts[()]["items"] == 2


def test_word_prediction():
    model = NGramModel(n=2, level="word")
    model.train(["for x in items:\n    pass\n"] * 5)
    assert model.predict("for z in ", 5)[0] == "items"


def test_unseen_context_falls_back():
    model = NGramModel(n=5, level="word")
    model.train(["return result\n"] * 4)
    suggestions = model.predict("unknown unusual context ", 5)
    assert len(suggestions) > 0


def test_prefix_completion():
    model = NGramModel(n=2, level="word")
    model.train(["return result\n"] * 4)
    assert "return" in model.predict("ret", 5)


def test_character_generation():
    model = NGramModel(n=5, level="char")
    model.train(["return total\n"] * 12)
    assert "return" in model.predict("ret", 5)


def test_reset_between_training_runs():
    model = NGramModel(n=2)
    model.train(["alpha = 1\n"])
    model.train(["beta = 2\n"])
    assert "alpha" not in model.vocabulary
    assert "beta" in model.vocabulary


def test_all_orders_can_train_and_predict():
    source = "def add(a, b):\n    return a + b\n"
    for level in ("word", "char"):
        for n in range(1, 11):
            model = NGramModel(n=n, level=level)
            model.train([source])
            preds = model.predict("def add(a, b):\n    ", 5)
            assert isinstance(preds, list)
            assert all(isinstance(p, str) for p in preds)