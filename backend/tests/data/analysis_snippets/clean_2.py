def first_repeat(words):
    seen = set()
    for i, w in enumerate(words):
        if w in seen:
            return i
        seen.add(w)
    return -1


def is_vowel(ch):
    return ch in ["a", "e", "i", "o", "u"]


def show(items):
    for i, item in enumerate(items):
        print(i, item)
