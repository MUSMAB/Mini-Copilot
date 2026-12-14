vowels = ["a", "e", "i", "o", "u"]


def count_vowels(text):
    count = 0
    for ch in text.lower():
        if ch in vowels:
            count += 1
    return count
