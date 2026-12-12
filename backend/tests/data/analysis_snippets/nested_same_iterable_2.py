def count_matches(word):
    matches = 0
    for c1 in word:
        for c2 in word:
            if c1 == c2:
                matches += 1
    return matches
