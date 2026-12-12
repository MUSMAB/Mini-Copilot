def common_pairs(items):
    pairs = []
    for a in items:
        for b in items:
            if a < b:
                pairs.append((a, b))
    return pairs
