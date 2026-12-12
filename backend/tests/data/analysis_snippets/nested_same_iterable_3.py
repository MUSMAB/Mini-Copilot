def find_close(points, limit):
    close = []
    for p in points:
        if p[0] < 0:
            continue
        for q in points:
            if p != q and abs(p[0] - q[0]) < limit:
                close.append((p, q))
    return close
