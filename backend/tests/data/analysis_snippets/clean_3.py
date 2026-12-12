def multiplication_table(n):
    rows = []
    for i in range(1, n + 1):
        row = []
        for j in range(1, n + 1):
            row.append(i * j)
        rows.append(row)
    return rows


def flatten(grid):
    cells = []
    for row in grid:
        for cell in row:
            cells.append(cell)
    return cells


def sums(a, b):
    for x in a:
        print(x)
    for y in a:
        print(y)
    return [p + q for p in a for q in b]
