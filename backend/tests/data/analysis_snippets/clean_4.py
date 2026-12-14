DAYS = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri"}
allowed = ["red", "green"]


class Library:
    def __init__(self):
        self.books = []

    def add(self, title):
        if title not in self.books:
            self.books.append(title)

    def shout(self):
        return [t.upper() for t in self.books]


def check(colors, allowed):
    ok = []
    for c in colors:
        if c in allowed:
            ok.append(c)
    return ok


def day_name(n):
    return DAYS.get(n, "weekend")
