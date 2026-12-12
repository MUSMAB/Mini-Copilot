def describe(shape, size):
    if shape == "circle":
        kind = "round"
    elif shape == "square":
        kind = "boxy"
    elif shape == "triangle":
        kind = "pointy"
    elif size == 0:
        kind = "empty"
    else:
        kind = "other"
    return kind


def grade(score):
    if score >= 90:
        return "A"
    elif score >= 80:
        return "B"
    elif score >= 70:
        return "C"
    elif score >= 60:
        return "D"
    return "F"
