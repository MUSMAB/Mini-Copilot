def apply_discount(price, tier):
    if tier == "bronze":
        rate = 0.02
    elif tier == "silver":
        rate = 0.05
    elif tier == "gold":
        rate = 0.10
    elif tier == "platinum":
        rate = 0.15
    elif tier == "diamond":
        rate = 0.20
    else:
        rate = 0
    return round(price * (1 - rate), 2)
