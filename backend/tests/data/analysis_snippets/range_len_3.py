def count_increases(readings):
    increases = 0
    for i in range(len(readings)):
        if i > 0 and readings[i] > readings[i - 1]:
            increases += 1
    return increases
