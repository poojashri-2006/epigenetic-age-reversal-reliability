with open("data/GSE40279_average_beta.txt") as f:
    header = f.readline().rstrip("\n").split("\t")
    n = bad = 0
    for line in f:
        n += 1
        if len(line.rstrip("\n").split("\t")) != len(header):
            bad += 1
print(len(header), n, bad)