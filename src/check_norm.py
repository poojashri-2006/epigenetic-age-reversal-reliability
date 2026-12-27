seen = set()
with open("data/GSE142439_series_matrix.txt") as f:
    for line in f:
        key = line.split("\t")[0]
        if key in ("!Series_overall_design", "!Sample_data_processing") and key not in seen:
            seen.add(key)
            print(line[:800])
        if line.startswith('"ID_REF"'):
            break