

PATH = "data/GSE40279_series_matrix.txt"
seen = set()
with open(PATH, "r", encoding="utf-8", errors="replace") as f:
    for line in f:
        if line.startswith('"ID_REF"') or line.startswith("!series_matrix_table_begin"):
            break
        parts = line.rstrip("\n").split("\t")
        key, vals = parts[0], parts[1:]
        if key in ("!Series_overall_design", "!Series_summary"):
            print(key, vals[0][:500])
        elif key == "!Sample_title":
            print(key, vals[:5], len(vals))
        elif key == "!Sample_characteristics_ch1":
            print(key, vals[:5])
        elif key == "!Sample_data_processing" and key not in seen:
            seen.add(key)
            print(key, vals[0][:600])