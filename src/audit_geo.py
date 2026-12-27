import sys, gzip

path = sys.argv[1]
opener = gzip.open if path.endswith(".gz") else open
seen = set()
header = None
n = 0
with opener(path, "rt", encoding="utf-8", errors="replace") as f:
    for line in f:
        if line.startswith("!series_matrix_table_begin"):
            break
        parts = line.rstrip("\n").split("\t")
        key, vals = parts[0], [v.strip('"') for v in parts[1:]]
        if key in ("!Series_title", "!Series_overall_design", "!Series_platform_id", "!Series_summary"):
            print(key, "|", " ".join(vals)[:600])
        elif key in ("!Sample_title", "!Sample_geo_accession", "!Sample_platform_id", "!Sample_source_name_ch1"):
            print(key, "|", vals[:40], "| n =", len(vals))
        elif key == "!Sample_characteristics_ch1":
            print(key, "|", vals[:40])
        elif key == "!Sample_data_processing" and key not in seen:
            seen.add(key)
            print(key, "|", vals[0][:600])
        elif key == "!Sample_supplementary_file":
            print(key, "|", vals[:3])
    for line in f:
        if line.startswith("!series_matrix_table_end"):
            break
        if header is None:
            header = line.rstrip("\n").split("\t")
            continue
        n += 1
print("matrix columns (samples):", (len(header) - 1) if header else 0, "| rows (probes):", n)