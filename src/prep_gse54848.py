import pandas as pd, numpy as np

P = "data/GSE54848-GPL13534_series_matrix.txt"
meta = {}
with open(P, encoding="utf-8", errors="replace") as f:
    for line in f:
        if line.startswith("!series_matrix_table_begin"):
            break
        parts = line.rstrip("\n").split("\t")
        key, vals = parts[0], [v.strip('"') for v in parts[1:]]
        if key in ("!Sample_title", "!Sample_geo_accession", "!Sample_source_name_ch1"):
            meta[key] = vals
        elif key == "!Sample_characteristics_ch1" and vals[0].startswith("cell type"):
            meta["celltype"] = [v.split(":", 1)[1].strip() for v in vals]

m = pd.DataFrame({"gsm": meta["!Sample_geo_accession"], "title": meta["!Sample_title"],
                  "source": meta["!Sample_source_name_ch1"], "celltype": meta["celltype"]})
m["day"] = m["title"].str.extract(r"^Day(\d+)_")[0].astype(float)
m.to_csv("processed/meta_gse54848.csv", index=False)
print(m.to_string(index=False))

mat = pd.read_csv(P, sep="\t", comment="!", index_col=0, nrows=20000)
print("\nfirst rows:\n", mat.iloc[:3, :4])
print("shape (first 20000 probes):", mat.shape)
print("min / max:", float(np.nanmin(mat.values)), float(np.nanmax(mat.values)))
print("NaN fraction:", float(np.isnan(mat.values).mean()))
print("median per sample (first 5):", mat.median().head().round(3).tolist())