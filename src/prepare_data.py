import os
import numpy as np
import pandas as pd

os.makedirs("processed", exist_ok=True)
SM40 = "data/GSE40279_series_matrix.txt"
BETA = "data/GSE40279_average_beta.txt"
SM142 = "data/GSE142439_series_matrix.txt"


def parse_meta(path):
    cols, geo, titles = {}, None, None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith('"ID_REF"') or line.startswith("!series_matrix_table_begin"):
                break
            parts = line.rstrip("\n").split("\t")
            key, vals = parts[0], [v.strip('"') for v in parts[1:]]
            if key == "!Sample_title":
                titles = vals
            elif key == "!Sample_geo_accession":
                geo = vals
            elif key == "!Sample_characteristics_ch1":
                name = vals[0].split(":")[0].strip()
                cols[name] = [v.split(":", 1)[1].strip() for v in vals]
    df = pd.DataFrame(cols)
    df.insert(0, "title", titles)
    df.insert(0, "gsm", geo)
    return df


# --- metadata ---
m40 = parse_meta(SM40)
m40["col"] = "X" + m40["title"].str.split().str[-1]
m40["age"] = m40["age (y)"].astype(float)
m142 = parse_meta(SM142)
m142["age"] = m142["age"].astype(float)

# --- GSE142439 matrix (16 samples x 866k probes) ---
mat142 = pd.read_csv(SM142, sep="\t", comment="!", index_col=0)
keep = set(mat142.index)

# --- GSE40279 betas, chunked, keep probes shared with GSE142439 ---
chunks = []
for ch in pd.read_csv(BETA, sep="\t", index_col=0, chunksize=50000):
    chunks.append(ch[ch.index.isin(keep)].astype(np.float32))
beta40 = pd.concat(chunks)
missing = set(m40["col"]) - set(beta40.columns)
print("metadata samples without beta column:", len(missing))
beta40 = beta40[m40["col"]]                      # align sample order to metadata
mat142 = mat142.loc[beta40.index, m142["gsm"]]   # same probe order, same sample order

# --- save ---
np.save("processed/X_gse40279.npy", beta40.T.values.astype(np.float32))
np.save("processed/X_gse142439.npy", mat142.T.values.astype(np.float32))
pd.Series(beta40.index).to_csv("processed/probes.csv", index=False, header=["probe"])
m40.to_csv("processed/meta_gse40279.csv", index=False)
m142.to_csv("processed/meta_gse142439.csv", index=False)

# --- report ---
print("shared probes:", beta40.shape[0], "of", len(keep), "in GSE142439")
print("GSE40279 X:", beta40.T.shape, "| GSE142439 X:", mat142.T.shape)
print("NaN fraction GSE40279:", float(np.isnan(beta40.values).mean()))
print("NaN fraction GSE142439:", float(np.isnan(mat142.values).mean()))
print("beta range GSE40279:", float(np.nanmin(beta40.values)), float(np.nanmax(beta40.values)))
print("beta range GSE142439:", float(np.nanmin(mat142.values)), float(np.nanmax(mat142.values)))
print(m40["age"].describe())
for c in ["gender", "ethnicity", "source", "plate", "tissue"]:
    print(m40[c].value_counts().to_string(), "\n")