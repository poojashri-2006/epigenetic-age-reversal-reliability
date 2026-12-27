import pandas as pd

KEY = "data/GSE40279_sample_key.txt"
BETA = "data/GSE40279_average_beta.txt"
SM = "data/GSE142439_series_matrix.txt"

print("=== 1. GSE40279 sample key ===")
key = pd.read_csv(KEY, sep="\t")
print(key.shape)
print(key.columns.tolist())
print(key.head())

print("\n=== 2. GSE142439 sample metadata ===")
meta = {}
with open(SM) as f:
    for line in f:
        if line.startswith("!Sample_"):
            k, *v = line.rstrip("\n").split("\t")
            meta.setdefault(k, []).append([x.strip('"') for x in v])
        elif line.startswith('"ID_REF"'):
            break
for k in ["!Sample_title", "!Sample_source_name_ch1", "!Sample_characteristics_ch1"]:
    print(k, meta.get(k))

print("\n=== 3. GSE142439 matrix ===")
mat = pd.read_csv(SM, sep="\t", comment="!", index_col=0)
print(mat.shape)
print(mat.iloc[:3, :4])

print("\n=== 4. GSE40279 beta file (peek) ===")
peek = pd.read_csv(BETA, sep="\t", nrows=5)
print(peek.shape)
print(peek.columns[:5].tolist())