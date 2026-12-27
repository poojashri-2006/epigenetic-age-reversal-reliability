import numpy as np, pandas as pd
from scipy.stats import spearmanr

P142 = "data/GSE142439_series_matrix.txt"
X = np.load("processed/X_gse40279.npy")
probes = pd.read_csv("processed/probes.csv")["probe"].values
C = pd.read_csv("processed/enet_coefficients_by_model.csv", index_col=0)["all"]
m = pd.read_csv("processed/meta_gse142439.csv")
clk = pd.read_csv("processed/gse142439_clocks.csv")

nz = np.where(C.values != 0)[0]
coef = C.values[nz]
want = list(probes[nz])
mu, sd = X[:, nz].mean(0), X[:, nz].std(0) + 1e-6
B = pd.concat([ch[ch.index.isin(want)] for ch in
               pd.read_csv(P142, sep="\t", comment="!", index_col=0, chunksize=50000)])
A = B.reindex(want)[m["gsm"]].T.values.astype(np.float32)
A = np.where(np.isnan(A), X[:, nz].mean(0), A)
con = ((A - mu) / sd) * coef

for df in (m, clk):
    df["person"] = df["title"].str.extract(r"Person (\d+)")[0].astype(int)
    df["treated"] = df["title"].str.contains("Treated")
clocks = [c for c in ["horvath2013", "hannum", "skinandblood", "dnamphenoage", "altumage"] if c in clk.columns]
print("clocks used:", clocks)

rows = []
for p in sorted(m["person"].unique()):
    i1 = np.where((m["person"] == p) & m["treated"])[0][0]
    i0 = np.where((m["person"] == p) & ~m["treated"])[0][0]
    d = con[i1] - con[i0]
    ch = {c: float(clk[(clk.person == p) & clk.treated][c].iloc[0] -
                   clk[(clk.person == p) & ~clk.treated][c].iloc[0]) for c in clocks}
    v = np.array(list(ch.values()))
    rows.append({"person": p, "younger": np.minimum(d, 0).sum(), "older": np.maximum(d, 0).sum(),
                 "net": d.sum(), "gross": np.abs(d).sum(),
                 "clock_range": v.max() - v.min(), "clock_sd": v.std(ddof=1)})
r = pd.DataFrame(rows)
print(r.round(2).to_string(index=False))
print("\n(net should be close to the Elastic Net Treated-Normal changes from the v2 run)")
for a, b in [("gross", "clock_range"), ("gross", "clock_sd"), ("net", "clock_range")]:
    print(f"Spearman({a}, {b}), n=8: {spearmanr(r[a], r[b])[0]:.2f}")