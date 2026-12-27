import numpy as np, pandas as pd

P54 = "data/GSE54848-GPL13534_series_matrix.txt"
P142 = "data/GSE142439_series_matrix.txt"
X = np.load("processed/X_gse40279.npy")
probes = pd.read_csv("processed/probes.csv")["probe"].values
C = pd.read_csv("processed/enet_coefficients_by_model.csv", index_col=0)["all"]
m54 = pd.read_csv("processed/meta_gse54848.csv")
m142 = pd.read_csv("processed/meta_gse142439.csv")

nz = np.where(C.values != 0)[0]
coef = C.values[nz]
want = list(probes[nz])
mu, sd = X[:, nz].mean(0), X[:, nz].std(0) + 1e-6
lo, hi = np.percentile(X[:, nz], 1, axis=0), np.percentile(X[:, nz], 99, axis=0)
print("probes in the all-data Elastic Net:", len(nz))


def load(path, gsms):
    B = pd.concat([ch[ch.index.isin(want)] for ch in
                   pd.read_csv(path, sep="\t", comment="!", index_col=0, chunksize=50000)])
    A = B.reindex(want)[gsms].T.values.astype(np.float32)
    return np.where(np.isnan(A), X[:, nz].mean(0), A)


def outside(A):
    return ((A < lo) | (A > hi)).mean(1)

print(f"blood (in-sample, so about 2 percent by construction): {outside(X[:, nz]).mean():.3f}")
# ---- GSE54848 ----
A = load(P54, m54["gsm"])
z = (A - mu) / sd
con = z * coef
grp = m54["title"].str.replace(r"_\d+$", "", regex=True).values
d = con - con[grp == "Day0"].mean(0)
order = ["Day0", "Day3", "Day7", "Day11", "Day15", "Day20", "Day28", "p1", "p2", "p3", "H9", "201B7"]
rows = []
for g in order:
    s = grp == g
    rows.append({"group": g, "outside_1_99pct": outside(A)[s].mean(), "mean_max_abs_z": np.abs(z[s]).max(1).mean(),
                 "pull_younger_yrs": np.minimum(d[s], 0).sum(1).mean(),
                 "pull_older_yrs": np.maximum(d[s], 0).sum(1).mean(), "net_yrs": d[s].sum(1).mean()})
print("\nGSE54848, contributions relative to Day 0:")
print(pd.DataFrame(rows).round(2).to_string(index=False))
for g in ["Day11", "Day28"]:
    v = pd.Series(d[grp == g].mean(0), index=want).sort_values()
    print(f"\n{g}: strongest pulls younger:", v.head(5).round(1).to_dict())
    print(f"{g}: strongest pulls older:", v.tail(5).round(1).to_dict())

# ---- GSE142439 ----
A2 = load(P142, m142["gsm"])
m142["outside"] = outside(A2)
m142["cell"] = m142["title"].str.extract(r"(SkinFibroblasts|VeinEndothelialCells)")[0]
m142["trt"] = m142["treatmentstatus"]
print("\nGSE142439, fraction of model probes outside the blood 1-99% range:")
print(m142.groupby(["cell", "trt"])["outside"].mean().round(3).to_string())