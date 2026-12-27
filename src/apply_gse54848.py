import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNetCV

K, NPC = 5000, 20
P = "data/GSE54848-GPL13534_series_matrix.txt"
X = np.load("processed/X_gse40279.npy")
m = pd.read_csv("processed/meta_gse40279.csv")
y = m["age"].values.astype(np.float32)
probes = pd.read_csv("processed/probes.csv")["probe"].values
m54 = pd.read_csv("processed/meta_gse54848.csv")

# load GSE54848 betas on the shared probes
keep = set(probes)
chunks = [ch[ch.index.isin(keep)] for ch in
          pd.read_csv(P, sep="\t", comment="!", index_col=0, chunksize=50000)]
B = pd.concat(chunks)
print("probes found in GSE54848:", B.shape[0], "of", len(probes))
B = B.reindex(probes)[m54["gsm"]]
print("probes missing entirely:", int(B.isna().all(axis=1).sum()))
print("NaN fraction after alignment:", round(float(B.isna().values.mean()), 5))

blood_mean = X.mean(0)
Xp = B.T.values.astype(np.float32)
Xp = np.where(np.isnan(Xp), blood_mean, Xp)          # impute with blood mean

# feature selection, scaling, PCA distance, Elastic Net (all fit on blood only)
Xc = X - blood_mean
yc = y - y.mean()
r = (yc @ Xc) / (np.sqrt(np.einsum("ij,ij->j", Xc, Xc)) * np.sqrt((yc ** 2).sum()) + 1e-12)
idx = np.argsort(-np.abs(r))[:K]
mu, sd = X[:, idx].mean(0), X[:, idx].std(0) + 1e-6
Z = (X[:, idx] - mu) / sd
pca = PCA(n_components=NPC, random_state=0).fit(Z)
enet = ElasticNetCV(l1_ratio=0.5, alphas=20, cv=3, max_iter=20000, tol=1e-3, n_jobs=-1).fit(Z, y)

Zp = (Xp[:, idx] - mu) / sd
Pp = pca.transform(Zp)
m54["mahal"] = np.sqrt(((Pp ** 2) / pca.explained_variance_).sum(1))
m54["enet_age"] = enet.predict(Zp)

m54["group"] = m54["title"].str.replace(r"_\d+$", "", regex=True)
order = ["Day0", "Day3", "Day7", "Day11", "Day15", "Day20", "Day28", "p1", "p2", "p3", "H9", "201B7"]
print("\nPer-sample:")
print(m54[["title", "mahal", "enet_age"]].round(1).to_string(index=False))
g = m54.groupby("group")[["mahal", "enet_age"]].mean().reindex(order).round(1)
g["n"] = m54.groupby("group").size().reindex(order)
print("\nGroup means (blood-trained Elastic Net; no chronological age is available here):")
print(g.to_string())
d = m54.dropna(subset=["day"])
for c in ["mahal", "enet_age"]:
    rho, p = spearmanr(d["day"], d[c])
    print(f"Spearman day vs {c} (days 0-28, n={len(d)}): rho={rho:.2f}")
m54.to_csv("processed/gse54848_applied.csv", index=False)