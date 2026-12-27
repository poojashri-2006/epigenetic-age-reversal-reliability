import numpy as np, pandas as pd
from itertools import combinations
from sklearn.linear_model import ElasticNetCV

K, TOP = 5000, 30
X = np.load("processed/X_gse40279.npy")
m = pd.read_csv("processed/meta_gse40279.csv")
y = m["age"].values.astype(np.float32)
probes = pd.read_csv("processed/probes.csv")["probe"].values


def select(Xtr, ytr, k):
    Xc = Xtr - Xtr.mean(0)
    yc = ytr - ytr.mean()
    r = (yc @ Xc) / (np.sqrt(np.einsum("ij,ij->j", Xc, Xc)) * np.sqrt((yc ** 2).sum()) + 1e-12)
    return np.argsort(-np.abs(r))[:k]


def fit(Xtr, ytr):
    idx = select(Xtr, ytr, K)
    mu, sd = Xtr[:, idx].mean(0), Xtr[:, idx].std(0) + 1e-6
    Z = (Xtr[:, idx] - mu) / sd
    en = ElasticNetCV(l1_ratio=0.5, alphas=20, cv=3, max_iter=20000, tol=1e-3, n_jobs=-1).fit(Z, ytr)
    coef = np.zeros(Xtr.shape[1], dtype=np.float32)
    coef[idx] = en.coef_            # years of predicted age per 1 SD of methylation
    return coef


models = {}
for s in sorted(m["source"].unique()):
    te = (m["source"] == s).values
    models["without_" + s] = fit(X[~te], y[~te])
    print("done", s, flush=True)
models["all"] = fit(X, y)

C = pd.DataFrame(models, index=probes)
nz = {k: set(C.index[C[k] != 0]) for k in C}
top = {k: set(C[k].abs().sort_values(ascending=False).index[:TOP]) for k in C}
jac = lambda a, b: len(a & b) / len(a | b)

print("\nNonzero probes per model:", {k: len(v) for k, v in nz.items()})
print("Mean pairwise Jaccard overlap, all nonzero probes: %.2f" %
      np.mean([jac(nz[a], nz[b]) for a, b in combinations(nz, 2)]))
print("Mean pairwise Jaccard overlap, top-%d probes:       %.2f" %
      (TOP, np.mean([jac(top[a], top[b]) for a, b in combinations(top, 2)])))

best = C["all"].abs().sort_values(ascending=False).index[:TOP]
ii = pd.Index(probes).get_indexer(best)
rows = pd.DataFrame({
    "probe": best,
    "coef_years_per_SD": C.loc[best, "all"].round(2).values,
    "corr_with_age": [np.corrcoef(X[:, i], y)[0, 1].round(2) for i in ii],
    "in_top%d_of_5_models" % TOP: [sum(p in top[k] for k in top) for p in best],
})
print("\nTop %d CpGs in the model trained on all 656 samples:" % TOP)
print(rows.to_string(index=False))
rows.to_csv("processed/enet_top_probes.csv", index=False)
C.to_csv("processed/enet_coefficients_by_model.csv")