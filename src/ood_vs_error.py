import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

K, NPC = 5000, 20
X = np.load("processed/X_gse40279.npy")
m = pd.read_csv("processed/meta_gse40279.csv")
y = m["age"].values.astype(np.float32)


def select(Xtr, ytr, k):
    Xc = Xtr - Xtr.mean(0)
    yc = ytr - ytr.mean()
    r = (yc @ Xc) / (np.sqrt(np.einsum("ij,ij->j", Xc, Xc)) * np.sqrt((yc ** 2).sum()) + 1e-12)
    return np.argsort(-np.abs(r))[:k]


d = np.zeros(len(y))
for s in sorted(m["source"].unique()):
    te = (m["source"] == s).values
    idx = select(X[~te], y[~te], K)
    mu = X[~te][:, idx].mean(0)
    sd = X[~te][:, idx].std(0) + 1e-6
    pca = PCA(n_components=NPC, random_state=0).fit((X[~te][:, idx] - mu) / sd)
    P = pca.transform((X[te][:, idx] - mu) / sd)
    d[te] = np.sqrt(((P ** 2) / pca.explained_variance_).sum(1))
    print("done", s, flush=True)

o = pd.read_csv("processed/oof_v2.csv")
assert (o["gsm"].values == m["gsm"].values).all()
o["mahal"] = d
o["abs_err_enet"] = (o["enet"] - o["age"]).abs()
o["abs_err_mlp"] = (o["mlp"] - o["age"]).abs()
o["disagree"] = (o["enet"] - o["mlp"]).abs()
o["age_dev"] = (o["age"] - o["age"].mean()).abs()

print("\nSpearman correlation with Mahalanobis distance (held-out blood, n=656):")
for c in ["abs_err_enet", "abs_err_mlp", "disagree", "mlp_sd", "age_dev"]:
    rho, p = spearmanr(o["mahal"], o[c])
    print(f"  {c:14s} rho={rho:.3f}  p={p:.2g}")

top = o["mahal"] >= o["mahal"].quantile(0.9)
print("\nMean by distance group (top 10% vs rest):")
print(o.groupby(top)[["abs_err_enet", "abs_err_mlp", "disagree", "mlp_sd"]].mean().round(2))
print("\nFive farthest blood samples:")
print(o.sort_values("mahal", ascending=False)[["gsm", "source", "age", "mahal"]].head(5).round(2).to_string(index=False))
o.to_csv("processed/oof_v2_ood.csv", index=False)