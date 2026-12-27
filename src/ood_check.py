import numpy as np, pandas as pd
from sklearn.decomposition import PCA

K, NPC = 5000, 20
X = np.load("processed/X_gse40279.npy")
Xi = np.load("processed/X_gse142439.npy")
m = pd.read_csv("processed/meta_gse40279.csv")
mi = pd.read_csv("processed/meta_gse142439.csv")
y = m["age"].values.astype(np.float32)


def select(Xtr, ytr, k):
    Xc = Xtr - Xtr.mean(0)
    yc = ytr - ytr.mean()
    r = (yc @ Xc) / (np.sqrt(np.einsum("ij,ij->j", Xc, Xc)) * np.sqrt((yc ** 2).sum()) + 1e-12)
    return np.argsort(-np.abs(r))[:k]


def fit_dist(Xtr, ytr):
    idx = select(Xtr, ytr, K)
    mu = Xtr[:, idx].mean(0)
    sd = Xtr[:, idx].std(0) + 1e-6
    pca = PCA(n_components=NPC, random_state=0).fit((Xtr[:, idx] - mu) / sd)
    def dist(Xte):
        P = pca.transform((Xte[:, idx] - mu) / sd)
        return np.sqrt(((P ** 2) / pca.explained_variance_).sum(1))
    return dist, idx, mu, sd, pca


# held-out blood cohorts
d_blood = np.zeros(len(y))
for s in sorted(m["source"].unique()):
    te = (m["source"] == s).values
    dist = fit_dist(X[~te], y[~te])[0]
    d_blood[te] = dist(X[te])
    print(f"{s:8s} held-out Mahalanobis: median={np.median(d_blood[te]):.2f} "
          f"p95={np.percentile(d_blood[te], 95):.2f} max={d_blood[te].max():.2f}", flush=True)
print("ALL held-out blood: median=%.2f p95=%.2f max=%.2f" %
      (np.median(d_blood), np.percentile(d_blood, 95), d_blood.max()))

# reprogramming samples vs full blood model
dist = fit_dist(X, y)[0]
d_int = dist(Xi)
mi["mahal"] = d_int
mi["pct_blood_below"] = [(d_blood < v).mean() for v in d_int]
print("\nGSE142439 Mahalanobis distance (fraction of held-out blood samples closer than this sample):")
print(mi[["title", "mahal", "pct_blood_below"]].round(2).to_string(index=False))
mi[["gsm", "title", "mahal", "pct_blood_below"]].to_csv("processed/gse142439_ood.csv", index=False)