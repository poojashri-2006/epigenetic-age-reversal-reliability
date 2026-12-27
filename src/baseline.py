import numpy as np, pandas as pd
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

X = np.load("processed/X_gse40279.npy")
Xi = np.load("processed/X_gse142439.npy")
m = pd.read_csv("processed/meta_gse40279.csv")
mi = pd.read_csv("processed/meta_gse142439.csv")
y = m["age"].values.astype(np.float32)

print(pd.crosstab(m["source"], m["ethnicity"]), "\n")
print(pd.crosstab(m["source"], m["plate"]), "\n")
print(m.groupby("source")["age"].describe().round(1), "\n")


def select(Xtr, ytr, k=20000):
    Xc = Xtr - Xtr.mean(0)
    yc = ytr - ytr.mean()
    num = yc @ Xc
    den = np.sqrt(np.einsum("ij,ij->j", Xc, Xc)) * np.sqrt((yc ** 2).sum()) + 1e-12
    return np.argsort(-np.abs(num / den))[:k]


def fit(Xtr, ytr):
    idx = select(Xtr, ytr)
    model = ElasticNetCV(l1_ratio=[0.5, 0.9], alphas=30, cv=5, max_iter=5000, n_jobs=-1)
    model.fit(Xtr[:, idx], ytr)
    return idx, model


def report(name, yt, yp):
    res = yp - yt
    slope = np.polyfit(yt, res, 1)[0]
    print(f"{name:10s} n={len(yt):3d} MAE={mean_absolute_error(yt, yp):.2f} "
          f"RMSE={mean_squared_error(yt, yp) ** 0.5:.2f} r={np.corrcoef(yt, yp)[0, 1]:.3f} "
          f"R2={r2_score(yt, yp):.3f} resid-vs-age slope={slope:.3f}")


# leave-one-cohort-out
oof = np.zeros(len(y))
for s in sorted(m["source"].unique()):
    te = (m["source"] == s).values
    idx, model = fit(X[~te], y[~te])
    oof[te] = model.predict(X[te][:, idx])
    report(s, y[te], oof[te])
    print(f"   probes with nonzero weight: {(model.coef_ != 0).sum()}, alpha={model.alpha_:.4f}")
report("ALL", y, oof)
pd.DataFrame({"gsm": m["gsm"], "source": m["source"], "age": y, "pred": oof}).to_csv(
    "processed/oof_elasticnet.csv", index=False)

# final model on all 656, applied to GSE142439 (sanity check only)
idx, model = fit(X, y)
mi["pred_age"] = model.predict(Xi[:, idx])
print("\n", mi[["title", "age", "pred_age"]].round(1).to_string(index=False))
mi.to_csv("processed/gse142439_elasticnet_pred.csv", index=False)