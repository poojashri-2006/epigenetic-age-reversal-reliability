import numpy as np, pandas as pd
from scipy.stats import rankdata

o = pd.read_csv("processed/oof_v2_ood.csv")
meta = pd.read_csv("processed/meta_gse40279.csv")
o = o.merge(meta[["gsm", "plate"]], on="gsm")
o["age_dev"] = (o["age"] - o["age"].mean()).abs()

cov = pd.get_dummies(o["plate"].astype(str), drop_first=True).astype(float)
cov["age_dev"] = rankdata(o["age_dev"])
C = np.column_stack([np.ones(len(o)), cov.values])


def resid(v):
    v = rankdata(v)
    beta, *_ = np.linalg.lstsq(C, v, rcond=None)
    return v - C @ beta


def pcorr(a, b):
    return np.corrcoef(resid(a), resid(b))[0, 1]


rng = np.random.RandomState(0)
groups = [np.where(o["plate"].values == p)[0] for p in o["plate"].unique()]
mahal = o["mahal"].values

print("Partial Spearman (controls: cohort + age extremity), within-cohort permutation p:")
for c in ["abs_err_enet", "abs_err_mlp", "disagree", "mlp_sd"]:
    r0 = pcorr(mahal, o[c].values)
    cnt = 0
    for _ in range(2000):
        perm = mahal.copy()
        for g in groups:
            perm[g] = rng.permutation(perm[g])
        if abs(pcorr(perm, o[c].values)) >= abs(r0):
            cnt += 1
    print(f"  {c:14s} partial rho={r0:.3f}  perm p={(cnt + 1) / 2001:.4f}", flush=True)

far = o.sort_values("mahal", ascending=False).head(5)[["gsm", "source", "age", "mahal"]]
cols = [c for c in ["gsm", "plate", "gender", "ethnicity"] if c in meta.columns]
print("\nFive farthest blood samples with metadata:")
print(far.merge(meta[cols], on="gsm").round(2).to_string(index=False))