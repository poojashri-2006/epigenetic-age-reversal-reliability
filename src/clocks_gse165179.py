import numpy as np, pandas as pd, pyaging as pya

SM = "data/GSE165179_series_matrix.txt"
BETA = "processed/gse165179_beta_noob.csv"
CLOCKS = ["horvath2013", "hannum", "skinandblood", "dnamphenoage", "altumage"]

rows = {}
with open(SM, encoding="utf-8", errors="replace") as f:
    for line in f:
        if line.startswith("!series_matrix_table_begin"):
            break
        p = line.rstrip("\n").split("\t")
        k, v = p[0], [x.strip('"') for x in p[1:]]
        if k == "!Sample_title":
            rows["title"] = v
        elif k == "!Sample_geo_accession":
            rows["gsm"] = v
        elif k == "!Sample_characteristics_ch1":
            rows[v[0].split(":")[0].strip()] = [x.split(":", 1)[1].strip() for x in v]
m = pd.DataFrame(rows)


def kind(t):
    t = t.lower()
    if " fib" in t:
        return "fibroblast"
    k = ("neg" if "negative_control" in t else
         "failed" if ("failed_to" in t or "failing_to" in t) else
         "transient" if "transient" in t else "other")
    return k + ("_int" if "intermediate" in t else "")


m["kind"] = m["title"].map(kind)
m["donor"] = m["title"].str.extract(r"^(O\d)")[0]
m["days"] = m["title"].str.extract(r"_(\d+)days")[0]
m["exp"] = m["title"].str.extract(r"_exp(\d)")[0]
m["donor_age"] = pd.to_numeric(m["donor age (years)"])
print(m["kind"].value_counts().to_string())

beta = pd.read_csv(BETA, index_col=0)
print("beta matrix:", beta.shape, "| NaN fraction:", float(beta.isna().values.mean()))
df = beta[m["gsm"]].T.astype(np.float32)
df["title"] = m["title"].values

adata = pya.pp.df_to_adata(df, metadata_cols=["title"], imputer_strategy="mean")
ok = []
for c in CLOCKS:
    try:
        pya.pred.predict_age(adata, c)
        ok.append(c)
        print(c, "percent of clock CpGs missing:", adata.uns.get(c + "_percent_na"), flush=True)
    except Exception as e:
        print(f"clock {c} FAILED: {type(e).__name__}: {e}", flush=True)

r = m.set_index("gsm").join(adata.obs[ok])
r.to_csv("processed/gse165179_clocks.csv")

# 1. accuracy on untreated fibroblasts of known donor age
nc = r[r["kind"] == "neg"]
print(f"\nNegative-control fibroblasts (n={len(nc)}), mean absolute error vs donor age (years):")
print({c: round(float((nc[c] - nc["donor_age"]).abs().mean()), 1) for c in ok})
print("mean signed error:", {c: round(float((nc[c] - nc["donor_age"]).mean()), 1) for c in ok})

# 2. noise floor: failed - negative control, same donor/length/experiment
key = ["donor", "days", "exp"]
fin = r[r["kind"].isin(["neg", "failed", "transient"])]
grp = lambda k: fin[fin["kind"] == k].groupby(key)[ok].mean()
neg, fail, trn = grp("neg"), grp("failed"), grp("transient")
ctrl = (fail - neg).dropna()
eff = (trn - neg).dropna()
print("\nControl changes (failed to reprogram minus negative control), years:")
print(ctrl.round(1).to_string())
print("\nTransient reprogramming effects (transient minus negative control), years:")
print(eff.round(1).to_string())

lo, hi = ctrl.min(), ctrl.max()
print("\nControl range per clock (min, max):")
print(pd.DataFrame({"min": lo, "max": hi}).round(1).T.to_string())
out = eff.lt(lo) | eff.gt(hi)
print("\nEffect outside the control range?")
print(out.to_string())
print("\nNumber of clocks showing a negative effect, per condition (of %d):" % len(ok))
print((eff < 0).sum(axis=1).to_string())