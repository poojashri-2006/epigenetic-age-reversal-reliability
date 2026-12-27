import numpy as np, pandas as pd

CLOCKS = ["horvath2013", "hannum", "skinandblood", "dnamphenoage", "altumage"]
r = pd.read_csv("processed/gse165179_clocks.csv", index_col=0)
key = ["donor", "days", "exp"]
fin = r[r["kind"].isin(["neg", "failed", "transient"])]
g = lambda k: fin[fin["kind"] == k].groupby(key)[CLOCKS].mean()
neg, fail, trn = g("neg"), g("failed"), g("transient")
ctrl, eff = (fail - neg).dropna(), (trn - neg).dropna()
lo, hi = ctrl.min(), ctrl.max()
print("Control range per clock (from %d control pairs):" % len(ctrl))
print(pd.DataFrame({"min": lo, "max": hi}).round(1).T.to_string())


def classify(ch):
    younger = [c for c in CLOCKS if ch[c] < lo[c]]
    older = [c for c in CLOCKS if ch[c] > hi[c]]
    if younger and older:
        cat = "2 reduction with clock disagreement"
    elif len(younger) >= 3:
        cat = "1 consistent reduction (independent evidence not assessed)"
    elif younger:
        cat = "4 insufficient evidence"
    elif older:
        cat = "increase beyond control range"
    else:
        cat = "5 no change beyond control variation"
    return pd.Series({"category": cat, "n_younger": len(younger), "n_older": len(older),
                      "n_negative": int(sum(ch[c] < 0 for c in CLOCKS))})


res = eff.apply(classify, axis=1)
flag = {}
for (d, n), sub in eff.groupby(level=["donor", "days"]):
    if len(sub) >= 2:
        flag[(d, n)] = int(sum(np.sign(sub[c]).nunique() > 1 for c in CLOCKS))
res["replicate_sign_disagreements"] = [flag.get((i[0], i[1]), np.nan) for i in res.index]
res.loc[res["replicate_sign_disagreements"] >= 2, "category"] = (
    "3 high uncertainty (replicates disagree); first-pass: " + res["category"])
print("\nGSE165179 transient conditions:")
print(res.to_string())
print(res["category"].value_counts().to_string())
res.to_csv("processed/reliability_v0_gse165179.csv")

# apply the same control ranges to GSE142439
c = pd.read_csv("processed/gse142439_clocks.csv")
rows = {}
for p, s in c.groupby("person"):
    t, n = s[s["treated"] == True], s[s["treated"] == False]
    rows[p] = {k: float(t[k].iloc[0] - n[k].iloc[0]) for k in CLOCKS}
chg = pd.DataFrame(rows).T
out = chg.round(1).join(chg.apply(classify, axis=1))
print("\nGSE142439 donors (Treated - Normal) against the GSE165179 control range:")
print(out.to_string())
out.to_csv("processed/reliability_v0_gse142439.csv")