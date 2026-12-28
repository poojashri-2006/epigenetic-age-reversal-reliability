import numpy as np, pandas as pd, pyaging as pya

STD = ["horvath2013", "hannum", "skinandblood", "dnamphenoage", "altumage"]
PC = ["pchorvath2013", "pchannum", "pcskinandblood", "pcphenoage"]
r = pd.read_csv("processed/gse165179_clocks_extended.csv", index_col=0)
key = ["donor", "days", "exp"]
fin = r[r["kind"].isin(["neg", "failed", "transient"])]
g = lambda k, cl: fin[fin["kind"] == k].groupby(key)[cl].mean()


def floor(cl):
    ctrl = (g("failed", cl) - g("neg", cl)).dropna()
    eff = (g("transient", cl) - g("neg", cl)).dropna()
    return ctrl.min(), ctrl.max(), eff


def classify(ch, cl, lo, hi):
    younger = [c for c in cl if ch[c] < lo[c]]
    older = [c for c in cl if ch[c] > hi[c]]
    if younger and older:
        return "2 reduction with clock disagreement"
    if len(younger) >= 3:
        return "1 consistent reduction"
    if younger:
        return "4 insufficient evidence"
    if older:
        return "increase beyond control range"
    return "5 no change beyond control variation"


lo_s, hi_s, eff_s = floor(STD)
lo_p, hi_p, eff_p = floor(PC)
tab = pd.concat([
    eff_s.apply(lambda c: classify(c, STD, lo_s, hi_s), axis=1).rename("standard"),
    eff_p.apply(lambda c: classify(c, PC, lo_p, hi_p), axis=1).rename("pc"),
    eff_s.apply(lambda c: sum(c[k] < lo_s[k] for k in STD), axis=1).rename("n_below_std"),
    eff_p.apply(lambda c: sum(c[k] < lo_p[k] for k in PC), axis=1).rename("n_below_pc"),
], axis=1)
pd.set_option("display.width", 200)
print("Per-condition categories, standard vs PC panel:")
print(tab.to_string())

# positive control: PC clocks on the GSE54848 fibroblast -> iPSC time course
m5 = pd.read_csv("processed/meta_gse54848.csv")
mat5 = pd.read_csv("data/GSE54848-GPL13534_series_matrix.txt", sep="\t", comment="!", index_col=0)
df5 = mat5.T.loc[m5["gsm"]].astype(np.float32)
df5["title"] = m5["title"].values
ad = pya.pp.df_to_adata(df5, metadata_cols=["title"], imputer_strategy="mean")
ok = []
for c in PC:
    try:
        pya.pred.predict_age(ad, c)
        ok.append(c)
    except Exception as e:
        print("FAILED", c, str(e)[:120])
o = ad.obs.copy()
o["group"] = o["title"].str.replace(r"_\d+$", "", regex=True)
order = ["Day0", "Day3", "Day7", "Day11", "Day15", "Day20", "Day28", "p1", "p2", "p3", "H9", "201B7"]
print("\nPC clocks on GSE54848, group means (years):")
print(o.groupby("group")[ok].mean().reindex(order).round(1).to_string())
d = o[ok] - o[o["group"] == "Day0"][ok].mean()
d["below"] = (d[ok] < lo_p[ok]).sum(axis=1)
d["above"] = (d[ok] > hi_p[ok]).sum(axis=1)
d["group"] = o["group"]
print("\nMean number of PC clocks outside the PC control range (of %d):" % len(ok))
print(d.groupby("group")[["below", "above"]].mean().reindex(order).round(1).to_string())