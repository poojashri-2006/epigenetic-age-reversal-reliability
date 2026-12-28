import numpy as np, pandas as pd, pyaging as pya

STD = ["horvath2013", "hannum", "skinandblood", "dnamphenoage", "altumage"]
PC = ["pchorvath2013", "pchannum", "pcskinandblood", "pcphenoage"]
r = pd.read_csv("processed/gse165179_clocks_extended.csv", index_col=0)
key = ["donor", "days", "exp"]
fin = r[r["kind"].isin(["neg", "failed", "transient"])]
g = lambda k, cl: fin[fin["kind"] == k].groupby(key)[cl].mean()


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


def run_panel(name, cl):
    ctrl = (g("failed", cl) - g("neg", cl)).dropna()
    eff = (g("transient", cl) - g("neg", cl)).dropna()
    lo, hi = ctrl.min(), ctrl.max()
    cats = eff.apply(lambda ch: classify(ch, cl, lo, hi), axis=1)
    flips = 0
    for (d, n), sub in eff.groupby(level=["donor", "days"]):
        if len(sub) >= 2:
            a, b = sub.iloc[0], sub.iloc[1]
            flips += int((np.sign(a) != np.sign(b)).sum() >= 2)
    print(f"\n{name} panel, GSE165179 transient conditions (n={len(eff)}):")
    print(cats.value_counts().to_string())
    print("replicated groups with >=2 clocks flipping sign:", flips, "of 4")
    return lo, hi


lo_s, hi_s = run_panel("Standard", STD)
lo_p, hi_p = run_panel("PC", PC)

# GSE142439: standard clocks from the earlier run, PC clocks computed now
m = pd.read_csv("processed/meta_gse142439.csv")
mat = pd.read_csv("data/GSE142439_series_matrix.txt", sep="\t", comment="!", index_col=0)
df = mat.T.loc[m["gsm"]].astype(np.float32)
df["title"] = m["title"].values
ad = pya.pp.df_to_adata(df, metadata_cols=["title"], imputer_strategy="mean")
okpc = []
for c in PC:
    try:
        pya.pred.predict_age(ad, c)
        okpc.append(c)
    except Exception as e:
        print("FAILED", c, str(e)[:120])
o = ad.obs.copy()
s = pd.read_csv("processed/gse142439_clocks.csv").set_index("title")
o = o.join(s[STD + ["person", "treated"]], on="title")
ch = {}
for p, sub in o.groupby("person"):
    t, n = sub[sub["treated"] == True], sub[sub["treated"] == False]
    ch[p] = {c: float(t[c].iloc[0] - n[c].iloc[0]) for c in STD + okpc}
ch = pd.DataFrame(ch).T
ch["cat_standard"] = ch.apply(lambda x: classify(x, STD, lo_s, hi_s), axis=1)
ch["cat_pc"] = ch.apply(lambda x: classify(x, okpc, lo_p, hi_p), axis=1)
print("\nGSE142439 Treated-Normal changes (years):")
print(ch.round(1).to_string())
print("\nPC-clock values outside the PC control range:",
      int(sum(((ch[c] < lo_p[c]) | (ch[c] > hi_p[c])).sum() for c in okpc)), "of", len(ch) * len(okpc))
ch.to_csv("processed/pc_panel_gse142439.csv")