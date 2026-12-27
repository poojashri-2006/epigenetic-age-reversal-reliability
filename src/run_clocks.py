import numpy as np, pandas as pd, pyaging as pya

CLOCKS = ["horvath2013", "hannum", "skinandblood", "dnamphenoage", "altumage"]

def run(df, meta_cols, clocks, label):
    adata = pya.pp.df_to_adata(df, metadata_cols=meta_cols, imputer_strategy="mean")
    ok = []
    for c in clocks:
        try:
            pya.pred.predict_age(adata, c)
            ok.append(c)
            print(f"[{label}] {c}: percent of clock CpGs missing =", adata.uns.get(c + "_percent_na"), flush=True)
        except Exception as e:
            print(f"[{label}] clock {c} FAILED: {type(e).__name__}: {e}", flush=True)
    return adata, ok


# ---------------- GSE142439 (EPIC, 8 donors, Normal vs Treated) ----------------
m = pd.read_csv("processed/meta_gse142439.csv")
mat = pd.read_csv("data/GSE142439_series_matrix.txt", sep="\t", comment="!", index_col=0)
df = mat.T.loc[m["gsm"]].astype(np.float32)
df["age"] = m["age"].values                                   # needed by GrimAge2
df["female"] = (m["Sex"] == "Female").astype(int).values
df["title"] = m["title"].values
a1, ok1 = run(df, ["title"], CLOCKS + ["grimage2"], "GSE142439")

o = a1.obs.copy()
o["age"] = m["age"].values
o["person"] = o["title"].str.extract(r"Person (\d+)")[0].values
o["treated"] = o["title"].str.contains("Treated").values
print("\nPredicted age per sample (years):")
print(o[["title", "age"] + ok1].round(1).to_string(index=False))

print("\nTreated - Normal change per donor (years):")
chg = pd.DataFrame({c: (lambda w: w[True] - w[False])(o.pivot(index="person", columns="treated", values=c))
                    for c in ok1})
chg["range_across_clocks"] = chg.max(axis=1) - chg.min(axis=1)
print(chg.round(2).to_string())
print("mean change:", chg[ok1].mean().round(2).to_dict())
print("donors with negative change:", (chg[ok1] < 0).sum().to_dict(), "of", len(chg))

# sanity check against the authors' deposited clock values
auth = m.set_index("gsm")
for mine, theirs in [("horvath2013", "dnamage"), ("skinandblood", "dnamageskinbloodclock")]:
    if mine in ok1:
        a = pd.to_numeric(auth[theirs]).values
        b = o[mine].values
        print(f"\nCheck vs authors' {theirs}: r={np.corrcoef(a, b)[0, 1]:.3f}, "
              f"mean abs diff={np.abs(a - b).mean():.2f} years")
o.to_csv("processed/gse142439_clocks.csv", index=False)

# ---------------- GSE54848 (450K, fibroblast -> iPSC time course) ----------------
m5 = pd.read_csv("processed/meta_gse54848.csv")
mat5 = pd.read_csv("data/GSE54848-GPL13534_series_matrix.txt", sep="\t", comment="!", index_col=0)
df5 = mat5.T.loc[m5["gsm"]].astype(np.float32)
df5["title"] = m5["title"].values
a2, ok2 = run(df5, ["title"], CLOCKS, "GSE54848")

o2 = a2.obs.copy()
o2["group"] = o2["title"].str.replace(r"_\d+$", "", regex=True)
order = ["Day0", "Day3", "Day7", "Day11", "Day15", "Day20", "Day28", "p1", "p2", "p3", "H9", "201B7"]
g = o2.groupby("group")[ok2].mean().reindex(order)
print("\nGSE54848 group means (years; no chronological age is available):")
print(g.round(1).to_string())
print("\nChange vs Day0 mean:")
print((g - g.loc["Day0"]).round(1).to_string())
o2.to_csv("processed/gse54848_clocks.csv", index=False)