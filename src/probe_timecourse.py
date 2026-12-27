import numpy as np, pandas as pd

top = pd.read_csv("processed/enet_top_probes.csv")
probes = pd.read_csv("processed/probes.csv")["probe"].values
X = np.load("processed/X_gse40279.npy")
m = pd.read_csv("processed/meta_gse40279.csv")
m54 = pd.read_csv("processed/meta_gse54848.csv")
P = "data/GSE54848-GPL13534_series_matrix.txt"

want = list(top["probe"].head(10))
ii = pd.Index(probes).get_indexer(want)
age = m["age"].values
B = pd.concat([ch[ch.index.isin(want)] for ch in
               pd.read_csv(P, sep="\t", comment="!", index_col=0, chunksize=50000)])
B = B.loc[want, m54["gsm"]]
grp = m54["title"].str.replace(r"_\d+$", "", regex=True).values
order = ["Day0", "Day3", "Day7", "Day11", "Day15", "Day20", "Day28", "p1", "p2", "p3", "H9", "201B7"]

rows = []
for p, i, coef in zip(want, ii, top["coef_years_per_SD"].head(10)):
    g = B.loc[p].groupby(grp).mean().reindex(order)
    row = {"probe": p, "coef": coef, "blood<40": X[age < 40, i].mean(), "blood>75": X[age > 75, i].mean()}
    row.update(g.to_dict())
    rows.append(row)
print("Mean beta values. coef > 0 means methylation rises with age in blood.")
print(pd.DataFrame(rows).round(2).to_string(index=False))