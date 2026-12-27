import numpy as np, pandas as pd
from scipy.stats import spearmanr

c = pd.read_csv("processed/gse54848_clocks.csv")
a = pd.read_csv("processed/gse54848_applied.csv")
d = c.merge(a[["title", "mahal", "enet_age", "day"]], on="title")
clocks = [k for k in ["horvath2013", "hannum", "skinandblood", "dnamphenoage", "altumage", "enet_age"]
          if k in d.columns]
d["group"] = d["title"].str.replace(r"_\d+$", "", regex=True)
print("models used:", clocks)

base = d[d["group"] == "Day0"][clocks].mean()
delta = d[clocks] - base
d["spread"] = delta.std(axis=1)          # disagreement about the size of the change vs fibroblasts
order = ["Day0", "Day3", "Day7", "Day11", "Day15", "Day20", "Day28", "p1", "p2", "p3", "H9", "201B7"]
print("\nGroup means:")
print(d.groupby("group")[["mahal", "spread"]].mean().reindex(order).round(1).to_string())

print("\nSpearman correlation with distance, all 30 samples:")
for k in clocks + ["spread"]:
    print(f"  {k:14s} rho={spearmanr(d['mahal'], d[k])[0]:.2f}")

inter = d[(d["day"] >= 3) & (d["day"] <= 20)]
print(f"\nIntermediate samples only (days 3-20, n={len(inter)}): "
      f"rho(distance, spread)={spearmanr(inter['mahal'], inter['spread'])[0]:.2f}")
print("\nPer-sample change vs Day0 (years):")
out = delta.round(1)
out.insert(0, "title", d["title"])
out["mahal"] = d["mahal"].round(1)
print(out.to_string(index=False))