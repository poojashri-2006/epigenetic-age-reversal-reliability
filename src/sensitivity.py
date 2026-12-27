import numpy as np, pandas as pd

CLOCKS = ["horvath2013", "hannum", "skinandblood", "dnamphenoage", "altumage"]
r = pd.read_csv("processed/gse165179_clocks.csv", index_col=0)
key = ["donor", "days", "exp"]
fin = r[r["kind"].isin(["neg", "failed", "transient"])]
g = lambda k: fin[fin["kind"] == k].groupby(key)[CLOCKS].mean()
neg, fail, trn = g("neg"), g("failed"), g("transient")
ctrl, eff = (fail - neg).dropna(), (trn - neg).dropna()
span = ctrl.max() - ctrl.min()

print("Replicate comparison (experiments of the same donor and length), per clock:")
print("flip = opposite signs; wide = the two experiments differ by more than the control span")
for (d, n), sub in eff.groupby(level=["donor", "days"]):
    if len(sub) < 2:
        continue
    a, b = sub.iloc[0], sub.iloc[1]
    flip = np.sign(a) != np.sign(b)
    wide = (a - b).abs() > span
    print(f"{d} {n:.0f}d: sign flips={int(flip.sum())}, wide gaps={int(wide.sum())}, "
          f"flip AND wide={int((flip & wide).sum())}")

c = pd.read_csv("processed/gse142439_clocks.csv")
ch = pd.DataFrame({p: {k: float(s[s["treated"] == True][k].iloc[0] - s[s["treated"] == False][k].iloc[0])
                       for k in CLOCKS} for p, s in c.groupby("person")}).T

print("\nLeave-one-donor-out control range (GSE142439 values outside / 40; GSE165179 effects outside / 65):")
for d in ["O1", "O2", "O3"]:
    sub = ctrl[ctrl.index.get_level_values("donor") != d]
    lo, hi = sub.min(), sub.max()
    o142 = int(((ch < lo) | (ch > hi)).values.sum())
    o165 = int(((eff < lo) | (eff > hi)).values.sum())
    print(f"without {d}: n_pairs={len(sub)}, GSE142439 outside={o142}, GSE165179 outside={o165}")
lo, hi = ctrl.min(), ctrl.max()
print("all donors: GSE142439 outside=%d, GSE165179 outside=%d" %
      (int(((ch < lo) | (ch > hi)).values.sum()), int(((eff < lo) | (eff > hi)).values.sum())))