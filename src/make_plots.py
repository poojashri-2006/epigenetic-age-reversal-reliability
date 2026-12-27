import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score

d = pd.read_csv("processed/oof_elasticnet.csv")

# 1. Actual vs predicted age, coloured by held-out cohort
fig, ax = plt.subplots(figsize=(6, 6))
for s, g in d.groupby("source"):
    ax.scatter(g["age"], g["pred"], s=14, alpha=0.7, label=f"{s} (n={len(g)})")
lo, hi = d["age"].min() - 2, d["age"].max() + 2
ax.plot([lo, hi], [lo, hi], "k--", lw=1)
mae, r2 = mean_absolute_error(d["age"], d["pred"]), r2_score(d["age"], d["pred"])
ax.set_xlabel("Chronological age (years)")
ax.set_ylabel("Predicted age (years)")
ax.set_title(f"Elastic Net, leave-one-cohort-out\nMAE = {mae:.2f} y, R² = {r2:.2f}")
ax.legend(title="Held-out cohort")
fig.tight_layout()
fig.savefig("fig_actual_vs_predicted.png", dpi=200)

# 2. Cohort-wise MAE
rows = [(s, mean_absolute_error(g["age"], g["pred"]), len(g)) for s, g in d.groupby("source")]
rows.append(("All", mae, len(d)))
names = [f"{r[0]}\n(n={r[2]})" for r in rows]
fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(names, [r[1] for r in rows])
for b, r in zip(bars, rows):
    ax.text(b.get_x() + b.get_width() / 2, r[1] + 0.05, f"{r[1]:.2f}", ha="center")
ax.set_ylabel("MAE (years)")
ax.set_title("Cohort-wise performance (held-out cohort)")
fig.tight_layout()
fig.savefig("fig_cohort_mae.png", dpi=200)
print("saved: fig_actual_vs_predicted.png, fig_cohort_mae.png")