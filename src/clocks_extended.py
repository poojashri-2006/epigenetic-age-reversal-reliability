import numpy as np, pandas as pd, pyaging as pya

SM = "data/GSE165179_series_matrix.txt"
BETA = "processed/gse165179_beta_noob.csv"
AGE = ["horvath2013", "hannum", "skinandblood", "dnamphenoage", "altumage",
       "pchorvath2013", "pchannum", "pcskinandblood", "pcphenoage"]
OTHER = ["dunedinpace", "epitoc2", "stemtoc", "replitali"]   # not in years; names unverified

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
    k = ("neg" if "negative_control" in t else "failed" if ("failed_to" in t or "failing_to" in t)
         else "transient" if "transient" in t else "other")
    return k + ("_int" if "intermediate" in t else "")


m["kind"] = m["title"].map(kind)
m["donor"] = m["title"].str.extract(r"^(O\d)")[0]
m["days"] = m["title"].str.extract(r"_(\d+)days")[0]
m["exp"] = m["title"].str.extract(r"_exp(\d)")[0]
m["donor_age"] = pd.to_numeric(m["donor age (years)"])

beta = pd.read_csv(BETA, index_col=0)
df = beta[m["gsm"]].T.astype(np.float32)
df["title"] = m["title"].values
adata = pya.pp.df_to_adata(df, metadata_cols=["title"], imputer_strategy="mean")
ok = []
for c in AGE + OTHER:
    try:
        pya.pred.predict_age(adata, c)
        ok.append(c)
        print(c, "OK; percent of CpGs missing:", adata.uns.get(c + "_percent_na"), flush=True)
    except Exception as e:
        print(f"{c} FAILED: {type(e).__name__}: {str(e)[:150]}", flush=True)

r = m.set_index("gsm").join(adata.obs[ok])
r.to_csv("processed/gse165179_clocks_extended.csv")

key = ["donor", "days", "exp"]
fin = r[r["kind"].isin(["neg", "failed", "transient"])]
g = lambda k: fin[fin["kind"] == k].groupby(key)[ok].mean()
ctrl, eff = (g("failed") - g("neg")).dropna(), (g("transient") - g("neg")).dropna()
nc = r[r["kind"] == "neg"]

out = []
for c in ok:
    row = {"clock": c}
    row["MAE_untreated_fibro"] = float((nc[c] - nc["donor_age"]).abs().mean()) if c in AGE else np.nan
    row["ctrl_sd"] = ctrl[c].std()
    row["ctrl_width"] = ctrl[c].max() - ctrl[c].min()
    row["effects_outside_of_13"] = int(((eff[c] < ctrl[c].min()) | (eff[c] > ctrl[c].max())).sum())
    row["median_abs_effect_over_ctrl_sd"] = eff[c].abs().median() / ctrl[c].std()
    flips = 0
    for (d, n), sub in eff.groupby(level=["donor", "days"]):
        if len(sub) >= 2:
            flips += int(np.sign(sub[c].iloc[0]) != np.sign(sub[c].iloc[1]))
    row["replicate_sign_flips_of_4"] = flips
    out.append(row)
print("\n", pd.DataFrame(out).round(2).to_string(index=False))