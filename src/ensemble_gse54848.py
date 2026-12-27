import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.stats import spearmanr

K, N_SEEDS = 5000, 5
torch.set_num_threads(4)
X = np.load("processed/X_gse40279.npy")
m = pd.read_csv("processed/meta_gse40279.csv")
y = m["age"].values.astype(np.float32)
probes = pd.read_csv("processed/probes.csv")["probe"].values
m54 = pd.read_csv("processed/meta_gse54848.csv")
a = pd.read_csv("processed/gse54848_applied.csv")
c = pd.read_csv("processed/gse54848_clocks.csv")

P = "data/GSE54848-GPL13534_series_matrix.txt"
keep = set(probes)
B = pd.concat([ch[ch.index.isin(keep)] for ch in
               pd.read_csv(P, sep="\t", comment="!", index_col=0, chunksize=50000)])
B = B.reindex(probes)[m54["gsm"]]
Xp = np.where(np.isnan(B.T.values), X.mean(0), B.T.values).astype(np.float32)


def select(Xtr, ytr, k):
    Xc = Xtr - Xtr.mean(0)
    yc = ytr - ytr.mean()
    r = (yc @ Xc) / (np.sqrt(np.einsum("ij,ij->j", Xc, Xc)) * np.sqrt((yc ** 2).sum()) + 1e-12)
    return np.argsort(-np.abs(r))[:k]


idx = select(X, y, K)
mu, sd = X[:, idx].mean(0), X[:, idx].std(0) + 1e-6
Z, Zp = (X[:, idx] - mu) / sd, (Xp[:, idx] - mu) / sd


class Net(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, 128), nn.ReLU(),
                               nn.Dropout(0.3), nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.f(x).squeeze(1)


def train_mlp(Xs, y, seed):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    mu_y, sd_y = float(y.mean()), float(y.std())
    Xt = torch.tensor(Xs, dtype=torch.float32)
    Yt = torch.tensor((y - mu_y) / sd_y, dtype=torch.float32)
    perm = rng.permutation(len(y))
    nv = int(0.2 * len(y))
    va, tr = perm[:nv], perm[nv:]
    net = Net(Xs.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-2)
    best, bad, state = 1e9, 0, None
    for ep in range(300):
        net.train()
        p = torch.tensor(rng.permutation(tr))
        for i in range(0, len(p), 64):
            b = p[i:i + 64]
            opt.zero_grad()
            nn.functional.mse_loss(net(Xt[b]), Yt[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = nn.functional.mse_loss(net(Xt[va]), Yt[va]).item()
        if v < best - 1e-4:
            best, bad = v, 0
            state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 25:
                break
    net.load_state_dict(state)
    return net, mu_y, sd_y


preds = []
for s in range(N_SEEDS):
    net, ymu, ysd = train_mlp(Z, y, s)
    net.eval()
    with torch.no_grad():
        preds.append(net(torch.tensor(Zp, dtype=torch.float32)).numpy() * ysd + ymu)
    print("trained network", s + 1, flush=True)
Pm = np.array(preds)

d = m54[["title", "day"]].copy()
d["mlp"], d["mlp_sd"] = Pm.mean(0), Pm.std(0)
clocks = [k for k in ["horvath2013", "hannum", "skinandblood", "dnamphenoage", "altumage"] if k in c.columns]
d = d.merge(a[["title", "mahal", "enet_age"]], on="title").merge(c[["title"] + clocks], on="title")
allm = clocks + ["enet_age"]
d["group"] = d["title"].str.replace(r"_\d+$", "", regex=True)
d["spread"] = (d[allm] - d[d["group"] == "Day0"][allm].mean()).std(axis=1)

order = ["Day0", "Day3", "Day7", "Day11", "Day15", "Day20", "Day28", "p1", "p2", "p3", "H9", "201B7"]
print("\nGroup means:")
print(d.groupby("group")[["mlp", "mlp_sd", "mahal", "spread"]].mean().reindex(order).round(1).to_string())
inter = d[(d["day"] >= 3) & (d["day"] <= 20)]
for name, sub in [("all 30", d), ("intermediates days 3-20", inter)]:
    print(f"\n{name} (n={len(sub)}):")
    for x, yv in [("mlp_sd", "mahal"), ("mlp_sd", "spread"), ("mlp_sd", "day"), ("mahal", "spread")]:
        if yv in sub and sub[yv].notna().all():
            print(f"  rho({x}, {yv}) = {spearmanr(sub[x], sub[yv])[0]:.2f}")
d.to_csv("processed/gse54848_ensemble.csv", index=False)