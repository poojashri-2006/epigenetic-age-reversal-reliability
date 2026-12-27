import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

K, N_SEEDS = 5000, 5
torch.set_num_threads(4)

X = np.load("processed/X_gse40279.npy")
Xi = np.load("processed/X_gse142439.npy")
m = pd.read_csv("processed/meta_gse40279.csv")
mi = pd.read_csv("processed/meta_gse142439.csv")
y = m["age"].values.astype(np.float32)


def select(Xtr, ytr, k):
    Xc = Xtr - Xtr.mean(0)
    yc = ytr - ytr.mean()
    r = (yc @ Xc) / (np.sqrt(np.einsum("ij,ij->j", Xc, Xc)) * np.sqrt((yc ** 2).sum()) + 1e-12)
    return np.argsort(-np.abs(r))[:k]


def prep(Xtr, ytr):
    idx = select(Xtr, ytr, K)
    mu = Xtr[:, idx].mean(0)
    sd = Xtr[:, idx].std(0) + 1e-6
    return idx, mu, sd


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
    mu, sd = float(y.mean()), float(y.std())
    Xt = torch.tensor(Xs, dtype=torch.float32)
    Yt = torch.tensor((y - mu) / sd, dtype=torch.float32)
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
    return net, mu, sd


def fit_all(Xtr, ytr):
    idx, mu, sd = prep(Xtr, ytr)
    Xs = (Xtr[:, idx] - mu) / sd
    enet = ElasticNetCV(l1_ratio=0.5, alphas=20, cv=3, max_iter=20000, tol=1e-3, n_jobs=-1).fit(Xs, ytr)
    nets = [train_mlp(Xs, ytr, s) for s in range(N_SEEDS)]
    return idx, mu, sd, enet, nets


def predict_all(model, Xte):
    idx, mu, sd, enet, nets = model
    Xs = (Xte[:, idx] - mu) / sd
    P = []
    for net, ymu, ysd in nets:
        net.eval()
        with torch.no_grad():
            P.append(net(torch.tensor(Xs, dtype=torch.float32)).numpy() * ysd + ymu)
    P = np.array(P)
    return enet.predict(Xs), P.mean(0), P.std(0)


def report(name, yt, yp):
    slope = np.polyfit(yt, yp - yt, 1)[0]
    print(f"{name:16s} n={len(yt):3d} MAE={mean_absolute_error(yt, yp):.2f} "
          f"RMSE={mean_squared_error(yt, yp) ** 0.5:.2f} r={np.corrcoef(yt, yp)[0, 1]:.3f} "
          f"R2={r2_score(yt, yp):.3f} slope={slope:.3f}", flush=True)


n = len(y)
oof_e, oof_m, oof_s = np.zeros(n), np.zeros(n), np.zeros(n)
for s in sorted(m["source"].unique()):
    te = (m["source"] == s).values
    mod = fit_all(X[~te], y[~te])
    oof_e[te], oof_m[te], oof_s[te] = predict_all(mod, X[te])
    report(f"{s} ENet", y[te], oof_e[te])
    report(f"{s} MLP-ens", y[te], oof_m[te])
report("ALL ENet", y, oof_e)
report("ALL MLP-ens", y, oof_m)
print("mean ensemble SD (years), held-out cohorts:", round(float(oof_s.mean()), 2), flush=True)
pd.DataFrame({"gsm": m["gsm"], "source": m["source"], "age": y, "enet": oof_e,
              "mlp": oof_m, "mlp_sd": oof_s}).to_csv("processed/oof_v2.csv", index=False)

# final models on all 656 -> GSE142439
mod = fit_all(X, y)
e, mm, ss = predict_all(mod, Xi)
mi["enet"], mi["mlp"], mi["mlp_sd"] = e, mm, ss
mi.to_csv("processed/gse142439_v2.csv", index=False)
mi["person"] = mi["title"].str.extract(r"Person (\d+)")[0]
mi["treated"] = mi["title"].str.contains("Treated")
for col in ["enet", "mlp"]:
    w = mi.pivot(index="person", columns="treated", values=col)
    print(f"\nTreated-Normal change, {col} (years):")
    print((w[True] - w[False]).round(2).to_string())
print("\nMLP ensemble SD on GSE142439 (years):")
print(mi[["title", "age", "enet", "mlp", "mlp_sd"]].round(1).to_string(index=False))