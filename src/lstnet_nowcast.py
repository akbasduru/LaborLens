"""
LSTNet nowcaster for the US unemployment rate, scored like the baselines.

Model : a compact LSTNet (Lai et al. 2018: convolution + GRU + skip-GRU + linear
        autoregressive part). It predicts the CHANGE from the last published
        rate, and starts training from "no change", i.e. the naive forecast.
Method: expanding window. At every scored month the model and the scaling are
        refit on earlier months only. The forecast averages several seeds.
Tuning: --tune compares the CANDIDATES below on development months that all end
        before the 36-month test window. Never pick settings from test scores.
Output: results/lstnet_scores.csv, results/lstnet_forecasts.csv
        (or in the folder given by --out, e.g. --out results/demo)

Run:  python src/lstnet_nowcast.py --tune     (development months only)
      python src/lstnet_nowcast.py            (test windows)
      python src/lstnet_nowcast.py --stress   (2020-2021, reported separately)
"""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from nowcast_data import ROOT, build

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
TEST_SIZES = [12, 24, 36]   # same as the baselines (calendar months)
SEEDS = 5
# Development months: a calm period and the post-2020 recovery, all pre-test
DEV_PERIODS = [("2012-01", "2019-12"), ("2022-01", "2023-10")]
DEV_REFIT_EVERY = 6         # months between refits while tuning (for speed only)

BASE = dict(look_back=12, hidden=16, epochs=60, lr=3e-3, weight_decay=1e-2,
            dropout=0.2, clip=3.0)
CANDIDATES = {
    "base": {},
    "fewer epochs": dict(epochs=25),
    "more regularised": dict(weight_decay=1e-1, dropout=0.4),
    "longer look-back": dict(look_back=24),
    "smaller": dict(hidden=8),
    "smaller, fewer epochs": dict(hidden=8, epochs=25),
}
CHOSEN = "more regularised"             # set from --tune, not from test scores


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class LSTNet(nn.Module):
    def __init__(self, n_features, hidden, dropout, kernel=3, skip=3):
        super().__init__()
        self.skip = skip
        self.conv = nn.Conv1d(n_features, hidden, kernel)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.skip_gru = nn.GRU(hidden, hidden // 2, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden + skip * (hidden // 2), 1)
        self.ar = nn.Linear(n_features, 1)  # linear part on the latest row
        for layer in (self.out, self.ar):   # start at "no change" = naive
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):                                  # (batch, time, features)
        c = self.drop(torch.relu(self.conv(x.transpose(1, 2)))).transpose(1, 2)
        _, h = self.gru(c)
        # Skip-GRU: run over every `skip`-th month, one pass per phase
        b, t, f = c.shape
        steps = t // self.skip
        s = c[:, -steps * self.skip:].reshape(b, steps, self.skip, f)
        s = s.transpose(1, 2).reshape(b * self.skip, steps, f)
        _, hs = self.skip_gru(s)
        deep = torch.cat([h[-1], hs[-1].reshape(b, -1)], dim=1)
        return (self.out(self.drop(deep)) + self.ar(x[:, -1])).squeeze(1)


def fit_predict(X, change, train_rows, predict_rows, cfg, seeds):
    """Fit on train_rows, return the mean predicted change for predict_rows."""
    L, clip = cfg["look_back"], cfg["clip"]
    train_rows = [t for t in train_rows if t >= L - 1 and np.isfinite(change[t])]
    last = max(train_rows) + 1

    # Scaling uses training months only. Values are clipped so that the 2020
    # shock does not dominate; the spread ignores the most extreme months.
    lo, hi = np.quantile(X[:last], [0.01, 0.99], axis=0)
    core = np.clip(X[:last], lo, hi)
    Z = np.clip((X - core.mean(0)) / (core.std(0) + 1e-8), -clip, clip)
    target = change[train_rows]
    scale = np.clip(target, *np.quantile(target, [0.01, 0.99])).std() + 1e-8

    def windows(rows):
        return torch.tensor(np.stack([Z[t - L + 1:t + 1] for t in rows]), dtype=torch.float32)

    xb = windows(train_rows)
    yb = torch.tensor(np.clip(target / scale, -clip, clip), dtype=torch.float32)
    xp, preds = windows(predict_rows), []
    for seed in range(seeds):
        torch.manual_seed(seed)
        model = LSTNet(X.shape[1], cfg["hidden"], cfg["dropout"])
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                weight_decay=cfg["weight_decay"])
        loss_fn = nn.HuberLoss()
        model.train()
        for _ in range(cfg["epochs"]):
            for batch in torch.randperm(len(xb)).split(32):
                opt.zero_grad()
                loss_fn(model(xb[batch]), yb[batch]).backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            preds.append(model(xp).numpy() * scale)
    return np.array(preds)  # (seeds, months)


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def expanding_window(features, actual, last_pub, rows, cfg, refit_every=1, seeds=SEEDS):
    X, change = features.to_numpy(), (actual - last_pub).to_numpy()
    parts = []
    for i in range(0, len(rows), refit_every):
        block = rows[i:i + refit_every]
        pred = fit_predict(X, change, range(block[0]), block, cfg, seeds)
        base = last_pub.iloc[block].to_numpy()
        part = pd.DataFrame({"actual": actual.iloc[block], "naive": base,
                             "lstnet": base + pred.mean(0)}, index=features.index[block])
        for s in range(seeds):
            part[f"seed_{s}"] = base + pred[s]
        parts.append(part)
    out = pd.concat(parts)
    out.index.name = "date"
    return out.dropna(subset=["actual"])  # unpublished months are not scored


def score(res, col):
    err = res[col] - res["actual"]
    return float(np.sqrt((err**2).mean())), float(err.abs().mean())


def rows_between(index, start, end):
    return list(np.flatnonzero((index >= start) & (index <= end)))


def tune(data):
    index = data[0].index
    test_start = index[-max(TEST_SIZES)]
    table = []
    for name, change in CANDIDATES.items():
        cfg = BASE | change
        res = []
        for start, end in DEV_PERIODS:
            rows = rows_between(index, start, end)
            assert index[rows[-1]] < test_start, "development months overlap the test window"
            res.append(expanding_window(*data, rows, cfg, DEV_REFIT_EVERY, seeds=3))
        both = pd.concat(res)
        table.append({"settings": name, "LSTNet_RMSE": score(both, "lstnet")[0],
                      "naive_RMSE": score(both, "naive")[0],
                      "LSTNet_2012_19": score(res[0], "lstnet")[0],
                      "naive_2012_19": score(res[0], "naive")[0],
                      "LSTNet_2022_23": score(res[1], "lstnet")[0],
                      "naive_2022_23": score(res[1], "naive")[0]})
        print(f"  done: {name}", flush=True)
    table = pd.DataFrame(table).sort_values("LSTNet_RMSE")
    print("\nDevelopment months (lower is better). Put the top row's name in CHOSEN:")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def report(name, res):
    n_rmse, n_mae = score(res, "naive")
    l_rmse, l_mae = score(res, "lstnet")
    seeds = [score(res, c)[0] for c in res if c.startswith("seed_")]
    return {"window": name, "n_scored": len(res), "naive_RMSE": n_rmse, "naive_MAE": n_mae,
            "LSTNet_RMSE": l_rmse, "LSTNet_MAE": l_mae,
            "seed_RMSE_min": min(seeds), "seed_RMSE_max": max(seeds)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tune", action="store_true")
    p.add_argument("--stress", action="store_true")
    p.add_argument("--out", default="results",
                   help="folder for the output files, relative to the project root "
                        "(default: results). Use e.g. --out results/demo to keep old results.")
    args = p.parse_args()
    torch.set_num_threads(1)
    data = build()
    index = data[0].index
    if args.tune:
        return tune(data)

    cfg = BASE | CANDIDATES[CHOSEN]
    print(f"Settings: {CHOSEN} {cfg}")
    if args.stress:
        res = expanding_window(*data, rows_between(index, "2020-01", "2021-12"), cfg)
        table, stem = pd.DataFrame([report("2020-2021", res)]), "lstnet_stress"
    else:
        n = len(index)
        res = expanding_window(*data, list(range(n - max(TEST_SIZES), n)), cfg)
        table = pd.DataFrame([report(f"last {k} months", res[res.index >= index[-k]])
                              for k in TEST_SIZES])
        stem = "lstnet"
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"{stem}_scores.csv", index=False)
    res.to_csv(out / f"{stem}_forecasts.csv")
    print(f"Saved {stem}_scores.csv and {stem}_forecasts.csv to {out}")


if __name__ == "__main__":
    main()
