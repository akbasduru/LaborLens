"""
Shock tests: naive, ARIMA and LSTNet on three crises, each scored separately.

Two ways of training, both one-step-ahead (each forecast sees inputs up to the
moment before that month's release):
  frozen     fitted once, only on months before the shock starts, then never
             refitted. New monthly inputs still come in.
  expanding  refitted every month on all earlier months, as in the main tests.
Naive has nothing to fit, so it is identical in both.

All models use the same FRED unemployment series. ARIMA(1,1,1) and LSTNet both
use history from 1995. LSTNet keeps the settings in lstnet_nowcast.py. Those were
chosen on 2012-2019 and 2022-2023, so the settings (not the fitted weights) are
hindsight for these shocks. Do not tune on these scores.

Output: results/shock_scores.csv, results/shock_forecasts.csv
        (or in the folder given by --out, e.g. --out results/demo)
Run:    python src/shock_test.py
"""
import argparse

import numpy as np
import pandas as pd
import torch

from arima_baseline import ORDER, fit_arima
from lstnet_nowcast import BASE, CANDIDATES, CHOSEN, expanding_window, rows_between
from nowcast_data import ROOT, build

SHOCKS = {
    "2001-2002 dot-com": ("2001-01", "2002-12"),
    "2008-2009 financial crisis": ("2008-01", "2009-12"),
    "2020-2021 COVID-19": ("2020-01", "2021-12"),
}
MODELS = ["naive", "arima", "lstnet"]


def arima_forecasts(y, rows, frozen):
    """One-step-ahead ARIMA forecasts for the given row numbers."""
    fitted = fit_arima(y.iloc[:rows[0]], ORDER) if frozen else None
    preds = []
    for t in rows:
        seen = y.iloc[:t]
        # apply() keeps the pre-shock parameters and only updates the history
        res = fitted.apply(seen) if frozen else fit_arima(seen, ORDER)
        preds.append(float(res.forecast(1).iloc[0]))
    return preds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results",
                   help="folder for the output files, relative to the project root "
                        "(default: results). Use e.g. --out results/demo to keep old results.")
    args = p.parse_args()
    torch.set_num_threads(1)
    features, actual, last_pub = build()
    y = actual.asfreq("MS")
    cfg = BASE | CANDIDATES[CHOSEN]
    scores, forecasts = [], []
    for shock, (start, end) in SHOCKS.items():
        rows = rows_between(features.index, start, end)
        for training in ("frozen", "expanding"):
            frozen = training == "frozen"
            res = expanding_window(features, actual, last_pub, rows, cfg,
                                   refit_every=len(rows) if frozen else 1)
            res["arima"] = pd.Series(arima_forecasts(y, rows, frozen),
                                     index=features.index[rows])
            err = res[MODELS].sub(res["actual"], axis=0)
            # One month can dominate a shock's RMSE, so also score without the
            # month where the rate moved most (same month for every model)
            jump = (res["actual"] - res["naive"]).abs().idxmax()
            for m in MODELS:
                e, rest = err[m], err[m].drop(jump)
                scores.append({
                    "shock": shock, "training": training, "model": m,
                    "trained_through": f"{features.index[rows[0] - 1]:%Y-%m}" if frozen else "month before",
                    "n_scored": len(e),
                    "RMSE": np.sqrt((e**2).mean()), "MAE": e.abs().mean(),
                    "biggest_move": f"{jump:%Y-%m}", "error_that_month": e[jump],
                    "RMSE_without_it": np.sqrt((rest**2).mean()),
                    "MAE_without_it": rest.abs().mean(),
                })
            res.insert(0, "training", training)
            res.insert(0, "shock", shock)
            forecasts.append(res)
            print(f"  done: {shock}, {training}", flush=True)

    table = pd.DataFrame(scores)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "shock_scores.csv", index=False)
    pd.concat(forecasts).to_csv(out / "shock_forecasts.csv")
    print(f"Saved shock_scores.csv and shock_forecasts.csv to {out}")


if __name__ == "__main__":
    main()
