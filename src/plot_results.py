"""
Plots of the saved results. Reads the CSVs in results/ only: nothing is
retrained and no scores change. Run the three models and shock_test.py first.

Output (in results/):
  comparison_forecasts_plot.png  actual and predicted rates, 24-month window
  comparison_errors_plot.png     RMSE and MAE for the 12/24/36-month windows
  shock_forecasts_plot.png       actual and predicted rates in each shock
  shock_errors_plot.png          RMSE in each shock, with and without April 2020

Run:  python src/plot_results.py
      python src/plot_results.py --out results/demo
         (saves the plots in results/demo and keeps the ones in results/.
          CSVs are read from results/demo, or from results/ if not there.)
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save plots to file, no window needed
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"  # saved results, used when --out has no copy of a file
OUT = RESULTS               # where this run reads first and saves plots (set by --out)
WINDOW = 24  # months in the forecast plot (the primary window)

# One colour and marker per model in every plot (colour-blind-checked)
MODELS = ["naive", "arima", "lstnet"]
NAMES = {"naive": "Naive", "arima": "ARIMA(1,1,1)", "lstnet": "LSTNet"}
COLORS = {"naive": "#eb6834", "arima": "#1baf7a", "lstnet": "#2a78d6"}
MARKERS = {"naive": "s", "arima": "^", "lstnet": "o"}
TRAINING = {"frozen": "Pre-shock training only", "expanding": "Retrained monthly"}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.titlesize": 11, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False,
})


def read(name, **kwargs):
    path = OUT / name
    if not path.exists():
        path = RESULTS / name
    if not path.exists():
        raise FileNotFoundError(f"{name} is missing. Run the models first (see README).")
    print(f"  reading {path.relative_to(ROOT)}")
    return pd.read_csv(path, **kwargs)


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {(OUT / name).relative_to(ROOT)}")


def draw_forecasts(ax, df):
    """Actual and predicted rates. Unpublished months show as a gap."""
    df = df.asfreq("MS")
    for m in MODELS:
        ax.plot(df.index, df[m], color=COLORS[m], marker=MARKERS[m], lw=1.8, ms=5,
                mec=SURFACE, mew=0.7, label=NAMES[m])
    ax.plot(df.index, df["actual"], color=INK, marker="D", lw=2.2, ms=5,
            mec=SURFACE, mew=0.7, label="Actual", zorder=5)
    pad = pd.Timedelta(days=20)
    ax.set_xlim(df.index[0] - pad, df.index[-1] + pad)


def draw_bars(ax, groups, values, width=0.27):
    """Grouped bars with the value on each one. values: model -> list of numbers."""
    x = np.arange(len(groups))
    for i, m in enumerate(MODELS):
        bars = ax.bar(x + (i - 1) * (width + 0.02), values[m], width,
                      color=COLORS[m], label=NAMES[m])
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8, color=INK)
    ax.set_xticks(x, groups)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.grid(False)  # every bar shows its value, so gridlines would only cross the labels
    ax.set_ylim(0, max(max(v) for v in values.values()) * 1.15)  # bars start at zero


def figure_legend(fig, ax, y):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, y))


# ----------------------------------------------------------------------------
# Main test
# ----------------------------------------------------------------------------
def main_test_plots():
    f = {m: read(f"{stem}_forecasts.csv", parse_dates=["date"], index_col="date")
         for m, stem in [("naive", "naive_baseline"), ("arima", "arima_baseline"),
                         ("lstnet", "lstnet")]}
    start = f["lstnet"].index[-1] - pd.DateOffset(months=WINDOW - 1)
    f = {m: d[d.index >= start] for m, d in f.items()}
    for m in ("naive", "arima"):
        if not f[m].index.equals(f["lstnet"].index) or not np.allclose(
                f[m]["actual"], f["lstnet"]["actual"]):
            raise ValueError(f"{m} and lstnet cover different data. Rerun all three models.")
    df = pd.DataFrame({"actual": f["lstnet"]["actual"], **{m: f[m][m] for m in MODELS}})

    fig, ax = plt.subplots(figsize=(10, 4.8))
    draw_forecasts(ax, df)
    full = pd.date_range(df.index[0], df.index[-1], freq="MS")
    for gap in full.difference(df.index):
        ax.axvspan(gap - pd.Timedelta(days=13), gap + pd.Timedelta(days=13), color=GRID, lw=0)
        ax.text(gap, 0.02, f"{gap:%b %Y}: not published", transform=ax.get_xaxis_transform(),
                rotation=90, ha="center", va="bottom", fontsize=8, color=MUTED)
    ax.set_ylabel("Unemployment rate (%)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.set_title(f"Actual and predicted U.S. unemployment rate, "
                 f"{df.index[0]:%b %Y} to {df.index[-1]:%b %Y}\n"
                 "One-month-ahead forecasts. The y-axis does not start at zero.", pad=30)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    save(fig, "comparison_forecasts_plot.png")

    naive, arima = read("naive_baseline_scores.csv"), read("arima_baseline_scores.csv")
    lstnet = read("lstnet_scores.csv")
    windows = [int(w.split()[1]) for w in lstnet["window"]]
    for s in (naive, arima):
        if list(s["test_months"]) != windows or list(s["n_scored"]) != list(lstnet["n_scored"]):
            raise ValueError("Score files cover different windows. Rerun all three models.")
    groups = [f"{w} months\n({n} scored)" for w, n in zip(windows, lstnet["n_scored"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, metric in zip(axes, ("RMSE", "MAE")):
        draw_bars(ax, groups, {"naive": list(naive[metric]), "arima": list(arima[metric]),
                               "lstnet": list(lstnet[f"LSTNet_{metric}"])})
        ax.set_title(metric)
    axes[0].set_ylim(0, max(naive["RMSE"].max(), arima["RMSE"].max(),
                            lstnet["LSTNet_RMSE"].max()) * 1.15)
    axes[0].set_ylabel("Error (percentage points)")
    fig.suptitle("Forecast error by test window (lower is better)", x=0.5, y=1.07)
    figure_legend(fig, axes[0], 1.03)
    save(fig, "comparison_errors_plot.png")


# ----------------------------------------------------------------------------
# Shock tests
# ----------------------------------------------------------------------------
def shock_plots():
    fc = read("shock_forecasts.csv", parse_dates=["date"])
    sc = read("shock_scores.csv")
    shocks = list(dict.fromkeys(fc["shock"]))

    fig, axes = plt.subplots(len(shocks), 2, figsize=(12, 3.3 * len(shocks)), sharey="row")
    for row, shock in zip(axes, shocks):
        for ax, (training, label) in zip(row, TRAINING.items()):
            d = fc[(fc["shock"] == shock) & (fc["training"] == training)].set_index("date")
            draw_forecasts(ax, d[["actual", *MODELS]])
            ax.set_title(f"{shock}: {label.lower()}")
            ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        row[0].set_ylabel("Unemployment rate (%)")
    title = fig.suptitle("Actual and predicted rates in each shock, one month ahead\n"
                         "Each row has its own y-axis, which does not start at zero", y=1.02)
    title.set_in_layout(False)  # place the panels without counting the title
    fig.tight_layout(h_pad=2, rect=(0, 0, 1, 0.96))
    title.set_in_layout(True)   # but keep it in the saved image
    figure_legend(fig, axes[0][0], 0.982)
    save(fig, "shock_forecasts_plot.png")

    # One panel per shock, plus an extra one for COVID without its biggest month
    panels = [(s, "RMSE", s) for s in shocks]
    covid = next(s for s in shocks if s.startswith("2020"))
    month = pd.Timestamp(sc.loc[sc["shock"] == covid, "biggest_move"].iloc[0])
    panels.append((covid, "RMSE_without_it", f"{covid}, without {month:%B %Y}"))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, (shock, column, title) in zip(axes.flat, panels):
        d = sc[sc["shock"] == shock].set_index(["model", "training"])[column]
        draw_bars(ax, list(TRAINING.values()),
                  {m: [d[(m, t)] for t in TRAINING] for m in MODELS}, width=0.16)
        ax.set_title(title)
        ax.set_ylabel("RMSE (percentage points)")
    title = fig.suptitle("Forecast error in each shock (lower is better)\n"
                         "Each panel has its own scale, so compare bars only within a panel. "
                         "Naive is not trained, so its bars match.", y=1.05)
    title.set_in_layout(False)  # place the panels without counting the title
    fig.tight_layout(h_pad=2, w_pad=2, rect=(0, 0, 1, 0.94))
    title.set_in_layout(True)   # but keep it in the saved image
    figure_legend(fig, axes[0][0], 0.985)
    save(fig, "shock_errors_plot.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results",
                   help="folder for the plots, relative to the project root (default: results)")
    OUT = ROOT / p.parse_args().out
    OUT.mkdir(parents=True, exist_ok=True)
    main_test_plots()
    shock_plots()
