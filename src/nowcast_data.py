"""
Data for the neural nowcaster: FRED series from 1994 on, lined up by what is
actually known just before BLS releases month t's unemployment rate.

Row t of the feature table holds only information available at that moment:
  same month (t)      initial claims, fed funds rate, consumer sentiment
  previous month      unemployment rate, payrolls, CPI
    - payrolls come out in the same BLS release as the unemployment rate
    - CPI for month t comes out about a week after that release
JOLTS (released about a month later still, starts Dec 2000) and the Indeed index
(starts 2020) are left out.

Every calendar month keeps its row. A month BLS did not publish (Oct 2025) is
never used as a target or scored; as an input, the last published value is
carried forward, exactly what a forecaster would have had.

Limitation: FRED serves today's revised values, not the values first published.

Run  python src/nowcast_data.py  to download any missing file in data/long/
(delete a file first to refresh it).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "long"
SERIES = ["UNRATE", "PAYEMS", "FEDFUNDS", "CPIAUCSL", "ICSA", "UMCSENT"]
START = "1994-01-01"


def download():
    import requests

    RAW.mkdir(parents=True, exist_ok=True)
    for sid in SERIES:
        path = RAW / f"{sid}.csv"
        if path.exists():
            continue
        r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv",
                         params={"id": sid}, timeout=60)
        r.raise_for_status()
        path.write_text(r.text)
        print(f"Downloaded {path.name}")


def read_series(sid):
    df = pd.read_csv(RAW / f"{sid}.csv", parse_dates=["observation_date"],
                     index_col="observation_date")
    s = pd.to_numeric(df[sid], errors="coerce").loc[START:]
    return s.resample("MS").mean()  # weekly claims -> monthly mean


def build(raw=None):
    """Return (features, actual, last_published), all on one gap-free monthly index."""
    if raw is None:
        raw = {sid: read_series(sid) for sid in SERIES}
    actual = raw["UNRATE"]
    idx = pd.date_range(START, actual.last_valid_index(), freq="MS")
    r = {k: v.reindex(idx) for k, v in raw.items()}
    actual = r["UNRATE"]
    u = actual.ffill()

    # The Oct 2025 payroll figure came out with November's report, so it was not
    # known beforehand. Hide payrolls wherever the unemployment rate is missing.
    payrolls = (r["PAYEMS"].pct_change(fill_method=None) * 100).where(actual.notna()).ffill()
    cpi = (r["CPIAUCSL"].pct_change(12, fill_method=None) * 100).ffill()
    claims = np.log(r["ICSA"].ffill())
    sentiment, fed = r["UMCSENT"].ffill(), r["FEDFUNDS"].ffill()

    features = pd.DataFrame({
        # previous month
        "unemp_lag1": u.shift(1),
        "unemp_change_lag1": u.diff().shift(1),
        "payrolls_pct_lag1": payrolls.shift(1),
        "cpi_yoy_lag1": cpi.shift(1),
        # same month
        "claims_change": claims.diff(),
        "claims_change_3m": claims.diff(3),
        "fed_funds_change": fed.diff(),
        "sentiment_change": sentiment.diff(),
    })
    # cpi_yoy needs 12 months plus a lag, so rows start in Feb 1995
    features = features.loc["1995-02-01":]
    if features.isna().any().any():
        raise ValueError(f"Unexpected gaps:\n{features.isna().sum()}")
    return features, actual.loc[features.index], u.shift(1).loc[features.index]


if __name__ == "__main__":
    download()
    X, y, _ = build()
    print(f"{len(X)} months, {X.index[0]:%Y-%m} to {X.index[-1]:%Y-%m}")
    print("Not published:", [f"{d:%Y-%m}" for d in y[y.isna()].index])
    print("Features:", list(X.columns))
