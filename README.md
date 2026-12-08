# LaborLens

**An AI Nowcasting Tool for Unemployment Using Real-Time Labor Market and Macroeconomic Data**

The Bureau of Labor Statistics (BLS) publishes each month's U.S. unemployment rate a few weeks after the month ends. LaborLens estimates the current month's rate before that release ("nowcasting"). It uses indicators that come out earlier. The current model uses same-month jobless claims, consumer sentiment and interest rates, plus the previous month's unemployment rate, payrolls and inflation. Job postings data is collected but not used in the model yet.

The main model is a deep neural network (LSTNet). It is judged against two simple baselines. An AI model is only useful if it beats them.

## Research question

Can a deep neural network trained on real-time labor market and macroeconomic indicators estimate the current U.S. unemployment rate more accurately than a naive forecast and a standard ARIMA model? In particular, does it do better around sharp turning points such as the 2020 shock?

## Project status

| Stage | Status |
|---|---|
| Collect BLS data (unemployment rate, payrolls, JOLTS job openings) | Done |
| Collect FRED data (Fed funds rate, CPI, initial jobless claims, consumer sentiment) | Done |
| Collect Indeed Hiring Lab job postings index | Done |
| Naive and ARIMA(1,1,1) baselines | Done |
| Extend data back to 1995 so it covers the 2001, 2008 and 2020 recessions | Done |
| Convert weekly jobless claims to monthly values | Done |
| LSTNet nowcaster compared with the baselines | Done |
| Shock tests on 2001–2002, 2008–2009 and 2020–2021 | Done |
| Convert the daily Indeed index to monthly values and test it in the model | Planned |
| MLP and LSTM nowcasters compared with the baselines | Planned |

## Results

In the main test, all three models are scored on the same months, through October 2026. Each forecast uses an expanding window: to predict a month, models are fitted only on earlier months. The baselines use only past unemployment rates. LSTNet also uses the indicators listed under [LSTNet nowcaster](#lstnet-nowcaster). In this test, ARIMA is fitted on data from 2015 and LSTNet on data from 1995. Errors are in percentage points of the unemployment rate. Lower is better.

| Test window | Months scored | Naive RMSE | Naive MAE | ARIMA RMSE | ARIMA MAE | LSTNet RMSE | LSTNet MAE |
|---|---|---|---|---|---|---|---|
| 12 months | 12 | **0.087** | **0.075** | 0.116 | 0.100 | 0.088 | 0.082 |
| 24 months (primary) | 23 | 0.106 | 0.087 | 0.122 | 0.101 | **0.098** | **0.086** |
| 36 months | 35 | 0.110 | 0.086 | 0.136 | 0.111 | **0.100** | **0.085** |

![Bar charts of RMSE and MAE for naive, ARIMA and LSTNet over 12, 24 and 36 months](results/comparison_errors_plot.png)

![Actual unemployment rate and the three models' forecasts over the 24-month test window](results/comparison_forecasts_plot.png)

- **Baselines:** the naive forecast ("next month equals the last published value") beats ARIMA in every window.
- **LSTNet:** its RMSE is about 8% lower than naive over 24 months and 9% lower over 36, but slightly higher over 12. MAE is nearly tied with naive over 24 and 36 months, and worse over 12.
- **Uncertainty:** in a one-off paired bootstrap check (not part of the scripts), the 95% interval for LSTNet's RMSE gain over naive includes zero in every window. The results do not show a statistically clear improvement.
- **Shocks:** 2001–2002, 2008–2009 and 2020–2021 are scored separately under [Shock tests](#shock-tests).

BLS did not publish an October 2025 value because of the government shutdown. That month is kept as missing. It is never used as a target, and it is not scored. When a later LSTNet forecast needs that month's unemployment rate as an input, it uses the last published value.

## Shock tests

Each shock covers 24 months and is scored separately. All forecasts are still one month ahead, so every model sees the latest published unemployment rate. LSTNet also sees its other inputs as they become available. There are two ways of training:

- **Pre-shock only:** the model is fitted once, on data through the December before the shock, and never refit.
- **Retrained monthly:** the model is refit for each month on all earlier months.

Naive has nothing to fit, so its score is the same both ways. Unlike in the main test, ARIMA and LSTNet both use data from 1995. LSTNet also uses the extra indicators. The table shows RMSE in percentage points. Lower is better.

| Shock | Naive | ARIMA (pre-shock only) | LSTNet (pre-shock only) | ARIMA (retrained monthly) | LSTNet (retrained monthly) |
|---|---|---|---|---|---|
| 2001–2002 | **0.151** | 0.190 | 0.224 | 0.171 | 0.157 |
| 2008–2009 | 0.282 | 0.312 | 0.263 | 0.221 | **0.151** |
| 2020–2021 | 2.259 | 2.356 | 2.255 | 3.346 | **2.219** |
| 2020–2021 without April 2020 | 0.788 | 1.086 | 0.840 | 2.658 | **0.753** |

![Bar charts of RMSE for each model and shock, with and without April 2020 for COVID-19](results/shock_errors_plot.png)

![Actual unemployment rate and the three models' forecasts in each shock, for both ways of training](results/shock_forecasts_plot.png)

In the charts, each shock has its own scale, so compare models within a shock, not bar heights or line distances across shocks.

- **2001–2002:** LSTNet was worse than naive with pre-shock training and about the same with monthly retraining.
- **2008–2009:** with monthly retraining, LSTNet's RMSE was 47% lower than naive (95% interval for the gain: 0.036 to 0.219). With pre-shock training only, the gain could be chance. This is one recession, and the test does not show whether the gain comes from the neural network or the extra indicators.
- **2020–2021:** with pre-shock training only, LSTNet's RMSE was about the same as naive's, but its MAE was worse (0.977 and 0.938). With monthly retraining, its gain was small and inconclusive (95% interval: −0.001 to 0.142).
- **April 2020:** the rate jumped from 4.4 to 14.8, and every model missed it by more than 10 points. That month dominates the 2020–2021 RMSE, so the table shows scores with and without it. LSTNet limits extreme values, which makes jumps this large harder to predict, but the effect of those limits has not been tested.
- **May 2020:** the retrained ARIMA predicted 25.47, when the actual rate was 13.2.

**Limitations:** the intervals come from a one-off paired bootstrap using 3-month blocks (not part of the scripts). With 24 months per shock, they are only rough. The data includes later revisions. LSTNet's settings were chosen on 2012–2019 and January 2022–October 2023, so even the pre-shock-only models use settings chosen with later data. Do not choose settings from these scores.

## LSTNet nowcaster

The model is a compact LSTNet: a convolution, a GRU, a skip-GRU and a linear autoregressive part. It predicts the change from the last published unemployment rate and starts training from "no change", which is the naive forecast. It is refit for every test month, except in the pre-shock-only tests. The forecast averages 5 random seeds.

To predict month *t*, it uses the 12 most recent monthly rows of these inputs:

| Latest month used | Inputs |
|---|---|
| Month *t* | Initial jobless claims, Fed funds rate, consumer sentiment |
| Month *t* − 1 | Unemployment rate, nonfarm payrolls, CPI |

Payrolls are released together with the unemployment rate, and CPI comes out after it, so their values for month *t* are not used. JOLTS comes out later still. JOLTS and the Indeed index are also left out because they do not go back to 1995.

Scaling uses only months before the forecast. Settings were chosen on 2012–2019 and January 2022–October 2023, before the 36-month test window. Over those months combined, RMSE was 0.122 for LSTNet and 0.136 for naive. For 2022–2023 alone, LSTNet was slightly worse (0.118 and 0.113). Do not choose settings from the test scores.

**Limitation:** FRED provides today's revised data, not the values first published. Real-time accuracy may differ. If a series has no value for a month yet, the model uses its last available value. For October 2026, the sentiment input is September's value.

## Data sources

| Source | Series | Frequency | Script |
|---|---|---|---|
| BLS | Unemployment rate, seasonally adjusted (`LNS14000000`) | Monthly | `src/unemployment_fetch.py` |
| BLS | Nonfarm payrolls (`CES0000000001`), JOLTS job openings (`JTU110099000000000HIL`) | Monthly | `src/apidata.py` |
| FRED | Federal funds rate (`FEDFUNDS`) | Monthly | `src/fred_data.py` |
| FRED | Consumer Price Index (`CPIAUCSL`) | Monthly | `src/fred_data.py` |
| FRED | Initial jobless claims (`ICSA`) | Weekly | `src/fred_data.py` |
| FRED | University of Michigan consumer sentiment (`UMCSENT`) | Monthly | `src/fred_data.py` |
| FRED | Unemployment rate (`UNRATE`), payrolls (`PAYEMS`) and the four FRED series above, long history used by LSTNet | Monthly (claims weekly) | `src/nowcast_data.py` |
| Indeed Hiring Lab | Job postings index | Daily | Downloaded manually to `data/raw/job-postings-headline-index.csv` |

## Repository layout

```
LaborLens/
├── data/
│   ├── raw/                  # BLS downloads and the Indeed postings index
│   ├── long/                 # Long-history FRED series used by LSTNet
│   └── *.csv                 # FRED series (fed_funds, cpi, claims, sentiment)
├── src/
│   ├── unemployment_fetch.py # BLS unemployment rate, 2015–2026
│   ├── apidata.py            # BLS payrolls, unemployment, JOLTS
│   ├── fred_data.py          # FRED indicators
│   ├── naive_baseline.py     # Naive baseline
│   ├── arima_baseline.py     # ARIMA baseline
│   ├── nowcast_data.py       # LSTNet inputs, lined up by release timing
│   ├── lstnet_nowcast.py     # LSTNet nowcaster
│   ├── shock_test.py         # All three models on each shock
│   └── plot_results.py       # Plots comparing the three models
├── results/                  # Scores, forecasts and plots
├── old results/              # Earlier ARIMA runs, kept for reference
├── presentation/             # Slide deck and pipeline diagram
└── requirements.txt
```

## Setup

This project needs Python 3 and the packages listed in `requirements.txt`.

### Option 1: uv (recommended)

Install [uv](https://docs.astral.sh/uv/) if you don't have it (`brew install uv` on macOS, or `curl -LsSf https://astral.sh/uv/install.sh | sh`). Then, from the repository root:

```bash
uv venv
uv pip install -r requirements.txt
```

### Option 2: pip

```bash
python3 -m pip install -r requirements.txt
```

### BLS API key

The BLS fetch scripts read your key from the `BLS_API_KEY` environment variable. You can get a free key from the [BLS registration page](https://data.bls.gov/registrationEngine/). Set it in your shell before running those scripts:

```bash
export BLS_API_KEY="your-key-here"
```

To keep it set in new terminal windows, add that line to `~/.zshrc`. The FRED script does not need a key.

## Usage

Run every script from the repository root so paths such as `data/` resolve correctly. With pip, replace `uv run python` with `python3`.

1. Fetch the data. The CSVs are already in `data/`, so this step is only needed to refresh them.

   ```bash
   uv run python src/unemployment_fetch.py
   uv run python src/fred_data.py
   ```

2. Run the baselines:

   ```bash
   uv run python src/naive_baseline.py
   uv run python src/arima_baseline.py
   ```

   Each baseline script prints RMSE and MAE for the 12-, 24- and 36-month test windows. It also writes the following to `results/`:
   - `*_scores.csv`: errors for each test window
   - `*_forecasts.csv`: actual and predicted values for the 24-month window
   - `*_plot.png`: a chart of actual and predicted values

3. Run LSTNet:

   ```bash
   uv run python src/lstnet_nowcast.py
   ```

   This prints the scores for the same three windows and saves `lstnet_scores.csv` and `lstnet_forecasts.csv` to `results/`. There are two other options:
   - `--tune` compares settings on the development months only
   - `--stress` scores 2020–2021 and saves the results to `lstnet_stress_*.csv`

   To refresh the LSTNet data, delete the files in `data/long/` and run `uv run python src/nowcast_data.py`. Refresh the BLS unemployment data too, then rerun all three models so their test months match.

4. Run the shock tests:

   ```bash
   uv run python src/shock_test.py
   ```

   This runs all three models on each shock, with both ways of training. It saves `shock_scores.csv` and `shock_forecasts.csv` to `results/`.

5. Create the comparison plots:

   ```bash
   uv run python src/plot_results.py
   ```

   This reads the saved CSVs and does not retrain anything. It saves `comparison_*_plot.png` and `shock_*_plot.png` to `results/`. Run it again after rerunning any model. It stops with an error if the main test results cover different months.

### Saving a run in another folder

Every script in steps 2–5 takes `--out`, a folder relative to the repository root. By default it is `results/`. To rerun without overwriting the saved results, for example in a demo, give another folder:

```bash
uv run python src/naive_baseline.py --out results/demo
uv run python src/arima_baseline.py --out results/demo
uv run python src/lstnet_nowcast.py --out results/demo
uv run python src/shock_test.py --out results/demo
uv run python src/plot_results.py --out results/demo
```

`plot_results.py` reads each CSV from the `--out` folder when it is there, and from `results/` otherwise. It prints which file it used, so you can rerun only some models and still draw every plot.

Settings such as the ARIMA order, the test windows and the minimum training length are listed at the top of each baseline script.

## Planned work

- **More models:** MLP and LSTM, using the same test months and error metrics
- **More data:** test the Indeed job postings index
- **Tuning:** Optuna, using development months only
- **Interpretability:** Captum or SHAP, to show which indicators drive each estimate
- **Turning points:** better handling of sudden shocks such as 2020

## Related work

- Xu & Liu (2025). *Labor Market Employment Rate Prediction and Optimization Based on Deep Neural Networks.* ICCSIE 2025, ACM, pp. 101–106. [doi:10.1145/3759179.3759194](https://doi.org/10.1145/3759179.3759194)
- Abbouchi et al. (2025). *Forecasting Labor Markets with LSTNet.* [arXiv:2507.01979](https://arxiv.org/abs/2507.01979)

## Author

Duru Akbas, Allegheny College
