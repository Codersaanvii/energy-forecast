# India Daily Electricity Generation Forecasting

Forecasts India's national daily electricity generation using CEA's (Central
Electricity Authority) official Daily Generation Reports — real government
data, not a Kaggle snapshot, pulled fresh each time the script runs.

## Data source

https://robbieandrew.github.io/india/ — daily national generation by fuel
type (coal, gas, hydro, nuclear, wind, solar...), compiled from CEA's
official reports. Covers April 2018 to present, updated regularly. No API
key needed, one CSV download.

**Note on data quality**: this dataset has a real gap — several fuel-type
columns (coal, gas, thermal) are missing for a stretch in 2020 (Apr–Sep),
almost certainly tied to reduced/disrupted reporting during COVID lockdowns,
while wind/solar columns keep reporting. This is a genuine "handle real
messy data" situation worth documenting rather than silently interpolating
over — it's more honest, and it's a good thing to point out in an
interview.

## Your 2–3 hour build plan

**Hour 1 — Data + EDA (45 min)**
1. Run `src/pipeline.py`'s `load_data()` — confirms the download works and
   shows you the date range and any gaps.
2. In a notebook, plot `total_generation` over the full period. Look for:
   weekly seasonality (weekday vs weekend), annual seasonality (summer
   demand peaks), and the 2020 data gap.
3. Note down 2–3 concrete observations with numbers (e.g. "generation drops
   X% on Sundays vs weekdays") — these become your README's EDA section.

**Hour 1.5 — Baseline + real model (45 min)**
4. Run `naive_baselines()` first. **Write down these numbers before building
   anything fancier** — this is your bar to beat, and reporting it is what
   makes your eventual model's performance mean something.
5. Run `walk_forward_eval()`. This is deliberately NOT a random train/test
   split — for time series, a random split lets the model "see the future"
   through nearby dates, which silently inflates performance. Walk-forward
   validation (train on the past, test on the next window, roll forward) is
   the correct approach and is worth calling out explicitly in your README
   since it's the mistake most tutorial projects make.
6. Compare your model's MAE/MAPE against both naive baselines from step 4.

**Hour 2 — Analysis + writeup (30–45 min)**
7. Plot actual vs. predicted for one fold, and a bar chart of error by fold
   (model performance should degrade gracefully, not randomly, across
   folds — if it doesn't, that's worth investigating and mentioning).
8. Write the README: problem, data (with the gap caveat), naive baseline
   numbers, your model's numbers, why walk-forward validation matters, and
   one plot.
9. Push to GitHub with a clean commit.

**If you have extra time**: add a SARIMA model as a second comparison point
(`statsmodels`), or break down error by season (does the model do worse in
summer peak-demand months?).

## Files

```
src/pipeline.py   # download, feature engineering, walk-forward validation, baselines
data/             # (empty -- pipeline.py downloads fresh from the source URL)
results/          # walk_forward_results.csv gets written here after running
```

## Running it

```bash
pip install pandas numpy scikit-learn matplotlib requests
cd src
python pipeline.py
```
