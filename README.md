# India Daily Electricity Generation Forecast

A time-series forecasting project predicting next-day total electricity generation in India, using real daily national generation data published by India's Central Electricity Authority (CEA).

## Problem

Can next-day total electricity generation be predicted from recent generation history and calendar signals — and if so, how much better can a model do than simply assuming "tomorrow looks like today"?

## Data

- **Source:** CEA Daily Generation Report (national level), compiled by Robbie Andrew from official CEA reports — [robbieandrew.github.io/india](https://robbieandrew.github.io/india/)
- **Original source:** [npp.gov.in/publishedReports](https://npp.gov.in/publishedReports)
- **Coverage:** Daily data from 1 April 2018 to present, with 76 known missing days across the full history
- **Units:** GWh (gigawatt-hours) per day
- **Target column:** `CEA.DGR.TOT` — total daily generation

To reproduce this project, download the current CSV from the link above and place it at `data/raw.csv`.

## Exploratory Data Analysis

Total generation shows a clear seasonal pattern, dipping to its lowest levels around October–November and climbing to a peak around April–August, alongside a general upward trend over time reflecting India's growing electricity demand.

*(See `results/raw_generation_plot.png`.)*

## Features

Built from the target column itself and calendar information, using only information that would genuinely be available the day before a forecast is needed:

| Feature | Description |
|---|---|
| `lag_1` | Generation value from the previous day |
| `lag_7` | Generation value from the same day one week earlier |
| `rolling_7` | Trailing 7-day average, shifted by one day to avoid leaking the current day's value |
| `dayofweek` | Day of week (0–6) |
| `month` | Month (1–12) |

## Validation Approach: Walk-Forward

Time series data cannot be validated with a random train/test split — doing so lets the model train on future data and test on the past, which misrepresents real-world forecasting conditions. Instead, this project uses **walk-forward validation** (`TimeSeriesSplit`, 5 folds): each fold trains only on data before the test window and evaluates only on data after it, mirroring how the model would actually be used — predicting forward in time.

## Naive Baselines

Before any model, two simple reference predictions were evaluated:

| Baseline | MAE (GWh) |
|---|---|
| Tomorrow = today | 92.8 |
| Tomorrow = same day last week | 178.1 |

A model must beat these to be considered useful — otherwise it's adding complexity.

## Models Compared

| Model | Average MAE across 5 folds (GWh) |
|---|---|
| **Linear Regression** | **77.1** |
| Naive (yesterday) | 92.8 |
| Random Forest | 97.8 |
| XGBoost | 113.6 |
| Naive (last week) | 178.1 |

**Linear Regression was the best**, beating the naive baseline by roughly 17%. Neither Random Forest nor XGBoost improved on the naive baseline.

## Why Linear Regression Won

| Feature | Coefficient |
|---|---|
| `lag_1` | 0.981 |
| `lag_7` | 0.125 |
| `rolling_7` | -0.127 |
| `month` | -1.146 |
| `dayofweek` | -30.745 |

The `lag_1` coefficient of ~0.98 shows that tomorrow's generation moves almost 1-for-1 with yesterday's actual value — the underlying relationship is close to linear. This is also reflected in the tree-based models' feature importances, where `lag_1` dominates both Random Forest (94%) and XGBoost (90%):

| Feature | RF Importance | XGB Importance |
|---|---|---|
| `lag_1` | 0.944 | 0.897 |
| `dayofweek` | 0.027 | 0.068 |
| `rolling_7` | 0.012 | 0.012 |
| `lag_7` | 0.012 | 0.012 |
| `month` | 0.006 | 0.011 |

Because independent model types agree that `lag_1` is by far the dominant signal. When a relationship is close to linear, a linear model represents it directly, while tree-based models can only approximate a straight line using step-like splits — introducing extra noise rather than removing it. Matching the model to the actual structure of the data matters more.

*(See `results/model_comparison_predicted.png` for actual vs. predicted values across all three models on the final validation fold.)*

Note: `dayofweek` and `month` were encoded as raw integers, which Linear Regression treats as continuous/ordered rather than cyclical categories. This likely understates their true effect; a cleaner encoding (e.g. one-hot) would be a natural next step.

## How to Run

```bash
git clone <this-repo-url>
cd energy-forecast
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Download the CEA CSV from [robbieandrew.github.io/india](https://robbieandrew.github.io/india/) and save it as `data/raw.csv`.

```bash
cd src
python model.py
```

This prints baseline and model MAEs for all 5 folds, prints final comparison numbers, feature importances/coefficients, and saves plots to `results/`.

## Project Structure

```
energy-forecast/
├── data/
│   └── raw.csv          (not included — see Data section above)
├── results/
│   ├── raw_generation_plot.png
│   └── model_comparison_predicted.png
├── src/
│   └── model.py
├── requirements.txt
└── README.md
```
