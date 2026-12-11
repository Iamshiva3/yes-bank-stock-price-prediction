# Yes Bank Stock Price Prediction — Presentation

## Slide 1 — Title
Yes Bank Stock Price Prediction using Machine Learning

## Slide 2 — Objective
- Explore historical monthly stock prices.
- Estimate the next month's closing price.
- Compare regression algorithms with a persistence baseline.
- Translate findings into practical recommendations.

## Slide 3 — Dataset
- 185 monthly observations.
- July 2005 to November 2020.
- Date, Open, High, Low and Close.
- No missing values or duplicate rows.

## Slide 4 — Preparation
- Sort observations chronologically.
- Create lagged close, returns, rolling means and rolling volatility.
- Target: next-month return.
- Chronological 80:20 train/test split.

## Slide 5 — Models
- Linear Regression
- Random Forest
- Extra Trees
- Gradient Boosting
- Persistence baseline

## Slide 6 — Evaluation
- Persistence baseline: MAE 24.24; RMSE 39.35.
- Tuned Extra Trees: MAE 25.08; RMSE 40.52.
- Baseline performed slightly better on the holdout.

## Slide 7 — Recommendations
- Refresh with recent adjusted market data.
- Add volume, benchmark, fundamental and macroeconomic features.
- Validate with multiple walk-forward test windows.
- Do not use the forecast as an automatic trading signal.
