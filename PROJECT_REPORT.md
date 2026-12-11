# Yes Bank Stock Price Prediction — Project Report

## Objective
Analyse historical monthly Yes Bank OHLC prices and test regression models for estimating the next month's closing price.

## Dataset
- 185 monthly observations, July 2005–November 2020.
- Fields: Date, Open, High, Low, Close.
- No missing values or duplicate rows.
- The source data is historical, not a live quote feed.

## Methodology
1. Parse dates and sort observations chronologically.
2. Engineer lagged closing prices (1, 2, 3, 6 and 12 months), monthly return, rolling means, rolling volatility, month number and time index.
3. Set next-month return as the target and convert predicted returns into next-month closing-price estimates.
4. Use the first 80% of usable observations for training and latest 20% for testing.
5. Compare Linear Regression, Random Forest, Extra Trees and Gradient Boosting with a persistence baseline.
6. Tune Extra Trees with GridSearchCV and TimeSeriesSplit.

## Results
| Approach | MAE | RMSE |
|---|---:|---:|
| Persistence baseline | 24.24 | 39.35 |
| Tuned Extra Trees | 25.08 | 40.52 |

The persistence baseline performed slightly better on this chronological holdout. The ML experiment therefore does not justify replacing the baseline.

## Interpretation
- MAE is the average absolute error in stock-price units.
- RMSE penalizes large errors more heavily.
- R² should be considered alongside error metrics, not alone.
- Historical OHLC-only data is limited for predicting equity prices.

## Recommendations
- Refresh the dataset with current, corporate-action-adjusted data.
- Add volume, benchmark returns, fundamentals, macroeconomic variables and event/news information.
- Use multiple walk-forward evaluation windows.
- Track forecast error, directional accuracy and prediction intervals.
- Never use a point forecast as a standalone buy/sell instruction.

## Limitations
Only 185 monthly observations are available, ending in November 2020. Volume, market benchmark, fundamentals, macroeconomic and sentiment variables are absent.

## Conclusion
The workflow demonstrates data preparation, feature engineering, time-aware validation, model comparison and interpretation. The baseline outperformed the tuned ML model on this test window. More recent and richer data plus repeated out-of-sample validation are required before practical deployment.

**Disclaimer:** Educational project only; not investment advice.
