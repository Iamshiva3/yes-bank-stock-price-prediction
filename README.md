# Yes Bank Stock Price Prediction using Machine Learning

A Python-based regression project that explores historical monthly Yes Bank OHLC prices and tests whether machine-learning models can estimate the next month's closing price.

## Project objective
- Explore monthly historical stock prices.
- Engineer lag, return and rolling-window features.
- Train regression models using chronological validation.
- Compare model predictions with a persistence baseline.
- Explain model performance and provide practical recommendations.

## Dataset
File: `data_YesBank_StockPrices.csv`  
Columns: `Date`, `Open`, `High`, `Low`, `Close`  
Coverage: July 2005 to November 2020 (185 monthly records).  
The dataset is historical and is **not** a live market feed.

## Notebooks
- `YesBank_EDA_Completed.ipynb` — data quality checks, descriptive analysis and 15 visualizations.
- `YesBank_ML_Completed.ipynb` — feature engineering, chronological split, model comparison, Extra Trees tuning and evaluation.

## Models evaluated
- Linear Regression
- Random Forest Regressor
- Extra Trees Regressor
- Gradient Boosting Regressor
- Persistence baseline (next close = current close)

## Evaluation
The chronological holdout comparison showed:
| Approach | MAE | RMSE |
|---|---:|---:|
| Persistence baseline | 24.24 | 39.35 |
| Tuned Extra Trees | 25.08 | 40.52 |

The simple persistence baseline performed slightly better than the tuned ML model on this holdout. The ML model should therefore be treated as an experiment, not a proven trading system.

## Run locally
1. Clone this repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Open either notebook in Jupyter.
4. Keep the CSV in the same directory as the notebooks and run cells from top to bottom.

## Limitations and next steps
- Only 185 monthly observations are available.
- Data ends in November 2020.
- Volume, market benchmarks, fundamentals, macroeconomic variables and news/sentiment are not included.
- Validate with multiple walk-forward windows and newer adjusted data before considering any operational use.

## Disclaimer
This is an educational machine-learning project, not investment advice. Predictions are uncertain and must not be used as standalone buy/sell instructions.
