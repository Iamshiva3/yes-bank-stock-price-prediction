# Yes Bank Stock Price Prediction using Machine Learning

A Python-based regression project that explores historical monthly Yes Bank OHLC prices and tests whether machine-learning models can estimate the next month's closing price.

## Project objective
- Explore monthly historical stock prices.
- Engineer lag, return and rolling-window features.
- Train regression models using chronological validation.
- Compare model predictions with a persistence baseline.
- Explain model performance and provide practical recommendations.

## Dataset
- File: `data_YesBank_StockPrices.csv`
- Columns: `Date`, `Open`, `High`, `Low`, `Close`
- Coverage: July 2005 to November 2020 (185 monthly records).
- This is historical data, not a live market feed.

## Repository contents
| File | Description |
|---|---|
| `data_YesBank_StockPrices.csv` | Historical Yes Bank monthly OHLC dataset |
| `YesBank_EDA_Completed.ipynb` | Notebook entry point for exploratory data analysis |
| `YesBank_ML_Completed.ipynb` | Notebook entry point for model training and evaluation |
| `eda_analysis.py` | EDA workflow and visualizations |
| `train_model.py` | Feature engineering, model comparison and Extra Trees tuning |
| `PROJECT_REPORT.md` | Project methodology, findings and recommendations |
| `PRESENTATION_SLIDES.md` | Slide-by-slide presentation content |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Common generated/local files to exclude |

## Run locally
1. Clone this repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Open either notebook in Jupyter, or run the scripts from the repository root:
   - `python eda_analysis.py`
   - `python train_model.py`
4. The training script saves `yesbank_extra_trees_model.joblib` locally.

## Models evaluated
- Linear Regression
- Random Forest Regressor
- Extra Trees Regressor
- Gradient Boosting Regressor
- Persistence baseline (next close = current close)

## Evaluation
On the chronological holdout:
| Approach | MAE | RMSE |
|---|---:|---:|
| Persistence baseline | 24.24 | 39.35 |
| Tuned Extra Trees | 25.08 | 40.52 |

The persistence baseline performed slightly better than the tuned ML model on this holdout. The ML model should therefore be treated as an experiment, not a proven trading system.

## Limitations and next steps
- Only 185 monthly observations are available.
- The data ends in November 2020.
- Volume, market benchmarks, fundamentals, macroeconomic variables and news/sentiment are not included.
- Validate with multiple walk-forward windows and newer adjusted data before considering any operational use.

## Disclaimer
This is an educational machine-learning project, not investment advice. Predictions are uncertain and must not be used as standalone buy/sell instructions.
