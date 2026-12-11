"""Train and compare time-aware Yes Bank next-month close regressors."""
import pandas as pd
import numpy as np
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("data_YesBank_StockPrices.csv")
df["Date"] = pd.to_datetime(df["Date"], format="%b-%y")
df = df.sort_values("Date").reset_index(drop=True)

for lag in [1, 2, 3, 6, 12]:
    df[f"Close_lag_{lag}"] = df["Close"].shift(lag)
df["return_1m"] = df["Close"].pct_change()
df["rolling_mean_3"] = df["Close"].rolling(3).mean()
df["rolling_mean_6"] = df["Close"].rolling(6).mean()
df["rolling_std_3"] = df["Close"].rolling(3).std()
df["month_num"] = df["Date"].dt.month
df["time_idx"] = np.arange(len(df))
df["target_next_close"] = df["Close"].shift(-1)
df["target_next_return"] = df["target_next_close"] / df["Close"] - 1

features = ["Open", "High", "Low", "Close", "Close_lag_1", "Close_lag_2",
            "Close_lag_3", "Close_lag_6", "Close_lag_12", "return_1m",
            "rolling_mean_3", "rolling_mean_6", "rolling_std_3",
            "month_num", "time_idx"]
data = df.dropna(subset=features + ["target_next_close", "target_next_return"])
X, y = data[features], data["target_next_return"]
split = int(len(data) * .8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train = y.iloc[:split]
actual = data["target_next_close"].iloc[split:].to_numpy()
current = data["Close"].iloc[split:].to_numpy()

def metrics(actual, pred):
    return {"MAE": mean_absolute_error(actual, pred),
            "RMSE": mean_squared_error(actual, pred) ** .5,
            "R2": r2_score(actual, pred)}

predictions = {"Persistence": current.copy()}
models = {
    "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
    "Random Forest": RandomForestRegressor(n_estimators=400, max_depth=3,
        min_samples_leaf=4, max_features=.8, random_state=42),
    "Extra Trees": ExtraTreesRegressor(n_estimators=400, max_depth=3,
        min_samples_leaf=4, max_features=.8, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=80, max_depth=1,
        learning_rate=.02, loss="huber", random_state=42)
}
results = {"Persistence": metrics(actual, current)}
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions[name] = current * (1 + model.predict(X_test))
    results[name] = metrics(actual, predictions[name])

search = GridSearchCV(
    ExtraTreesRegressor(random_state=42),
    {"n_estimators": [200, 400], "max_depth": [2, 3, 4, None],
     "min_samples_leaf": [2, 4, 6], "max_features": [.7, 1.0]},
    scoring="neg_mean_absolute_error", cv=TimeSeriesSplit(n_splits=4), n_jobs=-1
)
search.fit(X_train, y_train)
best = search.best_estimator_
tuned_pred = current * (1 + best.predict(X_test))
results["Tuned Extra Trees"] = metrics(actual, tuned_pred)
print(pd.DataFrame(results).T.sort_values("MAE"))
print("Best parameters:", search.best_params_)
joblib.dump({"model": best, "features": features}, "yesbank_extra_trees_model.joblib")
