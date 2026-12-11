"""Exploratory data analysis for the Yes Bank monthly stock dataset."""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

df = pd.read_csv("data_YesBank_StockPrices.csv")
df["Date"] = pd.to_datetime(df["Date"], format="%b-%y")
df = df.sort_values("Date").reset_index(drop=True)
cols = ["Open", "High", "Low", "Close"]
df["Monthly_Range"] = df["High"] - df["Low"]
df["Open_Close_Change"] = df["Close"] - df["Open"]
df["Monthly_Return"] = df["Close"].pct_change()
df["Year"], df["Month"] = df["Date"].dt.year, df["Date"].dt.month

print("Shape:", df.shape)
print("Missing values:\n", df.isna().sum())
print("Duplicate rows:", df.duplicated().sum())
print(df[cols].describe())

# Time-series views
for col in cols:
    plt.figure(figsize=(12, 4))
    plt.plot(df["Date"], df[col])
    plt.title(f"Monthly {col} price")
    plt.xlabel("Date")
    plt.ylabel(col)
    plt.tight_layout()
    plt.show()

# Distributions, relationships and rolling statistics
for col in cols:
    sns.histplot(df[col], kde=True)
    plt.title(f"Distribution of {col}")
    plt.show()

sns.boxplot(data=df[cols])
plt.title("OHLC boxplots")
plt.show()

sns.heatmap(df[cols + ["Monthly_Range", "Open_Close_Change"]].corr(),
            annot=True, cmap="coolwarm", center=0)
plt.title("Feature correlation")
plt.show()

sns.pairplot(df[cols], corner=True)
plt.show()

df["Close"].rolling(6).mean().plot(figsize=(12, 4), label="6-month mean")
df["Close"].plot(alpha=.5, label="Close")
plt.legend()
plt.title("Closing price and rolling average")
plt.show()

returns = df["Monthly_Return"].dropna()
print("One-sample t-test against zero return:", stats.ttest_1samp(returns, 0))
print("First-half vs second-half return test:",
      stats.ttest_ind(returns.iloc[:len(returns)//2],
                      returns.iloc[len(returns)//2:], equal_var=False))
