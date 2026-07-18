"""
EDA + forecasting on Japan's aging population and healthcare capacity data.

Two models are compared, which is a good story for an interview:
  1. Linear Regression  -> simple, interpretable baseline
  2. LSTM                -> sequence model, captures non-linear trend

Run 01_fetch_data.py first to produce japan_aging_health_data.csv.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

DATA_PATH = "japan_aging_health_data.csv"
TARGET = "pop_65_plus_pct"       # % of population aged 65+
TEST_YEARS = 8                    # hold out the last N years to evaluate honestly


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=[TARGET]).sort_values("year").reset_index(drop=True)
    return df


def plot_overview(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    cols = ["pop_65_plus_pct", "life_expectancy", "health_exp_pct_gdp", "hospital_beds_per_1000"]
    titles = ["Population 65+ (%)", "Life Expectancy (yrs)", "Health Exp. (% of GDP)", "Hospital Beds / 1,000"]
    for ax, col, title in zip(axes.flat, cols, titles):
        if col in df.columns:
            ax.plot(df["year"], df[col], marker="o", markersize=3)
            ax.set_title(title)
            ax.set_xlabel("Year")
    plt.tight_layout()
    plt.savefig("japan_overview_trends.png", dpi=150)
    print("Saved japan_overview_trends.png")


def linear_baseline(df: pd.DataFrame):
    train, test = df.iloc[:-TEST_YEARS], df.iloc[-TEST_YEARS:]
    model = LinearRegression()
    model.fit(train[["year"]], train[TARGET])
    preds = model.predict(test[["year"]])
    mae = mean_absolute_error(test[TARGET], preds)
    rmse = mean_squared_error(test[TARGET], preds) ** 0.5
    print(f"[Linear Regression]  MAE={mae:.3f}  RMSE={rmse:.3f}")
    return preds, mae, rmse


def make_sequences(values: np.ndarray, window: int):
    X, y = [], []
    for i in range(len(values) - window):
        X.append(values[i : i + window])
        y.append(values[i + window])
    return np.array(X), np.array(y)


def lstm_forecast(df: pd.DataFrame, window: int = 5):
    """Small LSTM for a univariate trend. Needs tensorflow (pip install tensorflow)."""
    from tensorflow import keras
    from tensorflow.keras import layers

    series = df[TARGET].values.reshape(-1, 1)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series).flatten()

    X, y = make_sequences(scaled, window)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    split = len(X) - TEST_YEARS
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = keras.Sequential([
        layers.Input(shape=(window, 1)),
        layers.LSTM(32, activation="tanh"),
        layers.Dense(16, activation="relu"),
        layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X_train, y_train, epochs=200, verbose=0)

    preds_scaled = model.predict(X_test, verbose=0).flatten()
    preds = scaler.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
    actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    mae = mean_absolute_error(actual, preds)
    rmse = mean_squared_error(actual, preds) ** 0.5
    print(f"[LSTM]                MAE={mae:.3f}  RMSE={rmse:.3f}")
    return preds, mae, rmse


if __name__ == "__main__":
    df = load_data()
    print(df.tail())
    plot_overview(df)
    linear_baseline(df)
    try:
        lstm_forecast(df)
    except ImportError:
        print("tensorflow not installed — run `pip install tensorflow` to also compare the LSTM model.")
