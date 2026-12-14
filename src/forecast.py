import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

# 1. Load or Generate Historical Data
def load_data(filepath=None):
    if filepath:
        df = pd.read_csv(filepath)
    else:
        dates = pd.date_range(start="2020-01-01", periods=72, freq="ME")
        trend = np.linspace(100, 250, 72)
        seasonality = 20 * np.sin(np.arange(72) * (2 * np.pi / 12))
        noise = np.random.normal(0, 8, 72)
        df = pd.DataFrame({"date": dates, "value": trend + seasonality + noise})
    return df

# 2. Clean and Preprocess
def preprocess_data(df):
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates(subset=["date"])
    df.set_index("date", inplace=True)
    df["value"] = df["value"].interpolate(method="linear")
    q1, q3 = df["value"].quantile([0.25, 0.75])
    iqr = q3 - q1
    df["value"] = df["value"].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)
    return df

# 3. Train, Evaluate & Forecast
def run_forecast(df, forecast_steps=12):
    train = df.iloc[:-forecast_steps]
    test = df.iloc[-forecast_steps:]

    model = SARIMAX(
        train["value"],
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted_model = model.fit(disp=False)

    preds = fitted_model.forecast(steps=forecast_steps)
    mae = mean_absolute_error(test["value"], preds)
    rmse = np.sqrt(mean_squared_error(test["value"], preds))
    mape = np.mean(np.abs((test["value"] - preds) / test["value"])) * 100

    print(f"Model Evaluation -> MAE: {mae:.2f} | RMSE: {rmse:.2f} | MAPE: {mape:.2f}%")

    full_model = SARIMAX(
        df["value"],
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)

    future_forecast = full_model.get_forecast(steps=forecast_steps)
    future_mean = future_forecast.predicted_mean
    conf_int = future_forecast.conf_int()

    # 4. Visualize Predictions
    plt.figure(figsize=(11, 5))
    plt.plot(df.index, df["value"], label="Historical Data", color="#1f77b4")
    plt.plot(test.index, preds, label="Validation Prediction", linestyle="--", color="#ff7f0e")
    plt.plot(future_mean.index, future_mean, label="Future Forecast", color="#2ca02c", linewidth=2)
    plt.fill_between(
        conf_int.index,
        conf_int.iloc[:, 0],
        conf_int.iloc[:, 1],
        color="#2ca02c",
        alpha=0.15,
        label="95% Confidence Interval",
    )
    plt.title("Historical Trend & Future Forecast")
    plt.xlabel("Date")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/forecast_plot.png", dpi=150)
    print("Saved plot to outputs/forecast_plot.png")

if __name__ == "__main__":
    raw_df = load_data()
    clean_df = preprocess_data(raw_df)
    run_forecast(clean_df, forecast_steps=12)
