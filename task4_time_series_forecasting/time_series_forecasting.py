"""
Time-Series Forecasting & Model Interpretability (Jena Climate 2009-2016)

Pipeline
  1. Load and clean the 10-minute weather readings
  2. Stationarity testing (ADF) with differencing and seasonal differencing
  3. SARIMA forecast of monthly temperature with 95% confidence intervals
  4. XGBoost model on daily data, explained with SHAP feature importance

Install : pip install pandas numpy matplotlib statsmodels xgboost shap scikit-learn
Run     : python time_series_forecasting.py
Output  : everything is saved into a 'results' folder next to this script
"""
import itertools
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save charts as files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

FOLDER = Path(__file__).resolve().parent
RESULTS = FOLDER / "results"
RESULTS.mkdir(exist_ok=True)
SEASON = 12            # monthly data, yearly seasonality
FORECAST_MONTHS = 12   # how far ahead to forecast
RANDOM_STATE = 42

COLUMN_NAMES = [
    "pressure", "temp", "temp_pot", "dew_point", "rel_humidity", "vp_max",
    "vp_act", "vp_def", "spec_humidity", "h2o_conc", "air_density",
    "wind_speed", "wind_speed_max", "wind_dir",
]


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


# ---------- 1. LOAD & CLEAN ----------
def load_data():
    matches = [p for p in FOLDER.glob("*.csv") if "jena" in p.name.lower()]
    if not matches:
        raise FileNotFoundError(
            "Could not find the Jena Climate CSV. Put jena_climate_2009_2016.csv "
            "in the same folder as this script."
        )
    path = matches[0]
    print(f"Loading {path.name} ...")
    raw = pd.read_csv(path)
    if raw.shape[1] != 15:
        raise ValueError(f"Expected 15 columns, found {raw.shape[1]}: {list(raw.columns)}")

    raw.columns = ["date_time"] + COLUMN_NAMES
    raw["date_time"] = pd.to_datetime(raw["date_time"], format="%d.%m.%Y %H:%M:%S")
    raw = raw.set_index("date_time").sort_index()
    raw = raw[~raw.index.duplicated(keep="first")]
    print(f"Loaded {len(raw):,} readings from {raw.index.min()} to {raw.index.max()}")

    # the dataset uses -9999 as an error code in the wind columns
    for col in ("wind_speed", "wind_speed_max"):
        raw.loc[raw[col] < 0, col] = np.nan
    print(f"Missing wind readings replaced: {int(raw['wind_speed'].isna().sum()):,}")

    # wind direction is an angle, so averaging degrees is meaningless:
    # convert it to two numeric wind components instead
    radians = np.deg2rad(raw["wind_dir"])
    raw["wind_x"] = raw["wind_speed"] * np.cos(radians)
    raw["wind_y"] = raw["wind_speed"] * np.sin(radians)

    # redundant columns that are direct transformations of temperature/humidity
    return raw.drop(columns=["wind_dir", "temp_pot", "vp_max", "vp_act", "h2o_conc"])


def make_daily(raw):
    daily = raw.resample("D").mean()
    daily = daily.interpolate(limit_direction="both")
    print(f"Daily table: {len(daily):,} days")
    return daily


def make_monthly_temperature(daily):
    monthly = daily["temp"].resample("MS").agg(["mean", "count"])
    monthly = monthly[monthly["count"] >= 25]  # drop partial months
    series = monthly["mean"]
    series.name = "temp"
    print(f"Monthly temperature series: {len(series)} months "
          f"({series.index.min():%Y-%m} to {series.index.max():%Y-%m})")
    return series


# ---------- 2. STATIONARITY ----------
def adf_row(name, series):
    stat, pvalue, _, nobs, crit, _ = adfuller(series.dropna(), autolag="AIC")
    return {
        "Transformation": name,
        "ADF statistic": round(stat, 3),
        "p-value": round(pvalue, 4),
        "Critical value (5%)": round(crit["5%"], 3),
        "Stationary (p<0.05)": "Yes" if pvalue < 0.05 else "No",
    }


def stationarity_analysis(series):
    versions = {
        "Original series": series,
        "First difference (d=1)": series.diff(),
        f"Seasonal difference (lag {SEASON})": series.diff(SEASON),
        f"Seasonal + first difference": series.diff(SEASON).diff(),
    }
    table = pd.DataFrame([adf_row(n, s) for n, s in versions.items()])
    print("\nStationarity tests (Augmented Dickey-Fuller):")
    print(table.to_string(index=False))
    table.to_csv(RESULTS / "stationarity_tests.csv", index=False)

    fig, axes = plt.subplots(len(versions), 1, figsize=(11, 10), sharex=True)
    for ax, (name, s) in zip(axes, versions.items()):
        ax.plot(s.index, s.values, lw=1.3)
        ax.set_title(name, fontsize=10, loc="left")
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / "fig2_stationarity.png", dpi=150)
    plt.close()

    # choose differencing orders from the tests
    seasonal_ok = table.iloc[2]["Stationary (p<0.05)"] == "Yes"
    d = 0 if seasonal_ok else 1
    print(f"\nChosen differencing: d={d}, D=1 (seasonal lag {SEASON})")

    stationary = series.diff(SEASON).dropna() if d == 0 else series.diff(SEASON).diff().dropna()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(stationary, lags=24, ax=axes[0])
    plot_pacf(stationary, lags=24, ax=axes[1], method="ywm")
    axes[0].set_title("ACF after differencing")
    axes[1].set_title("PACF after differencing")
    plt.tight_layout()
    plt.savefig(RESULTS / "fig3_acf_pacf.png", dpi=150)
    plt.close()
    return d


# ---------- 3. SARIMA ----------
def fit_sarima(series, order, seasonal_order):
    model = SARIMAX(series, order=order, seasonal_order=seasonal_order,
                    enforce_stationarity=False, enforce_invertibility=False)
    return model.fit(disp=False)


def search_best_sarima(train, d):
    print("\nSearching for the best SARIMA orders (lowest AIC)...")
    best = None
    for p, q, P, Q in itertools.product(range(3), range(3), range(2), range(2)):
        order, seasonal = (p, d, q), (P, 1, Q, SEASON)
        try:
            res = fit_sarima(train, order, seasonal)
        except Exception:
            continue
        if best is None or res.aic < best[0]:
            best = (res.aic, order, seasonal)
    aic, order, seasonal = best
    print(f"Best model: SARIMA{order}x{seasonal}  (AIC = {aic:.1f})")
    return order, seasonal


def plot_forecast(history, forecast, ci, title, filename, actual=None):
    plt.figure(figsize=(11, 5))
    plt.plot(history.index, history.values, label="Historical", color="tab:blue")
    if actual is not None:
        plt.plot(actual.index, actual.values, label="Actual", color="black", lw=2)
    plt.plot(forecast.index, forecast.values, label="Forecast", color="tab:red", lw=2)
    plt.fill_between(ci.index, ci.iloc[:, 0], ci.iloc[:, 1], color="tab:red",
                     alpha=0.2, label="95% confidence interval")
    plt.title(title)
    plt.ylabel("Temperature (°C)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / filename, dpi=150)
    plt.close()


def sarima_forecasting(series, d):
    train, test = series[:-FORECAST_MONTHS], series[-FORECAST_MONTHS:]
    order, seasonal = search_best_sarima(train, d)

    # validation: forecast the last 12 months we already know
    res = fit_sarima(train, order, seasonal)
    fc = res.get_forecast(FORECAST_MONTHS)
    pred, ci = fc.predicted_mean, fc.conf_int(alpha=0.05)
    mae, rmse_val = mean_absolute_error(test, pred), rmse(test, pred)
    coverage = float(((test.values >= ci.iloc[:, 0].values) &
                      (test.values <= ci.iloc[:, 1].values)).mean())
    print(f"\nSARIMA validation on the last {FORECAST_MONTHS} months: "
          f"MAE = {mae:.2f} °C, RMSE = {rmse_val:.2f} °C, "
          f"actual values inside the 95% band: {coverage:.0%}")
    plot_forecast(train, pred, ci, "SARIMA validation: forecast vs actual monthly temperature",
                  "fig4_sarima_validation.png", actual=test)

    # final model on all data -> real future forecast
    final = fit_sarima(series, order, seasonal)
    fc = final.get_forecast(FORECAST_MONTHS)
    future, future_ci = fc.predicted_mean, fc.conf_int(alpha=0.05)
    plot_forecast(series, future, future_ci,
                  f"SARIMA forecast: next {FORECAST_MONTHS} months of temperature",
                  "fig5_sarima_forecast.png")
    out = pd.DataFrame({"forecast_temp_C": future.round(2),
                        "lower_95": future_ci.iloc[:, 0].round(2),
                        "upper_95": future_ci.iloc[:, 1].round(2)})
    out.index.name = "month"
    out.to_csv(RESULTS / "sarima_forecast.csv")
    print("\nFuture forecast:")
    print(out.to_string())
    return {"order": order, "seasonal": seasonal, "mae": mae,
            "rmse": rmse_val, "coverage": coverage}


# ---------- 4. XGBOOST + SHAP ----------
def build_features(daily):
    features = daily.drop(columns=["temp"]).shift(1).add_suffix("_lag1")
    features["temp_lag1"] = daily["temp"].shift(1)
    features["temp_lag2"] = daily["temp"].shift(2)
    features["temp_lag7"] = daily["temp"].shift(7)
    doy = daily.index.dayofyear
    features["season_sin"] = np.sin(2 * np.pi * doy / 365.25)
    features["season_cos"] = np.cos(2 * np.pi * doy / 365.25)
    data = features.join(daily["temp"]).dropna()
    return data.drop(columns=["temp"]), data["temp"]


def shap_analysis(daily):
    X, y = build_features(daily)
    split = X.index.max() - pd.DateOffset(years=1)
    X_train, X_test = X[X.index <= split], X[X.index > split]
    y_train, y_test = y[X.index <= split], y[X.index > split]
    print(f"\nXGBoost: {len(X_train):,} training days, {len(X_test):,} test days "
          f"({len(X.columns)} features)")

    model = XGBRegressor(n_estimators=500, learning_rate=0.03, max_depth=4,
                         subsample=0.8, colsample_bytree=0.8,
                         random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    baseline = X_test["temp_lag1"]  # "tomorrow = today" benchmark
    metrics = {
        "mae": mean_absolute_error(y_test, pred),
        "rmse": rmse(y_test, pred),
        "r2": r2_score(y_test, pred),
        "baseline_mae": mean_absolute_error(y_test, baseline),
    }
    print(f"XGBoost test results: MAE = {metrics['mae']:.2f} °C, "
          f"RMSE = {metrics['rmse']:.2f} °C, R² = {metrics['r2']:.3f}")
    print(f"Naive benchmark (repeat yesterday): MAE = {metrics['baseline_mae']:.2f} °C")

    plt.figure(figsize=(11, 4.5))
    plt.plot(y_test.index, y_test.values, label="Actual", color="black")
    plt.plot(y_test.index, pred, label="XGBoost prediction", color="tab:orange")
    plt.title("Daily temperature: actual vs predicted (test year)")
    plt.ylabel("Temperature (°C)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / "fig8_xgboost_predictions.png", dpi=150)
    plt.close()

    # SHAP
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    shap.summary_plot(shap_values, X_test, show=False)
    plt.title("SHAP summary: how each feature pushes the prediction")
    plt.tight_layout()
    plt.savefig(RESULTS / "fig6_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    importance = pd.DataFrame({
        "feature": X_test.columns,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0).astype(float),
    }).sort_values("mean_abs_shap", ascending=False)
    importance["share_%"] = (importance["mean_abs_shap"] /
                             importance["mean_abs_shap"].sum() * 100).round(1)
    importance["mean_abs_shap"] = importance["mean_abs_shap"].round(4)
    importance.to_csv(RESULTS / "shap_importance.csv", index=False)
    print("\nSHAP feature importance (exact weights):")
    print(importance.to_string(index=False))

    top = importance.head(10).iloc[::-1]
    plt.figure(figsize=(9, 5))
    plt.barh(top["feature"], top["mean_abs_shap"], color="tab:purple")
    plt.xlabel("Mean |SHAP value| (average effect on predicted °C)")
    plt.title("Top 10 features by SHAP importance")
    plt.tight_layout()
    plt.savefig(RESULTS / "fig7_shap_importance.png", dpi=150)
    plt.close()
    return metrics, importance


# ---------- RUN ----------
def main():
    raw = load_data()
    daily = make_daily(raw)
    monthly = make_monthly_temperature(daily)

    plt.figure(figsize=(11, 4.5))
    plt.plot(daily.index, daily["temp"], lw=0.6, alpha=0.6, label="Daily mean")
    plt.plot(daily["temp"].rolling(30).mean(), color="tab:red", label="30-day average")
    plt.title("Jena daily mean temperature, 2009 to 2016")
    plt.ylabel("Temperature (°C)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / "fig1_daily_temperature.png", dpi=150)
    plt.close()

    d = stationarity_analysis(monthly)
    sarima = sarima_forecasting(monthly, d)
    xgb_metrics, importance = shap_analysis(daily)

    print("\n" + "=" * 60)
    print("KEY RESULTS")
    print("=" * 60)
    print(f"SARIMA{sarima['order']}x{sarima['seasonal']}: MAE {sarima['mae']:.2f} °C, "
          f"RMSE {sarima['rmse']:.2f} °C, {sarima['coverage']:.0%} of actual months inside the 95% band")
    print(f"XGBoost: MAE {xgb_metrics['mae']:.2f} °C, R² {xgb_metrics['r2']:.3f} "
          f"(naive benchmark MAE {xgb_metrics['baseline_mae']:.2f} °C)")
    print(f"Top SHAP feature: {importance.iloc[0]['feature']} "
          f"({importance.iloc[0]['share_%']}% of total importance)")
    print(f"\nAll charts and tables are saved in: {RESULTS}")


if __name__ == "__main__":
    main()