# 🌡️ Time-Series Forecasting & Model Interpretability

Can we predict the weather months ahead, and can we explain *why* a model predicts what it does? This project forecasts temperature using eight years of real weather station data, then opens up the model to show exactly which factors drive its predictions.

I built this during my Data Science internship at **Progree**.

---

## 📦 The Data

**Jena Climate 2009 to 2016**, recorded by the Max Planck Institute for Biogeochemistry in Jena, Germany. It has 14 weather measurements (temperature, pressure, humidity, wind and more) taken **every 10 minutes**, which is over 420,000 readings.

The file is too large for GitHub, so it isn't included. Download it here and place it in this folder:
[jena_climate_2009_2016.csv.zip](https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip) (extract it after downloading)

## 🔍 Approach

The project uses two complementary models, because each is good at something different.

**1. Forecasting with SARIMA (monthly temperature)**
- Averaged the readings into monthly temperatures (96 months).
- **Stationarity testing:** ran the Augmented Dickey-Fuller test on the original series, the first difference, the seasonal difference (12-month lag) and both combined, then chose the differencing from the results.
- Read the ACF and PACF plots, then searched through SARIMA settings and picked the one with the lowest AIC.
- **Validated honestly:** trained on 2009 to 2015, forecast 2016, and compared with what actually happened.
- Refit on all the data and forecast the next 12 months with **95% confidence intervals**.

**2. Explaining with XGBoost + SHAP (daily temperature)**
- Built a daily dataset and trained XGBoost to predict each day's temperature from the previous days' weather: temperature lags, pressure, humidity, wind and time of year.
- Used **SHAP** to measure the exact contribution of every feature, both overall and for individual predictions.
- Compared the model against a naive benchmark ("tomorrow will be the same as today") to check it adds real value.

## 📈 Results

Everything is saved in the `results/` folder when you run the script.

### The data and its patterns
![Daily temperature](results/fig1_daily_temperature.png)

### Making the series stationary
![Stationarity](results/fig2_stationarity.png)

Test results are in `results/stationarity_tests.csv`.

### SARIMA: validation and forecast
![SARIMA validation](results/fig4_sarima_validation.png)
![SARIMA forecast](results/fig5_sarima_forecast.png)

The forecast values with their confidence intervals are in `results/sarima_forecast.csv`.

### What drives the predictions (SHAP)
![SHAP summary](results/fig6_shap_summary.png)
![SHAP importance](results/fig7_shap_importance.png)

The exact importance weights for every feature are in `results/shap_importance.csv`.

## 🧠 Design Choices

- **Cleaned the sensor errors.** The wind columns use `-9999` as an error code, so those were treated as missing data.
- **Handled wind direction properly.** Averaging angles gives nonsense (the average of 350° and 10° is not 180°), so wind direction was converted into two wind components.
- **Removed redundant columns.** Some variables are direct calculations from temperature and humidity, so keeping them would let the model "cheat".
- **No data leakage.** The XGBoost model only sees weather from *before* the day it predicts.
- **Time-ordered testing.** The test period is always the final year. The data is never shuffled, because that would leak the future into training.
- **Correlated features share credit.** Humidity-related columns carry overlapping information, so SHAP splits their importance between them. Read those scores as a group.

## 🚀 How to Run

```bash
pip install pandas numpy matplotlib statsmodels xgboost shap scikit-learn
python time_series_forecasting.py
```

Put the Jena Climate CSV in the same folder first. The script finds it automatically. It takes a few minutes, and the SARIMA search is the slowest part.

## 📁 What's Inside

```
task4_time_series_forecasting/
├── time_series_forecasting.py   # full pipeline
├── results/
│   ├── fig1 to fig8 (.png)      # all charts
│   ├── stationarity_tests.csv
│   ├── sarima_forecast.csv
│   └── shap_importance.csv
└── README.md
```

## 🧰 Tech Stack

Python · pandas · NumPy · statsmodels (SARIMA) · XGBoost · SHAP · scikit-learn · Matplotlib

## 📚 Data Credit

Jena Climate dataset, recorded by the Max Planck Institute for Biogeochemistry, Jena, Germany.