# Japan's Aging Population vs Healthcare Capacity — Trend Analysis & Forecast

Analyzing how Japan's aging population (65+ years) relates to healthcare 
capacity — hospital beds, health expenditure, life expectancy — using real 
data from the World Bank Open Data API, and forecasting the trend with two 
models.

## Data
World Bank Open Data API (1990–2024), Japan-specific indicators:
population 65+ (%), life expectancy, health expenditure (% GDP and per 
capita), hospital beds per 1,000 people.

## Key finding
As of 2024, **29.78%** of Japan's population is 65+, up from ~12% in 1990 — 
one of the fastest-aging trends globally, alongside rising health 
expenditure (~11-12% of GDP).

## Models compared
| Model | MAE | RMSE |
|---|---|---|
| Linear Regression | 0.785 | 0.991 |
| LSTM | 1.701 | 1.806 |

Linear Regression outperformed the LSTM here — with only 35 yearly data 
points, a deep learning model doesn't have enough data to out-learn a 
simple trend line, and Japan's aging curve is close to linear over this 
period. A good reminder that model complexity should match data size.

## Files
- `01_fetch_data.py` — pulls the data from World Bank's API
- `02_eda_and_forecast.py` — EDA, plots, and both forecasting models
- `japan_aging_health_data.csv` — the fetched dataset
- `japan_overview_trends.png` — trend visualizations

## How to run
```bash
pip install requests pandas numpy matplotlib scikit-learn tensorflow
python 01_fetch_data.py
python 02_eda_and_forecast.py
```
