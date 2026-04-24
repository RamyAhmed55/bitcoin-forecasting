# Bitcoin Price Forecasting Portal

An interactive web application for Bitcoin time-series analysis and price forecasting, built with Streamlit and Plotly.

---

## Overview

This project was built as part of a practical AI Engineering curriculum. It allows users to upload a Kaggle-format BTC historical CSV and perform:

- Full historical price analysis with technical indicators
- Seasonal decomposition and monthly returns heatmap
- Price forecasting using Prophet, ARIMA, and LSTM
- Backtest evaluation with MAE and RMSE metrics
- Interactive multi-step results viewer

---


## Project Structure

```
bitcoin_forecasting/
│
├── modules/
│   ├── __init__.py
│   ├── data_loader.py       # CSV parsing, resampling, validation
│   ├── forecaster.py        # Prophet, ARIMA, XGBoost models
│   ├── metrics.py           # MAE, RMSE, MAPE calculations
│   ├── visualizer.py        # Plotly chart functions
│   └── tuner.py             # Hyperparameter grid search
│
├── data/
│   └── btc_daily.csv        # Pre-resampled daily data (not tracked by git)
│
├── .streamlit/
│   └── config.toml          # Streamlit theme and server config
│
├── app.py                   # Main Streamlit application
├── requirements.txt
└── README.md
```

---

## Dataset

This project uses the **Bitcoin Historical Data** dataset from Kaggle:

- Link: https://www.kaggle.com/datasets/mczielinski/bitcoin-historical-data
- Format: minute-level OHLCV data from 2012 to present
- The app automatically resamples minute-level data to daily frequency on upload

---

### 3. Download the dataset

The data folder already exists in the repo but is empty.
You need to download the BTC dataset manually from Kaggle:

Link: https://www.kaggle.com/datasets/mczielinski/bitcoin-historical-data

After download, place the CSV file inside the data/ folder like this:

data/
└── btcusd_1-min_data.csv

The app accepts both minute-level and daily CSV files.
It resamples automatically on upload — no extra steps needed.

### 4. Run the application

streamlit run app.py

---


## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/bitcoin-forecasting.git
cd bitcoin-forecasting
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> Note: Prophet requires cmdstanpy and will compile Stan models on first run. This is normal and takes 1-2 minutes.

> Note: TensorFlow installation may take a few minutes depending on your connection.

### 4. Run the application

```bash
streamlit run app.py
```

The app will open automatically at http://localhost:8501

### 5. Upload data

Upload any Kaggle-format BTC CSV file from the upload screen. The app supports both minute-level and daily CSV files up to 900MB.

---

## Models

### XGBoost (Recommended)
A gradient boosting model that uses lag features and technical indicators
to capture BTC's zigzag price movements.

Features used:
- Lag prices: 1, 3, 7, 14, 21, 30 days
- Rolling mean and std: 7, 14, 30 days
- EMA 12 and EMA 26
- MACD (EMA12 - EMA26)
- RSI (14-day)
- Price momentum: 7-day and 30-day
- Time features: day of week, day of month, month

How it handles crypto volatility:
Log transform is applied before training. The model is trained on the
most recent 3 years only. Recursive forecasting rolls forward one day
at a time using updated lag features, producing realistic zigzag
predictions instead of a flat trend line.

Tuned parameters: n_estimators=500, learning_rate=0.03, max_depth=5,
subsample=0.8, colsample_bytree=0.8.




### Prophet
Developed by Meta, Prophet is designed for time-series data with strong seasonal patterns. It handles missing data and outliers well.

How it handles crypto volatility:
Raw BTC prices span from $5 in 2012 to over $100,000 in 2024, making direct modeling unreliable. This implementation applies a log transform before training, which compresses the exponential price scale into a linear one. The model is also trained on the most recent 3 years only, focusing on current market behavior. Tuned hyperparameters: changepoint_prior_scale=0.3, seasonality_prior_scale=10.0, seasonality_mode=additive, changepoint_range=0.95.

### ARIMA
A classical statistical model that captures autocorrelation in time series. Uses pmdarima auto_arima to automatically select optimal p, d, q parameters. Applied with log transform and trained on the most recent 3 years.

Limitation: ARIMA assumes linear relationships and struggles with sudden market shocks, making it less reliable for long forecast horizons in crypto markets.


---

## Evaluation

All models are evaluated on a held-out test set using:

| Metric | Description |
|--------|-------------|
| MAE    | Mean Absolute Error in USD |
| RMSE   | Root Mean Squared Error in USD |

Lower values indicate better performance. Prophet with tuned hyperparameters achieves approximately MAE ~ $6,000 on recent BTC data.

---

## Requirements

- Python 3.10 or higher
- No GPU required — all models run on CPU
- Minimum 8GB RAM recommended for minute-level CSV parsing

---

## Notes

- The data/ folder is excluded from version control. Download the dataset from Kaggle separately.
- The tuner.py module can be used independently to run hyperparameter grid search.
- Forecasts are probabilistic estimates, not financial advice.
