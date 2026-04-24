import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def _calc_metrics(actuals: np.ndarray, preds: np.ndarray) -> dict:
    mae  = mean_absolute_error(actuals, preds)
    rmse = np.sqrt(mean_squared_error(actuals, preds))
    return {
        "MAE ($)" : round(mae, 2),
        "RMSE ($)": round(rmse, 2),
    }


def forecast_prophet(df: pd.DataFrame, horizon: int = 30, interval_width: float = 0.95):
    from prophet import Prophet

    cutoff    = df["Date"].max() - pd.DateOffset(years=6)
    df_recent = df[df["Date"] >= cutoff].reset_index(drop=True)

    prophet_df = df_recent.rename(columns={"Date": "ds", "Price": "y"}).copy()
    prophet_df["y"] = np.log(prophet_df["y"])

    test_size = 200
    train_df  = prophet_df.iloc[:-test_size].copy()
    test_df   = prophet_df.iloc[-test_size:].copy()

    def build_model():
        m = Prophet(
            interval_width          = interval_width,
            changepoint_prior_scale = 0.6,
            seasonality_prior_scale = 10.0,
            seasonality_mode        = "multiplicative",
            changepoint_range       = 0.95,
            yearly_seasonality      = True,
            weekly_seasonality      = True,
            daily_seasonality       = False,
        )
        m.add_seasonality(name="monthly", period=30.5, fourier_order=10, mode="additive")
        m.add_country_holidays(country_name="US")
        return m

    # Backtest metrics
    m1      = build_model()
    m1.fit(train_df)
    fut1    = m1.make_future_dataframe(periods=test_size)
    fc1     = m1.predict(fut1)
    preds   = np.exp(fc1.iloc[-test_size:]["yhat"].values)
    actuals = np.exp(test_df["y"].values)
    metrics = _calc_metrics(actuals, preds)

    # Full model on all recent data
    m2   = build_model()
    m2.fit(prophet_df)

    # Historical fitted values (forecast vs actual)
    hist_forecast = m2.predict(prophet_df[["ds"]])
    hist_df = pd.DataFrame({
        "Date"     : prophet_df["ds"].values,
        "Actual"   : np.exp(prophet_df["y"].values),
        "Fitted"   : np.exp(hist_forecast["yhat"].values),
        "Lower"    : np.exp(hist_forecast["yhat_lower"].values),
        "Upper"    : np.exp(hist_forecast["yhat_upper"].values),
    })

    # Future forecast
    fut2 = m2.make_future_dataframe(periods=horizon)
    fc2  = m2.predict(fut2)

    future_only = fc2[fc2["ds"] > prophet_df["ds"].max()].copy()
    future_df = pd.DataFrame({
        "Date"     : future_only["ds"].values,
        "Predicted": np.exp(future_only["yhat"].values),
        "Lower"    : np.exp(future_only["yhat_lower"].values),
        "Upper"    : np.exp(future_only["yhat_upper"].values),
    })

    return hist_df, future_df, metrics



# ======================================================================

# =====================================================================



def forecast_arima(df: pd.DataFrame, horizon: int = 30, interval_width: float = 0.95):
    import pmdarima as pm

    cutoff    = df["Date"].max() - pd.DateOffset(years=12)
    df_recent = df[df["Date"] >= cutoff].reset_index(drop=True)

    prices_log = np.log(df_recent["Price"].values)
    dates      = df_recent["Date"].values

    test_size  = 90
    train_data = prices_log[:-test_size]
    test_data  = prices_log[-test_size:]

    # Backtest
    m1 = pm.auto_arima(
        train_data, seasonal=False, stepwise=True,
        suppress_warnings=True, error_action="ignore",
        max_p=5, max_q=5,
    )
    preds_log, _ = m1.predict(n_periods=test_size, return_conf_int=True)
    metrics      = _calc_metrics(np.exp(test_data), np.exp(preds_log))

    # Full model
    m2 = pm.auto_arima(
        prices_log, seasonal=False, stepwise=True,
        suppress_warnings=True, error_action="ignore",
        max_p=5, max_q=5,
    )

    # Historical fitted
    fitted_log = m2.predict_in_sample()
    hist_df = pd.DataFrame({
        "Date"  : dates[:len(fitted_log)],
        "Actual": np.exp(prices_log[:len(fitted_log)]),
        "Fitted": np.exp(fitted_log),
    })

    # Future forecast
    alpha          = 1 - interval_width
    preds_log, conf = m2.predict(n_periods=horizon, return_conf_int=True, alpha=alpha)
    last_date      = df_recent["Date"].iloc[-1]
    future_dates   = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon)

    future_df = pd.DataFrame({
        "Date"     : future_dates,
        "Predicted": np.exp(preds_log),
        "Lower"    : np.exp(conf[:, 0]),
        "Upper"    : np.exp(conf[:, 1]),
    })

    return hist_df, future_df, metrics

# ================================================

# ===============================================



def forecast_xgboost(df: pd.DataFrame, horizon: int = 30, interval_width: float = 0.95):
    """
    XGBoost forecaster with lag features + technical indicators.
    Produces zigzag-like forecast that mirrors real BTC movement.
    """
    from xgboost import XGBRegressor
    from sklearn.preprocessing import MinMaxScaler

    # Recent 3 years
    cutoff    = df["Date"].max() - pd.DateOffset(years=3)
    df_recent = df[df["Date"] >= cutoff].reset_index(drop=True).copy()

    def build_features(d: pd.DataFrame) -> pd.DataFrame:
        d = d.copy()
        p = d["Price"]

        # Lag features — yesterday, 3d, 7d, 14d, 21d, 30d
        for lag in [1, 3, 7, 14, 21, 30]:
            d[f"lag_{lag}"] = p.shift(lag)

        # Rolling stats
        for w in [7, 14, 30]:
            d[f"roll_mean_{w}"] = p.shift(1).rolling(w).mean()
            d[f"roll_std_{w}"]  = p.shift(1).rolling(w).std()

        # Technical indicators
        d["ema_12"]   = p.shift(1).ewm(span=12, adjust=False).mean()
        d["ema_26"]   = p.shift(1).ewm(span=26, adjust=False).mean()
        d["macd"]     = d["ema_12"] - d["ema_26"]

        # RSI
        delta     = p.shift(1).diff()
        gain      = delta.clip(lower=0).rolling(14).mean()
        loss      = (-delta.clip(upper=0)).rolling(14).mean()
        rs        = gain / (loss + 1e-9)
        d["rsi"]  = 100 - (100 / (1 + rs))

        # Price momentum
        d["momentum_7"]  = p.shift(1) / p.shift(8)  - 1
        d["momentum_30"] = p.shift(1) / p.shift(31) - 1

        # Time features
        d["day_of_week"]  = d["Date"].dt.dayofweek
        d["day_of_month"] = d["Date"].dt.day
        d["month"]        = d["Date"].dt.month

        return d

    df_feat = build_features(df_recent).dropna().reset_index(drop=True)

    feature_cols = [c for c in df_feat.columns if c not in ["Date", "Price"]]
    X = df_feat[feature_cols].values
    y = np.log(df_feat["Price"].values)

    # Train / test split
    test_size  = 90
    X_train, X_test = X[:-test_size], X[-test_size:]
    y_train, y_test = y[:-test_size], y[-test_size:]

    scaler  = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    model = XGBRegressor(
        n_estimators      = 500,
        learning_rate     = 0.03,
        max_depth         = 5,
        subsample         = 0.8,
        colsample_bytree  = 0.8,
        reg_alpha         = 0.1,
        reg_lambda        = 1.0,
        random_state      = 42,
        verbosity         = 0,
    )
    model.fit(X_train, y_train)

    # Backtest
    test_preds  = np.exp(model.predict(X_test))
    test_actuals = np.exp(y_test)
    metrics     = _calc_metrics(test_actuals, test_preds)

    # Historical fitted (test window only for display)
    test_dates = df_feat["Date"].values[-test_size:]
    hist_df = pd.DataFrame({
        "Date"  : test_dates,
        "Actual": test_actuals,
        "Fitted": test_preds,
    })

    # Future forecast — recursive with feature update
    last_known  = df_recent.copy()
    future_preds = []
    future_dates = []

    for i in range(horizon):
        feat_df  = build_features(last_known)
        last_row = feat_df[feature_cols].iloc[[-1]]
        last_row_scaled = scaler.transform(last_row.values)
        pred_log = model.predict(last_row_scaled)[0]
        pred     = np.exp(pred_log)

        future_preds.append(pred)
        next_date = last_known["Date"].iloc[-1] + pd.Timedelta(days=1)
        future_dates.append(next_date)

        new_row = pd.DataFrame({"Date": [next_date], "Price": [pred]})
        last_known = pd.concat([last_known, new_row], ignore_index=True)

    future_preds = np.array(future_preds)

    # Confidence interval from test error std
    error_std = np.std(test_actuals - test_preds)
    z         = 1.96 if interval_width >= 0.95 else 1.28
    future_df = pd.DataFrame({
        "Date"     : future_dates,
        "Predicted": future_preds,
        "Lower"    : np.maximum(future_preds - z * error_std, 0),
        "Upper"    : future_preds + z * error_std,
    })

    return hist_df, future_df, metrics