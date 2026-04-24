# modules/tuner.py
import itertools
import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error


PARAM_GRID = {
    "changepoint_prior_scale" : [0.01, 0.05, 0.1, 0.3, 0.5],
    "seasonality_prior_scale" : [0.01, 0.1, 1.0, 10.0],
    "seasonality_mode"        : ["additive", "multiplicative"],
    "changepoint_range"       : [0.8, 0.9, 0.95],
}


def full_grid_search(df: pd.DataFrame, use_log: bool = True, recent_years: int = 3):
    """
    Full grid search over Prophet hyperparameters.
    Uses log transform + recent data only for better results.
    """
    # Use recent data only
    cutoff = df["Date"].max() - pd.DateOffset(years=recent_years)
    df_recent = df[df["Date"] >= cutoff].reset_index(drop=True)

    prophet_df = df_recent.rename(columns={"Date": "ds", "Price": "y"}).copy()

    if use_log:
        prophet_df["y"] = np.log(prophet_df["y"])

    test_size = 90
    train_df  = prophet_df.iloc[:-test_size].copy()
    test_df   = prophet_df.iloc[-test_size:].copy()

    keys   = list(PARAM_GRID.keys())
    values = list(PARAM_GRID.values())
    combos = list(itertools.product(*values))

    results = []

    print(f"Testing {len(combos)} combinations on last {recent_years} years...")
    print(f"{'CPS':<6} {'SPS':<6} {'Mode':<14} {'CPR':<6} {'MAE':>12} {'RMSE':>12}")
    print("-" * 60)

    for combo in combos:
        params = dict(zip(keys, combo))

        try:
            model = Prophet(
                changepoint_prior_scale  = params["changepoint_prior_scale"],
                seasonality_prior_scale  = params["seasonality_prior_scale"],
                seasonality_mode         = params["seasonality_mode"],
                changepoint_range        = params["changepoint_range"],
                yearly_seasonality       = True,
                weekly_seasonality       = True,
                daily_seasonality        = False,
            )
            model.add_seasonality(
                name="monthly", period=30.5,
                fourier_order=10, mode=params["seasonality_mode"]
            )
            model.add_country_holidays(country_name="US")
            model.fit(train_df)

            future   = model.make_future_dataframe(periods=test_size)
            forecast = model.predict(future)
            preds    = forecast.iloc[-test_size:]["yhat"].values
            actuals  = test_df["y"].values

            if use_log:
                preds   = np.exp(preds)
                actuals = np.exp(actuals)

            mae  = mean_absolute_error(actuals, preds)
            rmse = np.sqrt(mean_squared_error(actuals, preds))

            results.append({**params, "MAE": round(mae, 2), "RMSE": round(rmse, 2)})

            print(
                f"{params['changepoint_prior_scale']:<6} "
                f"{params['seasonality_prior_scale']:<6} "
                f"{params['seasonality_mode']:<14} "
                f"{params['changepoint_range']:<6} "
                f"${mae:>10,.0f} ${rmse:>10,.0f}"
            )

        except Exception as e:
            print(f"Failed: {params} → {e}")

    results_df = pd.DataFrame(results).sort_values("MAE")
    best       = results_df.iloc[0]

    print(f"\n{'='*60}")
    print(f"Best combination:")
    for k, v in best.items():
        print(f"  {k:<28} = {v}")

    results_df.to_csv("tuning_results.csv", index=False)
    print("\nFull results saved to tuning_results.csv")

    return best, results_df