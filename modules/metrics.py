import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def calculate_metrics(actuals: np.ndarray, predictions: np.ndarray) -> dict:
    """
    Calculate MAE and RMSE in USD terms.
    Used for backtesting evaluation.
    """
    mae  = mean_absolute_error(actuals, predictions)
    rmse = np.sqrt(mean_squared_error(actuals, predictions))
    mape = np.mean(np.abs((actuals - predictions) / actuals)) * 100

    return {
        "MAE ($)" : round(mae, 2),
        "RMSE ($)": round(rmse, 2),
        "MAPE (%)": round(mape, 2),
    }


def backtest_summary(df: pd.DataFrame, forecast_df: pd.DataFrame, model_name: str) -> dict:
    """
    Compare actual vs predicted on the overlapping date range.
    Returns a clean summary dict for display in Streamlit.
    """
    merged = pd.merge(
        df.rename(columns={"Price": "Actual"}),
        forecast_df[["Date", "Predicted"]],
        on="Date",
        how="inner",
    )

    if merged.empty:
        raise ValueError("No overlapping dates between actual and forecast data.")

    metrics = calculate_metrics(
        merged["Actual"].values,
        merged["Predicted"].values,
    )

    return {
        "Model"           : model_name,
        "Test samples"    : len(merged),
        **metrics,
    }