import pandas as pd
import numpy as np


def load_btc_data(file_path: str, price_col: str = "Close") -> pd.DataFrame:
    df = pd.read_csv(file_path)

    date_column = _find_date_column(df)
    if date_column is None:
        raise ValueError(
            "No date column found in the file. It must be named: Date, Timestamp, date, or timestamp"
        )

    df[date_column] = _parse_date_column(df[date_column])

    if price_col not in df.columns:
        available = [c for c in df.columns if c != date_column]
        raise ValueError(
            f"Column '{price_col}' not found in the file.\n"
            f"Available columns: {available}"
        )

    df = df[[date_column, price_col]].copy()
    df.columns = ["Date", "Price"]

    missing_count = df["Price"].isna().sum()
    if missing_count > 0:
        print(f"Warning: {missing_count} missing values — will be filled using forward fill")
        df["Price"] = df["Price"].ffill()

    df = df.sort_values("Date").reset_index(drop=True)

    duplicates = df["Date"].duplicated().sum()
    if duplicates > 0:
        print(f"Warning: {duplicates} duplicate dates — they will be removed")
        df = df.drop_duplicates(subset="Date").reset_index(drop=True)

    if not df["Date"].is_monotonic_increasing:
        raise ValueError("Data is not sorted chronologically even after sorting")

    print("Data loaded successfully!")
    print(f"  Number of records : {len(df)}")
    print(f"  From date         : {df['Date'].min().date()}")
    print(f"  To date           : {df['Date'].max().date()}")

    return df


def _find_date_column(df: pd.DataFrame) -> str | None:
    possible_names = ["Date", "date", "Timestamp", "timestamp", "TIME", "time"]
    for name in possible_names:
        if name in df.columns:
            return name
    return None


def _parse_date_column(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        sample = series.dropna().iloc[0]
        if sample > 1e12:
            return pd.to_datetime(series, unit="ms")
        else:
            return pd.to_datetime(series, unit="s")

    return pd.to_datetime(series, infer_datetime_format=True)


def get_summary(df: pd.DataFrame) -> dict:
    return {
        "Number of days": len(df),
        "Start date": str(df["Date"].min().date()),
        "End date": str(df["Date"].max().date()),
        "Highest price": f"${df['Price'].max():,.2f}",
        "Lowest price": f"${df['Price'].min():,.2f}",
        "Average price": f"${df['Price'].mean():,.2f}",
    }


def resample_to_daily(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert minute-level data to daily data.
    Takes the last closing price of each day.
    """
    df = df.set_index("Date")
    df_daily = df["Price"].resample("D").last()
    df_daily = df_daily.dropna()
    df_daily = df_daily.reset_index()
    df_daily.columns = ["Date", "Price"]

    print(f"Resampled to daily data!")
    print(f"  Number of days: {len(df_daily)}")
    print(f"  From: {df_daily['Date'].min().date()}")
    print(f"  To:   {df_daily['Date'].max().date()}")

    return df_daily