"""Preprocessing and lag feature engineering for time series sales data."""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar features to a DataFrame with a 'date' column."""
    df = df.copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    return df


def add_lag_features(df: pd.DataFrame, lags: list = None,
                     rolling_windows: list = None) -> pd.DataFrame:
    """
    Add lag and rolling features per product.

    Lags and rolling stats are computed within each product group to avoid
    cross-product data leakage.

    Args:
        df: DataFrame with columns [date, product, revenue] sorted by product, date
        lags: list of lag periods in months (default [1, 2, 3, 6])
        rolling_windows: list of window sizes for rolling mean/std (default [3, 6])
    """
    if lags is None:
        lags = [1, 2, 3, 6]
    if rolling_windows is None:
        rolling_windows = [3, 6]

    df = df.sort_values(["product", "date"]).copy()

    for lag in lags:
        df[f"lag_{lag}"] = df.groupby("product")["revenue"].shift(lag)

    for w in rolling_windows:
        df[f"rolling_mean_{w}"] = (
            df.groupby("product")["revenue"]
            .transform(lambda x: x.shift(1).rolling(w).mean())
        )
        df[f"rolling_std_{w}"] = (
            df.groupby("product")["revenue"]
            .transform(lambda x: x.shift(1).rolling(w).std())
        )

    le = LabelEncoder()
    df["product_encoded"] = le.fit_transform(df["product"])

    df = df.dropna().reset_index(drop=True)
    df = df.sort_values(["product", "date"]).reset_index(drop=True)
    return df, le


def get_feature_cols(df: pd.DataFrame) -> list:
    """Return the list of feature columns (exclude target and meta columns)."""
    exclude = {"date", "product", "revenue"}
    return [c for c in df.columns if c not in exclude]
