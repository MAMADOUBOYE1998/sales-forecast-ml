"""Generate forecasts for future months using a trained model."""

import pandas as pd
import numpy as np
import xgboost as xgb

from src.generate_data import PRODUCTS
from src.preprocess import add_time_features


def build_future_frame(last_df: pd.DataFrame, horizon: int = 3) -> pd.DataFrame:
    """
    Build a feature DataFrame for future months to forecast.

    Args:
        last_df: the historical feature DataFrame (used for lag extraction)
        horizon: number of months ahead to predict

    Returns:
        DataFrame with features for future months (lag values carried forward iteratively)
    """
    last_date = last_df["date"].max()
    future_dates = pd.date_range(
        start=last_date + pd.DateOffset(months=1),
        periods=horizon,
        freq="MS",
    )
    lags = [c for c in last_df.columns if c.startswith("lag_")]
    lag_nums = sorted(int(c.split("_")[1]) for c in lags)

    rows = []
    history = last_df.copy()

    for future_date in future_dates:
        for product in PRODUCTS:
            prod_hist = history[history["product"] == product].sort_values("date")
            row = {"date": future_date, "product": product}

            for lag in lag_nums:
                if len(prod_hist) >= lag:
                    row[f"lag_{lag}"] = prod_hist["revenue"].iloc[-lag]
                else:
                    row[f"lag_{lag}"] = np.nan

            for col in last_df.columns:
                if col.startswith("rolling_"):
                    row[col] = prod_hist[col].iloc[-1] if len(prod_hist) > 0 else np.nan

            row["product_encoded"] = last_df.loc[
                last_df["product"] == product, "product_encoded"
            ].iloc[0]
            rows.append(row)

        history = pd.concat([history,
                              pd.DataFrame(rows[-len(PRODUCTS):])], ignore_index=True)

    future = pd.DataFrame(rows)
    future = add_time_features(future)
    return future


def predict_future(model: xgb.XGBRegressor, future_df: pd.DataFrame,
                   feature_cols: list) -> pd.DataFrame:
    """Run inference and return a tidy predictions DataFrame."""
    available_cols = [c for c in feature_cols if c in future_df.columns]
    future_df = future_df.dropna(subset=available_cols).copy()
    future_df["predicted_revenue"] = model.predict(future_df[available_cols]).round(2)
    return future_df[["date", "product", "predicted_revenue"]]
