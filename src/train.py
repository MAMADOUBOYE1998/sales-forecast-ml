"""Train XGBoost forecaster with walk-forward validation."""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.generate_data import generate_sales_data
from src.preprocess import add_time_features, add_lag_features, get_feature_cols


def walk_forward_validate(df_feat: pd.DataFrame, feature_cols: list,
                          target: str = "revenue",
                          n_test_months: int = 12,
                          xgb_params: dict = None) -> tuple:
    """
    Walk-forward cross-validation (expanding window).

    Uses all data before the test start as training, evaluates on
    n_test_months sequential months. Mimics real production conditions
    with no look-ahead bias.

    Returns:
        (predictions_df, metrics_dict)
    """
    if xgb_params is None:
        xgb_params = {
            "n_estimators": 300,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "n_jobs": -1,
        }

    dates = sorted(df_feat["date"].unique())
    cutoff_idx = len(dates) - n_test_months

    preds_list = []

    for i in range(n_test_months):
        train_dates = dates[:cutoff_idx + i]
        test_date = dates[cutoff_idx + i]

        train = df_feat[df_feat["date"].isin(train_dates)]
        test = df_feat[df_feat["date"] == test_date]

        model = xgb.XGBRegressor(**xgb_params)
        model.fit(train[feature_cols], train[target])

        preds = model.predict(test[feature_cols])
        test = test.copy()
        test["predicted"] = preds
        preds_list.append(test[["date", "product", "revenue", "predicted"]])

    results = pd.concat(preds_list, ignore_index=True)

    mae = mean_absolute_error(results["revenue"], results["predicted"])
    rmse = np.sqrt(mean_squared_error(results["revenue"], results["predicted"]))
    mape = (np.abs((results["revenue"] - results["predicted"]) / results["revenue"])).mean() * 100

    metrics = {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE_%": round(mape, 2)}
    return results, metrics


def train_final_model(df_feat: pd.DataFrame, feature_cols: list,
                      target: str = "revenue") -> xgb.XGBRegressor:
    """Train on full dataset for production use."""
    model = xgb.XGBRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1,
    )
    model.fit(df_feat[feature_cols], df_feat[target])
    return model


if __name__ == "__main__":
    df = generate_sales_data(n_years=4)
    df = add_time_features(df)
    df_feat, label_enc = add_lag_features(df)
    feature_cols = get_feature_cols(df_feat)

    print(f"Features: {feature_cols}")
    print(f"Training rows: {len(df_feat)}")

    results, metrics = walk_forward_validate(df_feat, feature_cols, n_test_months=12)
    print("\nWalk-forward validation metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    per_product = (
        results.groupby("product")
        .apply(lambda g: pd.Series({
            "MAE": mean_absolute_error(g["revenue"], g["predicted"]),
            "MAPE_%": (np.abs((g["revenue"] - g["predicted"]) / g["revenue"])).mean() * 100,
        }))
        .round(2)
    )
    print("\nPer-product metrics:")
    print(per_product)
