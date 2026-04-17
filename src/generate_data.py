"""Generate synthetic B2B sales data with trend, seasonality and noise."""

import numpy as np
import pandas as pd

PRODUCTS = ["Software Licenses", "Consulting Services", "Hardware", "Support Contracts", "Training"]


def generate_sales_data(n_years: int = 4, seed: int = 42) -> pd.DataFrame:
    """
    Generate monthly B2B sales data for multiple product lines.

    Each product has:
    - A base revenue level
    - A linear growth trend
    - Seasonal pattern (higher Q1/Q4 for software, higher Q2/Q3 for consulting)
    - Random noise (lognormal)

    Returns a long-format DataFrame with columns:
        date, product, revenue
    """
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2020-01-01")
    dates = pd.date_range(start, periods=n_years * 12, freq="MS")

    product_params = {
        "Software Licenses":   {"base": 80_000, "growth": 0.008, "season": [1.2, 0.9, 0.85, 0.9, 0.9, 0.85, 0.85, 0.9, 0.95, 1.0, 1.1, 1.5]},
        "Consulting Services": {"base": 120_000, "growth": 0.006, "season": [0.8, 0.9, 1.1, 1.2, 1.2, 1.1, 1.0, 1.0, 1.1, 1.0, 0.9, 0.7]},
        "Hardware":            {"base": 50_000, "growth": 0.004, "season": [0.9, 0.9, 1.0, 1.0, 1.0, 0.9, 0.9, 1.0, 1.0, 1.1, 1.2, 1.1]},
        "Support Contracts":   {"base": 30_000, "growth": 0.010, "season": [1.0] * 12},
        "Training":            {"base": 15_000, "growth": 0.005, "season": [0.7, 1.0, 1.1, 1.2, 1.1, 0.9, 0.8, 0.8, 1.1, 1.1, 1.0, 0.8]},
    }

    rows = []
    for product, params in product_params.items():
        for t, date in enumerate(dates):
            trend = params["base"] * (1 + params["growth"]) ** t
            seasonal = params["season"][date.month - 1]
            noise = rng.lognormal(mean=0, sigma=0.08)
            revenue = trend * seasonal * noise
            rows.append({"date": date, "product": product, "revenue": round(revenue, 2)})

    df = pd.DataFrame(rows).sort_values(["product", "date"]).reset_index(drop=True)
    print(f"Generated {len(df):,} monthly records for {len(PRODUCTS)} products over {n_years} years")
    return df


if __name__ == "__main__":
    df = generate_sales_data()
    print(df.groupby("product")["revenue"].describe())
    df.to_csv("data/sales_data.csv", index=False)
    print("Saved to data/sales_data.csv")
