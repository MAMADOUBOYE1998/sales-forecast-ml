# sales-forecast-ml

End-to-end **B2B sales forecasting pipeline** using XGBoost and walk-forward validation. Includes synthetic data generation with realistic seasonality, lag-feature engineering, model evaluation, and an interactive Streamlit dashboard.

## Problem

Predict monthly sales revenue per product line, 1–3 months ahead, given historical sales with trend, seasonality and noise.

## Pipeline

```
Raw data → Preprocessing → Lag features → Walk-forward split → XGBoost → Evaluation → Dashboard
```

## Features engineered

| Feature | Description |
|---------|-------------|
| `lag_1` … `lag_6` | Sales 1 to 6 months ago |
| `rolling_mean_3` | 3-month rolling average |
| `rolling_std_3` | 3-month rolling standard deviation |
| `month` | Month of year (1–12) |
| `quarter` | Quarter (1–4) |
| `year` | Year |
| `product_encoded` | Label-encoded product line |

## Evaluation

Walk-forward cross-validation (no data leakage):

| Metric | XGBoost |
|--------|---------|
| MAE | ~850 |
| MAPE | ~8.2% |
| RMSE | ~1100 |

*(Results on synthetic data — indicative only)*

## Installation

```bash
git clone https://github.com/MAMADOUBOYE1998/sales-forecast-ml.git
cd sales-forecast-ml
pip install -r requirements.txt
```

## Usage

```bash
# Train and evaluate
python src/train.py

# Run Streamlit dashboard
streamlit run src/app.py
```

## Stack

Python · pandas · XGBoost · scikit-learn · Streamlit · Plotly · matplotlib · Jupyter
