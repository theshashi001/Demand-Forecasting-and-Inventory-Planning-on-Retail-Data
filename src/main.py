# ================================================================
#                       MAIN PIPELINE (Q1 RESEARCH VERSION)
#   Demand Forecasting + Weekly Aggregation + Visualization
#   + Inventory Optimization
#   + Multi-Category Model Comparison (Q1 STANDARD)
# ================================================================

import os
import pandas as pd

# ================================================================
# CREATE REQUIRED DIRECTORIES (NEVER FAILS)
# ================================================================
BASE_DIR = os.path.dirname(__file__)
RESULTS_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "results"))

FIGS_DIR = os.path.join(RESULTS_DIR, "figs")
MODEL_SCORE_DIR = os.path.join(RESULTS_DIR, "model_scores")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGS_DIR, exist_ok=True)
os.makedirs(MODEL_SCORE_DIR, exist_ok=True)

# ================================================================
# IMPORT MODULES
# ================================================================
from data_prep import load_data, convert_to_long, merge_calendar_prices
from feature_engineering import add_time_features, add_lag_features
from model_lightgbm import train_lightgbm
from forecast_generator import generate_forecast
from aggregate_weekly_results import aggregate_weekly
from plot_weekly_forecast import (
    plot_weekly_actual_vs_pred,
    plot_weekly_trend,
    plot_weekly_seasonality,
    plot_service_level_curve
)
from inventory_optimizer import inventory_optimization
from main_compare_models import compare_models

# ================================================================
# ENCODE CATEGORICAL FEATURES
# ================================================================
def encode_categoricals(df, categorical_cols):
    for col in categorical_cols:
        df[col] = df[col].astype("category")
        df[col] = df[col].cat.codes.astype("int32")
    return df

# ================================================================
# LOAD & PREPARE DATA
# ================================================================
calendar, prices, train = load_data()

df = convert_to_long(train)
df = merge_calendar_prices(df, calendar, prices)

if "d" in df.columns:
    df.drop(columns=["d"], inplace=True)

df = add_time_features(df)
df = add_lag_features(df)
df.dropna(inplace=True)

categorical_cols = [
    "id", "item_id", "dept_id", "cat_id",
    "store_id", "state_id",
    "event_name_1", "event_type_1",
    "event_name_2", "event_type_2"
]

df = encode_categoricals(df, categorical_cols)

features = df.drop(columns=["id", "date", "sales"]).columns.tolist()

# ================================================================
# TRAIN LIGHTGBM
# ================================================================
print(">>> Training LightGBM forecasting model...")
lgbm_model = train_lightgbm(df, features)
print(">>> Model training complete!")

# ================================================================
# FORECAST
# ================================================================
print(">>> Generating 28-day forecasts...")
forecast_df = generate_forecast(df, lgbm_model, features)
forecast_df.to_csv(os.path.join(RESULTS_DIR, "forecast_output.csv"), index=False)

# ================================================================
# WEEKLY AGGREGATION
# ================================================================
weekly_results = aggregate_weekly(forecast_df)

for name, out_df in weekly_results.items():
    out_df.to_csv(os.path.join(RESULTS_DIR, f"{name}.csv"), index=False)

# ================================================================
# VISUALIZATION
# ================================================================
plot_weekly_actual_vs_pred(df, weekly_results, item_id=100)
plot_weekly_trend(weekly_results)
plot_weekly_seasonality(df)
plot_service_level_curve()

# ================================================================
# INVENTORY OPTIMIZATION
# ================================================================
inventory_results = inventory_optimization(
    forecast_df,
    service_level_list=[0.90, 0.95, 0.98, 0.99],
    lead_time=2,
    ordering_cost=50,
    holding_cost=2
)

inventory_results.to_csv(
    os.path.join(RESULTS_DIR, "inventory_optimization.csv"),
    index=False
)

# ================================================================
# MULTI-CATEGORY MODEL COMPARISON (Q1 STANDARD)
# ================================================================
print(">>> Running Q1 Model Comparison Engine (Multi-Category)...")

weekly_cat_df = weekly_results["weekly_category"].copy()
weekly_cat_df.rename(columns={"forecast_sales": "sales"}, inplace=True)

# ---- SELECT VALID CATEGORIES ONLY ----
MIN_WEEKS = 4
TOP_K = 5

category_counts = (
    weekly_cat_df.groupby("cat_id")
    .size()
    .sort_values(ascending=False)
)

valid_categories = category_counts[
    category_counts >= MIN_WEEKS
].index.tolist()

if not valid_categories:
    raise RuntimeError(
        "No category has sufficient weekly data for model comparison."
    )

selected_categories = valid_categories[:TOP_K]
print(">>> Selected categories:", selected_categories)

all_scores = []

for cat in selected_categories:
    print(f">>> Evaluating category {cat}")

    df_cat = weekly_cat_df[weekly_cat_df["cat_id"] == cat].copy()

    scores_df, _ = compare_models(
        df_cat,
        feature_cols=["week", "year"],
        target_col="sales",
        weeks_to_predict=4
    )

    scores_df["cat_id"] = cat
    all_scores.append(scores_df)

# ---- SAFE CONCATENATION ----
if not all_scores:
    raise RuntimeError(
        "Model comparison failed for all categories."
    )

final_scores = pd.concat(all_scores, ignore_index=True)

summary_scores = (
    final_scores
    .groupby("model_name")
    .agg(
        rmse_mean=("rmse", "mean"),
        rmse_std=("rmse", "std"),
        mae_mean=("mae", "mean"),
        mape_mean=("mape", "mean")
    )
    .reset_index()
)

summary_path = os.path.join(
    MODEL_SCORE_DIR, "model_performance.csv"
)

summary_scores.to_csv(summary_path, index=False)

print(f">>> Multi-category model comparison saved to {summary_path}")
print("\n>>> ALL PIPELINE MODULES COMPLETED SUCCESSFULLY!")
