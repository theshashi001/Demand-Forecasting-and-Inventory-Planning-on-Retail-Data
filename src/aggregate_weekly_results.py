# ================================================================
# Weekly Aggregation Module
# ================================================================

import pandas as pd

def aggregate_weekly(forecast_df):

    print(">>> Running Weekly Aggregation Module...")

    # Ensure date is datetime
    if not pd.api.types.is_datetime64_any_dtype(forecast_df["date"]):
        forecast_df["date"] = pd.to_datetime(forecast_df["date"])

    # Extract week and year for aggregation
    forecast_df["week"] = forecast_df["date"].dt.isocalendar().week.astype(int)
    forecast_df["year"] = forecast_df["date"].dt.year.astype(int)

    # 1️⃣ Item-level weekly aggregation
    weekly_item = (
        forecast_df.groupby(["item_id", "week", "year"])
        .agg(forecast_sales=("sales", "sum"))
        .reset_index()
    )

    # 2️⃣ Category-level weekly aggregation
    weekly_category = (
        forecast_df.groupby(["cat_id", "week", "year"])
        .agg(forecast_sales=("sales", "sum"))
        .reset_index()
    )

    print(">>> Weekly aggregation completed.")

    # MUST return these keys — main.py expects them
    return {
        "weekly_item": weekly_item,
        "weekly_category": weekly_category,
    }
