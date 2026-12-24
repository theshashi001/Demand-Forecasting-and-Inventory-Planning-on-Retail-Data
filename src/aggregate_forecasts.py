import pandas as pd

def aggregate_forecasts(forecast_df):
    """
    Input: forecast_df returned from generate_forecast()
    Output: dictionary of aggregated DataFrames
    """

    results = {}

    # Daily demand per item
    results["daily_item"] = (
        forecast_df.groupby(["item_id", "date"])["sales"]
        .sum()
        .reset_index()
        .sort_values(["item_id", "date"])
    )

    # Store-level daily forecast
    results["daily_store"] = (
        forecast_df.groupby(["store_id", "date"])["sales"]
        .sum()
        .reset_index()
        .sort_values(["store_id", "date"])
    )

    # State-level daily forecast
    results["daily_state"] = (
        forecast_df.groupby(["state_id", "date"])["sales"]
        .sum()
        .reset_index()
        .sort_values(["state_id", "date"])
    )

    # Category-level daily forecast
    results["daily_category"] = (
        forecast_df.groupby(["cat_id", "date"])["sales"]
        .sum()
        .reset_index()
        .sort_values(["cat_id", "date"])
    )

    # Weekly aggregated forecast
    forecast_df["week"] = forecast_df["date"].dt.to_period("W").apply(lambda r: r.start_time)
    results["weekly_total"] = (
        forecast_df.groupby(["week"])["sales"]
        .sum()
        .reset_index()
        .sort_values("week")
    )

    return results
