# ================================================================
#   WEEKLY PLOT MODULE — ERROR-FREE FORECAST-ONLY VERSION
# ================================================================

import matplotlib.pyplot as plt
import os

# Ensure figs folder exists
os.makedirs("../results/figs", exist_ok=True)


# ------------------------------------------------------------
# 1) Weekly Forecast Plot (Forecast-only)
# ------------------------------------------------------------
def plot_weekly_actual_vs_pred(df_raw, weekly_results, item_id):
    if "weekly_item" not in weekly_results:
        print(">>> weekly_item dataset missing!")
        return

    weekly_item = weekly_results["weekly_item"]

    # Filter the chosen item
    item_df = weekly_item[weekly_item["item_id"] == item_id]

    if item_df.empty:
        print(f">>> No weekly data found for item_id {item_id}")
        return

    plt.figure(figsize=(10, 5))
    plt.plot(
        item_df["week"],
        item_df["forecast_sales"],
        marker="o",
        label="Forecasted Weekly Sales",
        color="blue"
    )

    plt.title(f"Weekly Forecast Trend — Item {item_id}")
    plt.xlabel("Week")
    plt.ylabel("Forecasted Sales")
    plt.grid(True)
    plt.legend()

    save_path = "../results/figs/weekly_forecast_item.png"
    plt.savefig(save_path)
    plt.close()

    print(f">>> Saved: {save_path}")


# ------------------------------------------------------------
# 2) Weekly Forecast Trend (Aggregated)
# ------------------------------------------------------------
def plot_weekly_trend(weekly_results):
    if "weekly_category" not in weekly_results:
        print(">>> weekly_category dataset missing!")
        return

    weekly_category = weekly_results["weekly_category"]

    weekly_sum = (
        weekly_category.groupby(["week"])["forecast_sales"].sum().reset_index()
    )

    plt.figure(figsize=(10, 5))
    plt.plot(
        weekly_sum["week"],
        weekly_sum["forecast_sales"],
        marker="o",
        color="green",
        label="Total Weekly Forecast"
    )

    plt.title("Overall Weekly Forecast Trend")
    plt.xlabel("Week")
    plt.ylabel("Forecasted Sales")
    plt.grid(True)
    plt.legend()

    save_path = "../results/figs/weekly_forecast_trend.png"
    plt.savefig(save_path)
    plt.close()

    print(f">>> Saved: {save_path}")


# ------------------------------------------------------------
# 3) Seasonality Plot (Month-level)
# ------------------------------------------------------------
def plot_weekly_seasonality(df_raw):

    if "month" not in df_raw.columns:
        print(">>> Cannot plot seasonality: 'month' column missing!")
        return

    monthly = df_raw.groupby("month")["sales"].mean().reset_index()

    plt.figure(figsize=(10, 5))
    plt.plot(
        monthly["month"],
        monthly["sales"],
        marker="o",
        color="purple",
        label="Average Monthly Sales"
    )

    plt.title("Seasonality Pattern (Monthly Avg Sales)")
    plt.xlabel("Month")
    plt.ylabel("Average Sales")
    plt.grid(True)
    plt.legend()

    save_path = "../results/figs/seasonality_pattern.png"
    plt.savefig(save_path)
    plt.close()

    print(f">>> Saved: {save_path}")


# ------------------------------------------------------------
# 4) Service Level Curve (Static Q1 Figure)
# ------------------------------------------------------------
def plot_service_level_curve():

    service_levels = [0.90, 0.95, 0.98, 0.99]
    z_scores = [1.28, 1.64, 2.05, 2.33]  # Standard normal z-table

    plt.figure(figsize=(8, 5))
    plt.plot(service_levels, z_scores, marker="o", color="red")

    plt.title("Service Level vs Safety Stock (Z-Score Curve)")
    plt.xlabel("Service Level")
    plt.ylabel("Z-Score")
    plt.grid(True)

    save_path = "../results/figs/service_level_curve.png"
    plt.savefig(save_path)
    plt.close()

    print(f">>> Saved: {save_path}")
