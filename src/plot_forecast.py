import pandas as pd
import matplotlib.pyplot as plt

def plot_actual_vs_pred(df, forecast_df, item_id):
    """Plot last 30 days actual vs predicted."""
    df_item = df[df["item_id"] == item_id].sort_values("date")
    
    last_30 = df_item.tail(30)
    
    plt.figure(figsize=(12,5))
    plt.plot(last_30["date"], last_30["sales"], label="Actual Sales")
    plt.title(f"Actual Sales - Last 30 Days (Item {item_id})")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.grid(True)
    plt.legend()
    plt.show()

    # Plot forecast
    forecast_item = forecast_df[forecast_df["item_id"] == item_id]

    plt.figure(figsize=(12,5))
    plt.plot(forecast_item["date"], forecast_item["sales"], label="Forecasted Sales", color="orange")
    plt.title(f"Forecast (Next 28 Days) - Item {item_id}")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.grid(True)
    plt.legend()
    plt.show()

def plot_forecast_trend(forecast_df):
    """Plot overall forecast trend."""
    daily_totals = forecast_df.groupby("date")["sales"].sum().reset_index()

    plt.figure(figsize=(12,5))
    plt.plot(daily_totals["date"], daily_totals["sales"], marker="o")
    plt.title("Total Forecast Demand Trend (Next 28 Days)")
    plt.xlabel("Date")
    plt.ylabel("Total Forecasted Sales")
    plt.grid(True)
    plt.show()

def plot_seasonality(df):
    """Plot month-wise seasonality pattern."""
    monthly = df.groupby("month")["sales"].mean()

    plt.figure(figsize=(10,4))
    plt.plot(monthly.index, monthly.values, marker="o")
    plt.title("Seasonality Pattern (Monthly Average Sales)")
    plt.xlabel("Month")
    plt.ylabel("Average Sales")
    plt.grid(True)
    plt.show()
