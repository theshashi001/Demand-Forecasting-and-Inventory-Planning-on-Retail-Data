# ================================================================
# Inventory Optimization Module (EOQ + ROP + SS)
# Safe, Error-Free Version for All Forecast Results
# ================================================================

import numpy as np
import pandas as pd
from scipy.stats import norm


def inventory_optimization(
        forecast_df,
        service_level_list=[0.90, 0.95, 0.98, 0.99],
        lead_time=2,
        ordering_cost=50,
        holding_cost=2):

    print(">>> Running Inventory Optimization Module...")

    df = forecast_df.copy()

    # Ensure valid demand values
    df["sales"] = df["sales"].fillna(0).clip(lower=0)

    # Group by item-week to compute demand stats
    weekly = (
        df.groupby(["item_id"])
        .agg(
            avg_demand=("sales", "mean"),
            std_demand=("sales", "std")
        )
        .reset_index()
    )

    # Replace NaN std deviation (e.g., only one value)
    weekly["std_demand"] = weekly["std_demand"].fillna(0)

    results = []

    for _, row in weekly.iterrows():

        item_id = row["item_id"]
        d = row["avg_demand"]
        sd = row["std_demand"]

        # EOQ with safe check
        if d > 0:
            eoq = np.sqrt((2 * d * ordering_cost) / holding_cost)
        else:
            eoq = 0

        for sl in service_level_list:

            z = norm.ppf(sl)

            # Safety stock
            ss = z * sd * np.sqrt(lead_time)

            # Reorder point: demand during LT + SS
            rop = (d * lead_time) + ss

            results.append({
                "item_id": item_id,
                "service_level": sl,
                "avg_demand": d,
                "std_demand": sd,
                "EOQ": round(eoq),
                "Safety_Stock": round(ss),
                "Reorder_Point": round(rop)
            })

    results = pd.DataFrame(results)
    print(">>> Inventory Optimization Completed.")
    return results
