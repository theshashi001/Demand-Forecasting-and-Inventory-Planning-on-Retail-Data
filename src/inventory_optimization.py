import pandas as pd
import numpy as np
from scipy.stats import norm

# -------------------------------
# SAFETY STOCK FORMULA
# -------------------------------
def calculate_safety_stock(std_dev, lead_time, service_level=0.95):
    z = norm.ppf(service_level)  # Z-score for service level
    return z * std_dev * np.sqrt(lead_time)


# -------------------------------
# REORDER POINT FORMULA
# -------------------------------
def calculate_reorder_point(avg_demand, lead_time, safety_stock):
    return (avg_demand * lead_time) + safety_stock


# -------------------------------
# ECONOMIC ORDER QUANTITY (EOQ)
# -------------------------------
def calculate_eoq(annual_demand, ordering_cost, holding_cost):
    return np.sqrt((2 * annual_demand * ordering_cost) / holding_cost)


# -------------------------------
# MAIN OPTIMIZATION ENGINE
# -------------------------------
def inventory_optimization(forecast_df,
                           service_level=0.95,
                           lead_time=2,
                           ordering_cost=50,
                           holding_cost=2):

    results = []

    grouped = forecast_df.groupby("Product_Code")

    for product, df in grouped:

        weekly_demand = df["Prediction"].values

        avg_demand = np.mean(weekly_demand)
        std_dev = np.std(weekly_demand)

        # 1️⃣ Safety Stock
        SS = calculate_safety_stock(std_dev, lead_time, service_level)

        # 2️⃣ Reorder Point
        ROP = calculate_reorder_point(avg_demand, lead_time, SS)

        # 3️⃣ EOQ
        annual_demand = np.sum(weekly_demand)
        EOQ = calculate_eoq(annual_demand, ordering_cost, holding_cost)

        results.append({
            "Product_Code": product,
            "Avg_Weekly_Demand": avg_demand,
            "Std_Dev": std_dev,
            "Safety_Stock": SS,
            "Reorder_Point": ROP,
            "EOQ": EOQ,
            "Annual_Demand": annual_demand
        })

    return pd.DataFrame(results)
