import pandas as pd
import numpy as np
from scipy.optimize import linprog
import warnings
warnings.filterwarnings("ignore")

def solve_fast_inventory(demands, holding_cost=2, ordering_cost=50, order_capacity=500):
    demands = np.clip(demands, 0, None)
    T       = len(demands)

    # Cost vector: holding cost per period
    c = np.array([holding_cost] * T + [ordering_cost] * T, dtype=float)

    # Inequality constraints: stock >= demand each period
    A_ub, b_ub = [], []
    for t in range(T):
        row = [0.0] * (2 * T)
        for k in range(t + 1):
            row[k] = -1.0   # orders up to t
        A_ub.append(row)
        b_ub.append(-np.sum(demands[:t+1]))

    A_ub = np.array(A_ub)
    b_ub = np.array(b_ub)

    # Bounds
    bounds = [(0, order_capacity)] * T + [(0, None)] * T

    result = linprog(c, A_ub=A_ub, b_ub=b_ub,
                     bounds=bounds, method="highs")

    if result.success:
        orders = result.x[:T]
        stock  = result.x[T:]
        return {
            "status"    : "Optimal",
            "total_cost": round(result.fun, 2),
            "avg_order" : round(np.mean(orders), 2),
            "avg_stock" : round(np.mean(stock), 2),
            "num_orders": int(np.sum(orders > 0.1))
        }
    else:
        return {
            "status"    : "Failed",
            "total_cost": -1,
            "avg_order" : -1,
            "avg_stock" : -1,
            "num_orders": -1
        }

# Load data
df    = pd.read_csv("../results/forecast_output.csv")
items = df["item_id"].unique()[:50]
print(f"Running fast inventory optimization for {len(items)} items...")

results = []
for i, item_id in enumerate(items):
    demands = df[df["item_id"] == item_id]["sales"].values
    result  = solve_fast_inventory(demands)
    result["item_id"] = item_id
    results.append(result)
    if (i + 1) % 10 == 0:
        print(f"  {i+1}/{len(items)} done")

milp_df = pd.DataFrame(results)[["item_id","status","total_cost",
                                   "avg_order","avg_stock","num_orders"]]
milp_df.to_csv("../results/inventory_milp_policy.csv", index=False)

print(f"\nOptimization done for {len(milp_df)} items")
print(milp_df.head(10).to_string(index=False))
print(f"\nAvg total cost : {milp_df['total_cost'].mean():.2f}")
print(f"Avg num orders : {milp_df['num_orders'].mean():.1f}")
print("\nSaved to results/inventory_milp_policy.csv")