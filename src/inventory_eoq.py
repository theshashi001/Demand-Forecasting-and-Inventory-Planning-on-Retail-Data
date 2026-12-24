import pandas as pd
import numpy as np

def compute_eoq(avg_demand, ordering_cost=50, holding_rate=0.25, unit_cost=10):
    annual_demand = avg_demand * 52
    holding_cost  = holding_rate * unit_cost
    if holding_cost == 0 or avg_demand == 0:
        return {"eoq": 0, "reorder_point": 0, "safety_stock": 0, "annual_orders": 0}
    eoq           = np.sqrt((2 * annual_demand * ordering_cost) / holding_cost)
    reorder_point = avg_demand * 1.5
    safety_stock  = avg_demand * 0.5
    annual_orders = annual_demand / eoq
    return {
        "eoq"          : round(eoq, 2),
        "reorder_point": round(reorder_point, 2),
        "safety_stock" : round(safety_stock, 2),
        "annual_orders": round(annual_orders, 2)
    }

df = pd.read_csv("../results/forecast_output.csv")

results = []
for item_id, group in df.groupby("item_id"):
    avg_demand = group["sales"].mean()
    std_demand = group["sales"].std()
    policy     = compute_eoq(avg_demand)
    policy["item_id"]    = item_id
    policy["avg_demand"] = round(avg_demand, 4)
    policy["std_demand"] = round(std_demand, 4)
    results.append(policy)

eoq_df = pd.DataFrame(results)[["item_id", "avg_demand", "std_demand",
                                  "eoq", "reorder_point", "safety_stock",
                                  "annual_orders"]]
eoq_df.to_csv("../results/inventory_eoq_policy.csv", index=False)

print(f"EOQ computed for {len(eoq_df)} items")
print(eoq_df.head(10).to_string(index=False))
print("\nSaved to results/inventory_eoq_policy.csv")