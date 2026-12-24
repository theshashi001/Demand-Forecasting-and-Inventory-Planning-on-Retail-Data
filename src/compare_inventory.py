import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

milp = pd.read_csv("../results/inventory_milp_policy.csv")
eoq  = pd.read_csv("../results/inventory_eoq_policy.csv")

print("=" * 55)
print("EOQ vs MILP COMPARISON")
print("=" * 55)
print(f"Avg MILP total cost  : {milp['total_cost'].mean():.2f}")
print(f"Avg EOQ order qty    : {eoq['eoq'].mean():.2f}")
print(f"Avg MILP num orders  : {milp['num_orders'].mean():.1f}")
print(f"Avg MILP avg order   : {milp['avg_order'].mean():.2f}")

print()
print("Top 5 most expensive items:")
top5 = milp.nlargest(5, "total_cost")[["item_id", "total_cost", "num_orders"]]
print(top5.to_string(index=False))

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.hist(milp["total_cost"], bins=20, color="steelblue", edgecolor="white")
plt.xlabel("Total Cost")
plt.ylabel("Number of Items")
plt.title("MILP Cost Distribution")

plt.subplot(1, 2, 2)
plt.hist(milp["num_orders"], bins=15, color="teal", edgecolor="white")
plt.xlabel("Number of Orders")
plt.ylabel("Number of Items")
plt.title("Order Frequency Distribution")

plt.tight_layout()
plt.savefig("../results/figs/inventory_milp_analysis.png", dpi=150)
plt.close()

print()
print("Plot saved to results/figs/inventory_milp_analysis.png")
print("=" * 55)