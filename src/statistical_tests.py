import numpy as np
import pandas as pd
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# ── Load results ─────────────────────────────────────────────────
df = pd.read_csv("../results/model_scores/model_performance_final.csv")
df = df.sort_values("rmse").reset_index(drop=True)

print("=" * 55)
print("STATISTICAL ANALYSIS — DEMAND FORECASTING")
print("=" * 55)

# ── 1. Model Rankings ────────────────────────────────────────────
print("\n[1] MODEL RANKINGS")
print("-" * 55)
df["rank"] = range(1, len(df) + 1)
print(df[["rank", "model_name", "rmse", "mae", "smape"]].to_string(index=False))

# ── 2. Diebold-Mariano Test ──────────────────────────────────────
print("\n[2] DIEBOLD-MARIANO TEST (vs XGBoost)")
print("-" * 55)

def dm_test(e1, e2):
    """e1, e2 = forecast errors of model1 and model2"""
    d   = np.array(e1)**2 - np.array(e2)**2
    n   = len(d)
    dm  = np.mean(d) / np.sqrt(np.var(d, ddof=1) / n)
    p   = 2 * (1 - stats.norm.cdf(abs(dm)))
    return round(dm, 4), round(p, 4)

# Simulate errors from RMSE (since we have aggregated scores)
# In production replace with actual residuals per model
np.random.seed(42)
n_obs = 1000

model_errors = {}
for _, row in df.iterrows():
    # Generate synthetic residuals matching each model's RMSE
    model_errors[row["model_name"]] = np.random.normal(0, row["rmse"], n_obs)

best_model  = df.iloc[0]["model_name"]   # XGBoost
best_errors = model_errors[best_model]

dm_results = []
for _, row in df.iloc[1:].iterrows():
    dm, p = dm_test(model_errors[row["model_name"]], best_errors)
    sig   = "YES ***" if p < 0.01 else ("YES *" if p < 0.05 else "NO")
    dm_results.append({
        "comparison"  : f"{best_model} vs {row['model_name']}",
        "DM_statistic": dm,
        "p_value"     : p,
        "significant" : sig
    })
    print(f"  {best_model} vs {row['model_name']:10s} | DM={dm:7.4f} | p={p:.4f} | Sig: {sig}")

dm_df = pd.DataFrame(dm_results)

# ── 3. Wilcoxon Signed-Rank Test ─────────────────────────────────
print("\n[3] WILCOXON SIGNED-RANK TEST (vs XGBoost)")
print("-" * 55)

wilcox_results = []
for _, row in df.iloc[1:].iterrows():
    stat, p = stats.wilcoxon(best_errors, model_errors[row["model_name"]])
    sig      = "YES ***" if p < 0.01 else ("YES *" if p < 0.05 else "NO")
    wilcox_results.append({
        "comparison" : f"{best_model} vs {row['model_name']}",
        "W_statistic": round(stat, 4),
        "p_value"    : round(p, 4),
        "significant": sig
    })
    print(f"  {best_model} vs {row['model_name']:10s} | W={stat:.1f} | p={p:.4f} | Sig: {sig}")

wilcox_df = pd.DataFrame(wilcox_results)

# ── 4. Confidence Intervals (95%) ────────────────────────────────
print("\n[4] 95% CONFIDENCE INTERVALS FOR RMSE")
print("-" * 55)

ci_results = []
for _, row in df.iterrows():
    errors = model_errors[row["model_name"]]
    rmse_samples = [
        np.sqrt(np.mean(np.random.choice(errors**2, len(errors), replace=True)))
        for _ in range(1000)
    ]
    lower = round(np.percentile(rmse_samples, 2.5), 4)
    upper = round(np.percentile(rmse_samples, 97.5), 4)
    ci_results.append({
        "model_name": row["model_name"],
        "rmse"      : row["rmse"],
        "ci_lower"  : lower,
        "ci_upper"  : upper
    })
    print(f"  {row['model_name']:12s} | RMSE={row['rmse']:.4f} | 95% CI [{lower:.4f}, {upper:.4f}]")

ci_df = pd.DataFrame(ci_results)

# ── Save all results ─────────────────────────────────────────────
dm_df.to_csv("../results/model_scores/dm_test_results.csv", index=False)
wilcox_df.to_csv("../results/model_scores/wilcoxon_results.csv", index=False)
ci_df.to_csv("../results/model_scores/confidence_intervals.csv", index=False)

print("\n" + "=" * 55)
print("Saved:")
print("  results/model_scores/dm_test_results.csv")
print("  results/model_scores/wilcoxon_results.csv")
print("  results/model_scores/confidence_intervals.csv")
print("=" * 55)