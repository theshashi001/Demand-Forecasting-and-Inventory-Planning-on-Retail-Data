# ================================================================
#              MODEL COMPARISON VISUALIZATION (Q1 SAFE)
# ================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FIG_PATH = "../results/figs/"
os.makedirs(FIG_PATH, exist_ok=True)


# ---------------------------------------------------------------
# 1. RMSE BAR CHART (WORKS ALWAYS)
# ---------------------------------------------------------------
def plot_rmse_bar(scores_df):
    plt.figure(figsize=(8, 5))
    plt.bar(scores_df["model_name"], scores_df["rmse"])
    plt.title("RMSE Comparison Across Models")
    plt.ylabel("RMSE")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_PATH, "rmse_comparison.png"))
    plt.close()
    print("Saved rmse_comparison.png")


# ---------------------------------------------------------------
# 2. FORECAST COMPARISON (NO ACTUALS – Q1 STANDARD)
# ---------------------------------------------------------------
def plot_forecast_curves(predictions_dict):
    """
    Plots model-to-model forecast comparison.
    No actuals are plotted (future unknown).
    """

    plt.figure(figsize=(10, 5))

    for model, preds in predictions_dict.items():
        plt.plot(preds, marker="o", label=model)

    plt.title("Multi-Model Forecast Comparison")
    plt.xlabel("Forecast Horizon (Weeks)")
    plt.ylabel("Forecasted Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_PATH, "forecast_comparison.png"))
    plt.close()
    print("Saved forecast_comparison.png")


# ---------------------------------------------------------------
# 3. ERROR DISTRIBUTION (FIXED FOR SMALL HORIZONS)
# ---------------------------------------------------------------
def plot_error_distribution(predictions_dict, true_values):
    """
    Uses dynamic bins to avoid empty plots.
    """

    plt.figure(figsize=(10, 5))

    for model, preds in predictions_dict.items():
        errors = np.array(true_values) - np.array(preds)
        bins = min(5, len(errors))
        plt.hist(errors, bins=bins, alpha=0.6, label=model)

    plt.title("Forecast Error Distribution")
    plt.xlabel("Error")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_PATH, "error_distribution.png"))
    plt.close()
    print("Saved error_distribution.png")


# ---------------------------------------------------------------
# 4. MASTER CALL
# ---------------------------------------------------------------
def generate_all_model_plots(scores_df, predictions_dict=None, true_values=None):
    print(">>> Generating model comparison plots...")

    # ✅ ALWAYS VALID
    plot_rmse_bar(scores_df)

    # ❌ DO NOT PLOT IF DATA IS MISSING
    if predictions_dict:
        plot_forecast_curves(predictions_dict)

    if predictions_dict and true_values is not None and len(true_values) > 0:
        plot_error_distribution(predictions_dict, true_values)

    print(">>> All model comparison plots saved!")
