# ================================================================
#        RUN MODEL COMPARISON PLOTS (FINAL WORKING VERSION)
# ================================================================

import os
import pickle
import numpy as np
import pandas as pd
from plot_model_comparison import generate_all_model_plots

BASE_DIR = os.path.dirname(__file__)
RESULTS_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "results"))
MODEL_SCORE_DIR = os.path.join(RESULTS_DIR, "model_scores")

scores_path = os.path.join(MODEL_SCORE_DIR, "model_performance.csv")
pred_path = os.path.join(MODEL_SCORE_DIR, "predictions.pkl")
ytrue_path = os.path.join(MODEL_SCORE_DIR, "y_true.npy")

print(">>> Loading model comparison results...")

# Load scores
scores_df = pd.read_csv(scores_path)

# Load predictions
with open(pred_path, "rb") as f:
    predictions = pickle.load(f)

# Load actual values
y_true = np.load(ytrue_path)

print(">>> Loaded scores:")
print(scores_df)

# Generate all plots
generate_all_model_plots(
    scores_df=scores_df,
    predictions_dict=predictions,
    true_values=y_true
)

print("\n>>> ALL MODEL COMPARISON PLOTS GENERATED SUCCESSFULLY")
