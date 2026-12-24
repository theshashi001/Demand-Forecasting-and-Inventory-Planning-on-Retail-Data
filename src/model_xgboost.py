# ============================================================
#                XGBOOST FORECASTING MODEL
#   Compatible with LightGBM-style training interface
#   For weekly/category-level demand forecasting
# ============================================================

import xgboost as xgb
import pandas as pd
import numpy as np


def train_xgboost(df, features, target="sales"):
    """
    Train XGBoost regression model.
    Works similarly to LightGBM training for easy comparison.
    """

    print(">>> Training XGBoost model...")

    # ------------------------------
    # Prepare training matrices
    # ------------------------------
    X = df[features]
    y = df[target]

    dtrain = xgb.DMatrix(X, label=y)

    # ------------------------------
    # XGBoost parameters (research-grade)
    # ------------------------------
    params = {
        "objective": "reg:squarederror",
        "eta": 0.05,
        "max_depth": 8,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 5,
        "lambda": 2.0,
        "eval_metric": "rmse",
        "tree_method": "hist",      # Fast on CPU
    }

    num_round = 800  # Balanced speed vs accuracy

    # ------------------------------
    # Train model
    # ------------------------------
    model = xgb.train(params, dtrain, num_round)

    print(">>> XGBoost training complete.")
    return model


def predict_xgboost(model, df, features):
    """
    Run predictions with trained XGBoost model.
    Returns a numpy array.
    """

    X = df[features]
    dmatrix = xgb.DMatrix(X)

    preds = model.predict(dmatrix)
    return preds
