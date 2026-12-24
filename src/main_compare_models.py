# ================================================================
#                   Q1 MODEL COMPARISON ENGINE
#  Compares: LightGBM, XGBoost, Auto-ARIMA
#  Input: Weekly aggregated data (category-level recommended)
# ================================================================

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

# -----------------------------
# IMPORT MODELS
# -----------------------------
from model_lightgbm import train_lightgbm
from model_xgboost import train_xgboost, predict_xgboost
from model_arima import train_auto_arima, predict_arima


# ================================================================
# METRICS
# ================================================================
def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / np.maximum(1, y_true))) * 100


# ================================================================
# MODEL COMPARISON FUNCTION
# ================================================================
def compare_models(df, feature_cols, target_col="sales", weeks_to_predict=4):

    print("\n======================================================")
    print("         RUNNING MULTI-MODEL COMPARISON ENGINE")
    print("======================================================\n")

    df = df.dropna().reset_index(drop=True)

    score_rows = []
    predictions = {}

    # ------------------------------------------------------------
    # Ground truth (last N weeks)
    # ------------------------------------------------------------
    y_true = df[target_col].iloc[-weeks_to_predict:].values

    # ============================================================
    # 1️⃣ LIGHTGBM
    # ============================================================
    print(">>> Training LightGBM...")
    lgbm = train_lightgbm(df, feature_cols)

    X_pred = df[feature_cols].iloc[-weeks_to_predict:]
    lgbm_pred = lgbm.predict(X_pred)

    predictions["LightGBM"] = lgbm_pred
    score_rows.append({
        "model_name": "LightGBM",
        "rmse": rmse(y_true, lgbm_pred),
        "mae": mean_absolute_error(y_true, lgbm_pred),
        "mape": mape(y_true, lgbm_pred)
    })

    # ============================================================
    # 2️⃣ XGBOOST
    # ============================================================
    print(">>> Training XGBoost...")
    xgb = train_xgboost(df, feature_cols)

    print(">>> Predicting with XGBoost...")
    xgb_pred = predict_xgboost(xgb, X_pred, feature_cols)

    predictions["XGBoost"] = xgb_pred
    score_rows.append({
        "model_name": "XGBoost",
        "rmse": rmse(y_true, xgb_pred),
        "mae": mean_absolute_error(y_true, xgb_pred),
        "mape": mape(y_true, xgb_pred)
    })

    # ============================================================
    # 3️⃣ AUTO-ARIMA (SAFE, AGGREGATED, ERROR-FREE)
    # ============================================================
    min_required_points = weeks_to_predict + 8  # minimum safe length
    y_total = df[target_col].values

    if len(y_total) >= min_required_points:
        print(">>> Training Auto-ARIMA (total weekly demand)...")

        y_train = y_total[:-weeks_to_predict]
        y_test = y_total[-weeks_to_predict:]

        arima_model = train_auto_arima(y_train)
        arima_pred = np.array(
            predict_arima(arima_model, periods=weeks_to_predict)
        )

        predictions["ARIMA"] = arima_pred
        score_rows.append({
            "model_name": "ARIMA",
            "rmse": rmse(y_test, arima_pred),
            "mae": mean_absolute_error(y_test, arima_pred),
            "mape": mape(y_test, arima_pred)
        })

    else:
        print(">>> Skipping Auto-ARIMA (insufficient historical data)")

    # ============================================================
    # FINAL SCORE TABLE
    # ============================================================
    scores_df = pd.DataFrame(score_rows)

    print("\n================ FINAL MODEL SCORES ================\n")
    print(scores_df)
    print("\n====================================================")
    print("                MODEL COMPARISON DONE")
    print("====================================================\n")

    return scores_df, predictions, y_true

