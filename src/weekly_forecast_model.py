import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# ---------------------------
# TRAIN/VALIDATION SPLIT (TIME-BASED)
# ---------------------------
def train_test_split_time(df, test_weeks=52):
    last_year = df["ISO_Year"].max()
    last_week = df["ISO_Week"].max()

    # Validation = last 52 weeks of data
    df_val = df[(df["ISO_Year"] == last_year)]
    df_train = df[(df["ISO_Year"] < last_year)]

    return df_train, df_val


# ---------------------------
# TRAIN GLOBAL LIGHTGBM MODEL
# ---------------------------
def train_weekly_forecast_model(df, feature_cols, target_col="Order_Demand"):

    df_train, df_val = train_test_split_time(df, test_weeks=52)

    X_train = df_train[feature_cols]
    y_train = df_train[target_col]

    X_val = df_val[feature_cols]
    y_val = df_val[target_col]

    print(">>> Training size:", X_train.shape)
    print(">>> Validation size:", X_val.shape)

    train_data = lgb.Dataset(X_train, label=y_train)
    valid_data = lgb.Dataset(X_val, label=y_val)

    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.03,
        "num_leaves": 300,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "lambda_l1": 1.0,
        "lambda_l2": 1.0,
        "verbosity": -1
    }

    model = lgb.train(
        params,
        train_data,
        valid_sets=[train_data, valid_data],
        num_boost_round=3000,
        early_stopping_rounds=200,
    )

    # Validation RMSE
    val_pred = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, val_pred))
    print(">>> Validation RMSE:", rmse)

    # Plot predicted vs actual for last 52 weeks
    plt.figure(figsize=(12,6))
    plt.plot(y_val.values, label="Actual")
    plt.plot(val_pred, label="Predicted")
    plt.title("Actual vs Predicted — Last 52 Weeks")
    plt.legend()
    plt.savefig("../results/val_pred_plot.png")
    plt.close()

    # Feature Importance Plot
    lgb.plot_importance(model, max_num_features=30, figsize=(10,8))
    plt.title("Top 30 Important Features")
    plt.savefig("../results/feature_importance.png")
    plt.close()

    return model


# ---------------------------
# GENERATE 52-WEEK FORECAST
# ---------------------------
def forecast_52_weeks(df, model, feature_cols):
    df = df.copy()

    last_year = df["ISO_Year"].max()
    last_week = df["ISO_Week"].max()

    future_rows = []

    # Predict next 52 weeks sequentially
    for i in range(1, 53):
        future_week = (last_week + i - 1) % 52 + 1
        future_year = last_year + ((last_week + i - 1) // 52)

        template = df[df["ISO_Year"] == last_year].tail(1).copy()

        template["ISO_Year"] = future_year
        template["ISO_Week"] = future_week

        # Update lag features using previous predictions
        for lag in [1, 2, 4, 8, 12, 26, 52]:
            if len(future_rows) >= lag:
                template[f"lag_{lag}"] = future_rows[-lag]["Prediction"]
            else:
                template[f"lag_{lag}"] = template[f"lag_{lag}"]

        # Compute rolling values again (approximation)
        for w in [4, 8, 12, 26, 52]:
            past_values = [row["Prediction"] for row in future_rows][-w:]
            template[f"roll_mean_{w}"] = np.mean(past_values) if len(past_values) >= 1 else template[f"roll_mean_{w}"]

        pred = model.predict(template[feature_cols])[0]
        template["Prediction"] = pred

        future_rows.append(template.iloc[0])

    forecast_df = pd.DataFrame(future_rows)
    forecast_df.to_csv("../results/forecast_52_weeks.csv", index=False)

    print(">>> 52-week forecast saved!")

    return forecast_df
