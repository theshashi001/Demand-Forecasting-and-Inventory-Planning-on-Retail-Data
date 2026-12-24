# ================================================================
#                           PROPHET MODEL
#    Q1-Ready Forecasting Model for Weekly or Daily Demand
# ================================================================

import pandas as pd
from prophet import Prophet


# -------------------------------------------------------------
# Format data for Prophet
# -------------------------------------------------------------
def prepare_prophet_df(df, date_col="date", target_col="sales"):
    """
    Prophet requires:
        ds → date
        y  → target
    """
    prophet_df = df[[date_col, target_col]].rename(
        columns={date_col: "ds", target_col: "y"}
    )

    # Prophet cannot handle negative or zero demand well
    prophet_df["y"] = prophet_df["y"].clip(lower=0)

    return prophet_df


# -------------------------------------------------------------
# Train Prophet Model
# -------------------------------------------------------------
def train_prophet(df, regressors=None):
    """
    Trains Prophet with optional external regressors.
    Works best for weekly/category aggregated data.
    """

    print(">>> Training Prophet model...")

    prophet_df = prepare_prophet_df(df)

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode="additive",
        changepoint_prior_scale=0.05
    )

    # Add external regressors (if provided)
    if regressors:
        for reg in regressors:
            model.add_regressor(reg)

        prophet_df = pd.concat([prophet_df, df[regressors]], axis=1)

    # Fit model
    model.fit(prophet_df)

    print(">>> Prophet training complete.")
    return model


# -------------------------------------------------------------
# Forecast Future Periods
# -------------------------------------------------------------
def predict_prophet(model, future_periods=28, regressors_df=None):
    """
    Generate prophet forecast for 'future_periods' days or weeks.
    """

    print(f">>> Prophet predicting next {future_periods} periods...")

    future = model.make_future_dataframe(periods=future_periods)

    # If regressors exist, attach them
    if regressors_df is not None:
        for col in regressors_df.columns:
            future[col] = regressors_df[col].values[: len(future)]

    forecast = model.predict(future)

    # Output required columns
    return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]]
