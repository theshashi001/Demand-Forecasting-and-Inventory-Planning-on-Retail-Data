import pandas as pd
import numpy as np

CATEGORICAL_COLS = [
    "id", "item_id", "dept_id", "cat_id", "store_id", "state_id",
    "event_name_1", "event_type_1", "event_name_2", "event_type_2"
]

NUMERIC_COLS = [
    "wm_yr_wk", "snap_CA", "snap_TX", "snap_WI",
    "sell_price", "day", "weekday", "week", "month", "quarter", "year",
    "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_14", "rolling_mean_28"
]


def generate_forecast(df, model, features):
    print(">>> Starting 28-day forecast generation...")

    df = df.copy()
    df = df.sort_values(["id", "date"])

    # Ensure categorical match training (already encoded as int32)
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].astype("int32")

    last_date = df["date"].max()
    print(">>> Last date in training:", last_date)

    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1),
                                 periods=28)

    forecast_frames = []

    for d, date in enumerate(future_dates):
        print(f">>> Predicting for day: {date.date()} (F{d+1})")

        # Get last known day
        base = df[df["date"] == last_date].copy()
        base["date"] = date  # KEEP date for final output

        # 1️⃣ Remove column d if present
        if "d" in base.columns:
            base = base.drop(columns=["d"])

        # 2️⃣ Lags
        for lag in [7, 14, 28]:
            base[f"lag_{lag}"] = (
                df.groupby("id")["sales"]
                .shift(lag)
                .iloc[-len(base):]
                .values
            )

        # 3️⃣ Rolling averages
        for w in [7, 14, 28]:
            base[f"rolling_mean_{w}"] = (
                df.groupby("id")["sales"]
                .shift(1)
                .rolling(w)
                .mean()
                .iloc[-len(base):]
                .values
            )

        # 4️⃣ Fill numeric columns
        for col in NUMERIC_COLS:
            if col in base.columns:
                base[col] = base[col].fillna(0)

        # 5️⃣ Prepare input for model
        # ❗ DO NOT DROP id — keep for output
        # ❗ DO NOT DROP date from base — only from X
        X = base.drop(columns=["date"])[features].copy()

        # Ensure categorical consistency
        for col in CATEGORICAL_COLS:
            if col in X.columns:
                X[col] = X[col].astype("int32")

        # Debug safety check — avoid feature mismatch
        if len(X.columns) != len(features):
            raise ValueError(
                f"Feature mismatch! Training used {len(features)} features "
                f"but forecasting has {len(X.columns)}.\n"
                f"Missing: {set(features) - set(X.columns)}\n"
                f"Extra:   {set(X.columns) - set(features)}"
            )

        # 6️⃣ Predict
        y_pred = model.predict(X)
        base["sales"] = y_pred

        # Save result
        forecast_frames.append(base)

        # Add to df for future recursive predictions
        df = pd.concat([df, base], ignore_index=True)

    forecast_df = pd.concat(forecast_frames)

    print(">>> Forecasting complete!")
    return forecast_df
