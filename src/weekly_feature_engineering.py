import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def add_weekly_features(df):
    df = df.sort_values(["Product_Code", "ISO_Year", "ISO_Week"]).reset_index(drop=True)

    # -----------------------------
    # 1. BASIC TIME FEATURES
    # -----------------------------
    df["week_of_year"] = df["ISO_Week"]
    df["year"] = df["ISO_Year"]

    # Season category
    df["season"] = pd.cut(
        df["week_of_year"],
        bins=[0, 13, 26, 39, 52],
        labels=["Q1", "Q2", "Q3", "Q4"],
        include_lowest=True
    )

    # -----------------------------
    # 2. LAG FEATURES (for 52 week horizon)
    # -----------------------------
    LAGS = [1, 2, 4, 8, 12, 26, 52]

    for lag in LAGS:
        df[f"lag_{lag}"] = df.groupby("Product_Code")["Order_Demand"].shift(lag)

    # -----------------------------
    # 3. ROLLING WINDOW FEATURES
    # -----------------------------
    WINDOWS = [4, 8, 12, 26, 52]

    for w in WINDOWS:
        df[f"roll_mean_{w}"] = df.groupby("Product_Code")["Order_Demand"].shift(1).rolling(w).mean()
        df[f"roll_std_{w}"] = df.groupby("Product_Code")["Order_Demand"].shift(1).rolling(w).std()

    # -----------------------------
    # 4. EXPONENTIAL WEIGHTED FEATURES (trend)
    # -----------------------------
    df["ewm_4"] = df.groupby("Product_Code")["Order_Demand"].shift(1).ewm(span=4).mean()
    df["ewm_12"] = df.groupby("Product_Code")["Order_Demand"].shift(1).ewm(span=12).mean()
    df["ewm_26"] = df.groupby("Product_Code")["Order_Demand"].shift(1).ewm(span=26).mean()

    # -----------------------------
    # 5. FOURIER FEATURES (annual seasonality)
    # -----------------------------
    # Critical for 52-week forecasting
    def create_fourier(df, n=3):
        for k in range(1, n+1):
            df[f"fourier_sin_{k}"] = np.sin(2 * np.pi * k * df["week_of_year"] / 52)
            df[f"fourier_cos_{k}"] = np.cos(2 * np.pi * k * df["week_of_year"] / 52)
        return df

    df = create_fourier(df, n=3)

    # -----------------------------
    # 6. PRICE ELASTICITY FEATURES
    # -----------------------------
    # Price difference from previous week
    df["price_lag_1"] = df.groupby("Product_Code")["weekly_price"].shift(1)
    df["price_change_pct"] = (df["weekly_price"] - df["price_lag_1"]) / (df["price_lag_1"] + 1e-5)

    # Elasticity proxy: change in demand / change in price
    df["elasticity_proxy"] = (df["lag_1"] - df["lag_2"]) / (df["price_change_pct"].abs() + 1e-5)

    # -----------------------------
    # 7. SELLER & FREIGHT FEATURES
    # -----------------------------
    df["freight_lag_1"] = df.groupby("Product_Code")["weekly_freight"].shift(1)

    # Seller reliability score (for optimization later)
    df["seller_stability"] = df.groupby("seller_id")["weekly_freight"].transform("std")

    # -----------------------------
    # 8. DEMAND VOLATILITY (for safety stock)
    # -----------------------------
    df["volatility_12"] = df.groupby("Product_Code")["Order_Demand"].rolling(12).std().reset_index(0,drop=True)
    df["volatility_26"] = df.groupby("Product_Code")["Order_Demand"].rolling(26).std().reset_index(0,drop=True)

    # -----------------------------
    # 9. CLEANUP
    # -----------------------------
    df = df.dropna()

    print(">>> Weekly feature engineering complete!")
    print("Final shape:", df.shape)

    return df
