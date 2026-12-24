import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

def smape(actual, predicted):
    actual    = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)
    denom = np.abs(actual) + np.abs(predicted) + 1e-8
    return round(100 * np.mean(2 * np.abs(predicted - actual) / denom), 4)

def evaluate(name, actual, predicted):
    return {
        "model_name": name,
        "rmse" : round(np.sqrt(mean_squared_error(actual, predicted)), 4),
        "mae"  : round(mean_absolute_error(actual, predicted), 4),
        "smape": smape(actual, predicted)
    }

# ── Load & prepare data ──────────────────────────────────────────
df = pd.read_csv("../results/forecast_output.csv")
df = df.sort_values(["item_id", "date"]).reset_index(drop=True)

# Use sales as actual demand target
actual = df["sales"].values
print(f"Dataset: {len(df)} rows | {df['item_id'].nunique()} items")

# ── Split train/test (last 20% = test) ───────────────────────────
split  = int(len(df) * 0.8)
train  = df.iloc[:split].copy()
test   = df.iloc[split:].copy()
y_test = test["sales"].values

results = []

# ── 1. LightGBM ──────────────────────────────────────────────────
try:
    import lightgbm as lgb
    from sklearn.preprocessing import LabelEncoder

    feature_cols = ["item_id", "dept_id", "cat_id", "store_id",
                    "wm_yr_wk", "sell_price" if "sell_price" in df.columns else "sales"]
    feature_cols = [c for c in feature_cols if c in df.columns]

    X_train = train[feature_cols].fillna(0)
    X_test  = test[feature_cols].fillna(0)
    y_train = train["sales"].values

    model = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05,
                               num_leaves=31, random_state=42, verbose=-1)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    results.append(evaluate("LightGBM", y_test, preds))
    print("LightGBM done")
except Exception as e:
    print(f"LightGBM error: {e}")

# ── 2. XGBoost ───────────────────────────────────────────────────
try:
    import xgboost as xgb

    X_train = train[feature_cols].fillna(0)
    X_test  = test[feature_cols].fillna(0)

    model = xgb.XGBRegressor(n_estimators=200, learning_rate=0.05,
                              max_depth=6, random_state=42, verbosity=0)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    results.append(evaluate("XGBoost", y_test, preds))
    print("XGBoost done")
except Exception as e:
    print(f"XGBoost error: {e}")

# ── 3. ARIMA (per item, averaged) ────────────────────────────────
try:
    from statsmodels.tsa.arima.model import ARIMA

    item_preds, item_actual = [], []
    items = df["item_id"].unique()[:20]   # limit to 20 items for speed

    for item in items:
        idf    = df[df["item_id"] == item]["sales"].values
        n      = len(idf)
        tr, te = idf[:int(n*0.8)], idf[int(n*0.8):]
        try:
            m = ARIMA(tr, order=(1,1,1)).fit()
            p = m.forecast(steps=len(te))
            item_preds.extend(p)
            item_actual.extend(te)
        except:
            pass

    results.append(evaluate("ARIMA", item_actual, item_preds))
    print("ARIMA done")
except Exception as e:
    print(f"ARIMA error: {e}")

# ── 4. Prophet ───────────────────────────────────────────────────
try:
    from prophet import Prophet

    item_preds, item_actual = [], []
    items = df["item_id"].unique()[:10]   # limit to 10 items for speed

    for item in items:
        idf = df[df["item_id"] == item][["date","sales"]].copy()
        idf.columns = ["ds", "y"]
        idf["ds"] = pd.to_datetime(idf["ds"])
        idf = idf.sort_values("ds")
        n   = len(idf)
        tr  = idf.iloc[:int(n*0.8)]
        te  = idf.iloc[int(n*0.8):]
        try:
            m = Prophet(yearly_seasonality=True, weekly_seasonality=True,
                        daily_seasonality=False, interval_width=0.95)
            m.fit(tr)
            future = m.make_future_dataframe(periods=len(te), freq="D")
            fc     = m.predict(future).tail(len(te))
            item_preds.extend(fc["yhat"].values)
            item_actual.extend(te["y"].values)
        except:
            pass

    results.append(evaluate("Prophet", item_actual, item_preds))
    print("Prophet done")
except Exception as e:
    print(f"Prophet error: {e}")

# ── 5. LSTM ──────────────────────────────────────────────────────
try:
    import tensorflow as tf
    from sklearn.preprocessing import MinMaxScaler

    item_preds, item_actual = [], []
    items = df["item_id"].unique()[:10]

    for item in items:
        series = df[df["item_id"] == item]["sales"].values.astype(float)
        n      = len(series)
        if n < 30:
            continue

        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(series.reshape(-1,1)).flatten()

        # Create sequences
        SEQ = 14
        X, y = [], []
        for i in range(SEQ, len(scaled)):
            X.append(scaled[i-SEQ:i])
            y.append(scaled[i])
        X, y = np.array(X), np.array(y)

        split_i = int(len(X) * 0.8)
        X_tr, X_te = X[:split_i], X[split_i:]
        y_tr, y_te = y[:split_i], y[split_i:]

        X_tr = X_tr.reshape(-1, SEQ, 1)
        X_te = X_te.reshape(-1, SEQ, 1)

        model = tf.keras.Sequential([
            tf.keras.layers.LSTM(32, input_shape=(SEQ,1)),
            tf.keras.layers.Dense(1)
        ])
        model.compile(optimizer="adam", loss="mse")
        model.fit(X_tr, y_tr, epochs=10, batch_size=16, verbose=0)

        preds  = model.predict(X_te, verbose=0).flatten()
        preds  = scaler.inverse_transform(preds.reshape(-1,1)).flatten()
        actual_inv = scaler.inverse_transform(y_te.reshape(-1,1)).flatten()

        item_preds.extend(preds)
        item_actual.extend(actual_inv)

    results.append(evaluate("LSTM", item_actual, item_preds))
    print("LSTM done")
except Exception as e:
    print(f"LSTM error: {e}")

# ── Save final table ─────────────────────────────────────────────
final_df = pd.DataFrame(results).sort_values("rmse").reset_index(drop=True)
final_df.to_csv("../results/model_scores/model_performance_final.csv", index=False)

print("\n========== FINAL RESULTS TABLE ==========")
print(final_df.to_string(index=False))
print("==========================================")
print("\nSaved to results/model_scores/model_performance_final.csv")