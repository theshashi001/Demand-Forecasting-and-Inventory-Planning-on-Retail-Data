# ================================================================
#                      LSTM FORECASTING MODEL
#   Deep Learning Model for Weekly/Category-Level Demand
#   Compatible with Q1 Model Comparison Engine
# ================================================================

import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler


# -------------------------------------------------------------
# Create sequences
# -------------------------------------------------------------
def create_sequences(df, feature_cols, target_col="sales", seq_len=12):
    X, y = [], []

    values = df[feature_cols + [target_col]].values

    for i in range(seq_len, len(values)):
        X.append(values[i - seq_len:i, :-1])
        y.append(values[i, -1])

    return np.array(X), np.array(y)


# -------------------------------------------------------------
# Build LSTM model
# -------------------------------------------------------------
def build_lstm(input_shape):
    model = Sequential()
    model.add(LSTM(64, return_sequences=True, activation="tanh",
                   input_shape=input_shape))
    model.add(Dropout(0.2))

    model.add(LSTM(32, activation="tanh"))
    model.add(Dropout(0.2))

    model.add(Dense(16, activation="relu"))
    model.add(Dense(1))

    model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
    return model


# -------------------------------------------------------------
# Train LSTM
# -------------------------------------------------------------
def train_lstm(df, feature_cols, target_col="sales",
               seq_len=12, epochs=20, batch_size=32):

    print(">>> Training LSTM model...")

    scaler = MinMaxScaler()
    df_scaled = df.copy()
    df_scaled[feature_cols + [target_col]] = scaler.fit_transform(
        df_scaled[feature_cols + [target_col]]
    )

    X, y = create_sequences(df_scaled, feature_cols, target_col, seq_len)
    input_shape = (X.shape[1], X.shape[2])

    model = build_lstm(input_shape)

    model.fit(
        X, y,
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )

    print(">>> LSTM training complete.")
    return model, scaler


# -------------------------------------------------------------
# Predict using LSTM
# -------------------------------------------------------------
def predict_lstm(model, df, scaler, feature_cols, seq_len=12):
    """
    Predict next-period demand using the last `seq_len` time steps.
    """

    df_scaled = df.copy()
    df_scaled[feature_cols + ["sales"]] = scaler.transform(
        df_scaled[feature_cols + ["sales"]]
    )

    values = df_scaled[feature_cols + ["sales"]].values
    last_seq = values[-seq_len:, :-1]

    X_input = np.expand_dims(last_seq, axis=0)
    pred_scaled = model.predict(X_input)[0][0]

    # inverse transform
    dummy = np.zeros((1, len(feature_cols) + 1))
    dummy[0, -1] = pred_scaled
    inv = scaler.inverse_transform(dummy)[0, -1]

    return inv
