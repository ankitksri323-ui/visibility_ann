"""
LSTM Basic Model (Light Version)
- Single station (VIDP)
- Window size = 8
- Lightweight for local CPU
"""

import pandas as pd
import numpy as np
import glob
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping

# ----- PARAMETERS -----
sequence_len = 8
TARGET_STATION = "VIDP"

# ----- LOAD CLEAN FILES -----
files = glob.glob("*_cleaned.csv")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

df = df[df["station"] != "station"]
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values(["station","datetime"]).reset_index(drop=True)

df = df[(df["visibility_m"] > 0) & (df["visibility_m"] <= 6000)]
df["weather"] = df["weather"].fillna("NONE")
df["cloud"]   = df["cloud"].fillna("NONE")

# ----- FILTER ONLY TARGET STATION -----
df_s = df[df["station"] == TARGET_STATION].reset_index(drop=True)

if len(df_s) < 300:
    raise ValueError("Not enough data for selected station")

print(f"Training for station: {TARGET_STATION}, rows: {len(df_s)}")

# One-hot encode
weather = pd.get_dummies(df_s["weather"], prefix="W")
cloud   = pd.get_dummies(df_s["cloud"], prefix="C")
df_s = pd.concat([df_s, weather, cloud], axis=1)

features = [
    "visibility_m",
    "wind_speed_ms","wind_dir_deg",
    "temp_c","dewpoint_c",
    "humidity_percent","pressure_hpa"
] + list(weather.columns) + list(cloud.columns)

df_s = df_s.replace([np.inf,-np.inf], np.nan).dropna().reset_index(drop=True)

# Scaling
data = df_s[features].values
scaler = StandardScaler()
data_scaled = scaler.fit_transform(data)

# ----- SEQUENCE WINDOW CREATION -----
X, y = [], []
for i in range(len(data_scaled) - sequence_len):
    X.append(data_scaled[i:i+sequence_len])
    y.append(data_scaled[i+sequence_len][0])  # visibility next step

X, y = np.array(X), np.array(y)

# Train/Val/Test split
n = len(X)
train_end = int(0.7*n)
val_end   = int(0.85*n)

X_train, y_train = X[:train_end], y[:train_end]
X_val,   y_val   = X[train_end:val_end], y[train_end:val_end]
X_test,  y_test  = X[val_end:], y[val_end:]

# Baseline (lag1)
baseline_pred = X_test[:,-1,0]

# True y_test values in real scale:
y_test_true = scaler.inverse_transform(
    np.hstack([X_test[:,-1,:1], X_test[:,-1,1:]])
)[:,0]

# ----- MODEL -----
model = Sequential([
    LSTM(32, return_sequences=False, input_shape=(sequence_len, X.shape[2])),
    Dense(1)
])

model.compile(optimizer="adam", loss="mse", metrics=["mae"])

model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=32,
    callbacks=[EarlyStopping(patience=4, restore_best_weights=True)],
    verbose=1
)

# Predict
y_pred = model.predict(X_test)
y_pred_actual = scaler.inverse_transform(
    np.hstack([y_pred, X_test[:,-1,1:]])
)[:,0]

# ----- METRICS -----
baseline_mae = mean_absolute_error(y_test_true, baseline_pred)
baseline_rmse = np.sqrt(mean_squared_error(y_test_true, baseline_pred))
mae = mean_absolute_error(y_test_true, y_pred_actual)
rmse = np.sqrt(mean_squared_error(y_test_true, y_pred_actual))

print("\n--- LSTM Basic (VIDP) ---")
print("Baseline MAE:", round(baseline_mae,2))
print("LSTM MAE:", round(mae,2))
print("Improvement:", round(baseline_mae - mae,2))
print("Baseline RMSE:", round(baseline_rmse,2))
print("LSTM RMSE:", round(rmse,2))
