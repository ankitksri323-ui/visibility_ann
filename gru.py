"""
Optimized Visibility Prediction Model (Colab-Friendly)
Modified as requested:
- Max visibility capped at 6000
- Added predicted/actual max & min
- Added zoomed graph (first 800 samples)
- Added full test graph
"""

import pandas as pd
import numpy as np
import glob
import gc
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense
from tensorflow.keras.callbacks import EarlyStopping

# PARAMETERS
sequence_len = 6
TARGET_STATION = "VIDP"


candidates = glob.glob(f"{TARGET_STATION}_cleaned.csv")
if not candidates:
    candidates = glob.glob(f"{TARGET_STATION}*cleaned.csv")
if not candidates:
    raise FileNotFoundError(f"No cleaned CSV found for station {TARGET_STATION}.")

file_path = candidates[0]
print("Using file:", file_path)

df = pd.read_csv(file_path)

# PREPROCESSING
df = df[df["station"] != "station"]
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)

# Cap visibility at 6000
df["visibility_m"] = df["visibility_m"].clip(0, 6000)

# Filter invalid visibility
df = df[(df["visibility_m"] > 0) & (df["visibility_m"] <= 6000)]
df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

df["weather"] = df["weather"].fillna("NONE")
df["cloud"]   = df["cloud"].fillna("NONE")

df["weather_code"] = df["weather"].astype("category").cat.codes
df["cloud_code"]   = df["cloud"].astype("category").cat.codes

features = [
    "visibility_m",
    "wind_speed_ms","wind_dir_deg",
    "temp_c","dewpoint_c",
    "humidity_percent","pressure_hpa",
    "weather_code", "cloud_code"
]

df = df[features].astype("float32")

# SCALING
scaler = StandardScaler()
scaled = scaler.fit_transform(df.values).astype("float32")

# SEQUENCE CREATION
X, y = [], []

for i in range(len(scaled) - sequence_len):
    X.append(scaled[i:i+sequence_len])
    y.append(scaled[i+sequence_len][0])  # visibility target

X = np.array(X, dtype="float32")
y = np.array(y, dtype="float32")

print("X shape:", X.shape)
print("y shape:", y.shape)

# TRAIN / VAL / TEST SPLIT
n = len(X)
train_end = int(0.70 * n)
val_end   = int(0.85 * n)

X_train, y_train = X[:train_end], y[:train_end]
X_val,   y_val   = X[train_end:val_end], y[train_end:val_end]
X_test,  y_test  = X[val_end:], y[val_end:]

test_rows_for_inverse = X_test[:, -1, :]

y_test_actual = scaler.inverse_transform(
    np.hstack([
        y_test.reshape(-1,1),
        test_rows_for_inverse[:,1:]
    ])
)[:,0]

# CLEAR GPU/TPU SESSION
gc.collect()
tf.keras.backend.clear_session()

# GRU MODEL
model = Sequential([
    GRU(32, return_sequences=False, input_shape=(sequence_len, X.shape[2])),
    Dense(16, activation="relu"),
    Dense(1)
])

model.compile(optimizer="adam", loss="mse", metrics=["mae"])

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=25,
    batch_size=32,
    callbacks=[EarlyStopping(patience=4, restore_best_weights=True)],
    verbose=1
)
# PREDICT
y_pred_scaled = model.predict(X_test)

y_pred_actual = scaler.inverse_transform(
    np.hstack([
        y_pred_scaled,
        test_rows_for_inverse[:, 1:]
    ])
)[:,0]

# Cap predictions at 6000 meters
y_pred_actual = np.clip(y_pred_actual, 0, 6000)

#RESULTS
print("\n===== RESULTS =====")
print("Actual Max Visibility:", round(np.max(y_test_actual), 2))
print("Actual Min Visibility:", round(np.min(y_test_actual), 2))
print("Predicted Max Visibility:", round(np.max(y_pred_actual), 2))
print("Predicted Min Visibility:", round(np.min(y_pred_actual), 2))

mae = mean_absolute_error(y_test_actual, y_pred_actual)
rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))

print("Model MAE:", round(mae, 2))
print("Model RMSE:", round(rmse, 2))

# PLOT 
plt.figure(figsize=(12,5))
plt.plot(y_test_actual[:800], label="Actual", linewidth=2)
plt.plot(y_pred_actual[:800], label="Predicted", linewidth=2)
plt.title("GRU Predicted vs Actual Visibility")
plt.xlabel("Time Index")
plt.ylabel("Visibility (meters)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# PLOT 
plt.figure(figsize=(14,6))
plt.plot(y_test_actual, label="Actual", linewidth=1)
plt.plot(y_pred_actual, label="Predicted", linewidth=1, linestyle="dashed")
plt.title("GRU Predicted vs Actual Visibility (Full Test Set)")
plt.xlabel("Time Index")
plt.ylabel("Visibility (meters)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()