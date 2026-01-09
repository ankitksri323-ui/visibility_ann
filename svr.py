"""
Time-Series Visibility Prediction using SVR (RBF Kernel)
Predicts next-step visibility using lag features + meteorological parameters
"""

import pandas as pd
import numpy as np
import glob
import matplotlib.pyplot as plt

from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load & Preprocess Dataset
files = glob.glob("*_cleaned.csv")  # Reads all cleaned station CSV files
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

df = df[df["station"] != "station"]
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values(["station", "datetime"]).reset_index(drop=True)

# Filter invalid visibility values
df = df[(df["visibility_m"] > 0) & (df["visibility_m"] <= 6000)]

# Create lag features
df["vis_lag1"] = df["visibility_m"].shift(1)
df["vis_lag2"] = df["visibility_m"].shift(2)

# Target: next visibility
df["vis_target"] = df["visibility_m"].shift(-1)

# Drop rows with NaN lag/target
df = df.dropna().reset_index(drop=True)

# Feature selection
features = [
    "vis_lag1","vis_lag2",
    "wind_speed_ms","wind_dir_deg",
    "temp_c","dewpoint_c",
    "humidity_percent","pressure_hpa"
]

print("\nFeatures used:", features)

for c in features + ["vis_target"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

X = df[features].values
y = df["vis_target"].values

# Train-test split
n = len(df)
train_end = int(0.75*n)

X_train, y_train = X[:train_end], y[:train_end]
X_test,  y_test  = X[train_end:], y[train_end:]

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# SVR Model
model = SVR(kernel='rbf', C=15, gamma='scale')
model.fit(X_train_scaled, y_train)

pred = model.predict(X_test_scaled)

# Evaluation
mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))

print("\nSVR MODEL PERFORMANCE")
print("------------------------------------")
print("MAE :", round(mae,2))
print("RMSE:", round(rmse,2))
print("Predicted MIN:", round(np.min(pred),2))
print("Predicted MAX:", round(np.max(pred),2))
print("Actual MIN   :", round(np.min(y_test),2))
print("Actual MAX   :", round(np.max(y_test),2))

# Plot Predicted vs Actual
plt.figure(figsize=(12,5))
plt.plot(y_test[:800], label="Actual", linewidth=2)
plt.plot(pred[:800], label="Predicted (SVR)", linewidth=2)
plt.title("SVR Visibility Forecast - Predicted vs Actual")
plt.xlabel("Time Index")
plt.ylabel("Visibility (meters)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
