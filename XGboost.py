"""
Time-Series Visibility Prediction using XGBoost + Weather Encoding
"""

import pandas as pd
import numpy as np
import glob
import matplotlib.pyplot as plt

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load & preprocess data
files = glob.glob("*_cleaned.csv")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

df = df[df["station"] != "station"]
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values(["station","datetime"]).reset_index(drop=True)
df = df[(df["visibility_m"] > 0) & (df["visibility_m"] <= 6000)]

# Lag features
df["vis_lag1"] = df["visibility_m"].shift(1)
df["vis_lag2"] = df["visibility_m"].shift(2)
df["vis_target"] = df["visibility_m"].shift(-1)

# Add weather encoding
df["weather"] = df["weather"].fillna("NONE")
weather_encoded = pd.get_dummies(df["weather"], prefix="W")

# Merge encoded columns
df = pd.concat([df, weather_encoded], axis=1)

df = df.dropna().reset_index(drop=True)

# Feature list
base_features = [
    "vis_lag1","vis_lag2",
    "wind_speed_ms","wind_dir_deg",
    "temp_c","dewpoint_c",
    "humidity_percent","pressure_hpa"
]

features = base_features + list(weather_encoded.columns)

for c in features + ["vis_target"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df = df.replace([np.inf,-np.inf],np.nan).dropna().reset_index(drop=True)

X = df[features].values
y = df["vis_target"].values

# Split
n = len(df)
train_end = int(0.7*n)
val_end   = int(0.85*n)

X_train, y_train = X[:train_end], y[:train_end]
X_test,  y_test  = X[val_end:], y[val_end:]

# XGBoost model
model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    objective='reg:squarederror'
)

model.fit(X_train, y_train)
pred = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------
mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))

print("\nXGBoost RESULTS (with Weather Encoding)")
print("-"*45)
print("MAE :", round(mae,2))
print("RMSE:", round(rmse,2))
print("Pred MIN:", np.min(pred))
print("Pred MAX:", np.max(pred))
print("Actual MIN:", np.min(y_test))
print("Actual MAX:", np.max(y_test))

# Plot Pred vs Actual
plt.figure(figsize=(12,5))
plt.plot(y_test[:800], label="Actual", linewidth=2)
plt.plot(pred[:800], label="Predicted", linewidth=2)
plt.title("XGBoost Predicted vs Actual Visibility (with Weather)")
plt.xlabel("Time Index")
plt.ylabel("Visibility (meters)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
