import pandas as pd
import numpy as np
import glob
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# Load and preprocess
files = glob.glob("*_cleaned.csv")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df = df[df["station"] != "station"]
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values(["station","datetime"]).reset_index(drop=True)
df = df[(df["visibility_m"] > 0) & (df["visibility_m"] <= 6000)]

df["vis_lag1"] = df["visibility_m"].shift(1)
df["vis_lag2"] = df["visibility_m"].shift(2)
df["vis_target"] = df["visibility_m"].shift(-1)
df = df.dropna().reset_index(drop=True)

features = [
    "vis_lag1","vis_lag2",
    "wind_speed_ms","wind_dir_deg",
    "temp_c","dewpoint_c",
    "humidity_percent","pressure_hpa"
]

for c in features + ["vis_target"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

X = df[features].values
y = df["vis_target"].values

n = len(df)
train_end = int(0.7*n)
val_end   = int(0.85*n)

X_train, y_train = X[:train_end], y[:train_end]
X_test,  y_test  = X[val_end:], y[val_end:]

# scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

results = {}
pred_store = {}

def run_model(model, name, scaled=False):
    if scaled:
        model.fit(X_train_scaled, y_train)
        pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))

    results[name] = {"rmse": rmse, "mae": mae}
    pred_store[name] = pred

    print(f"\n{name}")
    print("MAE :", round(mae,2))
    print("RMSE:", round(rmse,2))

# Train models
run_model(LinearRegression(), "Linear Regression", scaled=True)
run_model(DecisionTreeRegressor(max_depth=10), "Decision Tree")
run_model(RandomForestRegressor(n_estimators=200, random_state=42), "Random Forest")
run_model(GradientBoostingRegressor(), "Gradient Boosting")

# Plot separate graph for each model
for name, pred in pred_store.items():
    plt.figure(figsize=(12,5))
    plt.plot(y_test[:800], label="Actual (Test Data)", linewidth=2)
    plt.plot(pred[:800], label=f"Predicted - {name}", linewidth=2)
    plt.title(f"Predicted vs Actual Visibility ({name})")
    plt.xlabel("Time Index")
    plt.ylabel("Visibility (meters)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# Combined plot for comparison
plt.figure(figsize=(12,6))
plt.plot(y_test[:800], label="Actual", linewidth=2)

for name, pred in pred_store.items():
    plt.plot(pred[:800], label=name, linewidth=1)

plt.title("Combined Comparison: Predicted vs Actual (All Models)")
plt.xlabel("Time Index")
plt.ylabel("Visibility (meters)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
