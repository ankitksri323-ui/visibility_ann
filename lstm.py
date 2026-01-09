# ============================================================
#  Spatio-Temporal Visibility Prediction (Real Project Version)
#  Stations: VIDP, VABB, VECC, VOMM
#  - Per-station scaling
#  - Time features (hour/season, sine-cosine)
#  - Target = Δvisibility (future - current)
#  - Temporal encoder = CNN + LSTM
#  - Spatial encoder = simple GCN over station graph
# ============================================================

import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

import torch
import torch.nn as nn
import torch.optim as optim

# CONFIG / HYPERPARAMS
STATIONS = ["VIDP", "VABB", "VECC", "VOMM"]

DATA_DIR = "/content"   

STATION_FILES = {
    "VIDP": f"{DATA_DIR}/VIDP_cleaned.csv",
    "VABB": f"{DATA_DIR}/VABB_cleaned.csv",
    "VECC": f"{DATA_DIR}/VECC_cleaned.csv",
    "VOMM": f"{DATA_DIR}/VOMM_cleaned.csv",
}

WINDOW = 24          # past timesteps used as input
HORIZON = 1          # predict 1 step ahead
TRAIN_RATIO = 0.8    
BATCH_SIZE = 64
EPOCHS = 50
LR = 1e-3
VIS_MAX = 6000.0     

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# LOAD + CLEAN + TIME FEATURES
def load_station_df(path, station):
    df = pd.read_csv(path)

    df = df[df["station"] == station].copy()

    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime")

    # add time-of-day/season features
    df["hour"] = df["datetime"].dt.hour
    df["dayofyear"] = df["datetime"].dt.dayofyear
    df["month"] = df["datetime"].dt.month

    # cyclic encodings
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["doy_sin"] = np.sin(2 * np.pi * df["dayofyear"] / 365)
    df["doy_cos"] = np.cos(2 * np.pi * df["dayofyear"] / 365)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns.tolist()
    if "visibility_m" not in numeric_cols:
        raise ValueError(f"'visibility_m' not found as numeric column in {path}")

    # keep datetime + numeric columns
    df = df[["datetime"] + numeric_cols].copy()

    # interpolate numeric data by time
    df = df.set_index("datetime")
    df[numeric_cols] = df[numeric_cols].interpolate(method="time").ffill().bfill()
    df = df.reset_index()

    return df, numeric_cols

dfs = {}
numeric_cols_ref = None

for st in STATIONS:
    path = STATION_FILES[st]
    if not os.path.exists(path):
        raise FileNotFoundError(f"File for {st} not found at {path}")
    df_st, numeric_cols = load_station_df(path, st)
    dfs[st] = df_st

    if numeric_cols_ref is None:
        numeric_cols_ref = numeric_cols
    else:
        if set(numeric_cols_ref) != set(numeric_cols):
            raise ValueError(f"Numeric columns mismatch for station {st}")

numeric_cols = numeric_cols_ref
TARGET_COL = "visibility_m"
FEATURE_COLS = [c for c in numeric_cols if c != TARGET_COL]

print("Features:", FEATURE_COLS)
print("Target:", TARGET_COL)

# ALIGN TIME ACROSS STATIONS

common_times = set(dfs[STATIONS[0]]["datetime"])
for st in STATIONS[1:]:
    common_times &= set(dfs[st]["datetime"])

common_times = sorted(list(common_times))
if len(common_times) < WINDOW + HORIZON + 10:
    raise ValueError("Not enough common timestamps across all stations.")

for st in STATIONS:
    df = dfs[st]
    df = df[df["datetime"].isin(common_times)].sort_values("datetime").reset_index(drop=True)
    dfs[st] = df

T = len(common_times)
num_nodes = len(STATIONS)
num_features = len(FEATURE_COLS)
print("Aligned timesteps:", T)

# PER-STATION SCALING & BUILD ARRAYS
T_train_idx = int(T * TRAIN_RATIO)

feature_scalers = {}
X_scaled = np.zeros((T, num_nodes, num_features), dtype=np.float32)
vis_raw = np.zeros((T, num_nodes), dtype=np.float32)

for node_idx, st in enumerate(STATIONS):
    df = dfs[st]

    # clip visibility to physical range [0, VIS_MAX]
    vis = np.clip(df[TARGET_COL].values.astype(np.float32), 0.0, VIS_MAX)
    vis_raw[:, node_idx] = vis

    feats = df[FEATURE_COLS].values.astype(np.float32)
    scaler = StandardScaler()
    scaler.fit(feats[:T_train_idx])           # fit on training time slice only
    feature_scalers[st] = scaler
    feats_scaled = scaler.transform(feats)
    X_scaled[:, node_idx, :] = feats_scaled

print("X_scaled shape:", X_scaled.shape)   # (T, N, F)
print("vis_raw shape:", vis_raw.shape)

# BUILD WINDOWED SEQUENCES + Δvis TARGET
def build_sequences(X, vis, window, horizon):
    """
    X: (T, N, F) scaled features
    vis: (T, N) raw visibility (meters)
    Returns:
        X_seq:      (S, W, N, F)
        delta_seq:  (S, N)   future_vis - last_vis
        last_vis:   (S, N)
        fut_vis:    (S, N)
    """
    T_total = X.shape[0]
    num_nodes = X.shape[1]
    num_features = X.shape[2]

    S = T_total - window - horizon + 1
    X_seq = np.zeros((S, window, num_nodes, num_features), dtype=np.float32)
    delta_seq = np.zeros((S, num_nodes), dtype=np.float32)
    last_vis_seq = np.zeros((S, num_nodes), dtype=np.float32)
    fut_vis_seq = np.zeros((S, num_nodes), dtype=np.float32)

    for i in range(S):
        X_seq[i] = X[i:i+window]
        last_vis = vis[i+window-1]
        fut_vis = vis[i+window+horizon-1]
        delta = fut_vis - last_vis

        last_vis_seq[i] = last_vis
        fut_vis_seq[i] = fut_vis
        delta_seq[i] = delta

    return X_seq, delta_seq, last_vis_seq, fut_vis_seq

X_seq, y_delta_raw, last_vis, fut_vis = build_sequences(X_scaled, vis_raw, WINDOW, HORIZON)
S = X_seq.shape[0]
print("Samples (S):", S)

train_size = int(S * TRAIN_RATIO)

X_train = X_seq[:train_size]
X_val   = X_seq[train_size:]
y_delta_train_raw = y_delta_raw[:train_size]
y_delta_val_raw   = y_delta_raw[train_size:]
last_vis_val      = last_vis[train_size:]
fut_vis_val       = fut_vis[train_size:]

# PER-STATION SCALING FOR Δvis TARGET
target_scalers = {}
y_delta_scaled = np.zeros_like(y_delta_raw, dtype=np.float32)

for node_idx, st in enumerate(STATIONS):
    scaler = StandardScaler()
    train_deltas = y_delta_train_raw[:, node_idx].reshape(-1, 1)
    scaler.fit(train_deltas)
    target_scalers[st] = scaler

    all_deltas = y_delta_raw[:, node_idx].reshape(-1, 1)
    y_delta_scaled[:, node_idx] = scaler.transform(all_deltas).ravel()

y_train = y_delta_scaled[:train_size]
y_val   = y_delta_scaled[train_size:]

X_train_t = torch.from_numpy(X_train)
y_train_t = torch.from_numpy(y_train)
X_val_t   = torch.from_numpy(X_val)
y_val_t   = torch.from_numpy(y_val)

# STATION GRAPH 
A = np.ones((num_nodes, num_nodes), dtype=np.float32)
deg = A.sum(axis=1)
D_inv_sqrt = np.diag(1.0 / np.sqrt(deg))
A_hat = D_inv_sqrt @ A @ D_inv_sqrt
adj = torch.tensor(A_hat, dtype=torch.float32).to(device)
#  MODEL
class GraphConvLayer(nn.Module):
    def __init__(self, in_dim, out_dim, adj):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim)
        self.register_buffer("A_hat", adj)

    def forward(self, x):
        # x: (B, N, in_dim)
        ax = torch.matmul(self.A_hat, x)   # (B, N, in_dim)
        out = self.W(ax)
        return torch.relu(out)

class SimpleGCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, adj, dropout=0.2):
        super().__init__()
        self.gc1 = GraphConvLayer(in_dim, hidden_dim, adj)
        self.gc2 = GraphConvLayer(hidden_dim, out_dim, adj)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.gc1(x)
        x = self.dropout(x)
        x = self.gc2(x)
        return x

class TemporalEncoder(nn.Module):

    def __init__(self, num_features, cnn_hidden=64, lstm_hidden=64):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(num_features, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, cnn_hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=lstm_hidden,
            batch_first=True
        )
        self.out_dim = cnn_hidden + lstm_hidden
        self.proj = nn.Linear(self.out_dim, cnn_hidden)  # unify size

    def forward(self, x):
        # x: (B*N, W, F)
        Bn, W, F = x.shape

        # CNN path
        x_cnn = x.permute(0, 2, 1)          # (B*N, F, W)
        h_cnn = self.cnn(x_cnn).squeeze(-1) # (B*N, cnn_hidden)

        # LSTM path
        _, (h_last, _) = self.lstm(x)       # h_last: (1, B*N, lstm_hidden)
        h_lstm = h_last.squeeze(0)          # (B*N, lstm_hidden)

        h = torch.cat([h_cnn, h_lstm], dim=-1)  # (B*N, cnn_hidden + lstm_hidden)
        h = torch.relu(self.proj(h))            # (B*N, cnn_hidden)
        return h

class CNN_LSTM_GNN_Visibility(nn.Module):
    def __init__(self, num_nodes, num_features, window,
                 cnn_hidden=64, gnn_hidden=64, adj=None):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_features = num_features
        self.window = window

        self.temporal = TemporalEncoder(num_features, cnn_hidden=cnn_hidden, lstm_hidden=cnn_hidden)
        self.gnn = SimpleGCN(cnn_hidden, gnn_hidden, gnn_hidden, adj)
        self.fc = nn.Linear(gnn_hidden, 1)

    def forward(self, x):
        """
        x: (B, W, N, F)
        returns Δvis predictions: (B, N)
        """
        B, W, N, F = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B*N, W, F)  # (B*N, W, F)

        temp_emb = self.temporal(x)   # (B*N, cnn_hidden)
        temp_emb = temp_emb.reshape(B, N, -1)

        gnn_out = self.gnn(temp_emb)  # (B, N, gnn_hidden)
        delta_pred = self.fc(gnn_out).squeeze(-1)  # (B, N)
        return delta_pred

model = CNN_LSTM_GNN_Visibility(
    num_nodes=num_nodes,
    num_features=num_features,
    window=WINDOW,
    cnn_hidden=64,
    gnn_hidden=64,
    adj=adj
).to(device)

criterion = nn.SmoothL1Loss()
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)

print(model)

# 9. TRAINING LOOP
def iterate_minibatches(X_t, y_t, batch_size):
    n = X_t.shape[0]
    idx = np.arange(n)
    np.random.shuffle(idx)
    for start in range(0, n, batch_size):
        end = start + batch_size
        b = idx[start:end]
        yield X_t[b], y_t[b]

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_losses = []

    for Xb, yb in iterate_minibatches(X_train_t, y_train_t, BATCH_SIZE):
        Xb = Xb.to(device).float()
        yb = yb.to(device).float()

        optimizer.zero_grad()
        preds = model(Xb)
        loss = criterion(preds, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        train_losses.append(loss.item())

    model.eval()
    val_losses = []
    with torch.no_grad():
        n_val = X_val_t.shape[0]
        for start in range(0, n_val, BATCH_SIZE):
            end = start + BATCH_SIZE
            Xb = X_val_t[start:end].to(device).float()
            yb = y_val_t[start:end].to(device).float()
            preds = model(Xb)
            val_losses.append(criterion(preds, yb).item())

    print(f"Epoch {epoch:02d}/{EPOCHS} | Train Loss: {np.mean(train_losses):.5f} | Val Loss: {np.mean(val_losses):.5f}")

# EVALUATION IN METERS
model.eval()
val_pred_scaled_list = []

with torch.no_grad():
    n_val = X_val_t.shape[0]
    for start in range(0, n_val, BATCH_SIZE):
        end = start + BATCH_SIZE
        Xb = X_val_t[start:end].to(device).float()
        preds = model(Xb)                   # (batch, N)
        val_pred_scaled_list.append(preds.cpu().numpy())

val_pred_scaled = np.concatenate(val_pred_scaled_list, axis=0)  # (S_val, N)
S_val = val_pred_scaled.shape[0]

# inverse scale Δvis and reconstruct absolute visibility
pred_vis_all = np.zeros_like(val_pred_scaled)
true_vis_all = fut_vis_val.copy()  

for node_idx, st in enumerate(STATIONS):
    scaler = target_scalers[st]
    delta_pred_station = scaler.inverse_transform(
        val_pred_scaled[:, node_idx].reshape(-1, 1)
    ).ravel()
    vis_pred_station = last_vis_val[:, node_idx] + delta_pred_station
    vis_pred_station = np.clip(vis_pred_station, 0.0, VIS_MAX)
    pred_vis_all[:, node_idx] = vis_pred_station

# global metrics
y_true_flat = true_vis_all.reshape(-1)
y_pred_flat = pred_vis_all.reshape(-1)

MAE = mean_absolute_error(y_true_flat, y_pred_flat)
RMSE = mean_squared_error(y_true_flat, y_pred_flat) ** 0.5

print("\nFINAL VALIDATION METRICS (Δvis model)")
print(f"MAE  (meters): {MAE:.2f}")
print(f"RMSE (meters): {RMSE:.2f}")

print("\nPer-station metrics:")
for node_idx, st in enumerate(STATIONS):
    yt = true_vis_all[:, node_idx]
    yp = pred_vis_all[:, node_idx]
    mae_st = mean_absolute_error(yt, yp)
    rmse_st = mean_squared_error(yt, yp) ** 0.5
    print(f"{st}: MAE={mae_st:.2f} m | RMSE={rmse_st:.2f} m")


at_zero = np.mean(y_pred_flat <= 1e-3) * 100
at_max = np.mean(y_pred_flat >= VIS_MAX - 1e-3) * 100

print("\n CNN-LSTM-GNN Visibility Model — Full Evaluation Report")
print(f"MAE          : {MAE:.2f} m")
print(f"RMSE         : {RMSE:.2f} m")
print(f"Predicted MIN: {np.min(y_pred_flat):.2f} m")
print(f"Predicted MAX: {np.max(y_pred_flat):.2f} m")
print(f"Actual MIN   : {np.min(y_true_flat):.2f} m")
print(f"Actual MAX   : {np.max(y_true_flat):.2f} m")
print(f"Predictions exactly at 0 m          : {at_zero:.2f}% of cases")
print(f"Predictions exactly at {VIS_MAX:.0f} m : {at_max:.2f}% of cases")

# GRAPHS — ACTUAL vs PREDICTED 
station_to_plot = "VIDP"   # select station
idx = STATIONS.index(station_to_plot)

actual_series = true_vis_all[:, idx]
pred_series = pred_vis_all[:, idx]

# 1) Zoomed view 
plt.figure(figsize=(12, 5))
plt.plot(actual_series[:800], label="Actual", linewidth=2)
plt.plot(pred_series[:800], label="Predicted", linewidth=2)
plt.title(f"Actual vs Predicted Visibility ({station_to_plot})")
plt.xlabel("Time Index (Validation subset)")
plt.ylabel("Visibility (m)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# 2) Full validation view
plt.figure(figsize=(14, 6))
plt.plot(actual_series, label="Actual", linewidth=1.5)
plt.plot(pred_series, label="Predicted", alpha=0.8, linewidth=1.5)
plt.title(f"Actual vs Predicted Visibility ({station_to_plot}) — Full Validation Set")
plt.xlabel("Time Index (Validation subset)")
plt.ylabel("Visibility (m)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()