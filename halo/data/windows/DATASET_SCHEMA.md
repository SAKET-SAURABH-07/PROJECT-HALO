# HALO Dataset Schema
All `.npz` files live in `halo/data/windows/`.
Load with: `np.load(path, allow_pickle=True)`.

## Window array keys (all files)

| Key | Shape | dtype | Meaning |
|-----|-------|-------|---------|
| `X` | `(N, W, 2)` | float32 | Sliding window. **Channel 0**: scaled water_level. **Channel 1**: scaled 1-h rate-of-change. Scaled with per-station `StandardScaler` fitted on train-normal hours. |
| `y_window` | `(N,)` | int8 | 1 if the window contains ANY hour with `is_normal==0` (event, near-event, or jump). 0 otherwise. **Label for evaluation only — never used during training.** |
| `end_timestamp` | `(N,)` | str (ISO) | UTC timestamp of the LAST hour in the window. |
| `is_normal_window` | `(N,)` | int8 | 1 if ALL hours in window are `is_normal`. 0 otherwise. |
| `has_jump` | `(N,)` | bool | True if any hour in window is `suspect_jump`. |

Synthetic files additionally have:

| Key | Shape | dtype | Meaning |
|-----|-------|-------|---------|
| `anomaly_type` | `(N,)` | object/str | `''` (clean), `'spike'`, `'rapid_rise'`, `'level_shift'` (headline), `'flatline'`, `'flat_high'` (hard). |
| `magnitude` | `(N,)` | float32 | Scaled injection magnitude (0 for clean windows). |

## Feature scaling

```
X_scaled = (X_raw - scaler.mean_) / scaler.scale_
```

- Scalers: `scaler_10002.pkl`, `scaler_10003.pkl` (StandardScaler, sklearn)
- Fitted on: train-split `is_normal==1` hours only
- Station 10002: mean=0.5361, scale=0.1870
- Station 10003: mean=0.9855, scale=0.2374

## File inventory

| File | W | Split | Normal only? | Notes |
|------|---|-------|-------------|-------|
| `station_<S>_train_normal_W24.npz` | 24 | train | ✅ Yes | **Primary training file** |
| `station_<S>_train_normal_W48.npz` | 48 | train | ✅ Yes | Alternative wider context |
| `station_<S>_train_W24.npz` | 24 | train | No | Full train (all windows) |
| `station_<S>_train_W48.npz` | 48 | train | No | Full train W48 |
| `station_<S>_val_W24.npz` | 24 | val | No | Evaluation (has labels) |
| `station_<S>_val_W48.npz` | 48 | val | No | Evaluation W48 |
| `station_<S>_test_W24.npz` | 24 | test | No | Evaluation (has labels) |
| `station_<S>_test_W48.npz` | 48 | test | No | Evaluation W48 |
| `station_<S>_test_synthetic_W24.npz` | 24 | test | No | Synthetic anomaly injection W24 |
| `station_<S>_test_synthetic_W48.npz` | 48 | test | No | Synthetic anomaly injection W48 |
| `station_<S>_test_synthetic_hard.npz` | 24 | test | No | Hard synthetic (flatline, flat_high) |

## Window counts

| Station | W | Train-normal | Train-all | Val | Test |
|---------|---|-------------|----------|-----|------|

| 10002 | 24 | 163,765 | 168,284 | 56,079 | 56,080 |
| 10002 | 48 | 162,346 | 168,260 | 56,055 | 56,056 |
| 10003 | 24 | 163,872 | 168,284 | 56,079 | 56,080 |
| 10003 | 48 | 162,553 | 168,260 | 56,055 | 56,056 |

## How to load in training code

```python
import numpy as np, pickle

# Training (unsupervised autoencoder — use normal windows only)
train = np.load("halo/data/windows/station_10002_train_normal_W24.npz", allow_pickle=True)
X_train = train["X"]                   # shape (N, 24, 2)

# Evaluation
val  = np.load("halo/data/windows/station_10002_val_W24.npz",  allow_pickle=True)
test = np.load("halo/data/windows/station_10002_test_W24.npz", allow_pickle=True)
X_val,  y_val  = val["X"],  val["y_window"]
X_test, y_test = test["X"], test["y_window"]

# Scaler (to inverse-transform predictions)
with open("halo/data/windows/scaler_10002.pkl", "rb") as f:
    scaler = pickle.load(f)
```

## Notes
- `y_window` is a **proxy label** from the 99th percentile threshold. Not official flood records.
- Train the autoencoder on `train_normal` only. Use `y_window` only for evaluation.
- Both W=24 and W=48 files are ready; EDA recommends W=48 (ACF at lag 24h = 0.86).
- Do NOT use `train_W24.npz` (all windows) for unsupervised training — it contains event windows.


## Note on Synthetic Hard Sets (v2 Update)
- `station_<S>_test_synthetic_hard.npz` and `station_<S>_test_synthetic_hard_W24.npz` are **SUPERSEDED**.
- `station_<S>_test_synthetic_hard_W48.npz` is **SUPERSEDED**.
- **ACTIVE FOR EVALUATION:** `station_<S>_test_synthetic_hard_W48_v2.npz` and `station_<S>_test_synthetic_hard_W24_v2.npz`. These versions restrict the candidate injection pool strictly to verified `is_normal_window == 1` test windows (10% injection rate, seed 42), guaranteeing zero overlap with historical high-water events or lead-up buffers.
