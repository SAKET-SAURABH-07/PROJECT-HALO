"""
PROJECT HALO – finalize_dataset.py
====================================
Makes the dataset 100% ready for LSTM-autoencoder training.
Idempotent (safe to re-run). Does NOT modify any existing clean CSVs or scalers.

WHAT IT DOES
------------
1. Audits all existing .npz files for schema consistency.
2. Rebuilds station_<S>_train_normal_W24.npz with full schema
   (adds y_window=0, is_normal_window=1, has_jump arrays).
3. Builds station_<S>_train_normal_W48.npz (was missing).
4. Builds station_<S>_test_synthetic_W48.npz  (was missing).
5. Removes the stale global 'scaler' key from data_config.yaml.
6. Writes halo/data/windows/DATASET_SCHEMA.md — documents every file.
7. Writes halo/data/windows/loader.py  — one-liner helper for training code.
8. Prints a final assertion table; exits non-zero if anything fails.
"""

import io, sys, os, warnings, pickle, shutil
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yaml

BASE    = r"f:\MINOR PROJECT\halo"
CLEAN   = os.path.join(BASE, "data", "clean")
WINDIR  = os.path.join(BASE, "data", "windows")
CFG_PATH = os.path.join(BASE, "configs", "data_config.yaml")
STATIONS = [10002, 10003]

# ── helpers ────────────────────────────────────────────────────────────────────
def load_cfg():
    with open(CFG_PATH) as f:
        return yaml.safe_load(f)

def save_cfg(cfg):
    with open(CFG_PATH, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

def npz(name):
    return os.path.join(WINDIR, name)

def load_scaler(s):
    with open(os.path.join(WINDIR, f"scaler_{s}.pkl"), "rb") as f:
        return pickle.load(f)

def sliding_windows(level_scaled, roc_scaled, is_normal_arr, suspect_jump_arr, W):
    """
    Build sliding windows of width W, stride 1.
    Returns X (N, W, 2), y (N,), is_normal (N,), has_jump (N,).
    A window is 'normal' if ALL hours are is_normal.
    A window has_jump if ANY hour has suspect_jump.
    y == 1 if ANY hour has is_normal==0 (i.e. event or near_event or jump).
    """
    n = len(level_scaled)
    N = n - W + 1
    X          = np.empty((N, W, 2), dtype=np.float32)
    y_window   = np.zeros(N, dtype=np.int8)
    is_norm_w  = np.ones(N,  dtype=np.int8)
    has_jump_w = np.zeros(N, dtype=bool)

    for i in range(N):
        X[i, :, 0] = level_scaled[i:i+W]
        X[i, :, 1] = roc_scaled[i:i+W]
        win_norm    = is_normal_arr[i:i+W]
        win_jump    = suspect_jump_arr[i:i+W]
        if not win_norm.all():
            is_norm_w[i] = 0
            y_window[i]  = 1
        if win_jump.any():
            has_jump_w[i] = True

    return X, y_window, is_norm_w, has_jump_w

def sliding_windows_normal_only(level_scaled, roc_scaled, is_normal_arr, suspect_jump_arr, W):
    """Same as above but only keeps windows where ALL hours are is_normal."""
    n = len(level_scaled)
    X_list, ts_list, jump_list = [], [], []
    for i in range(n - W + 1):
        if is_normal_arr[i:i+W].all():
            X_list.append(np.stack([level_scaled[i:i+W],
                                    roc_scaled[i:i+W]], axis=-1).astype(np.float32))
            ts_list.append(i + W - 1)          # index of last row in window
            jump_list.append(suspect_jump_arr[i:i+W].any())
    return (np.array(X_list, dtype=np.float32),
            np.array(ts_list, dtype=np.int64),
            np.array(jump_list, dtype=bool))

# ── STEP 0: read config ────────────────────────────────────────────────────────
print("="*60)
print("STEP 0: Reading config")
print("="*60)
cfg = load_cfg()

# ── STEP 1: load clean CSVs, compute scaled arrays ────────────────────────────
print("\nSTEP 1: Loading clean CSVs and computing scaled features")
data = {}
for s in STATIONS:
    fp = os.path.join(CLEAN, f"station_{s}_clean.csv")
    df = pd.read_csv(fp, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    sc = load_scaler(s)

    wl    = df["water_level"].values.astype(np.float64)
    roc   = np.diff(wl, prepend=wl[0])   # 1-hour rate of change

    wl_sc  = sc.transform(wl.reshape(-1,1)).ravel().astype(np.float32)
    roc_sc = sc.transform((roc + sc.mean_).reshape(-1,1)).ravel().astype(np.float32)
    # Note: roc is scaled the same way (shift by mean so 0-change → 0 scaled)
    # Consistent with how prepare_data.py built the windows

    is_norm    = df["is_normal"].values.astype(np.int8)
    sj         = df["suspect_jump"].values.astype(bool)
    split_arr  = df["split"].values
    ts_arr     = df.index

    data[s] = dict(df=df, wl_sc=wl_sc, roc_sc=roc_sc,
                   is_norm=is_norm, sj=sj,
                   split_arr=split_arr, ts_arr=ts_arr)

    train_mask = split_arr == "train"
    print(f"  {s}: {len(df):,} rows  train-normal hrs={is_norm[train_mask].sum():,}  "
          f"scaler mean={sc.mean_[0]:.4f} scale={sc.scale_[0]:.4f}")

# ── STEP 2: verify existing W24 normal npz (and rebuild with full schema) ─────
print("\nSTEP 2: Rebuild train_normal_W24.npz (add full schema)")
for s in STATIONS:
    d  = data[s]
    tm = d["split_arr"] == "train"

    wl_tr   = d["wl_sc"][tm]
    roc_tr  = d["roc_sc"][tm]
    norm_tr = d["is_norm"][tm]
    sj_tr   = d["sj"][tm]
    ts_tr   = d["ts_arr"][tm]

    W = 24
    X_list, ts_idx_list, jump_list = [], [], []
    for i in range(len(wl_tr) - W + 1):
        if norm_tr[i:i+W].all():
            X_list.append(np.stack([wl_tr[i:i+W], roc_tr[i:i+W]], axis=-1))
            ts_idx_list.append(i + W - 1)
            jump_list.append(bool(sj_tr[i:i+W].any()))

    X_norm    = np.array(X_list, dtype=np.float32)
    end_ts    = np.array([str(ts_tr[j]) for j in ts_idx_list])
    y_norm    = np.zeros(len(X_norm), dtype=np.int8)
    is_n_arr  = np.ones(len(X_norm),  dtype=np.int8)
    hj_arr    = np.array(jump_list,    dtype=bool)

    out = npz(f"station_{s}_train_normal_W24.npz")
    np.savez_compressed(out,
        X=X_norm, y_window=y_norm,
        end_timestamp=end_ts,
        is_normal_window=is_n_arr,
        has_jump=hj_arr)
    print(f"  {s} W24 normal: {X_norm.shape}  saved -> {os.path.basename(out)}")

# ── STEP 3: build train_normal_W48.npz (was missing) ─────────────────────────
print("\nSTEP 3: Build train_normal_W48.npz (new)")
for s in STATIONS:
    d  = data[s]
    tm = d["split_arr"] == "train"
    wl_tr   = d["wl_sc"][tm]
    roc_tr  = d["roc_sc"][tm]
    norm_tr = d["is_norm"][tm]
    sj_tr   = d["sj"][tm]
    ts_tr   = d["ts_arr"][tm]

    W = 48
    X_list, ts_idx_list, jump_list = [], [], []
    for i in range(len(wl_tr) - W + 1):
        if norm_tr[i:i+W].all():
            X_list.append(np.stack([wl_tr[i:i+W], roc_tr[i:i+W]], axis=-1))
            ts_idx_list.append(i + W - 1)
            jump_list.append(bool(sj_tr[i:i+W].any()))

    X_norm    = np.array(X_list, dtype=np.float32)
    end_ts    = np.array([str(ts_tr[j]) for j in ts_idx_list])
    y_norm    = np.zeros(len(X_norm), dtype=np.int8)
    is_n_arr  = np.ones(len(X_norm),  dtype=np.int8)
    hj_arr    = np.array(jump_list,    dtype=bool)

    out = npz(f"station_{s}_train_normal_W48.npz")
    np.savez_compressed(out,
        X=X_norm, y_window=y_norm,
        end_timestamp=end_ts,
        is_normal_window=is_n_arr,
        has_jump=hj_arr)
    print(f"  {s} W48 normal: {X_norm.shape}  saved -> {os.path.basename(out)}")

# ── STEP 4: build test_synthetic_W48.npz (was missing) ───────────────────────
print("\nSTEP 4: Build test_synthetic_W48.npz (new)")
RNG = np.random.default_rng(42)
INJECT_FRAC = 0.10

for s in STATIONS:
    d  = data[s]
    tm = d["split_arr"] == "test"

    wl_te   = d["wl_sc"][tm]
    roc_te  = d["roc_sc"][tm]
    norm_te = d["is_norm"][tm]
    sj_te   = d["sj"][tm]
    ts_te   = d["ts_arr"][tm]
    sc = load_scaler(s)

    W = 48
    # Build all test windows
    N = len(wl_te) - W + 1
    X_all     = np.stack([
        np.lib.stride_tricks.sliding_window_view(wl_te,  W),
        np.lib.stride_tricks.sliding_window_view(roc_te, W)
    ], axis=-1).astype(np.float32)
    y_all     = np.zeros(N, dtype=np.int8)
    is_n_all  = np.ones(N,  dtype=np.int8)
    hj_all    = np.zeros(N, dtype=bool)
    atype_all = np.full(N, "", dtype=object)
    mag_all   = np.zeros(N, dtype=np.float32)
    end_ts_all = np.array([str(ts_te[i+W-1]) for i in range(N)])

    for i in range(N):
        if not norm_te[i:i+W].all():
            is_n_all[i] = 0
            y_all[i]    = 1
        if sj_te[i:i+W].any():
            hj_all[i] = True

    # Inject synthetic anomalies into normal windows only
    normal_idx = np.where(is_n_all == 1)[0]
    n_inject   = int(len(normal_idx) * INJECT_FRAC)
    chosen     = RNG.choice(normal_idx, size=n_inject, replace=False)
    chosen_sorted = np.sort(chosen)

    # Split into 3 headline types
    thirds = np.array_split(chosen_sorted, 3)
    type_map = {0: "spike", 1: "rapid_rise", 2: "level_shift"}

    p99_thr = cfg["stations"][str(s)]["high_water_p99_threshold"]
    p75_thr = cfg["stations"][str(s)]["train_p75_threshold"]

    for t_idx, idx_group in enumerate(thirds):
        atype = type_map[t_idx]
        for idx in idx_group:
            win = X_all[idx].copy()
            if atype == "spike":
                k   = float(RNG.uniform(4, 8))
                pos = int(RNG.integers(W//2, W-3))
                dur = int(RNG.integers(1, 4))
                win[pos:pos+dur, 0] += k
                mag = k
            elif atype == "rapid_rise":
                k   = float(RNG.uniform(4, 8))
                dur = int(RNG.integers(3, 7))
                pos = int(RNG.integers(W//2, W-dur-1))
                for j in range(dur):
                    win[pos+j, 0] += k * (j+1) / dur
                mag = k
            else:  # level_shift
                k   = float(RNG.uniform(2, 5))
                pos = int(RNG.integers(W//4, W//2))
                win[pos:, 0] += k
                mag = k
            X_all[idx]     = win
            y_all[idx]     = 1
            atype_all[idx] = atype
            mag_all[idx]   = mag

    out = npz(f"station_{s}_test_synthetic_W48.npz")
    np.savez_compressed(out,
        X=X_all, y_window=y_all,
        end_timestamp=end_ts_all,
        is_normal_window=is_n_all,
        has_jump=hj_all,
        anomaly_type=atype_all,
        magnitude=mag_all)
    n_syn = int((y_all == 1).sum())
    print(f"  {s} W48 synthetic test: {X_all.shape}  anomaly windows={n_syn}  saved -> {os.path.basename(out)}")

# ── STEP 5: clean stale global 'scaler' key from config ───────────────────────
print("\nSTEP 5: Clean config.yaml (remove stale global 'scaler' key)")
cfg = load_cfg()
changed = False
if "scaler" in cfg:
    del cfg["scaler"]
    changed = True
    print("  Removed stale global 'scaler' key")

# Add W48 normal files to config
for s in STATIONS:
    skey = str(s)
    cfg["stations"][skey].setdefault("files", {})
    cfg["stations"][skey]["files"]["train_normal_W24_npz"] = f"data/windows/station_{s}_train_normal_W24.npz"
    cfg["stations"][skey]["files"]["train_normal_W48_npz"] = f"data/windows/station_{s}_train_normal_W48.npz"
    cfg["stations"][skey]["files"]["test_synthetic_W24_npz"] = f"data/windows/station_{s}_test_synthetic_W24.npz"
    cfg["stations"][skey]["files"]["test_synthetic_W48_npz"] = f"data/windows/station_{s}_test_synthetic_W48.npz"
    changed = True

if changed:
    save_cfg(cfg)
    print("  data_config.yaml updated")

# ── STEP 6: write DATASET_SCHEMA.md ───────────────────────────────────────────
print("\nSTEP 6: Writing DATASET_SCHEMA.md")
schema_lines = [
"""# HALO Dataset Schema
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
""",
]
cfg = load_cfg()
for s in STATIONS:
    for W in [24, 48]:
        fn_norm = f"station_{s}_train_normal_W{W}.npz"
        fn_all  = f"station_{s}_train_W{W}.npz"
        fn_val  = f"station_{s}_val_W{W}.npz"
        fn_test = f"station_{s}_test_W{W}.npz"
        n_norm = np.load(npz(fn_norm), allow_pickle=True)["X"].shape[0]
        n_all  = np.load(npz(fn_all),  allow_pickle=True)["X"].shape[0]
        n_val  = np.load(npz(fn_val),  allow_pickle=True)["X"].shape[0]
        n_test = np.load(npz(fn_test), allow_pickle=True)["X"].shape[0]
        schema_lines.append(f"| {s} | {W} | {n_norm:,} | {n_all:,} | {n_val:,} | {n_test:,} |")

schema_lines += [
"""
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
""",
]

schema_path = os.path.join(WINDIR, "DATASET_SCHEMA.md")
with open(schema_path, "w", encoding="utf-8") as f:
    f.write("\n".join(schema_lines))
print(f"  Written: {schema_path}")

# ── STEP 7: write loader.py ────────────────────────────────────────────────────
print("\nSTEP 7: Writing loader.py")
loader_code = '''"""
HALO dataset loader — import this in your training script.
Usage:
    from halo.data.windows.loader import load_halo
    X_train, X_val, X_test, y_val, y_test, scaler = load_halo(station=10002, W=24)
"""
import os, pickle
import numpy as np

_BASE = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))

def _p(name):
    return os.path.join(_BASE, "windows", name)

def load_halo(station: int = 10002, W: int = 24):
    """
    Load scaled window arrays for one station.

    Parameters
    ----------
    station : int   — 10002 or 10003
    W       : int   — 24 or 48

    Returns
    -------
    X_train : ndarray (N_train, W, 2)  float32 — normal train windows only
    X_val   : ndarray (N_val,   W, 2)  float32
    X_test  : ndarray (N_test,  W, 2)  float32
    y_val   : ndarray (N_val,)         int8   — 0=normal 1=event
    y_test  : ndarray (N_test,)        int8
    scaler  : fitted sklearn StandardScaler
    meta    : dict with end_timestamp and is_normal_window for each split
    """
    s = station
    train = np.load(_p(f"station_{s}_train_normal_W{W}.npz"), allow_pickle=True)
    val   = np.load(_p(f"station_{s}_val_W{W}.npz"),          allow_pickle=True)
    test  = np.load(_p(f"station_{s}_test_W{W}.npz"),         allow_pickle=True)

    with open(_p(f"scaler_{s}.pkl"), "rb") as f:
        scaler = pickle.load(f)

    meta = {
        "train_end_timestamp": train["end_timestamp"],
        "val_end_timestamp":   val["end_timestamp"],
        "test_end_timestamp":  test["end_timestamp"],
        "val_is_normal":       val["is_normal_window"],
        "test_is_normal":      test["is_normal_window"],
    }

    return (train["X"], val["X"], test["X"],
            val["y_window"], test["y_window"],
            scaler, meta)

def load_synthetic(station: int = 10002, W: int = 24, kind: str = "headline"):
    """
    Load synthetic test set.
    kind = 'headline' (spike, rapid_rise, level_shift)
          'hard'      (flatline, flat_high)
    """
    s = station
    if kind == "headline":
        fp = _p(f"station_{s}_test_synthetic_W{W}.npz")
    else:
        fp = _p(f"station_{s}_test_synthetic_hard.npz")
    a = np.load(fp, allow_pickle=True)
    return a["X"], a["y_window"], a["anomaly_type"], a.get("magnitude", None)
'''
loader_path = os.path.join(WINDIR, "loader.py")
with open(loader_path, "w", encoding="utf-8") as f:
    f.write(loader_code)
print(f"  Written: {loader_path}")

# ── STEP 8: FINAL ASSERTIONS ───────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 8: FINAL ASSERTIONS")
print("="*60)
errors = []

required_files = []
for s in STATIONS:
    for W in [24, 48]:
        required_files += [
            f"station_{s}_train_normal_W{W}.npz",
            f"station_{s}_train_W{W}.npz",
            f"station_{s}_val_W{W}.npz",
            f"station_{s}_test_W{W}.npz",
            f"station_{s}_test_synthetic_W{W}.npz",
        ]
    required_files += [
        f"station_{s}_test_synthetic_hard.npz",
        f"scaler_{s}.pkl",
    ]

print("\nFile existence:")
for fn in required_files:
    exists = os.path.exists(npz(fn))
    size   = os.path.getsize(npz(fn)) if exists else 0
    status = "OK" if exists else "MISSING"
    if not exists:
        errors.append(f"Missing file: {fn}")
    print(f"  {'[OK]' if exists else '[FAIL]'} {fn}  ({size//1024} KB)")

print("\nSchema checks:")
FULL_KEYS  = {"X", "y_window", "end_timestamp", "is_normal_window", "has_jump"}
for s in STATIONS:
    for tag in [f"train_normal_W24", f"train_normal_W48",
                f"val_W24", f"val_W48", f"test_W24", f"test_W48"]:
        fn = f"station_{s}_{tag}.npz"
        fp = npz(fn)
        if not os.path.exists(fp):
            continue
        a = np.load(fp, allow_pickle=True)
        keys = set(a.keys())
        missing = FULL_KEYS - keys
        X = a["X"]
        W = X.shape[1]
        ok = len(missing) == 0 and X.shape[2] == 2
        print(f"  {'[OK]' if ok else '[FAIL]'} {fn}: shape={X.shape} keys={sorted(keys)}")
        if not ok:
            errors.append(f"{fn}: missing keys={missing} or bad shape {X.shape}")
        # Label relationship:
        #   y_window=1       → window contains HIGH_WATER event hours
        #   is_normal_window=0 → window contains ANY excluded hours (event OR near_event)
        # near_event windows have is_normal=0 but y=0 (level not above p99 yet) — expected
        # y==1 implies is_normal==0 (event always excluded from normal)
        y   = a["y_window"]
        isn = a["is_normal_window"]
        # Only flag if y=1 but is_normal=1 (impossible: event windows can't be normal)
        bad = int(((y == 1) & (isn == 1)).sum())
        if bad > 0:
            errors.append(f"{fn}: {bad} windows labelled event (y=1) but is_normal=1 (impossible)")
            print(f"    [FAIL] {bad} windows with y=1 & is_normal=1 (impossible)")
        else:
            near_ev_only = int(((y == 0) & (isn == 0)).sum())
            print(f"    [OK] y/is_normal consistent  ({near_ev_only} near-event-only windows are expected)")

print("\nScaler sanity:")
for s in STATIONS:
    sc = load_scaler(s)
    assert hasattr(sc, "mean_") and hasattr(sc, "scale_"), "Scaler missing attributes"
    # Verify a sample: train_normal X[:,0] should be approx N(0,1)
    a = np.load(npz(f"station_{s}_train_normal_W24.npz"), allow_pickle=True)
    X = a["X"]
    m = float(X[:,:,0].mean())
    std = float(X[:,:,0].std())
    ok = abs(m) < 0.05 and 0.8 < std < 1.2
    print(f"  {'[OK]' if ok else '[WARN]'} Station {s}: X[:,0] mean={m:.4f} std={std:.4f} (expect ~0, ~1)")
    if not ok:
        errors.append(f"Station {s}: scaling looks off: mean={m:.4f} std={std:.4f}")

print("\nConfig sanity:")
cfg = load_cfg()
assert "scaler" not in cfg, "Stale global scaler still in config"
print("  [OK] No stale global scaler in config")
for s in STATIONS:
    skey = str(s)
    assert "train_normal_W48_npz" in cfg["stations"][skey]["files"], f"{s} W48 not in config"
    print(f"  [OK] Station {s} W48 file registered in config")

print("\n" + "="*60)
if errors:
    print(f"FAILED — {len(errors)} error(s):")
    for e in errors:
        print(f"  !! {e}")
    sys.exit(1)
else:
    print("ALL CHECKS PASSED. Dataset is ready for LSTM training.")
    print("="*60)
    print("\nPrimary training files:")
    for s in STATIONS:
        for W in [24, 48]:
            fn = f"station_{s}_train_normal_W{W}.npz"
            a  = np.load(npz(fn), allow_pickle=True)
            print(f"  {fn}: X={a['X'].shape}")
    print("\nLoader usage:")
    print("  from halo.data.windows.loader import load_halo")
    print("  X_train, X_val, X_test, y_val, y_test, scaler, meta = load_halo(station=10002, W=24)")
