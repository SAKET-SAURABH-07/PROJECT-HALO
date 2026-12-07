"""
recalibrate_muri_mode_b.py
==========================
Recalibrate Muri's Mode B validation threshold with the 2024-08-02 16:00-19:00
dropout window MASKED OUT of the calibration set.

Data unchanged (mad_floor=0.15 original clean CSV and checkpoint).
No retraining — evaluation only.

Outputs:
  reports/muri_threshold_recalibration.csv   -- before/after table
  prints summary to stdout
"""

import os, sys, pickle, warnings
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import torch
warnings.filterwarnings("ignore")

BASE_DIR    = Path(r"F:\MINOR PROJECT\halo")
SCRIPTS_DIR = BASE_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from train_lstm_ae import HALOLSTMAutoencoder
from eval_sensitivity_followups import compute_auprc
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

WIN_DIR  = BASE_DIR / "data" / "windows"
CKPT_DIR = BASE_DIR / "checkpoints" / "cwc"
REP_DIR  = BASE_DIR / "reports"

# ── The dropout window to mask from calibration ────────────────────────
# Hours that contain suspicious readings and should not drive the threshold
DROPOUT_START = pd.Timestamp("2024-08-02 16:00")
DROPOUT_END   = pd.Timestamp("2024-08-02 19:00")  # inclusive

CAMELS_CKPT = BASE_DIR / "checkpoints" / "W48" / "checkpoint_best.pt"

torch.set_num_threads(4)

# ── Load original Muri clean CSV (floor=0.15) ─────────────────────────
print("Loading Muri original clean CSV (mad_floor=0.15)...")
clean_path = BASE_DIR / "data" / "clean" / "cwc_muri_clean.csv"
df = pd.read_csv(clean_path, parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)
df["year"] = df["timestamp"].dt.year

# ── Load original Muri scaler (floor=0.15) ────────────────────────────
scaler_path = WIN_DIR / "scaler_cwc_muri.pkl"
with open(scaler_path, "rb") as f:
    scaler = pickle.load(f)

# ── Load original Muri fine-tuned checkpoint ──────────────────────────
ckpt_path = CKPT_DIR / "checkpoint_cwc_muri_finetuned.pt"
model = HALOLSTMAutoencoder(input_dim=2, latent_dim=32, W=48, dropout_rate=0.1)
ckpt  = torch.load(ckpt_path, map_location="cpu", weights_only=False)
if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
    model.load_state_dict(ckpt["model_state_dict"])
else:
    model.load_state_dict(ckpt)
model.eval()
print("  Checkpoint loaded.")

# ── Build feature array ───────────────────────────────────────────────
wl  = df["water_level"].values.astype(float)
roc = np.diff(wl, prepend=wl[0])
X_all = np.stack(
    [(wl - scaler.mean_[0]) / scaler.scale_[0],
      roc / scaler.scale_[0]],
    axis=1
).astype(np.float32)

ts   = df["timestamp"].values
hw   = df["high_water_event"].values.astype(int)
is_n = df["is_normal"].values.astype(int)
year = df["year"].values
req  = np.timedelta64(47, "h")

# ── Build windowed splits ─────────────────────────────────────────────
wins   = {"val": [], "test": []}
meta   = {"val": [], "test": []}      # (hwe, is_normal)
win_ts = {"val": [], "test": []}      # end-timestamp of each window

for i in range(len(df) - 48 + 1):
    if ts[i + 47] - ts[i] == req:
        yr = year[i + 47]
        if yr == 2024:
            sp = "val"
        elif yr >= 2025:
            sp = "test"
        else:
            continue
        wins[sp].append(X_all[i:i+48])
        meta[sp].append((int(hw[i:i+48].any()), int(is_n[i:i+48].all())))
        # store the timestamp range covered by this window
        win_ts[sp].append((pd.Timestamp(ts[i]), pd.Timestamp(ts[i+47])))

for sp in wins:
    wins[sp]   = np.array(wins[sp],   dtype=np.float32) if wins[sp]   else np.empty((0,48,2), dtype=np.float32)
    meta[sp]   = np.array(meta[sp],   dtype=object)     if meta[sp]   else np.empty((0,2),    dtype=object)
    win_ts[sp] = win_ts[sp]

print(f"  Val windows: {len(wins['val'])}  |  Test windows: {len(wins['test'])}")

# ── Compute MSE for all val windows ──────────────────────────────────
from eval_cwc_complete import compute_model_mse

val_errs   = compute_model_mse(model, wins["val"])
test_errs  = compute_model_mse(model, wins["test"])

test_hw   = meta["test"][:, 0].astype(int)
test_norm = meta["test"][:, 1].astype(int)

# ── BEFORE: original threshold (p99 of all normal val windows) ────────
val_hw_orig   = meta["val"][:, 0].astype(int)
val_norm_orig = meta["val"][:, 1].astype(int)
val_norm_errs_orig = val_errs[val_norm_orig == 1]
tau_before = float(np.percentile(val_norm_errs_orig, 99.0))

recall_before = float((test_errs[test_hw == 1] >= tau_before).mean() * 100)
far_before    = float((test_errs[test_norm == 1] >= tau_before).mean() * 100)
auroc_before  = float(roc_auc_score(test_hw, test_errs))
auprc_before  = compute_auprc(test_hw, test_errs)
alerts_before = int((test_errs >= tau_before).sum())

print(f"\n  BEFORE (original p99 of all normal val windows):")
print(f"    tau = {tau_before:.6f}  Recall = {recall_before:.2f}%  "
      f"FAR = {far_before:.2f}%  AUROC = {auroc_before:.4f}  AUPRC = {auprc_before:.4f}")

# ── AFTER: mask out windows overlapping dropout period ────────────────
# A window overlaps the dropout if its start <= DROPOUT_END and end >= DROPOUT_START
dropout_mask = np.array([
    not (w_end < DROPOUT_START or w_start > DROPOUT_END)
    for (w_start, w_end) in win_ts["val"]
], dtype=bool)

n_masked = int(dropout_mask.sum())
print(f"\n  Windows overlapping {DROPOUT_START}–{DROPOUT_END}: {n_masked} masked out of calibration set")

# Keep only val-normal windows that do NOT overlap the dropout
val_norm_keep = (val_norm_orig == 1) & (~dropout_mask)
val_norm_errs_masked = val_errs[val_norm_keep]

if len(val_norm_errs_masked) == 0:
    print("  [WARN] No normal val windows remain after masking — using original tau")
    tau_after = tau_before
else:
    tau_after = float(np.percentile(val_norm_errs_masked, 99.0))

recall_after = float((test_errs[test_hw == 1] >= tau_after).mean() * 100)
far_after    = float((test_errs[test_norm == 1] >= tau_after).mean() * 100)
alerts_after = int((test_errs >= tau_after).sum())

print(f"\n  AFTER (normal val windows with dropout masked):")
print(f"    tau = {tau_after:.6f}  Recall = {recall_after:.2f}%  "
      f"FAR = {far_after:.2f}%  AUROC = {auroc_before:.4f}  AUPRC = {auprc_before:.4f}")
print(f"    n_normal_val_before_mask = {val_norm_orig.sum()}  |  n_normal_val_after_mask = {val_norm_keep.sum()}")
print(f"    test windows: {len(test_errs)}  |  event windows: {test_hw.sum()}  |  "
      f"alerts before: {alerts_before}  |  alerts after: {alerts_after}")

# ── Save table ────────────────────────────────────────────────────────
result = pd.DataFrame([
    {
        "station": "Muri",
        "regime": "Before (all normal val windows)",
        "masked_dropout": False,
        "n_normal_val_wins": int(val_norm_orig.sum()),
        "tau": round(tau_before, 6),
        "recall_pct": round(recall_before, 2),
        "far_pct": round(far_before, 2),
        "auroc": round(auroc_before, 4),
        "auprc": round(auprc_before, 4),
        "n_alerts": alerts_before,
        "n_test_windows": len(test_errs),
        "n_event_windows": int(test_hw.sum()),
    },
    {
        "station": "Muri",
        "regime": "After (dropout 2024-08-02 16-19 masked from calibration)",
        "masked_dropout": True,
        "n_normal_val_wins": int(val_norm_keep.sum()),
        "tau": round(tau_after, 6),
        "recall_pct": round(recall_after, 2),
        "far_pct": round(far_after, 2),
        "auroc": round(auroc_before, 4),
        "auprc": round(auprc_before, 4),
        "n_alerts": alerts_after,
        "n_test_windows": len(test_errs),
        "n_event_windows": int(test_hw.sum()),
    }
])

out_path = REP_DIR / "muri_threshold_recalibration.csv"
result.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")

# ── Also report which windows were masked ────────────────────────────
masked_windows = [(s, e) for i, (s, e) in enumerate(win_ts["val"]) if dropout_mask[i]]
if masked_windows:
    print(f"\n  Masked window ranges (val split, overlapping dropout period):")
    for s, e in masked_windows[:10]:
        is_norm_flag = val_norm_orig[list(w for w, (ws, we) in enumerate(win_ts["val"])).index(
            next(w for w, (ws, we) in enumerate(win_ts["val"]) if ws == s and we == e))] if False else "?"
        print(f"    {s} → {e}")
    if len(masked_windows) > 10:
        print(f"    ... and {len(masked_windows)-10} more")

print("\nDONE.")
