"""
eval_headline_015.py
====================
Recompute the full headline table using mad_floor=0.15 (PRIMARY) clean CSVs,
for all 7 headline stations and for 6 stations (excluding Gopiballavpur).

Uses the same eval_mode_a_df / eval_mode_b logic as eval_sensitivity_followups.py
but reads from data/clean/ and checkpoints/cwc/ (the original files).

Does NOT retrain anything. Reads pre-trained checkpoints.

Outputs:
  reports/cwc_headline_015_per_station.csv
  reports/cwc_headline_015_agg.csv
  reports/cwc_headline_015_summary.txt
"""

import os, sys, pickle, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
warnings.filterwarnings("ignore")

BASE_DIR    = Path(r"F:\MINOR PROJECT\halo")
SCRIPTS_DIR = BASE_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from train_lstm_ae import HALOLSTMAutoencoder
from eval_sensitivity_followups import eval_mode_a_df, compute_auprc
from eval_cwc_complete import build_continuous_windows, compute_model_mse

CLEAN_015 = BASE_DIR / "data" / "clean"
CKPT_015  = BASE_DIR / "checkpoints" / "cwc"
WIN_DIR   = BASE_DIR / "data" / "windows"
CAMELS_CKPT = BASE_DIR / "checkpoints" / "W48" / "checkpoint_best.pt"
REP_DIR   = BASE_DIR / "reports"
os.makedirs(REP_DIR, exist_ok=True)

CAMELS_TAU_P99 = 0.0023615

HEADLINE = {
    "Adityapur":    "adityapur",
    "Ghatsila":     "ghatsila",
    "Muri":         "muri",
    "Gopiballavpur":"gopiballavpur",
    "Jamshedpur":   "jamshedpur",
    "Jamsholaghat": "jamsholaghat",
    "Rajghat":      "rajghat",
}

torch.set_num_threads(6)

# ── Load CAMELS model + scaler ─────────────────────────────────────────
print("Loading CAMELS model and scaler...")
camels_model = HALOLSTMAutoencoder(input_dim=2, latent_dim=32, W=48, dropout_rate=0.1)
ckpt = torch.load(CAMELS_CKPT, map_location="cpu", weights_only=False)
camels_model.load_state_dict(ckpt["model_state_dict"])
camels_model.eval()

with open(WIN_DIR / "scaler_10002.pkl", "rb") as f:
    camels_scaler = pickle.load(f)

# ── Mode B evaluation helper (no retrain) ────────────────────────────
def eval_mode_b_015(df: pd.DataFrame, slug: str):
    """Load pre-trained floor=0.15 checkpoint, evaluate on val (2024) and test (2025)."""
    ckpt_path   = CKPT_015 / f"checkpoint_cwc_{slug}_finetuned.pt"
    scaler_path = WIN_DIR  / f"scaler_cwc_{slug}.pkl"

    if not ckpt_path.exists() or not scaler_path.exists():
        print(f"  [WARN] checkpoint/scaler missing for {slug}")
        return None

    with open(scaler_path, "rb") as f:
        sc = pickle.load(f)

    m = HALOLSTMAutoencoder(input_dim=2, latent_dim=32, W=48, dropout_rate=0.1)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model_state_dict"] if "model_state_dict" in ck else ck)
    m.eval()

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["year"]      = df["timestamp"].dt.year

    wl  = df["water_level"].values.astype(float)
    roc = np.diff(wl, prepend=wl[0])
    X_all = np.stack(
        [(wl - sc.mean_[0]) / sc.scale_[0],
          roc / sc.scale_[0]], axis=1
    ).astype(np.float32)

    ts   = df["timestamp"].values
    hw   = df["high_water_event"].values.astype(int)
    is_n = df["is_normal"].values.astype(int)
    year = df["year"].values
    req  = np.timedelta64(47, "h")

    wins = {"val": [], "test": []}
    meta = {"val": [], "test": []}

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

    for sp in wins:
        wins[sp] = np.array(wins[sp], dtype=np.float32) if wins[sp] else np.empty((0,48,2), dtype=np.float32)
        meta[sp] = np.array(meta[sp], dtype=object)     if meta[sp] else np.empty((0,2),    dtype=object)

    # Threshold: p99 of normal val windows
    if len(wins["val"]) > 0 and meta["val"][:, 1].astype(int).sum() > 0:
        val_errs = compute_model_mse(m, wins["val"])
        val_norm = meta["val"][:, 1].astype(int) == 1
        tau = float(np.percentile(val_errs[val_norm], 99.0))
    else:
        tau = CAMELS_TAU_P99

    test_X    = wins["test"]
    if len(test_X) == 0:
        return None
    test_hw   = meta["test"][:, 0].astype(int)
    test_norm = meta["test"][:, 1].astype(int)
    test_errs = compute_model_mse(m, test_X)

    # Also full (val+test)
    if len(wins["val"]) > 0:
        all_X    = np.concatenate([wins["val"], test_X], axis=0)
        all_hw   = np.concatenate([meta["val"][:, 0].astype(int), test_hw])
        all_norm = np.concatenate([meta["val"][:, 1].astype(int), test_norm])
        all_errs = compute_model_mse(m, all_X)
    else:
        all_X, all_hw, all_norm, all_errs = test_X, test_hw, test_norm, test_errs

    def safe_m(errs, hw_arr, norm_arr, t):
        if len(hw_arr) == 0 or hw_arr.sum() == 0 or hw_arr.sum() == len(hw_arr):
            return dict(auroc=float("nan"), auprc=float("nan"),
                        recall=float("nan"), far=float("nan"),
                        n_windows=len(hw_arr), n_events=int(hw_arr.sum()),
                        n_alerts=int((errs >= t).sum()))
        return dict(
            auroc=float(roc_auc_score(hw_arr, errs)),
            auprc=compute_auprc(hw_arr, errs),
            recall=float((errs[hw_arr == 1] >= t).mean()),
            far=float((errs[norm_arr == 1] >= t).mean()) if norm_arr.sum() > 0 else float("nan"),
            n_windows=len(hw_arr), n_events=int(hw_arr.sum()),
            n_alerts=int((errs >= t).sum()),
        )

    return {
        "tau": tau,
        "2025": safe_m(test_errs, test_hw, test_norm, tau),
        "full": safe_m(all_errs, all_hw, all_norm, tau),
    }

# ── Main loop ─────────────────────────────────────────────────────────
per_station_rows = []

for station, slug in HEADLINE.items():
    print(f"\n{'='*55}\n{station} ({slug})")

    csv_path = CLEAN_015 / f"cwc_{slug}_clean.csv"
    if not csv_path.exists():
        print(f"  [SKIP] floor015 CSV not found")
        continue

    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # ── Mode A ────────────────────────────────────────────────────
    try:
        res_a = eval_mode_a_df(df, station, camels_model, camels_scaler)
    except Exception as e:
        print(f"  [ERR] Mode A: {e}")
        res_a = None

    if res_a:
        f, y = res_a["full"], res_a["y2025"]
        print(f"  Mode A ZS full  AUROC={f['auroc']:.4f} AUPRC={f['auprc']:.4f} "
              f"Recall={f['rec_cam']:.1f}% FAR={f['far_cam']:.1f}%")
        print(f"  Mode A ZS 2025  AUROC={y['auroc']:.4f} AUPRC={y['auprc']:.4f} "
              f"Recall={y['rec_cam']:.1f}%")
        print(f"  Mode A Local    tau={f['local_tau']:.6f}  Recall(full)={f['rec_loc']:.1f}%")

        per_station_rows += [
            {"floor":"0.15m","station":station,"mode":"A_true_zs","scope":"full",
             "tau":CAMELS_TAU_P99,"auroc":f["auroc"],"auprc":f["auprc"],
             "recall":f["rec_cam"]/100,"far":f["far_cam"]/100,
             "n_windows":f["n_win"],"n_events":f["n_evt"]},
            {"floor":"0.15m","station":station,"mode":"A_true_zs","scope":"2025",
             "tau":CAMELS_TAU_P99,"auroc":y["auroc"],"auprc":y["auprc"],
             "recall":y["rec_cam"]/100,"far":y["far_cam"]/100,
             "n_windows":y["n_win"],"n_events":y["n_evt"]},
            {"floor":"0.15m","station":station,"mode":"A_local_tau","scope":"full",
             "tau":f["local_tau"],"auroc":f["auroc"],"auprc":f["auprc"],
             "recall":f["rec_loc"]/100,"far":f["far_loc"]/100,
             "n_windows":f["n_win"],"n_events":f["n_evt"]},
            {"floor":"0.15m","station":station,"mode":"A_local_tau","scope":"2025",
             "tau":f["local_tau"],"auroc":y["auroc"],"auprc":y["auprc"],
             "recall":y["rec_loc"]/100,"far":y["far_loc"]/100,
             "n_windows":y["n_win"],"n_events":y["n_evt"]},
        ]
    else:
        for mode in ["A_true_zs","A_local_tau"]:
            for scope in ["full","2025"]:
                per_station_rows.append({"floor":"0.15m","station":station,"mode":mode,"scope":scope,
                    "tau":float("nan"),"auroc":float("nan"),"auprc":float("nan"),
                    "recall":float("nan"),"far":float("nan"),"n_windows":0,"n_events":0})

    # ── Mode B ────────────────────────────────────────────────────
    res_b = eval_mode_b_015(df, slug)
    if res_b:
        b2, bf = res_b["2025"], res_b["full"]
        print(f"  Mode B 2025     tau={res_b['tau']:.6f}  AUROC={b2['auroc']:.4f} "
              f"Recall={b2['recall']:.2%} FAR={b2['far']:.2%}")
        per_station_rows += [
            {"floor":"0.15m","station":station,"mode":"B_finetune","scope":"2025",
             "tau":res_b["tau"],"auroc":b2["auroc"],"auprc":b2["auprc"],
             "recall":b2["recall"],"far":b2["far"],
             "n_windows":b2["n_windows"],"n_events":b2["n_events"]},
            {"floor":"0.15m","station":station,"mode":"B_finetune","scope":"full",
             "tau":res_b["tau"],"auroc":bf["auroc"],"auprc":bf["auprc"],
             "recall":bf["recall"],"far":bf["far"],
             "n_windows":bf["n_windows"],"n_events":bf["n_events"]},
        ]
    else:
        for scope in ["full","2025"]:
            per_station_rows.append({"floor":"0.15m","station":station,"mode":"B_finetune","scope":scope,
                "tau":float("nan"),"auroc":float("nan"),"auprc":float("nan"),
                "recall":float("nan"),"far":float("nan"),"n_windows":0,"n_events":0})

# ── Aggregate ─────────────────────────────────────────────────────────
df_all = pd.DataFrame(per_station_rows)

def agg_table(df_sub, label):
    rows = []
    for mode in ["A_true_zs","A_local_tau","B_finetune"]:
        for scope in ["full","2025"]:
            sub = df_sub[(df_sub["mode"]==mode) & (df_sub["scope"]==scope)].dropna(subset=["auroc"])
            if len(sub) == 0:
                continue
            rows.append({
                "floor":"0.15m", "stations":label, "mode":mode, "scope":scope,
                "macro_auroc":  round(sub["auroc"].mean(), 4),
                "macro_auprc":  round(sub["auprc"].mean(), 4),
                "macro_recall": round(sub["recall"].mean(), 4),
                "macro_far":    round(sub["far"].mean(), 4),
                "n_stations": len(sub),
            })
    return rows

rows_agg  = agg_table(df_all, "7_stations")
rows_agg += agg_table(df_all[df_all["station"] != "Gopiballavpur"], "6_stations_exGopi")
df_agg = pd.DataFrame(rows_agg)

# ── Save ───────────────────────────────────────────────────────────────
per_path = REP_DIR / "cwc_headline_015_per_station.csv"
agg_path = REP_DIR / "cwc_headline_015_agg.csv"
txt_path = REP_DIR / "cwc_headline_015_summary.txt"

df_all.to_csv(per_path, index=False)
df_agg.to_csv(agg_path, index=False)

# ── Print ──────────────────────────────────────────────────────────────
print("\n\n" + "="*70)
print("HEADLINE TABLE — mad_floor=0.15 m (PRIMARY)")
print("="*70)

for scope in ["2025","full"]:
    print(f"\n--- {scope.upper()} ---")
    sub = df_all[df_all["scope"]==scope]
    print(sub[["station","mode","auroc","auprc","recall","far","n_windows","n_events"]].to_string(index=False))

print("\n--- Aggregate (macro) ---")
print(df_agg.to_string(index=False))

with open(txt_path, "w") as fh:
    fh.write("HEADLINE TABLE — mad_floor=0.15 m (PRIMARY)\n" + "="*70 + "\n\n")
    for scope in ["2025","full"]:
        fh.write(f"\n--- {scope.upper()} ---\n")
        sub = df_all[df_all["scope"]==scope]
        fh.write(sub.to_string(index=False) + "\n")
    fh.write("\n--- Aggregate ---\n")
    fh.write(df_agg.to_string(index=False) + "\n")

print(f"\nSaved:\n  {per_path}\n  {agg_path}\n  {txt_path}")
print("DONE.")
