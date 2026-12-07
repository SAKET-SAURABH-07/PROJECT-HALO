"""
eval_headline_floor005.py
=========================
Recompute headline results table using mad_floor=0.05 clean CSVs.

Uses eval_mode_a_df and eval_mode_b_df (already-defined in
eval_sensitivity_followups.py), running on the floor005 data and the
already-trained floor005 checkpoints.  Does NOT retrain anything.

Outputs:
  reports/cwc_headline_floor005_per_station.csv
  reports/cwc_headline_floor005_agg.csv
  reports/cwc_headline_floor005_summary.txt
"""

import os, sys, pickle, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
warnings.filterwarnings("ignore")

BASE_DIR    = Path(r"F:\MINOR PROJECT\halo")
SCRIPTS_DIR = BASE_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from train_lstm_ae import HALOLSTMAutoencoder
from eval_sensitivity_followups import eval_mode_a_df   # reuse exact function

CLEAN_005   = BASE_DIR / "data" / "clean_floor005"
CKPT_005    = BASE_DIR / "checkpoints" / "cwc_floor005"
WIN_DIR     = BASE_DIR / "data" / "windows"
CAMELS_CKPT = BASE_DIR / "checkpoints" / "W48" / "checkpoint_best.pt"
REP_DIR     = BASE_DIR / "reports"
os.makedirs(REP_DIR, exist_ok=True)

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

# ── Mode B: load from pre-trained floor005 checkpoints ───────────────────
# eval_mode_b_df in eval_sensitivity_followups RETRAINS; we do NOT want that.
# Instead replicate the evaluation-only portion using the saved checkpoint.

from eval_cwc_complete import build_continuous_windows, compute_model_mse
from sklearn.metrics import roc_auc_score
from sklearn.metrics import precision_recall_curve, auc
from sklearn.preprocessing import StandardScaler

CAMELS_TAU_P99 = 0.0023615

def compute_auprc(y_true, y_score):
    p_prec, p_rec, _ = precision_recall_curve(y_true, y_score)
    return float(auc(p_rec, p_prec))

def eval_mode_b_floor005(df: pd.DataFrame, st_name: str, slug: str):
    """
    Evaluate using the pre-trained floor005 fine-tuned checkpoint and scaler.
    Returns test-split (2025) metrics only.
    Does NOT retrain.
    """
    ckpt_path   = CKPT_005 / f"checkpoint_cwc_floor005_{slug}_finetuned.pt"
    scaler_path = WIN_DIR  / f"scaler_cwc_floor005_{slug}.pkl"

    if not ckpt_path.exists() or not scaler_path.exists():
        print(f"  [WARN] floor005 checkpoint/scaler missing for {slug}")
        return None

    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    model_b = HALOLSTMAutoencoder(input_dim=2, latent_dim=32, W=48, dropout_rate=0.1)
    ckpt_b  = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt_b, dict) and "model_state_dict" in ckpt_b:
        model_b.load_state_dict(ckpt_b["model_state_dict"])
    else:
        model_b.load_state_dict(ckpt_b)
    model_b.eval()

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["year"]      = df["timestamp"].dt.year

    wl  = df["water_level"].values
    roc = np.diff(wl, prepend=wl[0])
    X_all = np.stack([(wl - scaler.mean_[0]) / scaler.scale_[0],
                       roc / scaler.scale_[0]], axis=1)
    ts    = df["timestamp"].values
    hw    = df["high_water_event"].values
    is_n  = df["is_normal"].values
    year  = df["year"].values
    req   = np.timedelta64(47, "h")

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
        wins[sp] = np.array(wins[sp], dtype=np.float32) if wins[sp] else np.empty((0, 48, 2), dtype=np.float32)
        meta[sp] = np.array(meta[sp], dtype=object)   if meta[sp] else np.empty((0, 2), dtype=object)

    # Threshold from val (p99 of normal val windows)
    val_norm_idx = np.where(meta["val"][:, 1] == 1)[0] if len(meta["val"]) > 0 else []
    if len(val_norm_idx) > 0:
        val_errs = compute_model_mse(model_b, wins["val"][val_norm_idx])
        tau_val  = float(np.percentile(val_errs, 99.0))
    elif len(wins["val"]) > 0:
        val_errs = compute_model_mse(model_b, wins["val"])
        tau_val  = float(np.percentile(val_errs, 99.0))
    else:
        # fallback: use p99 of normal test windows
        norm_idx = np.where(meta["test"][:, 1] == 1)[0] if len(meta["test"]) > 0 else []
        all_errs = compute_model_mse(model_b, wins["test"]) if len(wins["test"]) > 0 else np.array([])
        tau_val  = float(np.percentile(all_errs[norm_idx], 99.0)) if len(norm_idx) > 0 else CAMELS_TAU_P99

    test_X    = wins["test"]
    if len(test_X) == 0:
        print(f"  [WARN] no test (2025) windows for {slug}")
        return None
    test_hw   = meta["test"][:, 0].astype(int)
    test_norm = meta["test"][:, 1].astype(int)
    test_errs = compute_model_mse(model_b, test_X)

    # Also compute full-record (val+test) metrics
    all_X = np.concatenate([wins["val"], wins["test"]], axis=0) if len(wins["val"])>0 else test_X
    all_hw   = np.concatenate([meta["val"][:, 0].astype(int), test_hw]) if len(meta["val"])>0 else test_hw
    all_norm = np.concatenate([meta["val"][:, 1].astype(int), test_norm]) if len(meta["val"])>0 else test_norm
    all_errs = compute_model_mse(model_b, all_X)

    def safe_metrics(errs, hw_arr, norm_arr, tau):
        if len(hw_arr) == 0 or hw_arr.sum() == 0 or hw_arr.sum() == len(hw_arr):
            return dict(auroc=float("nan"), auprc=float("nan"),
                        recall=float("nan"), far=float("nan"),
                        n_windows=len(hw_arr), n_events=int(hw_arr.sum()),
                        n_alerts=int((errs >= tau).sum()))
        return dict(
            auroc=float(roc_auc_score(hw_arr, errs)),
            auprc=compute_auprc(hw_arr, errs),
            recall=float((errs[hw_arr == 1] >= tau).mean()),
            far=float((errs[norm_arr == 1] >= tau).mean()) if norm_arr.sum()>0 else float("nan"),
            n_windows=len(hw_arr),
            n_events=int(hw_arr.sum()),
            n_alerts=int((errs >= tau).sum()),
        )

    return {
        "tau": tau_val,
        "2025": safe_metrics(test_errs, test_hw, test_norm, tau_val),
        "full": safe_metrics(all_errs,  all_hw,  all_norm, tau_val),
    }

# ── Main loop ─────────────────────────────────────────────────────────
per_station_rows = []

for station, slug in HEADLINE.items():
    print(f"\n{'='*55}\n{station} ({slug})")

    csv_path = CLEAN_005 / f"cwc_{slug}_clean.csv"
    if not csv_path.exists():
        print(f"  [SKIP] floor005 CSV not found")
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
        f = res_a["full"]
        y = res_a["y2025"]
        print(f"  Mode A ZS full  AUROC={f['auroc']:.4f} AUPRC={f['auprc']:.4f} "
              f"Recall={f['rec_cam']:.1f}% FAR={f['far_cam']:.1f}%")
        print(f"  Mode A ZS 2025  AUROC={y['auroc']:.4f} AUPRC={y['auprc']:.4f} "
              f"Recall={y['rec_cam']:.1f}%")
        print(f"  Mode A Local    tau={f['local_tau']:.6f}  Recall={f['rec_loc']:.1f}% FAR={f['far_loc']:.1f}%")

        per_station_rows.append({"floor":"0.05m","station":station,"mode":"A_true_zs","scope":"full",
            "tau":CAMELS_TAU_P99,"auroc":f["auroc"],"auprc":f["auprc"],
            "recall":f["rec_cam"]/100,"far":f["far_cam"]/100,
            "n_windows":f["n_win"],"n_events":f["n_evt"]})
        per_station_rows.append({"floor":"0.05m","station":station,"mode":"A_true_zs","scope":"2025",
            "tau":CAMELS_TAU_P99,"auroc":y["auroc"],"auprc":y["auprc"],
            "recall":y["rec_cam"]/100,"far":y["far_cam"]/100,
            "n_windows":y["n_win"],"n_events":y["n_evt"]})
        per_station_rows.append({"floor":"0.05m","station":station,"mode":"A_local_tau","scope":"full",
            "tau":f["local_tau"],"auroc":f["auroc"],"auprc":f["auprc"],
            "recall":f["rec_loc"]/100,"far":f["far_loc"]/100,
            "n_windows":f["n_win"],"n_events":f["n_evt"]})
        per_station_rows.append({"floor":"0.05m","station":station,"mode":"A_local_tau","scope":"2025",
            "tau":f["local_tau"],"auroc":y["auroc"],"auprc":y["auprc"],
            "recall":y["rec_loc"]/100,"far":y["far_loc"]/100,
            "n_windows":y["n_win"],"n_events":y["n_evt"]})
    else:
        for mode in ["A_true_zs","A_local_tau"]:
            for scope in ["full","2025"]:
                per_station_rows.append({"floor":"0.05m","station":station,"mode":mode,"scope":scope,
                    "tau":float("nan"),"auroc":float("nan"),"auprc":float("nan"),
                    "recall":float("nan"),"far":float("nan"),"n_windows":0,"n_events":0})

    # ── Mode B ────────────────────────────────────────────────────
    res_b = eval_mode_b_floor005(df, station, slug)
    if res_b:
        b2 = res_b["2025"]
        bf = res_b["full"]
        print(f"  Mode B 2025     tau={res_b['tau']:.6f}  AUROC={b2['auroc']:.4f} "
              f"Recall={b2['recall']:.2%} FAR={b2['far']:.2%}")
        per_station_rows.append({"floor":"0.05m","station":station,"mode":"B_finetune","scope":"2025",
            "tau":res_b["tau"],"auroc":b2["auroc"],"auprc":b2["auprc"],
            "recall":b2["recall"],"far":b2["far"],
            "n_windows":b2["n_windows"],"n_events":b2["n_events"]})
        per_station_rows.append({"floor":"0.05m","station":station,"mode":"B_finetune","scope":"full",
            "tau":res_b["tau"],"auroc":bf["auroc"],"auprc":bf["auprc"],
            "recall":bf["recall"],"far":bf["far"],
            "n_windows":bf["n_windows"],"n_events":bf["n_events"]})
    else:
        for scope in ["full","2025"]:
            per_station_rows.append({"floor":"0.05m","station":station,"mode":"B_finetune","scope":scope,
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
                "floor": "0.05m",
                "stations": label,
                "mode": mode,
                "scope": scope,
                "macro_auroc":  round(sub["auroc"].mean(), 4),
                "macro_auprc":  round(sub["auprc"].mean(), 4),
                "macro_recall": round(sub["recall"].mean(), 4),
                "macro_far":    round(sub["far"].mean(), 4),
                "n_stations": len(sub),
            })
    return rows

rows_agg = []
rows_agg += agg_table(df_all, "7_stations")
rows_agg += agg_table(df_all[df_all["station"] != "Gopiballavpur"], "6_stations_exGopi")
df_agg = pd.DataFrame(rows_agg)

# ── Save ───────────────────────────────────────────────────────────────
per_path = REP_DIR / "cwc_headline_floor005_per_station.csv"
agg_path = REP_DIR / "cwc_headline_floor005_agg.csv"
txt_path = REP_DIR / "cwc_headline_floor005_summary.txt"

df_all.to_csv(per_path, index=False)
df_agg.to_csv(agg_path, index=False)

# ── Print ──────────────────────────────────────────────────────────────
print("\n\n" + "="*70)
print("HEADLINE TABLE — mad_floor = 0.05 m")
print("="*70)

for scope in ["full","2025"]:
    print(f"\n--- {scope.upper()} scope ---")
    sub = df_all[df_all["scope"]==scope][["station","mode","auroc","auprc","recall","far","n_windows","n_events"]]
    print(sub.to_string(index=False))

print("\n--- Aggregate (macro) ---")
print(df_agg.to_string(index=False))

with open(txt_path, "w") as fh:
    fh.write("HEADLINE TABLE — mad_floor=0.05 m\n" + "="*70 + "\n\n")
    for scope in ["full","2025"]:
        fh.write(f"\n--- {scope.upper()} ---\n")
        sub = df_all[df_all["scope"]==scope]
        fh.write(sub.to_string(index=False) + "\n")
    fh.write("\n--- Aggregate ---\n")
    fh.write(df_agg.to_string(index=False) + "\n")

print(f"\nSaved:\n  {per_path}\n  {agg_path}\n  {txt_path}")
print("DONE.")
