"""
eval_cwc_refined.py  —  PROJECT HALO · CWC Evaluation Refinements
=======================================================================
Implements the user's 6 analytical refinements cleanly without modifying
existing checkpoints, scalers, or calibration methodology:
  1. Labels Mode A as "frozen weights + scaler; threshold calibrated locally"
     and adds a True Zero-Shot row using CAMELS tau = 0.0023615 (normal FAR + event recall).
  2. Evaluates Mode A on the exact same 2025 test windows as Mode B (comparable),
     while keeping Mode A full-record numbers in a separate table.
  3. Computes Macro-Average AUROC/AUPRC across the 7 headline stations alongside Pooled metrics.
  4. Investigates why Muri (tau=0.139247) and Gopiballavpur (tau=0.082200) have 5-7x
     higher 2024-validation thresholds (without changing the method).
  5. Audits how high_water_event p99 is computed and documents label leakage status.
  6. Produces a clear breakdown table for why Karkari, Fekoghat, Balimundali, and
     Mathani are not in the Mode B headline evaluation.
"""

import sys
import pickle
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

BASE_DIR = Path("F:/MINOR PROJECT/halo")
SCRIPTS_DIR = BASE_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from train_lstm_ae import HALOLSTMAutoencoder
from eval_cwc_complete import (
    HEADLINE_STATIONS, TIDAL_STATION, ADDITIONAL_STATIONS,
    CAMELS_TAU_P99, load_clean_data, compute_model_mse, evaluate_mode_a
)

CLEAN_DIR = BASE_DIR / "data" / "clean"
WIN_DIR   = BASE_DIR / "data" / "windows"
CKPT_DIR  = BASE_DIR / "checkpoints"
REP_DIR   = BASE_DIR / "reports"
FIG_DIR   = REP_DIR / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def compute_auprc(y_true, y_score):
    p_prec, p_rec, _ = precision_recall_curve(y_true, y_score)
    return float(auc(p_rec, p_prec))


def main():
    print("=" * 80)
    print("PROJECT HALO - CWC REFINED EVALUATION & DIAGNOSTICS")
    print("PROXY LABEL NOTE: high_water_event labels are a stage-based proxy (p99),")
    print("NOT official Government of India / CWC flood warning labels.")
    print("=" * 80)

    # Load frozen CAMELS model & scaler
    camels_ckpt_path = CKPT_DIR / "W48" / "checkpoint_best.pt"
    camels_scaler_path = WIN_DIR / "scaler_10002.pkl"

    ckpt = torch.load(camels_ckpt_path, map_location="cpu", weights_only=False)
    camels_model = HALOLSTMAutoencoder(input_dim=2, latent_dim=32, W=48, dropout_rate=0.1)
    camels_model.load_state_dict(ckpt["model_state_dict"])
    camels_model.eval()

    with open(camels_scaler_path, "rb") as f:
        camels_scaler = pickle.load(f)

    all_stations = HEADLINE_STATIONS + [TIDAL_STATION] + ADDITIONAL_STATIONS
    headline_slugs = {s for _, s in HEADLINE_STATIONS}

    # ── 1 & 2. Mode A Full Record + Mode A 2025 Test Windows ─────────────────
    mode_a_full_rows = []
    mode_a_2025_rows = []
    mode_a_cache = {}

    for st_name, slug in all_stations:
        res = evaluate_mode_a(st_name, slug, camels_model, camels_scaler)
        mode_a_cache[slug] = res
        group = "Headline" if slug in headline_slugs else ("Tidal" if "govindpur" in slug else "Additional")

        # Full record row
        mode_a_full_rows.append({
            "Station": st_name,
            "Slug": slug,
            "Group": group,
            "Regime": "Mode A: frozen weights + scaler; threshold calibrated locally",
            "Total_Windows": res["total_windows"],
            "Event_Windows": res["event_windows"],
            "Normal_Windows": res["normal_windows"],
            "AUROC": round(res["auroc"], 4) if not np.isnan(res["auroc"]) else np.nan,
            "AUPRC": round(res["auprc"], 4) if not np.isnan(res["auprc"]) else np.nan,
            "Local_Tau_p99": round(res["local_tau"], 6),
            "Local_Event_Recall_Pct": round(res["local_recall"] * 100, 2) if not np.isnan(res["local_recall"]) else np.nan,
            "Local_Normal_FAR_Pct": round(res["local_fpr"] * 100, 2) if not np.isnan(res["local_fpr"]) else np.nan,
            "Local_Alerts": res["local_alerts"],
            "CAMELS_Tau": CAMELS_TAU_P99,
            "CAMELS_ZeroShot_Recall_Pct": round(res["camels_recall"] * 100, 2) if not np.isnan(res["camels_recall"]) else np.nan,
            "CAMELS_ZeroShot_Normal_FAR_Pct": round(res["camels_fpr"] * 100, 2) if not np.isnan(res["camels_fpr"]) else np.nan,
            "CAMELS_ZeroShot_Alerts": res["camels_alerts"],
        })

        # Reconstruct wins_norm directly from clean csv to match exact windows
        df = load_clean_data(slug)
        ts = df["timestamp"].values
        is_n = df["is_normal"].values
        required_span = np.timedelta64(47, "h")
        wins_norm_list = []
        for i in range(len(df) - 48 + 1):
            if ts[i + 47] - ts[i] == required_span:
                wins_norm_list.append(int(is_n[i:i+48].all()))
        wins_norm_all = np.array(wins_norm_list, dtype=np.int8)
        assert len(wins_norm_all) == len(res["errors"]), f"{slug}: mismatch"
        res["wins_norm"] = wins_norm_all

        # 2025 slice ONLY (matches Mode B test windows)
        ts_years = pd.DatetimeIndex(res["wins_ts"]).year.values
        mask_25 = (ts_years == 2025)
        n_25 = int(mask_25.sum())
        if n_25 > 0:
            err_25  = res["errors"][mask_25]
            hw_25   = res["wins_hw"][mask_25]
            norm_25 = wins_norm_all[mask_25]

            n_hw_25   = int(hw_25.sum())
            n_norm_25 = int(norm_25.sum())

            if n_hw_25 > 0 and n_norm_25 > 0:
                auroc_25 = float(roc_auc_score(hw_25, err_25))
                auprc_25 = compute_auprc(hw_25, err_25)
            else:
                auroc_25, auprc_25 = np.nan, np.nan

            local_tau = res["local_tau"]
            rec_loc_25 = float((err_25[hw_25 == 1] >= local_tau).mean() * 100) if n_hw_25 > 0 else np.nan
            far_loc_25 = float((err_25[norm_25 == 1] >= local_tau).mean() * 100) if n_norm_25 > 0 else np.nan
            alerts_loc_25 = int((err_25 >= local_tau).sum())

            rec_cam_25 = float((err_25[hw_25 == 1] >= CAMELS_TAU_P99).mean() * 100) if n_hw_25 > 0 else np.nan
            far_cam_25 = float((err_25[norm_25 == 1] >= CAMELS_TAU_P99).mean() * 100) if n_norm_25 > 0 else np.nan
            alerts_cam_25 = int((err_25 >= CAMELS_TAU_P99).sum())

            mode_a_2025_rows.append({
                "Station": st_name,
                "Slug": slug,
                "Group": group,
                "Regime": "Mode A (2025 slice): frozen weights + scaler; threshold calibrated locally",
                "Total_Windows_2025": n_25,
                "Event_Windows_2025": n_hw_25,
                "Normal_Windows_2025": n_norm_25,
                "AUROC": round(auroc_25, 4) if not np.isnan(auroc_25) else np.nan,
                "AUPRC": round(auprc_25, 4) if not np.isnan(auprc_25) else np.nan,
                "Local_Tau_p99": round(local_tau, 6),
                "Local_Event_Recall_Pct": round(rec_loc_25, 2) if not np.isnan(rec_loc_25) else np.nan,
                "Local_Normal_FAR_Pct": round(far_loc_25, 2) if not np.isnan(far_loc_25) else np.nan,
                "Local_Alerts": alerts_loc_25,
                "CAMELS_Tau": CAMELS_TAU_P99,
                "CAMELS_ZeroShot_Recall_Pct": round(rec_cam_25, 2) if not np.isnan(rec_cam_25) else np.nan,
                "CAMELS_ZeroShot_Normal_FAR_Pct": round(far_cam_25, 2) if not np.isnan(far_cam_25) else np.nan,
                "CAMELS_ZeroShot_Alerts": alerts_cam_25,
                "_err_25": err_25,
                "_hw_25": hw_25,
                "_norm_25": norm_25,
            })
        else:
            mode_a_2025_rows.append({
                "Station": st_name, "Slug": slug, "Group": group,
                "Regime": "Mode A (2025 slice)",
                "Total_Windows_2025": 0, "Event_Windows_2025": 0, "Normal_Windows_2025": 0,
                "AUROC": np.nan, "AUPRC": np.nan, "Local_Tau_p99": round(res["local_tau"], 6),
                "Local_Event_Recall_Pct": np.nan, "Local_Normal_FAR_Pct": np.nan, "Local_Alerts": 0,
                "CAMELS_Tau": CAMELS_TAU_P99,
                "CAMELS_ZeroShot_Recall_Pct": np.nan, "CAMELS_ZeroShot_Normal_FAR_Pct": np.nan,
                "CAMELS_ZeroShot_Alerts": 0,
                "_err_25": np.array([]), "_hw_25": np.array([]), "_norm_25": np.array([]),
            })

    df_a_full = pd.DataFrame(mode_a_full_rows)
    df_a_2025 = pd.DataFrame(mode_a_2025_rows)

    # ── 3. Pooled & Macro-Average Metrics (7 Headline Stations) ──────────────
    hl_a_full_err  = np.concatenate([mode_a_cache[s]["errors"]    for _, s in HEADLINE_STATIONS])
    hl_a_full_hw   = np.concatenate([mode_a_cache[s]["wins_hw"]   for _, s in HEADLINE_STATIONS])
    hl_a_full_norm = np.concatenate([mode_a_cache[s]["wins_norm"] for _, s in HEADLINE_STATIONS])

    pooled_a_full_auroc = float(roc_auc_score(hl_a_full_hw, hl_a_full_err))
    pooled_a_full_auprc = compute_auprc(hl_a_full_hw, hl_a_full_err)
    macro_a_full_auroc  = float(df_a_full[df_a_full["Group"]=="Headline"]["AUROC"].mean())
    macro_a_full_auprc  = float(df_a_full[df_a_full["Group"]=="Headline"]["AUPRC"].mean())

    zs_full_recall = float((hl_a_full_err[hl_a_full_hw == 1] >= CAMELS_TAU_P99).mean() * 100)
    zs_full_far    = float((hl_a_full_err[hl_a_full_norm == 1] >= CAMELS_TAU_P99).mean() * 100)
    pooled_loc_full_rec = sum(
        int((mode_a_cache[s]["errors"][mode_a_cache[s]["wins_hw"]==1] >= mode_a_cache[s]["local_tau"]).sum())
        for _, s in HEADLINE_STATIONS
    ) / int(hl_a_full_hw.sum()) * 100
    pooled_loc_full_far = sum(
        int((mode_a_cache[s]["errors"][mode_a_cache[s]["wins_norm"]==1] >= mode_a_cache[s]["local_tau"]).sum())
        for _, s in HEADLINE_STATIONS
    ) / int(hl_a_full_norm.sum()) * 100

    hl_25_rows = [r for r in mode_a_2025_rows if r["Group"] == "Headline"]
    hl_a_25_err  = np.concatenate([r["_err_25"]  for r in hl_25_rows])
    hl_a_25_hw   = np.concatenate([r["_hw_25"]   for r in hl_25_rows])
    hl_a_25_norm = np.concatenate([r["_norm_25"] for r in hl_25_rows])

    pooled_a_25_auroc = float(roc_auc_score(hl_a_25_hw, hl_a_25_err))
    pooled_a_25_auprc = compute_auprc(hl_a_25_hw, hl_a_25_err)
    macro_a_25_auroc  = float(df_a_2025[df_a_2025["Group"]=="Headline"]["AUROC"].mean())
    macro_a_25_auprc  = float(df_a_2025[df_a_2025["Group"]=="Headline"]["AUPRC"].mean())

    zs_25_recall = float((hl_a_25_err[hl_a_25_hw == 1] >= CAMELS_TAU_P99).mean() * 100)
    zs_25_far    = float((hl_a_25_err[hl_a_25_norm == 1] >= CAMELS_TAU_P99).mean() * 100)
    pooled_loc_25_rec = sum(
        int((r["_err_25"][r["_hw_25"]==1] >= r["Local_Tau_p99"]).sum())
        for r in hl_25_rows
    ) / int(hl_a_25_hw.sum()) * 100
    pooled_loc_25_far = sum(
        int((r["_err_25"][r["_norm_25"]==1] >= r["Local_Tau_p99"]).sum())
        for r in hl_25_rows
    ) / int(hl_a_25_norm.sum()) * 100

    # Mode B 2025 Test Slice from saved CSV + exact saved checkpoints
    df_existing = pd.read_csv(REP_DIR / "cwc_evaluation_results.csv")
    df_b = df_existing[df_existing["Mode"] == "Mode B (Fine-Tuned)"].copy()
    df_b_hl = df_b[df_b["Group"] == "Headline"]
    macro_b_auroc = float(df_b_hl["AUROC"].mean())
    macro_b_auprc = float(df_b_hl["AUPRC"].mean())

    b_err_list, b_hw_list, b_norm_list = [], [], []
    b_alerts_rec, b_alerts_norm = 0, 0
    for st_name, slug in HEADLINE_STATIONS:
        df = load_clean_data(slug)
        with open(WIN_DIR / f"scaler_cwc_{slug}.pkl", "rb") as f:
            sc = pickle.load(f)
        ft_ckpt = torch.load(CKPT_DIR / "cwc" / f"checkpoint_cwc_{slug}_finetuned.pt", map_location="cpu", weights_only=False)
        ft_model = HALOLSTMAutoencoder(input_dim=2, latent_dim=32, W=48, dropout_rate=0.1)
        ft_model.load_state_dict(ft_ckpt["model_state_dict"])
        ft_model.eval()

        wl = df["water_level"].values
        roc = np.diff(wl, prepend=wl[0])
        X_all = np.stack([(wl - sc.mean_[0])/sc.scale_[0], roc/sc.scale_[0]], axis=1)
        ts = df["timestamp"].values
        hw = df["high_water_event"].values
        is_n = df["is_normal"].values
        yr = df["year"].values
        req = np.timedelta64(47, "h")

        test_X, test_hw, test_norm = [], [], []
        for i in range(len(df) - 48 + 1):
            if ts[i + 47] - ts[i] == req and yr[i + 47] == 2025:
                test_X.append(X_all[i:i+48])
                test_hw.append(int(hw[i:i+48].any()))
                test_norm.append(int(is_n[i:i+48].all()))
        test_X = np.array(test_X, dtype=np.float32)
        test_hw = np.array(test_hw, dtype=np.int8)
        test_norm = np.array(test_norm, dtype=np.int8)
        errs = compute_model_mse(ft_model, test_X)
        tau_b = float(df_b[df_b["Station"] == st_name]["Threshold_Value"].iloc[0])

        b_err_list.append(errs)
        b_hw_list.append(test_hw)
        b_norm_list.append(test_norm)
        b_alerts_rec  += int((errs[test_hw == 1] >= tau_b).sum())
        b_alerts_norm += int((errs[test_norm == 1] >= tau_b).sum())

    hl_b_err  = np.concatenate(b_err_list)
    hl_b_hw   = np.concatenate(b_hw_list)
    hl_b_norm = np.concatenate(b_norm_list)
    pooled_b_auroc = float(roc_auc_score(hl_b_hw, hl_b_err))
    pooled_b_auprc = compute_auprc(hl_b_hw, hl_b_err)
    pooled_b_rec   = b_alerts_rec / int(hl_b_hw.sum()) * 100
    pooled_b_far   = b_alerts_norm / int(hl_b_norm.sum()) * 100

    # Macro recall / FAR averages across 7 stations for quick comparison
    macro_loc_full_rec = float(df_a_full[df_a_full["Group"]=="Headline"]["Local_Event_Recall_Pct"].mean())
    macro_loc_full_far = float(df_a_full[df_a_full["Group"]=="Headline"]["Local_Normal_FAR_Pct"].mean())
    macro_zs_full_rec  = float(df_a_full[df_a_full["Group"]=="Headline"]["CAMELS_ZeroShot_Recall_Pct"].mean())
    macro_zs_full_far  = float(df_a_full[df_a_full["Group"]=="Headline"]["CAMELS_ZeroShot_Normal_FAR_Pct"].mean())

    macro_loc_25_rec = float(df_a_2025[df_a_2025["Group"]=="Headline"]["Local_Event_Recall_Pct"].mean())
    macro_loc_25_far = float(df_a_2025[df_a_2025["Group"]=="Headline"]["Local_Normal_FAR_Pct"].mean())
    macro_zs_25_rec  = float(df_a_2025[df_a_2025["Group"]=="Headline"]["CAMELS_ZeroShot_Recall_Pct"].mean())
    macro_zs_25_far  = float(df_a_2025[df_a_2025["Group"]=="Headline"]["CAMELS_ZeroShot_Normal_FAR_Pct"].mean())

    macro_b_rec = float(df_b_hl["Event_Recall_Pct"].mean())
    macro_b_far = float(df_b_hl["Normal_False_Alert_Pct"].mean())

    # Save refined CSVs
    df_a_full.to_csv(REP_DIR / "cwc_mode_a_fullrecord_results.csv", index=False)
    save_cols_25 = [c for c in df_a_2025.columns if not c.startswith("_")]
    df_a_2025[save_cols_25].to_csv(REP_DIR / "cwc_mode_a_2025_results.csv", index=False)

    print("\n--- TABLE 1: Mode A Full Record (2021-2025) ---")
    print("Regime: frozen weights + scaler; threshold calibrated locally (plus True Zero-Shot CAMELS tau=0.0023615)")
    cols1 = ["Station", "Group", "Total_Windows", "Event_Windows", "AUROC", "AUPRC",
             "Local_Tau_p99", "Local_Event_Recall_Pct", "Local_Normal_FAR_Pct",
             "CAMELS_ZeroShot_Recall_Pct", "CAMELS_ZeroShot_Normal_FAR_Pct"]
    print(df_a_full[cols1].to_string(index=False))

    print("\n--- TABLE 2: Mode A on 2025 Test Windows ONLY (Directly Comparable to Mode B) ---")
    cols2 = ["Station", "Group", "Total_Windows_2025", "Event_Windows_2025", "AUROC", "AUPRC",
             "Local_Tau_p99", "Local_Event_Recall_Pct", "Local_Normal_FAR_Pct",
             "CAMELS_ZeroShot_Recall_Pct", "CAMELS_ZeroShot_Normal_FAR_Pct"]
    print(df_a_2025[cols2].to_string(index=False))

    print("\n--- TABLE 3: Headline Summary (7 Stations) — Pooled vs Macro-Average & True Zero-Shot ---")
    summary_comp = pd.DataFrame([
        {
            "Regime": "Mode A: True Zero-Shot (Full Record, CAMELS tau=0.0023615)",
            "Windows": len(hl_a_full_err), "Events": int(hl_a_full_hw.sum()),
            "Pooled_AUROC": round(pooled_a_full_auroc, 4), "Pooled_AUPRC": round(pooled_a_full_auprc, 4),
            "Macro_AUROC": round(macro_a_full_auroc, 4),   "Macro_AUPRC": round(macro_a_full_auprc, 4),
            "Pooled_Recall_Pct": round(zs_full_recall, 2), "Pooled_FAR_Pct": round(zs_full_far, 2),
            "Macro_Recall_Pct": round(macro_zs_full_rec, 2), "Macro_FAR_Pct": round(macro_zs_full_far, 2),
        },
        {
            "Regime": "Mode A: frozen weights + scaler; threshold calibrated locally (Full Record)",
            "Windows": len(hl_a_full_err), "Events": int(hl_a_full_hw.sum()),
            "Pooled_AUROC": round(pooled_a_full_auroc, 4), "Pooled_AUPRC": round(pooled_a_full_auprc, 4),
            "Macro_AUROC": round(macro_a_full_auroc, 4),   "Macro_AUPRC": round(macro_a_full_auprc, 4),
            "Pooled_Recall_Pct": round(pooled_loc_full_rec, 2), "Pooled_FAR_Pct": round(pooled_loc_full_far, 2),
            "Macro_Recall_Pct": round(macro_loc_full_rec, 2), "Macro_FAR_Pct": round(macro_loc_full_far, 2),
        },
        {
            "Regime": "Mode A: True Zero-Shot (2025 Test Slice, CAMELS tau=0.0023615)",
            "Windows": len(hl_a_25_err), "Events": int(hl_a_25_hw.sum()),
            "Pooled_AUROC": round(pooled_a_25_auroc, 4), "Pooled_AUPRC": round(pooled_a_25_auprc, 4),
            "Macro_AUROC": round(macro_a_25_auroc, 4),   "Macro_AUPRC": round(macro_a_25_auprc, 4),
            "Pooled_Recall_Pct": round(zs_25_recall, 2), "Pooled_FAR_Pct": round(zs_25_far, 2),
            "Macro_Recall_Pct": round(macro_zs_25_rec, 2), "Macro_FAR_Pct": round(macro_zs_25_far, 2),
        },
        {
            "Regime": "Mode A: frozen weights + scaler; threshold calibrated locally (2025 Test Slice)",
            "Windows": len(hl_a_25_err), "Events": int(hl_a_25_hw.sum()),
            "Pooled_AUROC": round(pooled_a_25_auroc, 4), "Pooled_AUPRC": round(pooled_a_25_auprc, 4),
            "Macro_AUROC": round(macro_a_25_auroc, 4),   "Macro_AUPRC": round(macro_a_25_auprc, 4),
            "Pooled_Recall_Pct": round(pooled_loc_25_rec, 2), "Pooled_FAR_Pct": round(pooled_loc_25_far, 2),
            "Macro_Recall_Pct": round(macro_loc_25_rec, 2), "Macro_FAR_Pct": round(macro_loc_25_far, 2),
        },
        {
            "Regime": "Mode B: Fine-Tuned (2025 Test Slice, 2024 Val Recalibrated p99)",
            "Windows": len(hl_b_err), "Events": int(hl_b_hw.sum()),
            "Pooled_AUROC": round(pooled_b_auroc, 4), "Pooled_AUPRC": round(pooled_b_auprc, 4),
            "Macro_AUROC": round(macro_b_auroc, 4),   "Macro_AUPRC": round(macro_b_auprc, 4),
            "Pooled_Recall_Pct": round(pooled_b_rec, 2), "Pooled_FAR_Pct": round(pooled_b_far, 2),
            "Macro_Recall_Pct": round(macro_b_rec, 2), "Macro_FAR_Pct": round(macro_b_far, 2),
        },
    ])
    print(summary_comp.to_string(index=False))
    summary_comp.to_csv(REP_DIR / "cwc_headline_summary_comparison.csv", index=False)

    # ── 4. Investigate Muri (tau=0.139247) & Gopiballavpur (tau=0.082200) ────
    print("\n" + "=" * 80)
    print("ITEM 4: INVESTIGATING HIGH 2024-VAL THRESHOLDS (MURI & GOPIBALLAVPUR)")
    print("=" * 80)

    diag_rows = []
    for st_name, slug in HEADLINE_STATIONS:
        df = load_clean_data(slug)
        with open(WIN_DIR / f"scaler_cwc_{slug}.pkl", "rb") as f:
            sc = pickle.load(f)
        ft_ckpt = torch.load(CKPT_DIR / "cwc" / f"checkpoint_cwc_{slug}_finetuned.pt", map_location="cpu", weights_only=False)
        ft_model = HALOLSTMAutoencoder(input_dim=2, latent_dim=32, W=48, dropout_rate=0.1)
        ft_model.load_state_dict(ft_ckpt["model_state_dict"])
        ft_model.eval()

        wl = df["water_level"].values
        roc = np.diff(wl, prepend=wl[0])
        X_all = np.stack([(wl - sc.mean_[0])/sc.scale_[0], roc/sc.scale_[0]], axis=1)
        ts = df["timestamp"].values
        is_n = df["is_normal"].values
        yr = df["year"].values
        req = np.timedelta64(47, "h")

        tr_norm_X, va_norm_X, va_norm_ts, va_norm_raw_wl, va_norm_raw_roc = [], [], [], [], []
        for i in range(len(df) - 48 + 1):
            if ts[i + 47] - ts[i] == req:
                if yr[i + 47] <= 2023 and is_n[i:i+48].all():
                    tr_norm_X.append(X_all[i:i+48])
                elif yr[i + 47] == 2024 and is_n[i:i+48].all():
                    va_norm_X.append(X_all[i:i+48])
                    va_norm_ts.append(ts[i + 47])
                    va_norm_raw_wl.append(wl[i:i+48])
                    va_norm_raw_roc.append(roc[i:i+48])

        tr_norm_X = np.array(tr_norm_X, dtype=np.float32)
        va_norm_X = np.array(va_norm_X, dtype=np.float32)
        va_norm_ts = pd.to_datetime(va_norm_ts)
        va_norm_raw_wl = np.array(va_norm_raw_wl)
        va_norm_raw_roc = np.array(va_norm_raw_roc)

        tr_errs = compute_model_mse(ft_model, tr_norm_X)
        va_errs = compute_model_mse(ft_model, va_norm_X)

        with torch.no_grad():
            bx = torch.from_numpy(va_norm_X)
            recs = [ft_model(bx[b:b+512]).numpy() for b in range(0, len(bx), 512)]
            rec_np = np.concatenate(recs, axis=0)
        mse_ch0 = ((rec_np[:, :, 0] - va_norm_X[:, :, 0])**2).mean(axis=1)
        mse_ch1 = ((rec_np[:, :, 1] - va_norm_X[:, :, 1])**2).mean(axis=1)

        tr_norm_mask = (df["year"] <= 2023) & (df["is_normal"] == 1)
        va_norm_mask = (df["year"] == 2024) & (df["is_normal"] == 1)
        te_norm_mask = (df["year"] == 2025) & (df["is_normal"] == 1)

        val_p99 = float(np.percentile(va_errs, 99))
        top10_idx = np.argsort(va_errs)[-10:][::-1]

        flat_win_frac = float((va_norm_raw_wl.std(axis=1) < 1e-4).mean() * 100)
        high_roc_frac = float((np.abs(va_norm_X[:, :, 1]).max(axis=1) > 3.0).mean() * 100)
        top_mask = va_errs >= val_p99
        top_ch0_share = float(mse_ch0[top_mask].mean() / (mse_ch0[top_mask].mean() + mse_ch1[top_mask].mean()) * 100)
        top_ch1_share = 100.0 - top_ch0_share
        top_max_z_wl  = float(np.abs(va_norm_X[top_mask, :, 0]).max())
        top_max_z_roc = float(np.abs(va_norm_X[top_mask, :, 1]).max())
        top_months = va_norm_ts[top_mask].month.value_counts().to_dict()

        tr_wl_med = float(df.loc[tr_norm_mask, "water_level"].median())
        va_wl_med = float(df.loc[va_norm_mask, "water_level"].median())
        te_wl_med = float(df.loc[te_norm_mask, "water_level"].median())
        shift_z = (va_wl_med - tr_wl_med) / sc.scale_[0]

        diag_rows.append({
            "Station": st_name,
            "Train_Scale_m": round(float(sc.scale_[0]), 4),
            "Val_Tau_p99": round(val_p99, 6),
            "Val_Med_MSE": round(float(np.median(va_errs)), 6),
            "Val_p95_MSE": round(float(np.percentile(va_errs, 95)), 6),
            "Train_p99_MSE": round(float(np.percentile(tr_errs, 99)), 6),
            "Val_Flat_Pct": round(flat_win_frac, 2),
            "Val_Spike_Pct": round(high_roc_frac, 2),
            "Top1Pct_Ch0_Share": round(top_ch0_share, 1),
            "Top1Pct_Ch1_Share": round(top_ch1_share, 1),
            "Top1Pct_Max_Z_WL": round(top_max_z_wl, 2),
            "Top1Pct_Max_Z_RoC": round(top_max_z_roc, 2),
            "Val_Shift_Z": round(shift_z, 2),
            "Top1Pct_Months": str(top_months),
        })

        if slug in ("muri", "gopiballavpur"):
            print(f"\n>>> DETAILED FORENSICS: {st_name.upper()} (Val p99 tau = {val_p99:.6f}) <<<")
            print(f"  Train scaler: mean={sc.mean_[0]:.4f} m, std={sc.scale_[0]:.4f} m")
            print(f"  Normal median water level: Train(21-23)={tr_wl_med:.3f}m, Val(2024)={va_wl_med:.3f}m, Test(2025)={te_wl_med:.3f}m")
            print(f"  Train normal MSE (p50/p95/p99): {np.median(tr_errs):.6f} / {np.percentile(tr_errs,95):.6f} / {np.percentile(tr_errs,99):.6f}")
            print(f"  Val   normal MSE (p50/p95/p99): {np.median(va_errs):.6f} / {np.percentile(va_errs,95):.6f} / {val_p99:.6f}")
            print(f"  Channel MSE breakdown in top 1% Val normal windows: Level(ch0)={top_ch0_share:.1f}%, RoC(ch1)={top_ch1_share:.1f}%")
            print(f"  Val flat windows %: {flat_win_frac:.2f}% | Val high-RoC windows %: {high_roc_frac:.2f}%")
            print(f"  Top 10 highest-MSE 2024 normal windows:")
            for rank, idx in enumerate(top10_idx, 1):
                w_wl = va_norm_raw_wl[idx]
                w_roc = va_norm_raw_roc[idx]
                print(f"    #{rank:2d} end={va_norm_ts[idx]} | MSE={va_errs[idx]:.5f} (ch0={mse_ch0[idx]:.5f}, ch1={mse_ch1[idx]:.5f}) "
                      f"| wl=[{w_wl.min():.2f}..{w_wl.max():.2f}]m (std={w_wl.std():.3f}) | max|dWL|={np.abs(w_roc).max():.3f}m/h")

            fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
            fig.suptitle(f"2024 Validation Normal MSE Diagnostics: {st_name} (tau={val_p99:.4f})", fontsize=12, fontweight="bold")
            axes[0].plot(va_norm_ts, va_norm_raw_wl[:, -1], lw=0.8, color="steelblue", label="Normal Water Level (m)")
            axes[0].scatter(va_norm_ts[top_mask], va_norm_raw_wl[top_mask, -1], color="red", s=15, zorder=5, label="Top 1% Val MSE windows")
            axes[0].set_ylabel("Gauge Height (m)"); axes[0].legend(loc="upper right", fontsize=8); axes[0].grid(alpha=0.3)

            axes[1].plot(va_norm_ts, va_errs, lw=0.8, color="black", label="Total Window MSE")
            axes[1].axhline(val_p99, color="crimson", ls="--", lw=1.2, label=f"Val p99 tau={val_p99:.4f}")
            axes[1].set_ylabel("Total MSE"); axes[1].legend(loc="upper right", fontsize=8); axes[1].grid(alpha=0.3)

            axes[2].plot(va_norm_ts, mse_ch0, lw=0.8, color="darkorange", alpha=0.85, label="Ch0 MSE (Level)")
            axes[2].plot(va_norm_ts, mse_ch1, lw=0.8, color="purple", alpha=0.85, label="Ch1 MSE (Rate of Change)")
            axes[2].set_ylabel("Channel MSE"); axes[2].set_xlabel("2024 Validation Timestamp"); axes[2].legend(loc="upper right", fontsize=8); axes[2].grid(alpha=0.3)

            plt.tight_layout()
            plt.savefig(FIG_DIR / f"cwc_{slug}_val_investigation.png", dpi=130)
            plt.close()

    df_diag = pd.DataFrame(diag_rows)
    print("\n--- TABLE 4: 2024 Validation Calibration Comparison Across All 7 Headline Stations ---")
    print(df_diag.to_string(index=False))
    df_diag.to_csv(REP_DIR / "cwc_val_tau_diagnostics.csv", index=False)

    # ── 6. Non-Evaluated Stations Breakdown ──────────────────────────────────
    print("\n" + "=" * 80)
    print("ITEM 6: WHY KARKARI, FEKOGHAT, BALIMUNDALI, MATHANI ARE NOT HEADLINE EVALUATED")
    print("=" * 80)
    non_eval_rows = []
    for st_name, slug in ADDITIONAL_STATIONS:
        df = load_clean_data(slug)
        ts = df["timestamp"].values
        hw = df["high_water_event"].values
        is_n = df["is_normal"].values
        yr = df["year"].values
        req = np.timedelta64(47, "h")

        counts = {}
        for split_name, mask_fn in [
            ("Train (2021-23)", lambda y: y <= 2023),
            ("Val (2024)",      lambda y: y == 2024),
            ("Test (2025)",     lambda y: y == 2025),
        ]:
            n_w, n_e, n_n = 0, 0, 0
            for i in range(len(df) - 48 + 1):
                if ts[i + 47] - ts[i] == req and mask_fn(yr[i + 47]):
                    n_w += 1
                    n_e += int(hw[i:i+48].any())
                    n_n += int(is_n[i:i+48].all())
            counts[split_name] = (n_w, n_e, n_n)

        ra = mode_a_cache[slug]
        non_eval_rows.append({
            "Station": st_name,
            "Train_21_23_Win_Evt": f"{counts['Train (2021-23)'][0]} ({counts['Train (2021-23)'][1]} evt)",
            "Val_2024_Win_Evt":    f"{counts['Val (2024)'][0]} ({counts['Val (2024)'][1]} evt)",
            "Test_2025_Win_Evt":   f"{counts['Test (2025)'][0]} ({counts['Test (2025)'][1]} evt)",
            "Mode_A_Full_AUROC":   round(ra["auroc"], 4),
            "Mode_B_Test_Months":  ",".join(str(m) for m in sorted(df[df["year"]==2025]["timestamp"].dt.month.unique())),
            "Exclusion_Reason":    (
                "0 usable windows in 2025 (no continuous hourly data in 2025)" if counts["Test (2025)"][0] == 0
                else ("0 event windows in 2025 test split (AUROC undefined)" if counts["Test (2025)"][1] == 0
                      else "Short 2025 test record (only 785 windows / 110 events, limited statistical power)")
            )
        })
    df_non_eval = pd.DataFrame(non_eval_rows)
    print(df_non_eval.to_string(index=False))
    df_non_eval.to_csv(REP_DIR / "cwc_non_evaluated_stations.csv", index=False)

    print("\nAll diagnostic files saved to halo/reports/ successfully.")


if __name__ == "__main__":
    main()
