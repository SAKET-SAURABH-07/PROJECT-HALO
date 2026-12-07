"""
PROJECT HALO - Phase 2 Master Pipeline
======================================
Orchestrates:
  1. Waiting for W24_full to finish 50 epochs
  2. Sequential training of the 3 ablations (50 epochs, cosine decay, seed 42):
     - abl_level_only (input_dim=1, latent_dim=32, W=48)
     - abl_latent16   (input_dim=2, latent_dim=16, W=48)
     - abl_latent64   (input_dim=2, latent_dim=64, W=48)
  3. Comprehensive evaluation of all models:
     - W48 (Station 10002 & 10003 zero-shot & recalibrated)
     - W24_full (Station 10002 & 10003 zero-shot & recalibrated)
     - Ablations (Station 10002)
  4. Generation of all 5 required tables (Thresholds, Synthetic detection, Event lead-times, Matched Baselines, Ablations)
  5. Generation of all 4 required report charts saved directly to halo\\reports\\:
     - roc_curves_all.png
     - score_histograms.png
     - event_plots_sample.png
     - ablation_comparison.png
"""

import os
import sys
import time
import json
import subprocess
from datetime import timedelta
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
os.environ['PYTHONUTF8'] = '1'
os.environ['MPLCONFIGDIR'] = os.path.join(os.path.dirname(__file__), '..', '.cache', 'mpl')
os.makedirs(os.environ['MPLCONFIGDIR'], exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, roc_curve

sys.path.insert(0, os.path.dirname(__file__))
from train_lstm_ae import HALOLSTMAutoencoder

torch.set_num_threads(6)

BASE_DIR = r"F:\MINOR PROJECT\halo"
DATA_DIR = os.path.join(BASE_DIR, "data", "windows")
EVENTS_DIR = os.path.join(BASE_DIR, "data", "events")
CLEAN_DIR = os.path.join(BASE_DIR, "data", "clean")
CHECKPOINTS_DIR = os.path.join(BASE_DIR, "checkpoints")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
PHASE2_DIR = os.path.join(REPORTS_DIR, "phase2")
os.makedirs(PHASE2_DIR, exist_ok=True)


def log(msg):
    ts = time.strftime("[%Y-%m-%d %H:%M:%S]")
    line = f"{ts} {msg}"
    print(line, flush=True)


def wait_for_w24():
    log("Checking W24_full training status...")
    log_file = os.path.join(REPORTS_DIR, "train_W24_full.log")
    ckpt_file = os.path.join(CHECKPOINTS_DIR, "W24_full", "checkpoint_best.pt")
    
    while True:
        if os.path.exists(ckpt_file):
            if os.path.exists(log_file):
                with open(log_file, "r", encoding="utf-8") as f:
                    content = f.read()
                    if "Training Complete" in content or "Training complete" in content:
                        log("W24_full training has completed!")
                        break
        time.sleep(5)


def run_training_command(W, input_dim, latent_dim, ckpt_name, log_name):
    ckpt_path = os.path.join(CHECKPOINTS_DIR, ckpt_name)
    best_pt = os.path.join(ckpt_path, "checkpoint_best.pt")
    log_file = os.path.join(REPORTS_DIR, log_name)
    
    if os.path.exists(best_pt):
        log(f"Checkpoint {best_pt} already exists. Skipping training.")
        return

    log(f"Launching training for {ckpt_name} (W={W}, input_dim={input_dim}, latent_dim={latent_dim})...")
    cmd = [
        sys.executable,
        os.path.join(BASE_DIR, "scripts", "train_lstm_ae.py"),
        "--W", str(W),
        "--input_dim", str(input_dim),
        "--latent_dim", str(latent_dim),
        "--epochs", "50",
        "--no_early_stopping",
        "--seed", "42",
        "--checkpoint_dir", ckpt_path,
        "--log_file", log_file
    ]
    
    t0 = time.time()
    res = subprocess.run(cmd, env=dict(os.environ, PYTHONUTF8="1"))
    if res.returncode != 0:
        raise RuntimeError(f"Training failed for {ckpt_name} with return code {res.returncode}")
    dur_min = (time.time() - t0) / 60.0
    log(f"Finished training {ckpt_name} in {dur_min:.2f} min.")


def load_model(ckpt_path, W=48, input_dim=2, latent_dim=32):
    model = HALOLSTMAutoencoder(input_dim=input_dim, latent_dim=latent_dim, W=W, dropout_rate=0.1)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model, ckpt


def score_windows(model, X, batch_size=512):
    model.eval()
    scores = []
    t = torch.from_numpy(X.astype(np.float32))
    with torch.no_grad():
        for b in range(0, len(t), batch_size):
            bx = t[b:b+batch_size]
            rec = model(bx)
            if bx.dim() == 3 and bx.shape[-1] > 1:
                err = ((rec - bx)**2).mean(dim=(1, 2)).numpy()
            else:
                err = ((rec - bx)**2).mean(dim=1).squeeze(-1).numpy()
            scores.extend(err.tolist())
    return np.array(scores, dtype=np.float64)


def count_episodes(alert_timestamps, merge_gap_hours=6):
    if len(alert_timestamps) == 0:
        return 0
    ts = pd.to_datetime(alert_timestamps).sort_values()
    diffs = (ts[1:].values - ts[:-1].values) / np.timedelta64(1, 'h')
    new_episodes = np.sum(diffs > merge_gap_hours) + 1
    return int(new_episodes)


def get_test_duration_years(station=10002):
    df = pd.read_csv(os.path.join(CLEAN_DIR, f"station_{station}_clean.csv"))
    test_rows = df[df['split'] == 'test']
    hours = len(test_rows)
    return hours / (365.25 * 24.0)


def evaluate_thresholds(model, W=48, input_dim=2):
    # Station 10002 Val Normal
    d_val_10002 = np.load(os.path.join(DATA_DIR, f"station_10002_val_W{W}.npz"))
    X_val_10002 = d_val_10002["X"]
    if input_dim == 1:
        X_val_10002 = X_val_10002[:, :, :1]
    mask_10002 = (d_val_10002["is_normal_window"] == 1)
    scores_val_10002 = score_windows(model, X_val_10002[mask_10002])

    p99_10002 = float(np.percentile(scores_val_10002, 99.0))
    p995_10002 = float(np.percentile(scores_val_10002, 99.5))
    p999_10002 = float(np.percentile(scores_val_10002, 99.9))

    # Station 10003 Val Normal (Recalibration)
    d_val_10003 = np.load(os.path.join(DATA_DIR, f"station_10003_val_W{W}.npz"))
    X_val_10003 = d_val_10003["X"]
    if input_dim == 1:
        X_val_10003 = X_val_10003[:, :, :1]
    mask_10003 = (d_val_10003["is_normal_window"] == 1)
    scores_val_10003 = score_windows(model, X_val_10003[mask_10003])

    p99_10003 = float(np.percentile(scores_val_10003, 99.0))
    p995_10003 = float(np.percentile(scores_val_10003, 99.5))
    p999_10003 = float(np.percentile(scores_val_10003, 99.9))

    # Clean test metrics for 10002
    d_test_10002 = np.load(os.path.join(DATA_DIR, f"station_10002_test_W{W}.npz"))
    X_test_10002 = d_test_10002["X"]
    if input_dim == 1:
        X_test_10002 = X_test_10002[:, :, :1]
    mask_test_norm_10002 = (d_test_10002["is_normal_window"] == 1)
    scores_test_10002 = score_windows(model, X_test_10002)
    scores_test_norm_10002 = scores_test_10002[mask_test_norm_10002]
    ts_test_norm_10002 = pd.to_datetime(d_test_10002["end_timestamp"][mask_test_norm_10002])

    dur_10002 = get_test_duration_years(10002)
    fpr_10002_p99 = float(np.mean(scores_test_norm_10002 >= p99_10002))
    al_ts_10002_p99 = ts_test_norm_10002[scores_test_norm_10002 >= p99_10002]
    ep_10002_p99 = count_episodes(al_ts_10002_p99, 6) / dur_10002

    fpr_10002_p995 = float(np.mean(scores_test_norm_10002 >= p995_10002))
    ep_10002_p995 = count_episodes(ts_test_norm_10002[scores_test_norm_10002 >= p995_10002], 6) / dur_10002

    fpr_10002_p999 = float(np.mean(scores_test_norm_10002 >= p999_10002))
    ep_10002_p999 = count_episodes(ts_test_norm_10002[scores_test_norm_10002 >= p999_10002], 6) / dur_10002

    # Clean test metrics for 10003
    d_test_10003 = np.load(os.path.join(DATA_DIR, f"station_10003_test_W{W}.npz"))
    X_test_10003 = d_test_10003["X"]
    if input_dim == 1:
        X_test_10003 = X_test_10003[:, :, :1]
    mask_test_norm_10003 = (d_test_10003["is_normal_window"] == 1)
    scores_test_10003 = score_windows(model, X_test_10003)
    scores_test_norm_10003 = scores_test_10003[mask_test_norm_10003]
    ts_test_norm_10003 = pd.to_datetime(d_test_10003["end_timestamp"][mask_test_norm_10003])

    dur_10003 = get_test_duration_years(10003)
    # Strict zero-shot (10002 p99)
    fpr_10003_strict = float(np.mean(scores_test_norm_10003 >= p99_10002))
    ep_10003_strict = count_episodes(ts_test_norm_10003[scores_test_norm_10003 >= p99_10002], 6) / dur_10003

    # Recalibrated (10003 p99)
    fpr_10003_recal = float(np.mean(scores_test_norm_10003 >= p99_10003))
    ep_10003_recal = count_episodes(ts_test_norm_10003[scores_test_norm_10003 >= p99_10003], 6) / dur_10003

    thresh_table = [
        {"Station": 10002, "Percentile": "p99.0", "Threshold": p99_10002, "Clean_Test_FPR": fpr_10002_p99, "False_Episodes_Yr": ep_10002_p99},
        {"Station": 10002, "Percentile": "p99.5", "Threshold": p995_10002, "Clean_Test_FPR": fpr_10002_p995, "False_Episodes_Yr": ep_10002_p995},
        {"Station": 10002, "Percentile": "p99.9", "Threshold": p999_10002, "Clean_Test_FPR": fpr_10002_p999, "False_Episodes_Yr": ep_10002_p999},
        {"Station": "10003 (Strict Zero-Shot)", "Percentile": "10002 p99.0", "Threshold": p99_10002, "Clean_Test_FPR": fpr_10003_strict, "False_Episodes_Yr": ep_10003_strict},
        {"Station": "10003 (Recalibrated)", "Percentile": "10003 p99.0", "Threshold": p99_10003, "Clean_Test_FPR": fpr_10003_recal, "False_Episodes_Yr": ep_10003_recal},
        {"Station": "10003 (Recalibrated)", "Percentile": "10003 p99.5", "Threshold": p995_10003, "Clean_Test_FPR": float(np.mean(scores_test_norm_10003 >= p995_10003)), "False_Episodes_Yr": count_episodes(ts_test_norm_10003[scores_test_norm_10003 >= p995_10003], 6) / dur_10003},
        {"Station": "10003 (Recalibrated)", "Percentile": "10003 p99.9", "Threshold": p999_10003, "Clean_Test_FPR": float(np.mean(scores_test_norm_10003 >= p999_10003)), "False_Episodes_Yr": count_episodes(ts_test_norm_10003[scores_test_norm_10003 >= p999_10003], 6) / dur_10003},
    ]

    tau_dict = {
        "10002_p99": p99_10002,
        "10002_p995": p995_10002,
        "10002_p999": p999_10002,
        "10003_p99": p99_10003,
        "10003_p995": p995_10003,
        "10003_p999": p999_10003,
        "table": pd.DataFrame(thresh_table)
    }
    return tau_dict


def compute_binary_metrics(pos_scores, neg_scores, tau):
    y_true = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    y_scores = np.concatenate([pos_scores, neg_scores])

    auroc = float(roc_auc_score(y_true, y_scores))
    p_prec, p_rec, _ = precision_recall_curve(y_true, y_scores)
    auprc = float(auc(p_rec, p_prec))
    recall_at_tau = float(np.mean(pos_scores >= tau))
    fpr_at_tau = float(np.mean(neg_scores >= tau))

    neg_p99 = float(np.percentile(neg_scores, 99.0))
    med_pos = float(np.median(pos_scores))

    return {
        "N_pos": len(pos_scores),
        "N_neg": len(neg_scores),
        "auroc": auroc,
        "auprc": auprc,
        "recall_at_tau": recall_at_tau,
        "fpr_at_tau": fpr_at_tau,
        "median_pos": med_pos,
        "neg_p99": neg_p99
    }


def evaluate_synthetic(model, tau_dict, W=48, input_dim=2):
    rows = []
    
    for station in [10002, 10003]:
        # 1. Headline file
        fn_hl = os.path.join(DATA_DIR, f"station_{station}_test_synthetic_W{W}.npz")
        d_hl = np.load(fn_hl, allow_pickle=True)
        X_hl = d_hl["X"]
        if input_dim == 1:
            X_hl = X_hl[:, :, :1]
        at_hl = d_hl["anomaly_type"].astype(str)
        is_n_hl = d_hl["is_normal_window"]
        ts_hl = d_hl["end_timestamp"]
        scores_hl = score_windows(model, X_hl)

        # 2. Hard file (_v2)
        fn_hd = os.path.join(DATA_DIR, f"station_{station}_test_synthetic_hard_W{W}_v2.npz")
        d_hd = np.load(fn_hd, allow_pickle=True)
        X_hd = d_hd["X"]
        if input_dim == 1:
            X_hd = X_hd[:, :, :1]
        at_hd = d_hd["anomaly_type"].astype(str)
        is_n_hd = d_hd["is_normal_window"]
        ts_hd = d_hd["end_timestamp"]
        scores_hd = score_windows(model, X_hd)

        if station == 10002:
            tau_modes = [("Standard", tau_dict["10002_p99"])]
        else:
            tau_modes = [
                ("Strict Zero-Shot (10002 tau)", tau_dict["10002_p99"]),
                ("Recalibrated (10003 tau)", tau_dict["10003_p99"])
            ]

        for tau_mode, tau_val in tau_modes:
            # Headline Negatives
            neg_mask_hl = (at_hl == "") & (is_n_hl == 1)
            neg_scores_hl = scores_hl[neg_mask_hl]

            for t in ["spike", "rapid_rise", "level_shift"]:
                pos_mask = (at_hl == t) & (is_n_hl == 1)
                pos_scores = scores_hl[pos_mask]
                m = compute_binary_metrics(pos_scores, neg_scores_hl, tau_val)
                rows.append({
                    "Model": f"W{W}",
                    "Station": station,
                    "Tau_Mode": tau_mode,
                    "Tau": tau_val,
                    "Anomaly_Type": t,
                    "Positives": m["N_pos"],
                    "Negatives": m["N_neg"],
                    "AUROC": m["auroc"],
                    "AUPRC": m["auprc"],
                    "Recall_at_Tau": m["recall_at_tau"],
                    "Median_Pos_Score": m["median_pos"],
                    "Negative_p99": m["neg_p99"],
                    "Ratio_Med_vs_NegP99": m["median_pos"] / m["neg_p99"] if m["neg_p99"] > 0 else np.nan
                })

            # Hard Negatives
            neg_mask_hd = (at_hd == "") & (is_n_hd == 1)
            neg_scores_hd = scores_hd[neg_mask_hd]

            for t in ["flatline", "flat_high"]:
                pos_mask = (at_hd == t) & (is_n_hd == 1)
                pos_scores = scores_hd[pos_mask]
                m = compute_binary_metrics(pos_scores, neg_scores_hd, tau_val)
                rows.append({
                    "Model": f"W{W}",
                    "Station": station,
                    "Tau_Mode": tau_mode,
                    "Tau": tau_val,
                    "Anomaly_Type": t,
                    "Positives": m["N_pos"],
                    "Negatives": m["N_neg"],
                    "AUROC": m["auroc"],
                    "AUPRC": m["auprc"],
                    "Recall_at_Tau": m["recall_at_tau"],
                    "Median_Pos_Score": m["median_pos"],
                    "Negative_p99": m["neg_p99"],
                    "Ratio_Med_vs_NegP99": m["median_pos"] / m["neg_p99"] if m["neg_p99"] > 0 else np.nan
                })

    return pd.DataFrame(rows)


def evaluate_events(model, tau, station=10002, W=48, input_dim=2):
    d_test = np.load(os.path.join(DATA_DIR, f"station_{station}_test_W{W}.npz"))
    X_test = d_test["X"]
    if input_dim == 1:
        X_test = X_test[:, :, :1]
    ts_test = pd.to_datetime(d_test["end_timestamp"])
    scores_test = score_windows(model, X_test)

    df_clean = pd.read_csv(os.path.join(CLEAN_DIR, f"station_{station}_clean.csv"), parse_dates=["timestamp"])
    df_test_clean = df_clean[df_clean["split"] == "test"].copy()
    
    df_events = pd.read_csv(os.path.join(EVENTS_DIR, f"events_{station}.csv"), parse_dates=["start", "end"])
    test_events = df_events[df_events["split"] == "test"].copy().reset_index(drop=True)

    event_rows = []
    alert_mask = scores_test >= tau
    alert_times = ts_test[alert_mask]

    for idx, ev in test_events.iterrows():
        e_id = int(ev["event_id"])
        t_start = ev["start"]
        t_end = ev["end"]
        p_lvl = float(ev["peak_level"])
        dur = float(ev["duration_h"])

        sub = df_test_clean[(df_test_clean["timestamp"] >= t_start) & (df_test_clean["timestamp"] <= t_end)]
        if len(sub) > 0:
            peak_row = sub.loc[sub["water_level"].idxmax()]
            t_peak = peak_row["timestamp"]
        else:
            t_peak = t_start

        t_early_bound = t_start - timedelta(hours=72)
        valid_alerts = alert_times[(alert_times >= t_early_bound) & (alert_times <= t_peak)]

        detected = len(valid_alerts) > 0
        if detected:
            first_alert = valid_alerts.min()
            lead_time_start = (t_start - first_alert).total_seconds() / 3600.0
            lead_time_peak = (t_peak - first_alert).total_seconds() / 3600.0
        else:
            first_alert = None
            lead_time_start = np.nan
            lead_time_peak = np.nan

        event_rows.append({
            "event_id": e_id,
            "start": str(t_start),
            "peak_time": str(t_peak),
            "peak_level": p_lvl,
            "duration_h": dur,
            "detected": detected,
            "first_alert_time": str(first_alert) if first_alert is not None else "None",
            "lead_time_start_h": lead_time_start,
            "lead_time_peak_h": lead_time_peak
        })

    df_events_res = pd.DataFrame(event_rows)

    # Matched False Alarm Rate computation on normal test windows
    is_norm_test = d_test["is_normal_window"]
    norm_alert_times = ts_test[(is_norm_test == 1) & (scores_test >= tau)]
    n_episodes = count_episodes(norm_alert_times, merge_gap_hours=6)
    dur_years = get_test_duration_years(station)
    target_fp_per_year = n_episodes / dur_years

    # Baseline calculations
    norm_clean = df_test_clean[df_test_clean["is_normal"] == 1].copy()
    level_vals = norm_clean["water_level"].values
    ts_clean_norm = norm_clean["timestamp"].values

    # 1. Static level matched to FAR
    cand_h = np.linspace(np.percentile(level_vals, 95), np.max(level_vals), 500)
    best_h = None
    best_h_diff = float("inf")
    for h in cand_h:
        al_ts = ts_clean_norm[level_vals >= h]
        ep = count_episodes(al_ts, 6) / dur_years
        diff = abs(ep - target_fp_per_year)
        if diff < best_h_diff:
            best_h_diff = diff
            best_h = h
            if diff == 0:
                break

    # 2. Rate of change matched to FAR
    roc_vals = np.abs(np.diff(norm_clean["water_level"].values, prepend=norm_clean["water_level"].values[0]))
    cand_roc = np.linspace(np.percentile(roc_vals, 95), np.max(roc_vals), 500)
    best_roc = None
    best_roc_diff = float("inf")
    for r in cand_roc:
        al_ts = ts_clean_norm[roc_vals >= r]
        ep = count_episodes(al_ts, 6) / dur_years
        diff = abs(ep - target_fp_per_year)
        if diff < best_roc_diff:
            best_roc_diff = diff
            best_roc = r
            if diff == 0:
                break

    # 3. Validation normal lower static threshold (val normal p75 and p95)
    df_val_clean = df_clean[df_clean["split"] == "val"]
    val_norm_lvl = df_val_clean[df_val_clean["is_normal"] == 1]["water_level"].values
    h_val_p75 = float(np.percentile(val_norm_lvl, 75.0))
    h_val_p95 = float(np.percentile(val_norm_lvl, 95.0))

    def eval_baseline(ts_all, val_all, ts_norm, val_norm, thresh, name):
        al_norm = ts_norm[val_norm >= thresh]
        far = count_episodes(al_norm, 6) / dur_years
        b_rows = []
        al_ts_all = ts_all[val_all >= thresh]
        for idx, ev in test_events.iterrows():
            t_start = ev["start"]
            t_end = ev["end"]
            sub = df_test_clean[(df_test_clean["timestamp"] >= t_start) & (df_test_clean["timestamp"] <= t_end)]
            t_peak = sub.loc[sub["water_level"].idxmax()]["timestamp"] if len(sub) > 0 else t_start
            t_early_bound = t_start - timedelta(hours=72)
            valid_al = al_ts_all[(al_ts_all >= t_early_bound) & (al_ts_all <= t_peak)]
            det = len(valid_al) > 0
            if det:
                fa = valid_al.min()
                l_start = (t_start - fa).total_seconds() / 3600.0
                l_peak = (t_peak - fa).total_seconds() / 3600.0
            else:
                l_start = np.nan
                l_peak = np.nan
            b_rows.append({"det": det, "l_start": l_start, "l_peak": l_peak})
        df_b = pd.DataFrame(b_rows)
        rec = float(df_b["det"].mean())
        med_lead_start = float(df_b["l_start"].dropna().median()) if df_b["det"].sum() > 0 else np.nan
        med_lead_peak = float(df_b["l_peak"].dropna().median()) if df_b["det"].sum() > 0 else np.nan
        return {
            "Method": name,
            "Threshold": thresh,
            "False_Episodes_Yr": far,
            "Recall": rec,
            "Detected_Count": int(df_b["det"].sum()),
            "Total_Events": len(test_events),
            "Median_Lead_Time_Start_h": med_lead_start,
            "Median_Lead_Time_Peak_h": med_lead_peak
        }

    all_ts = df_test_clean["timestamp"].values
    all_lvl = df_test_clean["water_level"].values
    all_roc = np.abs(np.diff(all_lvl, prepend=all_lvl[0]))
    norm_ts = norm_clean["timestamp"].values
    norm_lvl = norm_clean["water_level"].values
    norm_roc = np.abs(np.diff(norm_lvl, prepend=norm_lvl[0]))

    b_matched_h = eval_baseline(all_ts, all_lvl, norm_ts, norm_lvl, best_h, f"Static Level (Matched FAR={target_fp_per_year:.2f}/yr)")
    b_matched_roc = eval_baseline(all_ts, all_roc, norm_ts, norm_roc, best_roc, f"Rate-of-Change |dh| (Matched FAR={target_fp_per_year:.2f}/yr)")
    b_val_h75 = eval_baseline(all_ts, all_lvl, norm_ts, norm_lvl, h_val_p75, f"Static Level (Val Normal p75={h_val_p75:.3f}m)")
    b_val_h95 = eval_baseline(all_ts, all_lvl, norm_ts, norm_lvl, h_val_p95, f"Static Level (Val Normal p95={h_val_p95:.3f}m)")

    halo_rec = float(df_events_res["detected"].mean())
    halo_med_lead_start = float(df_events_res["lead_time_start_h"].dropna().median()) if df_events_res["detected"].sum() > 0 else np.nan
    halo_med_lead_peak = float(df_events_res["lead_time_peak_h"].dropna().median()) if df_events_res["detected"].sum() > 0 else np.nan

    halo_summary = {
        "Method": f"HALO LSTM-AE (tau={tau:.6f})",
        "Threshold": tau,
        "False_Episodes_Yr": target_fp_per_year,
        "Recall": halo_rec,
        "Detected_Count": int(df_events_res["detected"].sum()),
        "Total_Events": len(test_events),
        "Median_Lead_Time_Start_h": halo_med_lead_start,
        "Median_Lead_Time_Peak_h": halo_med_lead_peak
    }

    df_comp = pd.DataFrame([halo_summary, b_matched_h, b_matched_roc, b_val_h75, b_val_h95])
    return df_events_res, df_comp, target_fp_per_year


def generate_plots(model_w48, tau_dict_w48, df_events_10002_w48, df_ablations):
    log("Generating 4 Phase 2 charts...")
    
    # 1. roc_curves_all.png (W48 on 10002, all 5 anomaly types)
    fig, ax = plt.subplots(figsize=(8, 6))
    station = 10002
    d_hl = np.load(os.path.join(DATA_DIR, f"station_{station}_test_synthetic_W48.npz"), allow_pickle=True)
    at_hl = d_hl["anomaly_type"].astype(str)
    is_n_hl = d_hl["is_normal_window"]
    scores_hl = score_windows(model_w48, d_hl["X"])
    neg_scores_hl = scores_hl[(at_hl == "") & (is_n_hl == 1)]

    d_hd = np.load(os.path.join(DATA_DIR, f"station_{station}_test_synthetic_hard_W48_v2.npz"), allow_pickle=True)
    at_hd = d_hd["anomaly_type"].astype(str)
    is_n_hd = d_hd["is_normal_window"]
    scores_hd = score_windows(model_w48, d_hd["X"])
    neg_scores_hd = scores_hd[(at_hd == "") & (is_n_hd == 1)]

    colors = {"spike": "#1f77b4", "rapid_rise": "#ff7f0e", "level_shift": "#2ca02c", "flatline": "#d62728", "flat_high": "#9467bd"}
    linestyles = {"spike": "-", "rapid_rise": "--", "level_shift": "-.", "flatline": ":", "flat_high": "-"}

    for t in ["spike", "rapid_rise", "level_shift"]:
        pos_s = scores_hl[(at_hl == t) & (is_n_hl == 1)]
        y_true = np.concatenate([np.ones(len(pos_s)), np.zeros(len(neg_scores_hl))])
        y_score = np.concatenate([pos_s, neg_scores_hl])
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc_val = roc_auc_score(y_true, y_score)
        ax.plot(fpr, tpr, label=f"{t} (AUC = {auc_val:.4f})", color=colors[t], linestyle=linestyles[t], lw=1.8)

    for t in ["flatline", "flat_high"]:
        pos_s = scores_hd[(at_hd == t) & (is_n_hd == 1)]
        y_true = np.concatenate([np.ones(len(pos_s)), np.zeros(len(neg_scores_hd))])
        y_score = np.concatenate([pos_s, neg_scores_hd])
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc_val = roc_auc_score(y_true, y_score)
        ax.plot(fpr, tpr, label=f"{t} (AUC = {auc_val:.4f})", color=colors[t], linestyle=linestyles[t], lw=1.8)

    ax.plot([0, 1], [0, 1], color="silver", linestyle=":", lw=1)
    ax.set_title("Receiver Operating Characteristic (ROC) by Anomaly Type\n(HALO W=48, Station 10002)", fontsize=11, fontweight="bold")
    ax.set_xlabel("False Positive Rate", fontsize=10)
    ax.set_ylabel("True Positive Rate", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    plt.tight_layout()
    chart1 = os.path.join(REPORTS_DIR, "roc_curves_all.png")
    plt.savefig(chart1, dpi=300)
    plt.close()

    # 2. score_histograms.png
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=False)
    axes = axes.flatten()
    tau_val = tau_dict_w48["10002_p99"]
    all_types = ["spike", "rapid_rise", "level_shift", "flatline", "flat_high"]

    for i, t in enumerate(all_types):
        ax = axes[i]
        if t in ["spike", "rapid_rise", "level_shift"]:
            pos_s = scores_hl[(at_hl == t) & (is_n_hl == 1)]
            neg_s = neg_scores_hl
        else:
            pos_s = scores_hd[(at_hd == t) & (is_n_hd == 1)]
            neg_s = neg_scores_hd

        bins = np.logspace(-6, 2, 60)
        ax.hist(neg_s, bins=bins, color="lightgray", edgecolor="gray", alpha=0.7, label="Normal Negatives", density=True)
        ax.hist(pos_s, bins=bins, color=colors[t], edgecolor="black", alpha=0.6, label=f"Anomaly: {t}", density=True)
        ax.axvline(tau_val, color="red", linestyle="--", lw=1.5, label=f"τ (p99={tau_val:.5f})")
        ax.set_xscale("log")
        ax.set_title(f"Anomaly: {t}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Reconstruction MSE (log scale)", fontsize=9)
        ax.set_ylabel("Density", fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.5)
        if i == 0:
            ax.legend(fontsize=8, frameon=True)

    axes[5].axis("off")
    plt.suptitle("Anomaly Score Distributions vs. Validation Threshold τ (p99)\n(HALO W=48, Station 10002)", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    chart2 = os.path.join(REPORTS_DIR, "score_histograms.png")
    plt.savefig(chart2, dpi=300)
    plt.close()

    # 3. event_plots_sample.png (3 sample events showing stage, score, tau, and alert time)
    d_test = np.load(os.path.join(DATA_DIR, f"station_{station}_test_W48.npz"))
    ts_test = pd.to_datetime(d_test["end_timestamp"])
    scores_test = score_windows(model_w48, d_test["X"])

    df_clean = pd.read_csv(os.path.join(CLEAN_DIR, f"station_{station}_clean.csv"), parse_dates=["timestamp"])
    df_test_clean = df_clean[df_clean["split"] == "test"].set_index("timestamp")

    sample_event_ids = [80, 89, 94]
    fig, axes = plt.subplots(3, 2, figsize=(14, 9), sharex=False)

    for r, eid in enumerate(sample_event_ids):
        ev_info = df_events_10002_w48[df_events_10002_w48["event_id"] == eid].iloc[0]
        t_start = pd.to_datetime(ev_info["start"])
        t_peak = pd.to_datetime(ev_info["peak_time"])
        t_plot_start = t_start - timedelta(hours=72)
        t_plot_end = t_peak + timedelta(hours=48)

        sub_lvl = df_test_clean.loc[t_plot_start:t_plot_end]
        mask_w = (ts_test >= t_plot_start) & (ts_test <= t_plot_end)
        sub_ts_w = ts_test[mask_w]
        sub_sc_w = scores_test[mask_w]

        # Left plot: Water Level
        axes[r, 0].plot(sub_lvl.index, sub_lvl["water_level"], color="black", lw=1.5, label="River Stage (m)")
        axes[r, 0].axvline(t_start, color="blue", linestyle="--", label="Event Start" if r==0 else "")
        axes[r, 0].axvline(t_peak, color="red", linestyle=":", label="Peak Stage" if r==0 else "")
        if ev_info["detected"] and ev_info["first_alert_time"] != "None":
            t_fa = pd.to_datetime(ev_info["first_alert_time"])
            axes[r, 0].axvline(t_fa, color="green", linestyle="-", lw=1.8, label="First Alert" if r==0 else "")
        axes[r, 0].set_ylabel(f"Event #{eid}\nStage (m)", fontsize=9)
        axes[r, 0].grid(True, linestyle=":", alpha=0.5)

        # Right plot: Anomaly Score
        axes[r, 1].plot(sub_ts_w, sub_sc_w, color="dimgray", lw=1.5, label="HALO Score" if r==0 else "")
        axes[r, 1].axhline(tau_val, color="red", linestyle="--", label="τ (p99)" if r==0 else "")
        axes[r, 1].axvline(t_start, color="blue", linestyle="--")
        axes[r, 1].axvline(t_peak, color="red", linestyle=":")
        if ev_info["detected"] and ev_info["first_alert_time"] != "None":
            t_fa = pd.to_datetime(ev_info["first_alert_time"])
            axes[r, 1].axvline(t_fa, color="green", linestyle="-", lw=1.8)
        axes[r, 1].set_ylabel("Reconstruction MSE", fontsize=9)
        axes[r, 1].grid(True, linestyle=":", alpha=0.5)

    axes[0, 0].set_title("River Stage & Event Timeline", fontsize=10.5, fontweight="bold")
    axes[0, 1].set_title("HALO Anomaly Score & Early Warning Alert", fontsize=10.5, fontweight="bold")
    axes[0, 0].legend(loc="upper left", fontsize=8, frameon=True)
    axes[0, 1].legend(loc="upper left", fontsize=8, frameon=True)
    plt.tight_layout()
    chart3 = os.path.join(REPORTS_DIR, "event_plots_sample.png")
    plt.savefig(chart3, dpi=300)
    plt.close()

    # 4. ablation_comparison.png (visual comparison of the 5 models)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    models = df_ablations["Model"].tolist()
    x = np.arange(len(models))

    # Panel A: Best Validation Loss
    axes[0, 0].bar(x, df_ablations["Best_Val_Loss"], color="#1f77b4", width=0.5)
    axes[0, 0].set_title("Best Validation Loss (Normal Windows)", fontsize=10.5, fontweight="bold")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(models, rotation=15, ha="right", fontsize=9)
    axes[0, 0].set_ylabel("MSE Loss", fontsize=9)
    axes[0, 0].grid(True, linestyle=":", alpha=0.5, axis="y")

    # Panel B: Mean AUROC (Headline vs Hard)
    width = 0.35
    axes[0, 1].bar(x - width/2, df_ablations["Mean_AUROC_Headline"], width=width, label="Headline Types", color="#2ca02c")
    axes[0, 1].bar(x + width/2, df_ablations["Mean_AUROC_Hard"], width=width, label="Hard Types (_v2)", color="#d62728")
    axes[0, 1].set_title("Detection AUROC by Set", fontsize=10.5, fontweight="bold")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(models, rotation=15, ha="right", fontsize=9)
    axes[0, 1].set_ylabel("AUROC", fontsize=9)
    axes[0, 1].set_ylim(0.0, 1.05)
    axes[0, 1].grid(True, linestyle=":", alpha=0.5, axis="y")
    axes[0, 1].legend(fontsize=8, frameon=True)

    # Panel C: Event Recall (%)
    axes[1, 0].bar(x, df_ablations["Event_Recall"] * 100.0, color="#9467bd", width=0.5)
    axes[1, 0].set_title("Proxy Flood Event Recall (%)", fontsize=10.5, fontweight="bold")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(models, rotation=15, ha="right", fontsize=9)
    axes[1, 0].set_ylabel("Recall (%)", fontsize=9)
    axes[1, 0].set_ylim(0, 105)
    axes[1, 0].grid(True, linestyle=":", alpha=0.5, axis="y")

    # Panel D: Median Lead Time to Peak (hours)
    axes[1, 1].bar(x, df_ablations["Median_Lead_Time_Peak_h"], color="#ff7f0e", width=0.5)
    axes[1, 1].set_title("Median Early Warning Lead Time to Peak (h)", fontsize=10.5, fontweight="bold")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(models, rotation=15, ha="right", fontsize=9)
    axes[1, 1].set_ylabel("Hours", fontsize=9)
    axes[1, 1].grid(True, linestyle=":", alpha=0.5, axis="y")

    plt.suptitle("HALO Model & Ablation Comparison (5 Architectures)", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    chart4 = os.path.join(REPORTS_DIR, "ablation_comparison.png")
    plt.savefig(chart4, dpi=300)
    plt.close()

    log("All 4 charts successfully generated.")
    return chart1, chart2, chart3, chart4


def main():
    log("=======================================================")
    log("Starting Project HALO Phase 2 Master Pipeline Execution")
    log("=======================================================")

    # Step 1: Wait for W24_full
    wait_for_w24()

    # Step 2: Sequential Training of Ablations
    run_training_command(W=48, input_dim=1, latent_dim=32, ckpt_name="abl_level_only", log_name="train_abl_level_only.log")
    run_training_command(W=48, input_dim=2, latent_dim=16, ckpt_name="abl_latent16",   log_name="train_abl_latent16.log")
    run_training_command(W=48, input_dim=2, latent_dim=64, ckpt_name="abl_latent64",   log_name="train_abl_latent64.log")

    # Step 3: Load Models
    log("Loading all trained models...")
    m_w48, ckpt_w48 = load_model(os.path.join(CHECKPOINTS_DIR, "W48", "checkpoint_best.pt"), W=48, input_dim=2, latent_dim=32)
    m_w24, ckpt_w24 = load_model(os.path.join(CHECKPOINTS_DIR, "W24_full", "checkpoint_best.pt"), W=24, input_dim=2, latent_dim=32)
    m_lvl, ckpt_lvl = load_model(os.path.join(CHECKPOINTS_DIR, "abl_level_only", "checkpoint_best.pt"), W=48, input_dim=1, latent_dim=32)
    m_l16, ckpt_l16 = load_model(os.path.join(CHECKPOINTS_DIR, "abl_latent16", "checkpoint_best.pt"), W=48, input_dim=2, latent_dim=16)
    m_l64, ckpt_l64 = load_model(os.path.join(CHECKPOINTS_DIR, "abl_latent64", "checkpoint_best.pt"), W=48, input_dim=2, latent_dim=64)

    # Step 4: Calibrate Thresholds
    log("Calibrating thresholds on validation normal windows...")
    tau_w48 = evaluate_thresholds(m_w48, W=48, input_dim=2)
    tau_w24 = evaluate_thresholds(m_w24, W=24, input_dim=2)
    tau_lvl = evaluate_thresholds(m_lvl, W=48, input_dim=1)
    tau_l16 = evaluate_thresholds(m_l16, W=48, input_dim=2)
    tau_l64 = evaluate_thresholds(m_l64, W=48, input_dim=2)

    # Save Threshold Calibration Table
    df_thresh_w48 = tau_w48["table"]
    df_thresh_w48.to_csv(os.path.join(PHASE2_DIR, "threshold_calibration_w48.csv"), index=False)

    # Step 5: Synthetic Evaluations
    log("Evaluating synthetic anomaly detection (Headline & Hard _v2)...")
    df_syn_w48 = evaluate_synthetic(m_w48, tau_w48, W=48, input_dim=2)
    df_syn_w24 = evaluate_synthetic(m_w24, tau_w24, W=24, input_dim=2)
    df_syn_all = pd.concat([df_syn_w48, df_syn_w24], ignore_index=True)
    df_syn_all.to_csv(os.path.join(PHASE2_DIR, "synthetic_detection_all.csv"), index=False)

    # Step 6: Historical Proxy Flood Event Evaluations
    log("Evaluating historical proxy flood events and lead times...")
    # W48 Station 10002
    ev_10002_w48, comp_10002_w48, far_10002_w48 = evaluate_events(m_w48, tau_w48["10002_p99"], station=10002, W=48, input_dim=2)
    ev_10002_w48.to_csv(os.path.join(PHASE2_DIR, "events_station_10002_w48.csv"), index=False)
    comp_10002_w48.to_csv(os.path.join(PHASE2_DIR, "baseline_comparison_station_10002_w48.csv"), index=False)

    # W48 Station 10003 Strict Zero-Shot & Recalibrated
    ev_10003_w48_strict, comp_10003_w48_strict, _ = evaluate_events(m_w48, tau_w48["10002_p99"], station=10003, W=48, input_dim=2)
    ev_10003_w48_recal,  comp_10003_w48_recal,  _ = evaluate_events(m_w48, tau_w48["10003_p99"], station=10003, W=48, input_dim=2)
    ev_10003_w48_strict.to_csv(os.path.join(PHASE2_DIR, "events_station_10003_w48_strict.csv"), index=False)
    ev_10003_w48_recal.to_csv(os.path.join(PHASE2_DIR, "events_station_10003_w48_recal.csv"), index=False)

    # W24 Station 10002
    ev_10002_w24, comp_10002_w24, _ = evaluate_events(m_w24, tau_w24["10002_p99"], station=10002, W=24, input_dim=2)
    ev_10002_w24.to_csv(os.path.join(PHASE2_DIR, "events_station_10002_w24.csv"), index=False)
    comp_10002_w24.to_csv(os.path.join(PHASE2_DIR, "baseline_comparison_station_10002_w24.csv"), index=False)

    # Step 7: Ablations Evaluation on Station 10002
    log("Evaluating ablation models on Station 10002...")
    df_syn_lvl = evaluate_synthetic(m_lvl, tau_lvl, W=48, input_dim=1)
    ev_10002_lvl, _, _ = evaluate_events(m_lvl, tau_lvl["10002_p99"], station=10002, W=48, input_dim=1)

    df_syn_l16 = evaluate_synthetic(m_l16, tau_l16, W=48, input_dim=2)
    ev_10002_l16, _, _ = evaluate_events(m_l16, tau_l16["10002_p99"], station=10002, W=48, input_dim=2)

    df_syn_l64 = evaluate_synthetic(m_l64, tau_l64, W=48, input_dim=2)
    ev_10002_l64, _, _ = evaluate_events(m_l64, tau_l64["10002_p99"], station=10002, W=48, input_dim=2)

    def summarize_model(name, ckpt, df_syn, df_ev):
        # Filter for 10002 Standard
        sub = df_syn[(df_syn["Station"] == 10002) & (df_syn["Tau_Mode"].isin(["Standard", "tau_p99"]))]
        hl = sub[sub["Anomaly_Type"].isin(["spike", "rapid_rise", "level_shift"])]
        hd = sub[sub["Anomaly_Type"].isin(["flatline", "flat_high"])]
        
        auc_hl = float(hl["AUROC"].mean())
        auc_hd = float(hd["AUROC"].mean())
        rec_ev = float(df_ev["detected"].mean())
        lead_peak = float(df_ev["lead_time_peak_h"].dropna().median()) if df_ev["detected"].sum() > 0 else np.nan

        best_vl = float(ckpt.get("best_val_loss", ckpt.get("val_loss", 0.0)))
        best_ep = int(ckpt.get("best_epoch", ckpt.get("epoch", 0)))

        return {
            "Model": name,
            "Best_Val_Loss": best_vl,
            "Best_Val_Epoch": best_ep,
            "AUROC_Spike": float(sub[sub["Anomaly_Type"] == "spike"]["AUROC"].iloc[0]),
            "AUROC_RapidRise": float(sub[sub["Anomaly_Type"] == "rapid_rise"]["AUROC"].iloc[0]),
            "AUROC_LevelShift": float(sub[sub["Anomaly_Type"] == "level_shift"]["AUROC"].iloc[0]),
            "AUROC_Flatline": float(sub[sub["Anomaly_Type"] == "flatline"]["AUROC"].iloc[0]),
            "AUROC_FlatHigh": float(sub[sub["Anomaly_Type"] == "flat_high"]["AUROC"].iloc[0]),
            "Mean_AUROC_Headline": auc_hl,
            "Mean_AUROC_Hard": auc_hd,
            "Event_Recall": rec_ev,
            "Event_Detected_Count": int(df_ev["detected"].sum()),
            "Total_Events": len(df_ev),
            "Median_Lead_Time_Peak_h": lead_peak
        }

    abl_rows = [
        summarize_model("HALO (W=48, Main)", ckpt_w48, df_syn_w48, ev_10002_w48),
        summarize_model("W=24_full (Window Ablation)", ckpt_w24, df_syn_w24, ev_10002_w24),
        summarize_model("Level-Only (Channel Ablation)", ckpt_lvl, df_syn_lvl, ev_10002_lvl),
        summarize_model("Latent-16 (Capacity Ablation)", ckpt_l16, df_syn_l16, ev_10002_l16),
        summarize_model("Latent-64 (Capacity Ablation)", ckpt_l64, df_syn_l64, ev_10002_l64),
    ]
    df_ablations = pd.DataFrame(abl_rows)
    df_ablations.to_csv(os.path.join(PHASE2_DIR, "ablation_comparison_table.csv"), index=False)

    # Step 8: Generate Plots
    generate_plots(m_w48, tau_w48, ev_10002_w48, df_ablations)

    # Step 9: Save Comprehensive Results Summary JSON
    summary = {
        "status": "PHASE_2_COMPLETE",
        "W48": {
            "best_val_loss": float(ckpt_w48.get("best_val_loss", ckpt_w48.get("val_loss", 0.0))),
            "best_val_epoch": int(ckpt_w48.get("best_epoch", ckpt_w48.get("epoch", 0))),
            "tau_p99_10002": tau_w48["10002_p99"],
            "tau_p99_10003": tau_w48["10003_p99"],
            "false_episodes_yr_10002": float(tau_w48["table"][tau_w48["table"]["Percentile"] == "p99.0"]["False_Episodes_Yr"].iloc[0]),
            "event_recall_10002": float(ev_10002_w48["detected"].mean()),
            "median_lead_time_peak_10002_h": float(ev_10002_w48["lead_time_peak_h"].dropna().median())
        },
        "W24_full": {
            "best_val_loss": float(ckpt_w24.get("best_val_loss", ckpt_w24.get("val_loss", 0.0))),
            "best_val_epoch": int(ckpt_w24.get("best_epoch", ckpt_w24.get("epoch", 0))),
            "tau_p99_10002": tau_w24["10002_p99"],
            "event_recall_10002": float(ev_10002_w24["detected"].mean()),
            "median_lead_time_peak_10002_h": float(ev_10002_w24["lead_time_peak_h"].dropna().median())
        },
        "ablations": df_ablations.to_dict(orient="records")
    }

    with open(os.path.join(PHASE2_DIR, "phase2_master_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    log("=======================================================")
    log("Phase 2 Master Pipeline Finished Successfully!")
    log("=======================================================")


if __name__ == "__main__":
    main()
