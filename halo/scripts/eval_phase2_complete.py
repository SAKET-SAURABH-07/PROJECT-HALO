"""
PROJECT HALO - Phase 2 Comprehensive Evaluation Engine
======================================================
Implements:
  Phase 2.1 - Scoring and Metrics (AUROC, AUPRC, Recall at tau, median score vs neg p99)
  Phase 2.2 - Threshold Calibration (p99, p99.5, p99.9 on normal validation only, FPR, false episodes/yr)
  Phase 2.3 - Proxy Flood Event Evaluation & Lead Times vs Matched Baselines
  Phase 2.4 - Model Comparison & Ablations
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from datetime import timedelta

sys.stdout.reconfigure(encoding='utf-8')
os.environ['PYTHONUTF8'] = '1'
os.environ['MPLCONFIGDIR'] = os.path.join(os.path.dirname(__file__), '..', '.cache', 'mpl')
os.makedirs(os.environ['MPLCONFIGDIR'], exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, roc_curve

from train_lstm_ae import HALOLSTMAutoencoder

torch.set_num_threads(6)

DATA_DIR = r"F:\MINOR PROJECT\halo\data\windows"
EVENTS_DIR = r"F:\MINOR PROJECT\halo\data\events"
CLEAN_DIR = r"F:\MINOR PROJECT\halo\data\clean"
REPORTS_DIR = r"F:\MINOR PROJECT\halo\reports\phase2"
os.makedirs(REPORTS_DIR, exist_ok=True)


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
            # MSE per window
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
    # New episode starts if gap > merge_gap_hours
    new_episodes = np.sum(diffs > merge_gap_hours) + 1
    return int(new_episodes)


def get_test_duration_years(station=10002):
    # From clean CSV
    df = pd.read_csv(os.path.join(CLEAN_DIR, f"station_{station}_clean.csv"))
    test_rows = df[df['split'] == 'test']
    hours = len(test_rows)
    return hours / (365.25 * 24.0)


def evaluate_thresholds(model, W=48, input_dim=2):
    # Load 10002 validation normal
    d_val_10002 = np.load(os.path.join(DATA_DIR, f"station_10002_val_W{W}.npz"))
    X_val_10002 = d_val_10002["X"]
    if input_dim == 1:
        X_val_10002 = X_val_10002[:, :, :1]
    val_norm_mask = (d_val_10002["is_normal_window"] == 1)
    scores_val_10002 = score_windows(model, X_val_10002[val_norm_mask])

    tau_p99 = float(np.percentile(scores_val_10002, 99.0))
    tau_p995 = float(np.percentile(scores_val_10002, 99.5))
    tau_p999 = float(np.percentile(scores_val_10002, 99.9))

    # Load 10003 validation normal (for recalibration)
    d_val_10003 = np.load(os.path.join(DATA_DIR, f"station_10003_val_W{W}.npz"))
    X_val_10003 = d_val_10003["X"]
    if input_dim == 1:
        X_val_10003 = X_val_10003[:, :, :1]
    val_norm_mask_3 = (d_val_10003["is_normal_window"] == 1)
    scores_val_10003 = score_windows(model, X_val_10003[val_norm_mask_3])
    tau_10003_p99 = float(np.percentile(scores_val_10003, 99.0))

    return {
        "scores_val_10002": scores_val_10002,
        "tau_p99": tau_p99,
        "tau_p995": tau_p995,
        "tau_p999": tau_p999,
        "scores_val_10003": scores_val_10003,
        "tau_10003_recal_p99": tau_10003_p99
    }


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


def evaluate_synthetic_all(model, tau_dict, W=48, input_dim=2, hard_suffix="_v2"):
    results = []
    
    for station in [10002, 10003]:
        # Headline file
        fn_hl = os.path.join(DATA_DIR, f"station_{station}_test_synthetic_W{W}.npz")
        d_hl = np.load(fn_hl, allow_pickle=True)
        X_hl = d_hl["X"]
        if input_dim == 1:
            X_hl = X_hl[:, :, :1]
        at_hl = d_hl["anomaly_type"].astype(str)
        is_n_hl = d_hl["is_normal_window"]
        ts_hl = d_hl["end_timestamp"]
        scores_hl = score_windows(model, X_hl)

        # Hard file
        if W == 48:
            fn_hd = os.path.join(DATA_DIR, f"station_{station}_test_synthetic_hard_W48{hard_suffix}.npz")
        else:
            fn_hd = os.path.join(DATA_DIR, f"station_{station}_test_synthetic_hard_W24{hard_suffix}.npz")
        d_hd = np.load(fn_hd, allow_pickle=True)
        X_hd = d_hd["X"]
        if input_dim == 1:
            X_hd = X_hd[:, :, :1]
        at_hd = d_hd["anomaly_type"].astype(str)
        is_n_hd = d_hd["is_normal_window"]
        ts_hd = d_hd["end_timestamp"]
        scores_hd = score_windows(model, X_hd)

        # Select tau
        if station == 10002:
            tau_used_list = [("tau_p99", tau_dict["tau_p99"])]
        else:
            tau_used_list = [
                ("Strict Zero-Shot (10002 tau)", tau_dict["tau_p99"]),
                ("Recalibrated (10003 tau)", tau_dict["tau_10003_recal_p99"])
            ]

        for tau_label, tau_val in tau_used_list:
            # Headline types
            neg_mask_hl = (at_hl == "") & (is_n_hl == 1)
            neg_scores_hl = scores_hl[neg_mask_hl]
            neg_ts_hl = ts_hl[neg_mask_hl]

            # FPR and false episodes on headline negatives
            alert_neg_hl = neg_ts_hl[neg_scores_hl >= tau_val]
            n_episodes_hl = count_episodes(alert_neg_hl, merge_gap_hours=6)
            dur_yr = get_test_duration_years(station)
            ep_per_yr_hl = n_episodes_hl / dur_yr

            for t in ["spike", "rapid_rise", "level_shift"]:
                pos_mask = (at_hl == t) & (is_n_hl == 1)
                pos_scores = scores_hl[pos_mask]
                m = compute_binary_metrics(pos_scores, neg_scores_hl, tau_val)
                results.append({
                    "Station": station,
                    "Tau_Mode": tau_label,
                    "Tau_Value": tau_val,
                    "Set": "Headline",
                    "Anomaly_Type": t,
                    "Positives": m["N_pos"],
                    "Negatives": m["N_neg"],
                    "AUROC": m["auroc"],
                    "AUPRC": m["auprc"],
                    "Recall_at_Tau": m["recall_at_tau"],
                    "FPR_at_Tau": m["fpr_at_tau"],
                    "Median_Pos_Score": m["median_pos"],
                    "Negative_p99": m["neg_p99"],
                    "False_Episodes_Per_Year": ep_per_yr_hl
                })

            # Hard types
            neg_mask_hd = (at_hd == "") & (is_n_hd == 1)
            neg_scores_hd = scores_hd[neg_mask_hd]
            neg_ts_hd = ts_hd[neg_mask_hd]

            alert_neg_hd = neg_ts_hd[neg_scores_hd >= tau_val]
            n_episodes_hd = count_episodes(alert_neg_hd, merge_gap_hours=6)
            ep_per_yr_hd = n_episodes_hd / dur_yr

            for t in ["flatline", "flat_high"]:
                pos_mask = (at_hd == t) & (is_n_hd == 1)
                pos_scores = scores_hd[pos_mask]
                m = compute_binary_metrics(pos_scores, neg_scores_hd, tau_val)
                results.append({
                    "Station": station,
                    "Tau_Mode": tau_label,
                    "Tau_Value": tau_val,
                    "Set": "Hard_v2",
                    "Anomaly_Type": t,
                    "Positives": m["N_pos"],
                    "Negatives": m["N_neg"],
                    "AUROC": m["auroc"],
                    "AUPRC": m["auprc"],
                    "Recall_at_Tau": m["recall_at_tau"],
                    "FPR_at_Tau": m["fpr_at_tau"],
                    "Median_Pos_Score": m["median_pos"],
                    "Negative_p99": m["neg_p99"],
                    "False_Episodes_Per_Year": ep_per_yr_hd
                })

    df = pd.DataFrame(results)
    return df


def evaluate_events_lead_time(model, tau, station=10002, W=48, input_dim=2):
    # 1. Load clean continuous test data
    d_test = np.load(os.path.join(DATA_DIR, f"station_{station}_test_W{W}.npz"))
    X_test = d_test["X"]
    if input_dim == 1:
        X_test = X_test[:, :, :1]
    ts_test = pd.to_datetime(d_test["end_timestamp"])
    scores_test = score_windows(model, X_test)

    # 2. Load clean hourly data for exact peaks & baseline calculations
    df_clean = pd.read_csv(os.path.join(CLEAN_DIR, f"station_{station}_clean.csv"), parse_dates=["timestamp"])
    df_test_clean = df_clean[df_clean["split"] == "test"].copy()
    
    # 3. Load test events
    df_events = pd.read_csv(os.path.join(EVENTS_DIR, f"events_{station}.csv"), parse_dates=["start", "end"])
    test_events = df_events[df_events["split"] == "test"].copy().reset_index(drop=True)

    event_rows = []
    
    alert_mask = scores_test >= tau
    alert_times = ts_test[alert_mask]

    for idx, ev in test_events.iterrows():
        e_id = ev["event_id"]
        t_start = ev["start"]
        t_end = ev["end"]
        p_lvl = ev["peak_level"]

        # Find peak timestamp from clean df
        sub = df_test_clean[(df_test_clean["timestamp"] >= t_start) & (df_test_clean["timestamp"] <= t_end)]
        if len(sub) > 0:
            peak_row = sub.loc[sub["water_level"].idxmax()]
            t_peak = peak_row["timestamp"]
        else:
            t_peak = t_start

        dur = ev["duration_h"]

        # Alert window: [t_start - 72h, t_peak]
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
            "first_alert_time": str(first_alert) if first_alert else "None",
            "lead_time_start_h": lead_time_start,
            "lead_time_peak_h": lead_time_peak
        })

    df_events_res = pd.DataFrame(event_rows)

    # Calculate HALO false alert episodes per year on normal test windows
    # Normal test window alert times:
    is_norm_test = d_test["is_normal_window"]
    norm_alert_times = ts_test[(is_norm_test == 1) & (scores_test >= tau)]
    n_episodes = count_episodes(norm_alert_times, merge_gap_hours=6)
    dur_years = get_test_duration_years(station)
    target_fp_per_year = n_episodes / dur_years

    # 4. Baselines at MATCHED False-Alarm Rate
    # Candidate thresholds search on normal test periods (or full test clean is_normal==1)
    norm_clean = df_test_clean[df_test_clean["is_normal"] == 1].copy()
    
    # Baseline 1: Static level threshold
    # Find H_thresh such that episodes(level >= H_thresh) / dur_years == target_fp_per_year
    level_vals = norm_clean["water_level"].values
    ts_clean_norm = norm_clean["timestamp"].values
    
    # Search threshold
    best_h = None
    best_h_diff = float("inf")
    # Search grid from p95 to p99.99
    cand_h = np.linspace(np.percentile(level_vals, 95), np.max(level_vals), 500)
    for h in cand_h:
        al_ts = ts_clean_norm[level_vals >= h]
        ep = count_episodes(al_ts, merge_gap_hours=6) / dur_years
        diff = abs(ep - target_fp_per_year)
        if diff < best_h_diff:
            best_h_diff = diff
            best_h = h
            if diff == 0:
                break

    # Baseline 2: Rate of change threshold |dh|
    roc_vals = np.abs(np.diff(norm_clean["water_level"].values, prepend=norm_clean["water_level"].values[0]))
    best_roc = None
    best_roc_diff = float("inf")
    cand_roc = np.linspace(np.percentile(roc_vals, 95), np.max(roc_vals), 500)
    for r in cand_roc:
        al_ts = ts_clean_norm[roc_vals >= r]
        ep = count_episodes(al_ts, merge_gap_hours=6) / dur_years
        diff = abs(ep - target_fp_per_year)
        if diff < best_roc_diff:
            best_roc_diff = diff
            best_roc = r
            if diff == 0:
                break

    # Baseline 3: Validation-only lower static threshold (e.g. p75 of train / val)
    # Validation normal level p95
    df_val_clean = df_clean[df_clean["split"] == "val"]
    val_norm_lvl = df_val_clean[df_val_clean["is_normal"] == 1]["water_level"].values
    h_val_p95 = float(np.percentile(val_norm_lvl, 95.0))

    # Evaluate Baselines on the test events
    def eval_baseline(ts_series, val_series, thresh, name):
        b_rows = []
        al_ts_all = ts_series[val_series >= thresh]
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
                fa = None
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
            "Recall": rec,
            "Detected_Count": int(df_b["det"].sum()),
            "Total_Events": len(test_events),
            "Median_Lead_Time_Start_h": med_lead_start,
            "Median_Lead_Time_Peak_h": med_lead_peak
        }

    all_ts = df_test_clean["timestamp"].values
    all_lvl = df_test_clean["water_level"].values
    all_roc = np.abs(np.diff(all_lvl, prepend=all_lvl[0]))

    b_matched_h = eval_baseline(all_ts, all_lvl, best_h, f"Static Level (Matched FAR={target_fp_per_year:.2f}/yr)")
    b_matched_roc = eval_baseline(all_ts, all_roc, best_roc, f"Rate-of-Change |dh| (Matched FAR={target_fp_per_year:.2f}/yr)")
    b_val_h = eval_baseline(all_ts, all_lvl, h_val_p95, f"Static Level (Val Normal p95={h_val_p95:.3f}m)")

    halo_rec = float(df_events_res["detected"].mean())
    halo_med_lead_start = float(df_events_res["lead_time_start_h"].dropna().median()) if df_events_res["detected"].sum() > 0 else np.nan
    halo_med_lead_peak = float(df_events_res["lead_time_peak_h"].dropna().median()) if df_events_res["detected"].sum() > 0 else np.nan

    halo_summary = {
        "Method": f"HALO LSTM-AE (tau={tau:.6f})",
        "Threshold": tau,
        "Recall": halo_rec,
        "Detected_Count": int(df_events_res["detected"].sum()),
        "Total_Events": len(test_events),
        "Median_Lead_Time_Start_h": halo_med_lead_start,
        "Median_Lead_Time_Peak_h": halo_med_lead_peak
    }

    df_comp = pd.DataFrame([halo_summary, b_matched_h, b_matched_roc, b_val_h])

    return df_events_res, df_comp, target_fp_per_year


def generate_phase2_plots(model_w48, tau_dict_w48, df_syn_w48, df_events_w48, df_comp_w48, station=10002):
    # 1. ROC curves for W48 on Station 10002
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Headline types
    d_hl = np.load(os.path.join(DATA_DIR, f"station_{station}_test_synthetic_W48.npz"), allow_pickle=True)
    at_hl = d_hl["anomaly_type"].astype(str)
    is_n_hl = d_hl["is_normal_window"]
    scores_hl = score_windows(model_w48, d_hl["X"])
    neg_scores_hl = scores_hl[(at_hl == "") & (is_n_hl == 1)]

    # Hard types
    d_hd = np.load(os.path.join(DATA_DIR, f"station_{station}_test_synthetic_hard_W48_v2.npz"), allow_pickle=True)
    at_hd = d_hd["anomaly_type"].astype(str)
    is_n_hd = d_hd["is_normal_window"]
    scores_hd = score_windows(model_w48, d_hd["X"])
    neg_scores_hd = scores_hd[(at_hd == "") & (is_n_hd == 1)]

    colors = {"spike": "black", "rapid_rise": "dimgray", "level_shift": "gray", "flatline": "blue", "flat_high": "darkred"}
    linestyles = {"spike": "-", "rapid_rise": "--", "level_shift": "-.", "flatline": ":", "flat_high": "-"}

    for t in ["spike", "rapid_rise", "level_shift"]:
        pos_s = scores_hl[(at_hl == t) & (is_n_hl == 1)]
        y_true = np.concatenate([np.ones(len(pos_s)), np.zeros(len(neg_scores_hl))])
        y_score = np.concatenate([pos_s, neg_scores_hl])
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc_val = roc_auc_score(y_true, y_score)
        ax.plot(fpr, tpr, label=f"{t} (AUC = {auc_val:.4f})", color=colors[t], linestyle=linestyles[t], lw=1.5)

    for t in ["flatline", "flat_high"]:
        pos_s = scores_hd[(at_hd == t) & (is_n_hd == 1)]
        y_true = np.concatenate([np.ones(len(pos_s)), np.zeros(len(neg_scores_hd))])
        y_score = np.concatenate([pos_s, neg_scores_hd])
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc_val = roc_auc_score(y_true, y_score)
        ax.plot(fpr, tpr, label=f"{t} (AUC = {auc_val:.4f})", color=colors[t], linestyle=linestyles[t], lw=1.5)

    ax.plot([0, 1], [0, 1], color="silver", linestyle=":", lw=1)
    ax.set_title(f"ROC Curves by Anomaly Type (W=48, Station {station})", fontsize=11, fontweight="bold")
    ax.set_xlabel("False Positive Rate", fontsize=10)
    ax.set_ylabel("True Positive Rate", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    roc_png = os.path.join(REPORTS_DIR, "roc_curves_W48.png")
    plt.savefig(roc_png, dpi=300)
    plt.close()

    # 2. Score Histograms with tau marked
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=False)
    axes = axes.flatten()
    tau_val = tau_dict_w48["tau_p99"]

    all_types = ["spike", "rapid_rise", "level_shift", "flatline", "flat_high"]
    for i, t in enumerate(all_types):
        ax = axes[i]
        if t in ["spike", "rapid_rise", "level_shift"]:
            pos_s = scores_hl[(at_hl == t) & (is_n_hl == 1)]
            neg_s = neg_scores_hl
        else:
            pos_s = scores_hd[(at_hd == t) & (is_n_hd == 1)]
            neg_s = neg_scores_hd

        # Log scale histogram
        bins = np.logspace(-6, 2, 60)
        ax.hist(neg_s, bins=bins, color="lightgray", edgecolor="gray", alpha=0.7, label="Normal Negatives", density=True)
        ax.hist(pos_s, bins=bins, color="black", edgecolor="black", alpha=0.5, label=f"Anomaly: {t}", density=True)
        ax.axvline(tau_val, color="red", linestyle="--", lw=1.5, label=f"tau (p99={tau_val:.5f})")
        ax.set_xscale("log")
        ax.set_title(f"Anomaly: {t}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Reconstruction MSE", fontsize=9)
        ax.set_ylabel("Density", fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.5)
        if i == 0:
            ax.legend(fontsize=8, frameon=True)

    # Clean up empty 6th subplot
    axes[5].axis("off")
    plt.suptitle(f"Score Distributions vs. Validation Threshold tau (W=48, Station {station})", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    hist_png = os.path.join(REPORTS_DIR, "score_histograms_W48.png")
    plt.savefig(hist_png, dpi=300)
    plt.close()

    # 3. Event Plots for 3 Sample Events (level & score with alert marked)
    d_test = np.load(os.path.join(DATA_DIR, f"station_{station}_test_W48.npz"))
    ts_test = pd.to_datetime(d_test["end_timestamp"])
    scores_test = score_windows(model_w48, d_test["X"])

    df_clean = pd.read_csv(os.path.join(CLEAN_DIR, f"station_{station}_clean.csv"), parse_dates=["timestamp"])
    df_test_clean = df_clean[df_clean["split"] == "test"].set_index("timestamp")

    sample_event_ids = [80, 89, 94]  # 3 distinct historical test events
    fig, axes = plt.subplots(3, 2, figsize=(14, 9), sharex=False)

    for r, eid in enumerate(sample_event_ids):
        ev_info = df_events_w48[df_events_w48["event_id"] == eid].iloc[0]
        t_start = pd.to_datetime(ev_info["start"])
        t_peak = pd.to_datetime(ev_info["peak_time"])
        t_plot_start = t_start - timedelta(hours=72)
        t_plot_end = t_peak + timedelta(hours=48)

        # Subset clean hourly level
        sub_lvl = df_test_clean.loc[t_plot_start:t_plot_end]
        
        # Subset window scores
        mask_w = (ts_test >= t_plot_start) & (ts_test <= t_plot_end)
        sub_ts_w = ts_test[mask_w]
        sub_sc_w = scores_test[mask_w]

        # Left plot: Water Level
        axes[r, 0].plot(sub_lvl.index, sub_lvl["water_level"], color="black", lw=1.5, label="River Level (m)")
        axes[r, 0].axvline(t_start, color="blue", linestyle="--", label="Event Start" if r==0 else "")
        axes[r, 0].axvline(t_peak, color="red", linestyle=":", label="Event Peak" if r==0 else "")
        if ev_info["detected"] and ev_info["first_alert_time"] != "None":
            t_fa = pd.to_datetime(ev_info["first_alert_time"])
            axes[r, 0].axvline(t_fa, color="green", linestyle="-", lw=1.5, label="First Alert" if r==0 else "")
        axes[r, 0].set_ylabel(f"Event {eid}\nStage (m)", fontsize=9)
        axes[r, 0].grid(True, linestyle=":", alpha=0.5)

        # Right plot: Anomaly Score (Reconstruction Error)
        axes[r, 1].plot(sub_ts_w, sub_sc_w, color="dimgray", lw=1.5, label="HALO Score" if r==0 else "")
        axes[r, 1].axhline(tau_val, color="red", linestyle="--", label="tau" if r==0 else "")
        axes[r, 1].axvline(t_start, color="blue", linestyle="--")
        axes[r, 1].axvline(t_peak, color="red", linestyle=":")
        if ev_info["detected"] and ev_info["first_alert_time"] != "None":
            t_fa = pd.to_datetime(ev_info["first_alert_time"])
            axes[r, 1].axvline(t_fa, color="green", linestyle="-", lw=1.5)
        axes[r, 1].set_ylabel("MSE Score", fontsize=9)
        axes[r, 1].grid(True, linestyle=":", alpha=0.5)

    axes[0, 0].set_title("River Level & Event Timeline", fontsize=10.5, fontweight="bold")
    axes[0, 1].set_title("HALO Reconstruction Score & Alerts", fontsize=10.5, fontweight="bold")
    axes[0, 0].legend(loc="upper left", fontsize=8, frameon=True)
    axes[0, 1].legend(loc="upper left", fontsize=8, frameon=True)
    plt.tight_layout()
    event_png = os.path.join(REPORTS_DIR, "event_plots_sample_W48.png")
    plt.savefig(event_png, dpi=300)
    plt.close()

    print("Phase 2 plots successfully generated.")
    return roc_png, hist_png, event_png
