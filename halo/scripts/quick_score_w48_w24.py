"""
PROJECT HALO - Quick Standalone Scoring for W48 and W24_full
============================================================
Runs in parallel with ablation training (lightweight, uses 2 threads).
Scores:
  1. W48 and W24_full on Headline and Hard _v2 sets (10002 & 10003 zero-shot & recalibrated)
  2. Resolves peak timestamps for all test events (26 at 10002, 16 at 10003)
  3. Calibrates baseline thresholds on VALIDATION normal windows only
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import timedelta

sys.stdout.reconfigure(encoding='utf-8')
os.environ['PYTHONUTF8'] = '1'

import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

torch.set_num_threads(2)  # Lightweight to avoid contending with ablation training

BASE_DIR = r"F:\MINOR PROJECT\halo"
DATA_DIR = os.path.join(BASE_DIR, "data", "windows")
EVENTS_DIR = os.path.join(BASE_DIR, "data", "events")
CLEAN_DIR = os.path.join(BASE_DIR, "data", "clean")
CHECKPOINTS_DIR = os.path.join(BASE_DIR, "checkpoints")

sys.path.insert(0, os.path.join(BASE_DIR, "scripts"))
from train_lstm_ae import HALOLSTMAutoencoder


def load_model(ckpt_path, W=48, input_dim=2, latent_dim=32):
    model = HALOLSTMAutoencoder(input_dim=input_dim, latent_dim=latent_dim, W=W, dropout_rate=0.1)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model, ckpt


def score_windows(model, X, batch_size=1024):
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
    return int(np.sum(diffs > merge_gap_hours) + 1)


def get_duration_years(station, split="test"):
    df = pd.read_csv(os.path.join(CLEAN_DIR, f"station_{station}_clean.csv"))
    rows = df[df['split'] == split]
    return len(rows) / (365.25 * 24.0)


def compute_metrics(pos_scores, neg_scores, tau):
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


def score_model_synthetic(model, W):
    # 1. Validation threshold (tau) on validation normal windows only
    d_val_10002 = np.load(os.path.join(DATA_DIR, f"station_10002_val_W{W}.npz"))
    mask_val_norm_10002 = (d_val_10002["is_normal_window"] == 1)
    scores_val_10002 = score_windows(model, d_val_10002["X"][mask_val_norm_10002])
    tau_10002_p99 = float(np.percentile(scores_val_10002, 99.0))

    d_val_10003 = np.load(os.path.join(DATA_DIR, f"station_10003_val_W{W}.npz"))
    mask_val_norm_10003 = (d_val_10003["is_normal_window"] == 1)
    scores_val_10003 = score_windows(model, d_val_10003["X"][mask_val_norm_10003])
    tau_10003_p99 = float(np.percentile(scores_val_10003, 99.0))

    results = []

    for station in [10002, 10003]:
        # Headline
        d_hl = np.load(os.path.join(DATA_DIR, f"station_{station}_test_synthetic_W{W}.npz"), allow_pickle=True)
        scores_hl = score_windows(model, d_hl["X"])
        at_hl = d_hl["anomaly_type"].astype(str)
        is_n_hl = d_hl["is_normal_window"]
        neg_scores_hl = scores_hl[(at_hl == "") & (is_n_hl == 1)]

        # Hard _v2
        d_hd = np.load(os.path.join(DATA_DIR, f"station_{station}_test_synthetic_hard_W{W}_v2.npz"), allow_pickle=True)
        scores_hd = score_windows(model, d_hd["X"])
        at_hd = d_hd["anomaly_type"].astype(str)
        is_n_hd = d_hd["is_normal_window"]
        neg_scores_hd = scores_hd[(at_hd == "") & (is_n_hd == 1)]

        if station == 10002:
            tau_modes = [("Standard", tau_10002_p99)]
        else:
            tau_modes = [
                ("Strict Zero-Shot (10002 tau)", tau_10002_p99),
                ("Recalibrated (10003 tau)", tau_10003_p99)
            ]

        for tau_mode, tau_val in tau_modes:
            for t in ["spike", "rapid_rise", "level_shift"]:
                pos_mask = (at_hl == t) & (is_n_hl == 1)
                pos_scores = scores_hl[pos_mask]
                m = compute_metrics(pos_scores, neg_scores_hl, tau_val)
                results.append({
                    "Model": f"W{W}",
                    "Station": station,
                    "Tau_Mode": tau_mode,
                    "Tau": tau_val,
                    "Set": "Headline",
                    "Anomaly_Type": t,
                    "Positives": m["N_pos"],
                    "Negatives": m["N_neg"],
                    "AUROC": m["auroc"],
                    "AUPRC": m["auprc"],
                    "Recall_at_Tau": m["recall_at_tau"],
                    "Median_Pos_Score": m["median_pos"],
                    "Negative_p99": m["neg_p99"]
                })

            for t in ["flatline", "flat_high"]:
                pos_mask = (at_hd == t) & (is_n_hd == 1)
                pos_scores = scores_hd[pos_mask]
                m = compute_metrics(pos_scores, neg_scores_hd, tau_val)
                results.append({
                    "Model": f"W{W}",
                    "Station": station,
                    "Tau_Mode": tau_mode,
                    "Tau": tau_val,
                    "Set": "Hard_v2",
                    "Anomaly_Type": t,
                    "Positives": m["N_pos"],
                    "Negatives": m["N_neg"],
                    "AUROC": m["auroc"],
                    "AUPRC": m["auprc"],
                    "Recall_at_Tau": m["recall_at_tau"],
                    "Median_Pos_Score": m["median_pos"],
                    "Negative_p99": m["neg_p99"]
                })

    return pd.DataFrame(results), tau_10002_p99, tau_10003_p99


def resolve_event_peaks(station):
    df_clean = pd.read_csv(os.path.join(CLEAN_DIR, f"station_{station}_clean.csv"), parse_dates=["timestamp"])
    df_events = pd.read_csv(os.path.join(EVENTS_DIR, f"events_{station}.csv"), parse_dates=["start", "end"])
    test_events = df_events[df_events["split"] == "test"].copy().reset_index(drop=True)

    rows = []
    for idx, ev in test_events.iterrows():
        e_id = int(ev["event_id"])
        t_start = ev["start"]
        t_end = ev["end"]
        sub = df_clean[(df_clean["timestamp"] >= t_start) & (df_clean["timestamp"] <= t_end)]
        if len(sub) > 0:
            peak_row = sub.loc[sub["water_level"].idxmax()]
            t_peak = peak_row["timestamp"]
            p_lvl = peak_row["water_level"]
        else:
            t_peak = t_start
            p_lvl = ev["peak_level"]
        dur = float(ev["duration_h"])
        rows.append({
            "event_id": e_id,
            "start": str(t_start),
            "peak_time": str(t_peak),
            "peak_level": p_lvl,
            "duration_h": dur
        })
    return pd.DataFrame(rows)


def calibrate_baselines_on_val(station=10002, W=48, model=None, tau_val=None):
    # Validation data
    df_clean = pd.read_csv(os.path.join(CLEAN_DIR, f"station_{station}_clean.csv"), parse_dates=["timestamp"])
    df_val_clean = df_clean[df_clean["split"] == "val"].copy()
    val_norm_clean = df_val_clean[df_val_clean["is_normal"] == 1].copy()
    val_dur_yr = len(df_val_clean) / (365.25 * 24.0)

    # HALO false alarm rate on validation normal
    d_val = np.load(os.path.join(DATA_DIR, f"station_{station}_val_W{W}.npz"))
    ts_val = pd.to_datetime(d_val["end_timestamp"])
    mask_val_norm = (d_val["is_normal_window"] == 1)
    scores_val = score_windows(model, d_val["X"])
    scores_val_norm = scores_val[mask_val_norm]
    ts_val_norm = ts_val[mask_val_norm]

    halo_val_alerts = ts_val_norm[scores_val_norm >= tau_val]
    halo_val_episodes = count_episodes(halo_val_alerts, merge_gap_hours=6)
    target_val_far = halo_val_episodes / val_dur_yr

    # 1. Match Static Level on Validation Normal
    val_lvl = val_norm_clean["water_level"].values
    ts_val_c = val_norm_clean["timestamp"].values
    cand_h = np.linspace(np.percentile(val_lvl, 90), np.max(val_lvl), 1000)
    best_h = None
    best_h_diff = float("inf")
    for h in cand_h:
        al = ts_val_c[val_lvl >= h]
        ep = count_episodes(al, 6) / val_dur_yr
        diff = abs(ep - target_val_far)
        if diff < best_h_diff:
            best_h_diff = diff
            best_h = h
            if diff == 0:
                break

    # 2. Match Rate of Change on Validation Normal
    val_roc = np.abs(np.diff(val_lvl, prepend=val_lvl[0]))
    cand_roc = np.linspace(np.percentile(val_roc, 90), np.max(val_roc), 1000)
    best_roc = None
    best_roc_diff = float("inf")
    for r in cand_roc:
        al = ts_val_c[val_roc >= r]
        ep = count_episodes(al, 6) / val_dur_yr
        diff = abs(ep - target_val_far)
        if diff < best_roc_diff:
            best_roc_diff = diff
            best_roc = r
            if diff == 0:
                break

    # 3. Lower static threshold from validation normal (p75)
    h_val_p75 = float(np.percentile(val_lvl, 75.0))
    h_val_p95 = float(np.percentile(val_lvl, 95.0))

    return {
        "halo_val_far": target_val_far,
        "best_h_val": best_h,
        "best_roc_val": best_roc,
        "h_val_p75": h_val_p75,
        "h_val_p95": h_val_p95,
        "val_dur_yr": val_dur_yr
    }


def main():
    print("===============================================================")
    print("PROJECT HALO - W48 & W24_full Verification & Scoring Engine")
    print("===============================================================")

    # 1. Load W48 and W24_full
    m_w48, ckpt_w48 = load_model(os.path.join(CHECKPOINTS_DIR, "W48", "checkpoint_best.pt"), W=48, input_dim=2, latent_dim=32)
    m_w24, ckpt_w24 = load_model(os.path.join(CHECKPOINTS_DIR, "W24_full", "checkpoint_best.pt"), W=24, input_dim=2, latent_dim=32)

    val_loss_w48 = ckpt_w48.get('best_val_loss', ckpt_w48.get('val_loss', 0.0))
    epoch_w48 = ckpt_w48.get('best_epoch', ckpt_w48.get('epoch', 0))
    val_loss_w24 = ckpt_w24.get('best_val_loss', ckpt_w24.get('val_loss', 0.0))
    epoch_w24 = ckpt_w24.get('best_epoch', ckpt_w24.get('epoch', 0))

    print(f"Loaded W48: best val_loss={val_loss_w48:.6f} at epoch {epoch_w48}")
    print(f"Loaded W24_full: best val_loss={val_loss_w24:.6f} at epoch {epoch_w24}")

    # 2. Synthetic Scoring
    print("\n--- Scoring W48 on Synthetic Sets ---")
    df_w48, tau_10002_w48, tau_10003_w48 = score_model_synthetic(m_w48, W=48)
    print(f"W48 Tau (10002 p99): {tau_10002_w48:.6f} | Tau (10003 p99): {tau_10003_w48:.6f}")

    print("\n--- Scoring W24_full on Synthetic Sets ---")
    df_w24, tau_10002_w24, tau_10003_w24 = score_model_synthetic(m_w24, W=24)
    print(f"W24 Tau (10002 p99): {tau_10002_w24:.6f} | Tau (10003 p99): {tau_10003_w24:.6f}")

    # Combine synthetic results
    df_all_syn = pd.concat([df_w48, df_w24], ignore_index=True)
    df_all_syn.to_csv(os.path.join(BASE_DIR, "reports", "phase2", "quick_synthetic_scores.csv"), index=False)

    print("\n--- SYNTHETIC DETECTION SUMMARY ---")
    cols = ["Model", "Station", "Tau_Mode", "Anomaly_Type", "AUROC", "AUPRC", "Recall_at_Tau", "Median_Pos_Score", "Negative_p99"]
    print(df_all_syn[cols].to_string(index=False))

    # 3. Peak Resolution for Events
    print("\n--- RESOLVING EVENT PEAKS ---")
    ev_10002 = resolve_event_peaks(10002)
    ev_10003 = resolve_event_peaks(10003)
    ev_10002.to_csv(os.path.join(BASE_DIR, "reports", "phase2", "event_peaks_10002.csv"), index=False)
    ev_10003.to_csv(os.path.join(BASE_DIR, "reports", "phase2", "event_peaks_10003.csv"), index=False)
    print(f"Resolved {len(ev_10002)} test events for Station 10002.")
    print(f"Resolved {len(ev_10003)} test events for Station 10003.")

    # 4. Baseline Calibration on Validation Normal Only
    print("\n--- BASELINE THRESHOLD CALIBRATION ON VALIDATION NORMAL ONLY (Station 10002) ---")
    calib_w48 = calibrate_baselines_on_val(station=10002, W=48, model=m_w48, tau_val=tau_10002_w48)
    print(f"HALO Val FAR: {calib_w48['halo_val_far']:.2f} episodes/yr")
    print(f"Matched Static Level (Val Normal): H = {calib_w48['best_h_val']:.3f} m")
    print(f"Matched Rate-of-Change (Val Normal): |dh| = {calib_w48['best_roc_val']:.3f} m/h")
    print(f"Validation Normal Lower Static Threshold (p75): H = {calib_w48['h_val_p75']:.3f} m")
    print(f"Validation Normal Static Threshold (p95): H = {calib_w48['h_val_p95']:.3f} m")


if __name__ == "__main__":
    main()
