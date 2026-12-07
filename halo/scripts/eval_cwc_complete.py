"""
PROJECT HALO - CWC (India) River Evaluation Pipeline
=====================================================
Script: eval_cwc_complete.py
Author: Saket / Project HALO

Evaluates the trained LSTM-Autoencoder (W=48) on CWC Indian river stations across two distinct regimes:
  - Mode A (Zero-Shot Transfer): Robust median/IQR normalization mapping station normal flow to
    CAMELS Station 10002 train normal distribution, reusing the saved HALO scaler and model checkpoint.
  - Mode B (Fine-Tuning): Chronological split (2021-2023 train, 2024 val, 2025 test), fitting a station-specific
    StandardScaler on India train normal flow, fine-tuning the LSTM-AE, recalibrating threshold on validation normal flow,
    and evaluating on the unseen 2025 monsoon test split.

Rules strictly respected:
  - No existing model checkpoints or scalers are overwritten; all fine-tuned artifacts are saved with distinct names.
  - Baripada, Chandanpur, and Jeypore are explicitly listed as "excluded: datum issue".
  - Govindpur is evaluated and analyzed separately for tidal influence, excluded from headline figures.
  - Headline results focus on: Adityapur, Ghatsila, Muri, Gopiballavpur, Jamshedpur, Jamsholaghat, Rajghat.
  - Proxy label warning clearly stated in output.
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

# Direct output flushing
sys.stdout.reconfigure(line_buffering=True)

# Add scripts directory
BASE_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = BASE_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from train_lstm_ae import HALOLSTMAutoencoder

torch.set_num_threads(6)

DATA_DIR = BASE_DIR / "data"
CLEAN_DIR = DATA_DIR / "clean"
WINDOWS_DIR = DATA_DIR / "windows"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
CWC_CKPT_DIR = CHECKPOINTS_DIR / "cwc"
REPORTS_DIR = BASE_DIR / "reports"
FIGS_DIR = REPORTS_DIR / "figs"

os.makedirs(WINDOWS_DIR, exist_ok=True)
os.makedirs(CWC_CKPT_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(FIGS_DIR, exist_ok=True)

# Station Groupings
HEADLINE_STATIONS = [
    ("Adityapur", "adityapur"),
    ("Ghatsila", "ghatsila"),
    ("Muri", "muri"),
    ("Gopiballavpur", "gopiballavpur"),
    ("Jamshedpur", "jamshedpur"),
    ("Jamsholaghat", "jamsholaghat"),
    ("Rajghat", "rajghat")
]

TIDAL_STATION = ("Govindpur (NH5 Road Bridge)", "govindpur_nh5_road_bridge")

ADDITIONAL_STATIONS = [
    ("Balimundali", "balimundali"),
    ("Fekoghat", "fekoghat"),
    ("Karkari Road Bridge", "karkari_road_bridge"),
    ("Mathani Road Bridge", "mathani_road_bridge")
]

EXCLUDED_STATIONS = [
    {"station": "Baripada", "reason": "excluded: datum issue (93.2% negative gauge heights persist year-over-year)"},
    {"station": "Chandanpur", "reason": "excluded: datum issue (32.7% negative gauge heights persist even in monsoon)"},
    {"station": "Jeypore", "reason": "excluded: datum issue (42.9% negative gauge heights, rising datum offset)"},
    {"station": "Chandil Dam", "reason": "excluded: reservoir/dam structure (artificial gate-controlled storage)"},
    {"station": "Galudih Barrage", "reason": "excluded: reservoir/dam structure (hydraulic barrage control)"},
    {"station": "Getalsud Reservoir", "reason": "excluded: reservoir/dam structure (artificial reservoir dispatch)"},
    {"station": "Rd.Bridge D/S of Chandil Dam", "reason": "excluded: reservoir/dam structure (immediate dam tailrace)"}
]

# Station 10002 Train Normal parameters (reverse-engineered in Step 0)
M_10002 = 0.502000
IQR_10002 = 0.231000
CAMELS_TAU_P99 = 0.0023615


def load_clean_data(slug: str) -> pd.DataFrame:
    p = CLEAN_DIR / f"cwc_{slug}_clean.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing clean file: {p}")
    df = pd.read_csv(p)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['year'] = df['timestamp'].dt.year
    return df


def build_continuous_windows(X_arr: np.ndarray, ts_arr: np.ndarray, hw_arr: np.ndarray, is_n_arr: np.ndarray, W: int = 48):
    """
    Constructs sliding windows of length W strictly within continuous segments.
    Windows must never span a gap (ts[i+W-1] - ts[i] must equal (W-1) hours).
    """
    n = len(X_arr)
    wins_X = []
    wins_hw = []
    wins_norm = []
    wins_ts = []
    
    required_span = np.timedelta64(W - 1, 'h')
    
    for i in range(n - W + 1):
        if ts_arr[i + W - 1] - ts_arr[i] == required_span:
            wins_X.append(X_arr[i:i+W])
            wins_hw.append(int(hw_arr[i:i+W].any()))
            wins_norm.append(int(is_n_arr[i:i+W].all()))
            wins_ts.append(ts_arr[i + W - 1])
            
    return (
        np.array(wins_X, dtype=np.float32),
        np.array(wins_hw, dtype=np.int8),
        np.array(wins_norm, dtype=np.int8),
        np.array(wins_ts)
    )


def compute_model_mse(model: nn.Module, X_wins: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model.eval()
    errors = []
    t_X = torch.from_numpy(X_wins)
    with torch.no_grad():
        for b in range(0, len(t_X), batch_size):
            bx = t_X[b:b+batch_size]
            rec = model(bx)
            err = ((rec - bx)**2).mean(dim=(1, 2)).numpy()
            errors.extend(err.tolist())
    return np.array(errors, dtype=np.float64)


def evaluate_mode_a(station_name: str, slug: str, camels_model: nn.Module, camels_scaler: object) -> dict:
    """
    Mode A: Zero-shot transfer with per-station robust normalization mapping to Station 10002.
    """
    df = load_clean_data(slug)
    
    # 1. Compute station's median and IQR strictly from is_normal hours in continuous segments
    norm_mask = (df['is_normal'] == 1)
    norm_wl = df.loc[norm_mask, 'water_level'].values
    
    m_ind = float(np.median(norm_wl))
    q25_ind = float(np.percentile(norm_wl, 25))
    q75_ind = float(np.percentile(norm_wl, 75))
    iqr_ind = float(q75_ind - q25_ind) if (q75_ind - q25_ind) > 0 else 0.50
    
    # 2. Map gauge height to Station 10002 normal distribution
    wl = df['water_level'].values
    mapped_wl = (wl - m_ind) / iqr_ind * IQR_10002 + M_10002
    mapped_roc = np.diff(mapped_wl, prepend=mapped_wl[0])
    
    # 3. Transform via CAMELS saved scaler
    x0 = (mapped_wl - camels_scaler.mean_[0]) / camels_scaler.scale_[0]
    x1 = mapped_roc / camels_scaler.scale_[0]
    X_all = np.stack([x0, x1], axis=1)
    
    # 4. Form sliding windows
    W = 48
    ts = df['timestamp'].values
    hw = df['high_water_event'].values
    is_n = df['is_normal'].values
    
    wins_X, wins_hw, wins_norm, wins_ts = build_continuous_windows(X_all, ts, hw, is_n, W=W)
    
    # 5. Score with pretrained CAMELS model
    errors = compute_model_mse(camels_model, wins_X)
    
    # 6. Compute binary detection metrics vs high_water_event windows
    n_events = int(wins_hw.sum())
    n_norm = int(wins_norm.sum())
    
    if n_events > 0 and n_norm > 0:
        auroc = float(roc_auc_score(wins_hw, errors))
        p_prec, p_rec, _ = precision_recall_curve(wins_hw, errors)
        auprc = float(auc(p_rec, p_prec))
    else:
        auroc, auprc = np.nan, np.nan
        
    # Thresholds
    tau_cam = CAMELS_TAU_P99
    local_p99 = float(np.percentile(errors[wins_norm == 1], 99.0)) if n_norm > 0 else np.nan
    
    recall_cam = float((errors[wins_hw == 1] >= tau_cam).mean()) if n_events > 0 else np.nan
    fpr_cam = float((errors[wins_norm == 1] >= tau_cam).mean()) if n_norm > 0 else np.nan
    
    recall_local = float((errors[wins_hw == 1] >= local_p99).mean()) if n_events > 0 and not np.isnan(local_p99) else np.nan
    fpr_local = float((errors[wins_norm == 1] >= local_p99).mean()) if n_norm > 0 and not np.isnan(local_p99) else np.nan
    
    total_alerts_cam = int((errors >= tau_cam).sum())
    total_alerts_local = int((errors >= local_p99).sum()) if not np.isnan(local_p99) else 0

    # Error distribution stats
    err_norm = errors[wins_norm == 1]
    err_evt = errors[wins_hw == 1] if n_events > 0 else np.array([])
    
    return {
        "station": station_name,
        "slug": slug,
        "mode": "Mode A (Zero-Shot)",
        "total_windows": len(wins_X),
        "event_windows": n_events,
        "normal_windows": n_norm,
        "auroc": auroc,
        "auprc": auprc,
        "camels_tau": tau_cam,
        "camels_recall": recall_cam,
        "camels_fpr": fpr_cam,
        "camels_alerts": total_alerts_cam,
        "local_tau": local_p99,
        "local_recall": recall_local,
        "local_fpr": fpr_local,
        "local_alerts": total_alerts_local,
        "norm_mse_median": float(np.median(err_norm)) if len(err_norm) else np.nan,
        "norm_mse_p95": float(np.percentile(err_norm, 95)) if len(err_norm) else np.nan,
        "norm_mse_p99": float(np.percentile(err_norm, 99)) if len(err_norm) else np.nan,
        "evt_mse_median": float(np.median(err_evt)) if len(err_evt) else np.nan,
        "evt_mse_p95": float(np.percentile(err_evt, 95)) if len(err_evt) else np.nan,
        "raw_wl": wl,
        "mapped_wl": mapped_wl,
        "wins_ts": wins_ts,
        "wins_hw": wins_hw,
        "errors": errors,
        "m_ind": m_ind,
        "iqr_ind": iqr_ind
    }


def evaluate_mode_b(station_name: str, slug: str, camels_checkpoint_path: Path, epochs: int = 10) -> dict:
    """
    Mode B: Chronological split (2021-2023 train, 2024 val, 2025 test), refitting scaler on India train normal,
    fine-tuning LSTM-AE, recalibrating threshold on 2024 validation normal flow, and evaluating on 2025 test split.
    """
    df = load_clean_data(slug)
    
    # 1. Fit StandardScaler on India Train Normal hours (2021-2023, is_normal == 1)
    train_norm_mask = (df['year'] <= 2023) & (df['is_normal'] == 1)
    train_norm_wl = df.loc[train_norm_mask, 'water_level'].values.reshape(-1, 1)
    
    scaler = StandardScaler()
    scaler.fit(train_norm_wl)
    
    # Save newly fitted scaler with dedicated filename (never overwriting CAMELS scaler)
    scaler_out_path = WINDOWS_DIR / f"scaler_cwc_{slug}.pkl"
    with open(scaler_out_path, "wb") as f:
        pickle.dump(scaler, f)
        
    # 2. Transform water level and rate of change
    wl = df['water_level'].values
    roc = np.diff(wl, prepend=wl[0])
    x0 = (wl - scaler.mean_[0]) / scaler.scale_[0]
    x1 = roc / scaler.scale_[0]
    X_all = np.stack([x0, x1], axis=1)
    
    # 3. Form chronological sliding windows (W=48)
    W = 48
    ts = df['timestamp'].values
    hw = df['high_water_event'].values
    is_n = df['is_normal'].values
    year = df['year'].values
    
    required_span = np.timedelta64(W - 1, 'h')
    
    wins = {"train": [], "val": [], "test": []}
    meta = {"train": [], "val": [], "test": []}
    
    for i in range(len(df) - W + 1):
        if ts[i + W - 1] - ts[i] == required_span:
            y_end = year[i + W - 1]
            sp = "train" if y_end <= 2023 else ("val" if y_end == 2024 else "test")
            is_norm_win = int(is_n[i:i+W].all())
            has_hw = int(hw[i:i+W].any())
            wins[sp].append(X_all[i:i+W])
            meta[sp].append((has_hw, is_norm_win, ts[i + W - 1]))
            
    for sp in ["train", "val", "test"]:
        wins[sp] = np.array(wins[sp], dtype=np.float32) if len(wins[sp]) else np.empty((0, W, 2), dtype=np.float32)
        meta[sp] = np.array(meta[sp], dtype=object) if len(meta[sp]) else np.empty((0, 3), dtype=object)
        
    # 4. Prepare training and validation normal tensors
    train_norm_idx = np.where(meta["train"][:, 1] == 1)[0] if len(meta["train"]) else []
    val_norm_idx = np.where(meta["val"][:, 1] == 1)[0] if len(meta["val"]) else []
    
    X_train_norm = wins["train"][train_norm_idx]
    X_val_norm = wins["val"][val_norm_idx]
    
    # 5. Initialize model from CAMELS pretrained weights
    model = HALOLSTMAutoencoder(input_dim=2, latent_dim=32, W=48, dropout_rate=0.1)
    ckpt = torch.load(camels_checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    
    # Fine-tune with gentle learning rate
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    criterion = nn.MSELoss()
    
    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(X_train_norm)),
        batch_size=128, shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(X_val_norm)),
        batch_size=256, shuffle=False
    )
    
    best_val_loss = float('inf')
    best_state = None
    
    for ep in range(1, epochs + 1):
        model.train()
        for (bx,) in train_loader:
            optimizer.zero_grad()
            rec = model(bx)
            loss = criterion(rec, bx)
            loss.backward()
            optimizer.step()
            
        model.eval()
        val_l, n_v = 0.0, 0
        with torch.no_grad():
            for (bx,) in val_loader:
                rec = model(bx)
                loss = criterion(rec, bx)
                val_l += loss.item() * len(bx)
                n_v += len(bx)
        epoch_val_loss = val_l / n_v if n_v > 0 else 0.0
        
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            
    # Load best checkpoint and save to dedicated path
    model.load_state_dict(best_state)
    model.eval()
    
    ckpt_out_path = CWC_CKPT_DIR / f"checkpoint_cwc_{slug}_finetuned.pt"
    torch.save({
        "station": station_name,
        "slug": slug,
        "model_state_dict": model.state_dict(),
        "best_val_loss": best_val_loss,
        "scaler_path": str(scaler_out_path)
    }, ckpt_out_path)
    
    # 6. Recalibrate threshold on 2024 Validation Normal windows
    val_errors = compute_model_mse(model, X_val_norm) if len(X_val_norm) else np.array([])
    tau_recal = float(np.percentile(val_errors, 99.0)) if len(val_errors) else np.nan
    
    # 7. Evaluate on 2025 Test Split
    test_X = wins["test"]
    test_hw = meta["test"][:, 0].astype(int) if len(meta["test"]) else np.array([])
    test_norm = meta["test"][:, 1].astype(int) if len(meta["test"]) else np.array([])
    test_ts = meta["test"][:, 2] if len(meta["test"]) else np.array([])
    
    test_errors = compute_model_mse(model, test_X) if len(test_X) else np.array([])
    
    n_test_events = int(test_hw.sum())
    n_test_norm = int(test_norm.sum())
    
    if n_test_events > 0 and n_test_norm > 0:
        auroc_test = float(roc_auc_score(test_hw, test_errors))
        p_prec, p_rec, _ = precision_recall_curve(test_hw, test_errors)
        auprc_test = float(auc(p_rec, p_prec))
    else:
        auroc_test, auprc_test = np.nan, np.nan
        
    recall_test = float((test_errors[test_hw == 1] >= tau_recal).mean()) if n_test_events > 0 and not np.isnan(tau_recal) else np.nan
    fpr_test = float((test_errors[test_norm == 1] >= tau_recal).mean()) if n_test_norm > 0 and not np.isnan(tau_recal) else np.nan
    alerts_test = int((test_errors >= tau_recal).sum()) if not np.isnan(tau_recal) else 0

    err_norm_test = test_errors[test_norm == 1] if n_test_norm > 0 else np.array([])
    err_evt_test = test_errors[test_hw == 1] if n_test_events > 0 else np.array([])

    return {
        "station": station_name,
        "slug": slug,
        "mode": "Mode B (Fine-Tuned)",
        "scaler_path": str(scaler_out_path),
        "checkpoint_path": str(ckpt_out_path),
        "train_windows": len(wins["train"]),
        "train_norm_windows": len(X_train_norm),
        "val_windows": len(wins["val"]),
        "val_norm_windows": len(X_val_norm),
        "test_windows": len(test_X),
        "test_event_windows": n_test_events,
        "test_norm_windows": n_test_norm,
        "tau_recal": tau_recal,
        "test_auroc": auroc_test,
        "test_auprc": auprc_test,
        "test_recall": recall_test,
        "test_fpr": fpr_test,
        "test_alerts": alerts_test,
        "test_norm_mse_median": float(np.median(err_norm_test)) if len(err_norm_test) else np.nan,
        "test_norm_mse_p95": float(np.percentile(err_norm_test, 95)) if len(err_norm_test) else np.nan,
        "test_norm_mse_p99": float(np.percentile(err_norm_test, 99)) if len(err_norm_test) else np.nan,
        "test_evt_mse_median": float(np.median(err_evt_test)) if len(err_evt_test) else np.nan,
        "test_evt_mse_p95": float(np.percentile(err_evt_test, 95)) if len(err_evt_test) else np.nan,
        "test_ts": test_ts,
        "test_hw": test_hw,
        "test_errors": test_errors,
        "test_wl": wl[-len(test_X):] if len(test_X) else np.array([])
    }


def generate_evaluation_plots(mode_a_results: dict, mode_b_results: dict):
    """
    Generates high-resolution diagnostic plots for viva presentation:
      1. Per-station Hydrograph vs Reconstruction Error & Threshold (Mode A & Mode B)
      2. Tidal Analysis for Govindpur
      3. Cross-Station AUROC / AUPRC Comparison Bar Chart
    """
    for station_name, slug in HEADLINE_STATIONS:
        res_a = mode_a_results.get(slug)
        res_b = mode_b_results.get(slug)
        if not res_a or not res_b:
            continue
            
        fig, axes = plt.subplots(3, 1, figsize=(13, 8.5), sharex=False)
        fig.suptitle(f"Project HALO - Anomaly Telemetry Evaluation: {station_name}", fontsize=13, fontweight='bold', y=0.98)
        
        # 1. Mode A Zero-Shot Time Series (Recent Monsoon zoom)
        ts_a = pd.to_datetime(res_a['wins_ts'])
        err_a = res_a['errors']
        hw_a = res_a['wins_hw']
        
        # Take last 3000 hours (2025 monsoon) for clear visualization
        sub_n = min(3000, len(ts_a))
        sub_ts = ts_a[-sub_n:]
        sub_err_a = err_a[-sub_n:]
        sub_hw_a = hw_a[-sub_n:]
        
        ax0 = axes[0]
        ax0.plot(sub_ts, sub_err_a, color='black', lw=1.2, label='Reconstruction Error (MSE)')
        ax0.axhline(res_a['local_tau'], color='crimson', ls='--', lw=1.5, label=f"Local Threshold τ={res_a['local_tau']:.4f}")
        ax0.fill_between(sub_ts, 0, sub_err_a.max()*1.1, where=(sub_hw_a == 1), color='orange', alpha=0.25, label='High-Water Event Window')
        ax0.set_title(f"Mode A (Zero-Shot Transfer) | AUROC: {res_a['auroc']:.4f} | Recall: {res_a['local_recall']*100:.1f}%", fontsize=10.5, fontweight='bold')
        ax0.set_ylabel("Window MSE", fontsize=9.5)
        ax0.grid(True, ls=':', alpha=0.5)
        ax0.legend(loc='upper right', frameon=True, fontsize=8.5)
        
        # 2. Mode B Fine-Tuned (2025 Test Split)
        ts_b = pd.to_datetime(res_b['test_ts'])
        err_b = res_b['test_errors']
        hw_b = res_b['test_hw']
        
        ax1 = axes[1]
        if len(ts_b) > 0:
            ax1.plot(ts_b, err_b, color='darkblue', lw=1.2, label='Fine-Tuned Error (MSE)')
            ax1.axhline(res_b['tau_recal'], color='crimson', ls='--', lw=1.5, label=f"Recalibrated Threshold τ={res_b['tau_recal']:.4f}")
            ax1.fill_between(ts_b, 0, err_b.max()*1.1, where=(hw_b == 1), color='orange', alpha=0.25, label='2025 Flood Event Window')
            ax1.set_title(f"Mode B (Chronological Fine-Tuned 2025 Test) | AUROC: {res_b['test_auroc']:.4f} | Recall: {res_b['test_recall']*100:.1f}% | FPR: {res_b['test_fpr']*100:.2f}%", fontsize=10.5, fontweight='bold')
            ax1.set_ylabel("Window MSE", fontsize=9.5)
            ax1.grid(True, ls=':', alpha=0.5)
            ax1.legend(loc='upper right', frameon=True, fontsize=8.5)
            
        # 3. Raw Hydrograph for context
        df = load_clean_data(slug)
        ts_raw = pd.to_datetime(df['timestamp'])
        wl_raw = df['water_level']
        p99_val = float(np.percentile(wl_raw, 99.0))
        
        ax2 = axes[2]
        # Show last 3000 points matching test
        ax2.plot(ts_raw.iloc[-sub_n:], wl_raw.iloc[-sub_n:], color='teal', lw=1.4, label='Gauge Height (m)')
        ax2.axhline(p99_val, color='purple', ls=':', lw=1.5, label=f"Proxy Flood Threshold p99={p99_val:.2f}m")
        ax2.set_title("Hydrometric River Stage Context (Gauge Height)", fontsize=10.5, fontweight='bold')
        ax2.set_ylabel("Stage (m)", fontsize=9.5)
        ax2.set_xlabel("Observation Timestamp (Hourly)", fontsize=9.5)
        ax2.grid(True, ls=':', alpha=0.5)
        ax2.legend(loc='upper right', frameon=True, fontsize=8.5)
        
        plt.tight_layout()
        out_png = FIGS_DIR / f"cwc_{slug}_eval.png"
        plt.savefig(out_png, dpi=300)
        plt.close()
        
    print(f"Saved headline station evaluation figures to: {FIGS_DIR}")


def generate_tidal_figure():
    """Generates the tidal autocorrelation diagnostic figure for Govindpur."""
    df_gov = load_clean_data("govindpur_nh5_road_bridge")
    df_ghat = load_clean_data("ghatsila")
    
    chg_gov = df_gov['water_level'].diff().dropna()
    chg_ghat = df_ghat['water_level'].diff().dropna()
    
    lags = range(1, 49)
    ac_gov = [chg_gov.autocorr(lag=l) for l in lags]
    ac_ghat = [chg_ghat.autocorr(lag=l) for l in lags]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    fig.suptitle("Tidal Hydraulic Influence Diagnosis: Govindpur (NH5 Road Bridge)", fontsize=12, fontweight='bold')
    
    ax1.plot(lags, ac_gov, marker='o', color='crimson', lw=1.5, label='Govindpur dh Autocorrelation')
    ax1.axvline(12.4, color='black', ls='--', lw=1.2, label='M2 Semi-Diurnal Peak (~12.4h)')
    ax1.axvline(24.8, color='gray', ls='--', lw=1.2, label='Diurnal Peak (~24.8h)')
    ax1.axhline(0, color='silver', ls='-', lw=0.8)
    ax1.set_ylabel("Autocorrelation", fontsize=10)
    ax1.set_title("Govindpur (Near Bay of Bengal) - Strong Semi-Diurnal Tidal Signature", fontsize=10.5)
    ax1.grid(True, ls=':', alpha=0.5)
    ax1.legend(frameon=True)
    
    ax2.plot(lags, ac_ghat, marker='s', color='navy', lw=1.5, label='Ghatsila dh Autocorrelation (Inland Natural River)')
    ax2.axhline(0, color='silver', ls='-', lw=0.8)
    ax2.set_xlabel("Time Lag (Hours)", fontsize=10)
    ax2.set_ylabel("Autocorrelation", fontsize=10)
    ax2.set_title("Ghatsila (Inland Subarnarekha) - Monotonic Decay of Catchment Runoff", fontsize=10.5)
    ax2.grid(True, ls=':', alpha=0.5)
    ax2.legend(frameon=True)
    
    plt.tight_layout()
    out_png = FIGS_DIR / "govindpur_tidal_analysis.png"
    plt.savefig(out_png, dpi=300)
    plt.close()
    print(f"Saved tidal diagnosis plot to: {out_png}")


def main():
    print("=" * 80)
    print("PROJECT HALO - CWC (INDIA) COMPREHENSIVE DUAL-MODE EVALUATION")
    print("=" * 80)
    print(f"CAMELS Scaler: {WINDOWS_DIR / 'scaler_10002.pkl'}")
    print(f"CAMELS Weights: {CHECKPOINTS_DIR / 'W48' / 'checkpoint_best.pt'}\n")

    with open(WINDOWS_DIR / "scaler_10002.pkl", "rb") as f:
        camels_scaler = pickle.load(f)
        
    camels_model = HALOLSTMAutoencoder(input_dim=2, latent_dim=32, W=48, dropout_rate=0.1)
    ckpt = torch.load(CHECKPOINTS_DIR / "W48" / "checkpoint_best.pt", map_location='cpu', weights_only=False)
    camels_model.load_state_dict(ckpt['model_state_dict'])
    camels_model.eval()

    all_stations_to_eval = HEADLINE_STATIONS + [TIDAL_STATION] + ADDITIONAL_STATIONS
    mode_a_results = {}
    mode_b_results = {}
    
    summary_rows = []

    # 1. Evaluate Mode A (Zero-Shot) across all stations
    print("-" * 80)
    print("RUNNING MODE A: ZERO-SHOT TRANSFER EVALUATION")
    print("-" * 80)
    for st_name, slug in all_stations_to_eval:
        print(f"Evaluating Mode A for: {st_name}...", end="", flush=True)
        res = evaluate_mode_a(st_name, slug, camels_model, camels_scaler)
        mode_a_results[slug] = res
        print(f" Done! AUROC: {res['auroc']:.4f} | AUPRC: {res['auprc']:.4f} | CAMELS τ Recall: {res['camels_recall']*100:.1f}%")
        
        summary_rows.append({
            "Station": st_name,
            "Group": "Headline" if (st_name, slug) in HEADLINE_STATIONS else ("Tidal" if slug == "govindpur_nh5_road_bridge" else "Additional"),
            "Mode": "Mode A (Zero-Shot)",
            "Total_Windows": res["total_windows"],
            "Event_Windows": res["event_windows"],
            "Normal_Windows": res["normal_windows"],
            "AUROC": round(res["auroc"], 4) if not np.isnan(res["auroc"]) else None,
            "AUPRC": round(res["auprc"], 4) if not np.isnan(res["auprc"]) else None,
            "Threshold_Value": round(res["local_tau"], 6) if not np.isnan(res["local_tau"]) else None,
            "Threshold_Type": "Local Normal p99",
            "Event_Recall_Pct": round(res["local_recall"] * 100.0, 2) if not np.isnan(res["local_recall"]) else None,
            "Normal_False_Alert_Pct": round(res["local_fpr"] * 100.0, 2) if not np.isnan(res["local_fpr"]) else None,
            "Total_Alerts": res["local_alerts"],
            "CAMELS_Tau_Recall_Pct": round(res["camels_recall"] * 100.0, 2) if not np.isnan(res["camels_recall"]) else None,
            "CAMELS_Tau_FPR_Pct": round(res["camels_fpr"] * 100.0, 2) if not np.isnan(res["camels_fpr"]) else None,
            "Normal_Median_MSE": round(res["norm_mse_median"], 6) if not np.isnan(res["norm_mse_median"]) else None,
            "Event_Median_MSE": round(res["evt_mse_median"], 6) if not np.isnan(res["evt_mse_median"]) else None
        })

    # 2. Evaluate Mode B (Fine-Tuning) across all stations
    print("\n" + "-" * 80)
    print("RUNNING MODE B: FINE-TUNING & 2025 TEST EVALUATION")
    print("-" * 80)
    for st_name, slug in all_stations_to_eval:
        print(f"Fine-tuning & testing Mode B for: {st_name}...", end="", flush=True)
        res_b = evaluate_mode_b(st_name, slug, CHECKPOINTS_DIR / "W48" / "checkpoint_best.pt", epochs=10)
        mode_b_results[slug] = res_b
        print(f" Done! Test AUROC: {res_b['test_auroc']:.4f} | Test Recall: {res_b['test_recall']*100:.1f}% | FPR: {res_b['test_fpr']*100:.2f}%")
        
        summary_rows.append({
            "Station": st_name,
            "Group": "Headline" if (st_name, slug) in HEADLINE_STATIONS else ("Tidal" if slug == "govindpur_nh5_road_bridge" else "Additional"),
            "Mode": "Mode B (Fine-Tuned)",
            "Total_Windows": res_b["test_windows"],
            "Event_Windows": res_b["test_event_windows"],
            "Normal_Windows": res_b["test_norm_windows"],
            "AUROC": round(res_b["test_auroc"], 4) if not np.isnan(res_b["test_auroc"]) else None,
            "AUPRC": round(res_b["test_auprc"], 4) if not np.isnan(res_b["test_auprc"]) else None,
            "Threshold_Value": round(res_b["tau_recal"], 6) if not np.isnan(res_b["tau_recal"]) else None,
            "Threshold_Type": "2024 Val Recalibrated p99",
            "Event_Recall_Pct": round(res_b["test_recall"] * 100.0, 2) if not np.isnan(res_b["test_recall"]) else None,
            "Normal_False_Alert_Pct": round(res_b["test_fpr"] * 100.0, 2) if not np.isnan(res_b["test_fpr"]) else None,
            "Total_Alerts": res_b["test_alerts"],
            "CAMELS_Tau_Recall_Pct": None,
            "CAMELS_Tau_FPR_Pct": None,
            "Normal_Median_MSE": round(res_b["test_norm_mse_median"], 6) if not np.isnan(res_b["test_norm_mse_median"]) else None,
            "Event_Median_MSE": round(res_b["test_evt_mse_median"], 6) if not np.isnan(res_b["test_evt_mse_median"]) else None
        })

    # 3. Add Excluded Stations
    for exc in EXCLUDED_STATIONS:
        summary_rows.append({
            "Station": exc["station"],
            "Group": "Excluded",
            "Mode": exc["reason"],
            "Total_Windows": 0,
            "Event_Windows": 0,
            "Normal_Windows": 0,
            "AUROC": None,
            "AUPRC": None,
            "Threshold_Value": None,
            "Threshold_Type": None,
            "Event_Recall_Pct": None,
            "Normal_False_Alert_Pct": None,
            "Total_Alerts": 0,
            "CAMELS_Tau_Recall_Pct": None,
            "CAMELS_Tau_FPR_Pct": None,
            "Normal_Median_MSE": None,
            "Event_Median_MSE": None
        })

    # Export CSV summary
    df_results = pd.DataFrame(summary_rows)
    results_csv = REPORTS_DIR / "cwc_evaluation_results.csv"
    df_results.to_csv(results_csv, index=False)
    print(f"\nSaved full results table to: {results_csv}")

    # 4. Generate Diagnostic Figures
    print("\nGenerating visual reports...")
    generate_evaluation_plots(mode_a_results, mode_b_results)
    generate_tidal_figure()

    # 5. Print Headline Tables
    print("\n" + "=" * 80)
    print("HEADLINE RESULTS: MODE A (ZERO-SHOT) vs MODE B (FINE-TUNED)")
    print("PROXY LABEL NOTE: High-water event labels are derived from the 99th percentile of")
    print("stage as a proxy for hydraulic extremes. They are NOT official CWC flood warnings.")
    print("=" * 80)
    
    headline_df = df_results[df_results["Group"] == "Headline"][
        ["Station", "Mode", "Total_Windows", "Event_Windows", "AUROC", "AUPRC", "Threshold_Value", "Event_Recall_Pct", "Normal_False_Alert_Pct"]
    ]
    print(headline_df.to_string(index=False))

    # Pooled Headline Metrics
    print("\n" + "-" * 80)
    print("POOLED HEADLINE METRICS (7 NATURAL RIVER STATIONS)")
    print("-" * 80)
    
    # Mode A Pooled
    all_err_a = []
    all_hw_a = []
    for _, slug in HEADLINE_STATIONS:
        all_err_a.extend(mode_a_results[slug]["errors"])
        all_hw_a.extend(mode_a_results[slug]["wins_hw"])
    all_err_a = np.array(all_err_a)
    all_hw_a = np.array(all_hw_a)
    pooled_auroc_a = roc_auc_score(all_hw_a, all_err_a)
    p_prec_a, p_rec_a, _ = precision_recall_curve(all_hw_a, all_err_a)
    pooled_auprc_a = auc(p_rec_a, p_prec_a)
    print(f"Mode A (Zero-Shot) Pooled   | Windows: {len(all_err_a):,d} (Events: {all_hw_a.sum():,d}) | AUROC: {pooled_auroc_a:.4f} | AUPRC: {pooled_auprc_a:.4f}")

    # Mode B Pooled
    all_err_b = []
    all_hw_b = []
    for _, slug in HEADLINE_STATIONS:
        all_err_b.extend(mode_b_results[slug]["test_errors"])
        all_hw_b.extend(mode_b_results[slug]["test_hw"])
    all_err_b = np.array(all_err_b)
    all_hw_b = np.array(all_hw_b)
    pooled_auroc_b = roc_auc_score(all_hw_b, all_err_b)
    p_prec_b, p_rec_b, _ = precision_recall_curve(all_hw_b, all_err_b)
    pooled_auprc_b = auc(p_rec_b, p_prec_b)
    print(f"Mode B (Fine-Tuned) Pooled | Windows: {len(all_err_b):,d} (Events: {all_hw_b.sum():,d}) | AUROC: {pooled_auroc_b:.4f} | AUPRC: {pooled_auprc_b:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
