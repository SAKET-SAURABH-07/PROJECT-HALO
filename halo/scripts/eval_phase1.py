"""
PROJECT HALO - Phase 1 Complete Evaluation Module
=================================================
Calculates:
  1. Train vs Validation Loss curves PNG
  2. 3 Validation sample reconstruction comparisons PNG (Low, Median, High-flow)
  3. Mean reconstruction error table on normal validation windows vs each synthetic type:
     - spike
     - rapid_rise
     - level_shift
     - flatline
     - flat_high
     Using ONLY is_normal_window == 1 windows.
     Includes Ratio = Mean(Anomaly) / Mean(Normal Val).
     Highlights any ratio < 2.0.
"""

import os
import sys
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

from train_lstm_ae import HALOLSTMAutoencoder

torch.set_num_threads(6)


def parse_log(log_path):
    epochs, train_l, val_l, lrs, times = [], [], [], [], []
    best_val, best_ep = float('inf'), 0
    stopped_reason = "Completed all planned epochs"
    
    with open(log_path, 'r', encoding='utf-8') as f:
        for line in f:
            if 'Epoch ' in line and 'Train Loss:' in line:
                parts = line.split('|')
                ep = int(parts[0].split('Epoch')[1].split('/')[0].strip())
                tr = float(parts[1].split('Train Loss:')[1].strip())
                va = float(parts[2].split('Val Loss:')[1].strip())
                lr = float(parts[3].split('LR:')[1].strip())
                t  = float(parts[4].split('Time:')[1].strip().split('s')[0].strip())
                epochs.append(ep); train_l.append(tr); val_l.append(va)
                lrs.append(lr); times.append(t)
                if va < best_val:
                    best_val = va
                    best_ep  = ep
            if 'Early stopping triggered' in line:
                stopped_reason = line.strip()
            elif 'Training Complete' in line and stopped_reason == "Completed all planned epochs":
                stopped_reason = "Completed 50 epochs"

    return epochs, train_l, val_l, lrs, times, best_val, best_ep, stopped_reason


def compute_window_errors(model, X_arr, batch_size=512):
    model.eval()
    errors = []
    t = torch.from_numpy(X_arr.astype(np.float32))
    with torch.no_grad():
        for b in range(0, len(t), batch_size):
            bx = t[b:b+batch_size]
            rec = model(bx)
            # Window MSE = mean over W timesteps and 2 channels
            err = ((rec - bx) ** 2).mean(dim=(1, 2)).numpy()
            errors.extend(err.tolist())
    return np.array(errors, dtype=np.float64)


def evaluate_model(W=48):
    data_dir = r"F:\MINOR PROJECT\halo\data\windows"
    reports_dir = r"F:\MINOR PROJECT\halo\reports"
    ckpt_path = rf"F:\MINOR PROJECT\halo\checkpoints\W{W}\checkpoint_best.pt"
    log_path = rf"F:\MINOR PROJECT\halo\reports\train_W{W}.log"

    print("=" * 70)
    print(f"EVALUATING MODEL W={W}")
    print("=" * 70)

    # 1. Parse log
    epochs, train_l, val_l, lrs, times, best_val, best_ep, stopped_reason = parse_log(log_path)
    total_time_s = sum(times)
    total_time_m = total_time_s / 60.0
    print(f"Epochs run: {len(epochs)}")
    print(f"Training stop reason: {stopped_reason}")
    print(f"Best Validation Loss: {best_val:.6f} at Epoch {best_ep}")
    print(f"Total training runtime: {total_time_m:.2f} min ({total_time_s:.1f} s)")

    # 2. Loss curves plot
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(epochs, train_l, color='black', lw=1.5, label='Train Loss (MSE)')
    ax.plot(epochs, val_l, color='gray', lw=1.5, linestyle='--', label='Val Loss (Normal Only)')
    ax.scatter([best_ep], [best_val], color='black', s=70, zorder=5, label=f'Best Val: {best_val:.6f} (Ep {best_ep})')
    ax.set_title(f'HALO LSTM Autoencoder Loss Curves (W={W})', fontsize=12, fontweight='bold')
    ax.set_xlabel('Epoch', fontsize=10)
    ax.set_ylabel('Masked MSE Loss', fontsize=10)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(frameon=True)
    plt.tight_layout()
    loss_png = os.path.join(reports_dir, f'loss_curves_W{W}.png')
    plt.savefig(loss_png, dpi=300)
    plt.close()
    print(f"Saved loss curve to {loss_png}")

    # 3. Load best model
    model = HALOLSTMAutoencoder(input_dim=2, latent_dim=32, W=W, dropout_rate=0.1)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # 4. Reconstruction plots (3 normal validation windows)
    d_val = np.load(os.path.join(data_dir, f"station_10002_val_W{W}.npz"))
    X_val = d_val["X"]
    is_normal_val = d_val["is_normal_window"]
    val_norm_idx = np.where(is_normal_val == 1)[0]
    X_val_norm = X_val[val_norm_idx]

    # Select 3 representative windows based on level
    vmeans = X_val_norm[:, :, 0].mean(axis=1)
    idx_p20 = val_norm_idx[np.argmin(np.abs(vmeans - np.percentile(vmeans, 20)))]
    idx_p50 = val_norm_idx[np.argmin(np.abs(vmeans - np.percentile(vmeans, 50)))]
    idx_p85 = val_norm_idx[np.argmin(np.abs(vmeans - np.percentile(vmeans, 85)))]
    samples = [(idx_p20, "Low Stage Normal"), (idx_p50, "Median Stage Normal"), (idx_p85, "High-Flow Normal")]

    fig, axes = plt.subplots(3, 2, figsize=(11, 7.5), sharex=True)
    with torch.no_grad():
        for row, (s_idx, lab) in enumerate(samples):
            x_in = torch.from_numpy(X_val[s_idx:s_idx+1])
            x_rec = model(x_in).numpy()[0]
            x_orig = X_val[s_idx]

            # Level
            axes[row, 0].plot(x_orig[:, 0], color='black', lw=1.5, label='Actual' if row == 0 else '')
            axes[row, 0].plot(x_rec[:, 0], color='gray', lw=1.5, linestyle='--', label='Reconstruction' if row == 0 else '')
            axes[row, 0].set_ylabel(f"{lab}\nLevel (scaled)", fontsize=8.5)
            axes[row, 0].grid(True, linestyle=':', alpha=0.5)

            # RoC
            axes[row, 1].plot(x_orig[:, 1], color='black', lw=1.5)
            axes[row, 1].plot(x_rec[:, 1], color='gray', lw=1.5, linestyle='--')
            axes[row, 1].set_ylabel("RoC (scaled)", fontsize=8.5)
            axes[row, 1].grid(True, linestyle=':', alpha=0.5)

    axes[0, 0].set_title("Water Level Channel", fontsize=10.5, fontweight='bold')
    axes[0, 1].set_title("Rate-of-Change Channel", fontsize=10.5, fontweight='bold')
    axes[2, 0].set_xlabel(f"Hour in Window (0-{W-1})", fontsize=9.5)
    axes[2, 1].set_xlabel(f"Hour in Window (0-{W-1})", fontsize=9.5)
    fig.legend(loc='upper center', bbox_to_anchor=(0.5, 0.98), ncol=2, frameon=True)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    recon_png = os.path.join(reports_dir, f'val_reconstruction_samples_W{W}.png')
    plt.savefig(recon_png, dpi=300)
    plt.close()
    print(f"Saved reconstruction samples to {recon_png}")

    # 5. Reconstruction Error Statistics Table
    # A: Normal validation windows
    val_norm_errs = compute_window_errors(model, X_val_norm)
    base_mean_val = float(np.mean(val_norm_errs))

    # B: Headline synthetic test anomalies (is_normal_window == 1)
    syn_file = os.path.join(data_dir, f"station_10002_test_synthetic_W{W}.npz")
    d_syn = np.load(syn_file, allow_pickle=True)
    X_syn = d_syn["X"]
    y_syn = d_syn["y_window"]
    atypes_syn = d_syn["anomaly_type"].astype(str)
    is_n_syn = d_syn["is_normal_window"]
    syn_errs = compute_window_errors(model, X_syn)

    # Clean test windows
    clean_test_mask = (atypes_syn == "") & (is_n_syn == 1)
    clean_test_errs = syn_errs[clean_test_mask]

    # Headline types: spike, rapid_rise, level_shift
    headline_errs = {}
    for t in ["spike", "rapid_rise", "level_shift"]:
        m = (atypes_syn == t) & (is_n_syn == 1)
        headline_errs[t] = syn_errs[m]

    # C: Hard synthetic test anomalies (flatline, flat_high)
    # For both W48 and W24, use the newly verified v2 hard files
    if W == 48:
        hard_file = os.path.join(data_dir, "station_10002_test_synthetic_hard_W48_v2.npz")
    else:
        hard_file = os.path.join(data_dir, "station_10002_test_synthetic_hard_W24_v2.npz")
    
    d_hard = np.load(hard_file, allow_pickle=True)
    X_hard = d_hard["X"]
    atypes_hard = d_hard["anomaly_type"].astype(str)
    is_n_hard = d_hard["is_normal_window"]
    hard_errs_all = compute_window_errors(model, X_hard)

    hard_errs = {}
    for t in ["flatline", "flat_high"]:
        m = (atypes_hard == t) & (is_n_hard == 1)
        hard_errs[t] = hard_errs_all[m]

    # Build summary table
    table_rows = []
    
    def add_row(category, arr):
        cnt = len(arr)
        m_val = float(np.mean(arr)) if cnt > 0 else 0.0
        med_val = float(np.median(arr)) if cnt > 0 else 0.0
        std_val = float(np.std(arr)) if cnt > 0 else 0.0
        p95_val = float(np.percentile(arr, 95)) if cnt > 0 else 0.0
        p99_val = float(np.percentile(arr, 99)) if cnt > 0 else 0.0
        ratio = (m_val / base_mean_val) if base_mean_val > 0 else 1.0
        flag = "HARD TO DETECT (<2.0x)" if ratio < 2.0 and category != "Val Normal (Benchmark)" and category != "Test Clean (Normal)" else ("BENCHMARK" if "Normal" in category or "Clean" in category else "OK (>=2.0x)")
        
        table_rows.append({
            "Subset / Anomaly Type": category,
            "N (Windows)": cnt,
            "Mean MSE": m_val,
            "Median MSE": med_val,
            "Std Dev": std_val,
            "p95 MSE": p95_val,
            "p99 MSE": p99_val,
            "Ratio (Anomaly / Normal)": ratio,
            "Detectability": flag
        })

    add_row("Val Normal (Benchmark)", val_norm_errs)
    add_row("Test Clean (Normal)", clean_test_errs)
    add_row("Synthetic: spike", headline_errs["spike"])
    add_row("Synthetic: rapid_rise", headline_errs["rapid_rise"])
    add_row("Synthetic: level_shift", headline_errs["level_shift"])
    add_row("Synthetic: flatline", hard_errs["flatline"])
    add_row("Synthetic: flat_high", hard_errs["flat_high"])

    df_summary = pd.DataFrame(table_rows)
    print("\n" + "=" * 70)
    print(f"RECONSTRUCTION ERROR SUMMARY TABLE (W={W})")
    print("=" * 70)
    print(df_summary.to_string(index=False))

    summary_csv = os.path.join(reports_dir, f"rec_error_summary_W{W}.csv")
    df_summary.to_csv(summary_csv, index=False)
    print(f"\nSaved CSV summary to {summary_csv}")

    # Bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    names = [r["Subset / Anomaly Type"] for r in table_rows]
    ratios = [r["Ratio (Anomaly / Normal)"] for r in table_rows]
    colors = ['gray' if "Normal" in n or "Clean" in n else ('black' if r >= 2.0 else 'silver') for n, r in zip(names, ratios)]
    
    bars = ax.bar(names, ratios, color=colors, edgecolor='black', linewidth=0.8)
    ax.axhline(2.0, color='black', linestyle=':', lw=1.5, label='Threshold Ratio 2.0x')
    ax.set_ylabel("Error Ratio (Anomaly / Val Normal)", fontsize=10)
    ax.set_title(f"Reconstruction Error Ratio by Anomaly Type (W={W})", fontsize=11, fontweight='bold')
    ax.tick_params(axis='x', rotation=25, labelsize=9)
    ax.grid(True, axis='y', linestyle=':', alpha=0.5)
    ax.legend(frameon=True)
    plt.tight_layout()
    bar_png = os.path.join(reports_dir, f"rec_error_by_type_W{W}.png")
    plt.savefig(bar_png, dpi=300)
    plt.close()

    return {
        "W": W,
        "epochs_run": len(epochs),
        "stopped_reason": stopped_reason,
        "best_epoch": best_ep,
        "best_val_loss": best_val,
        "total_time_min": total_time_m,
        "summary_df": df_summary,
        "ckpt_path": ckpt_path,
        "loss_png": loss_png,
        "recon_png": recon_png,
        "bar_png": bar_png
    }

if __name__ == "__main__":
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 48
    evaluate_model(W=w)
