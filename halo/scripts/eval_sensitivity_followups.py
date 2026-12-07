"""
eval_sensitivity_followups.py  —  PROJECT HALO · Sensitivity Follow-Ups
=======================================================================
1. Hampel MAD floor sensitivity: runs process_cwc_station(..., mad_floor=0.05)
   across ALL 15 candidate CWC stations (preserving original floor=0.15 clean
   CSVs, scalers, and checkpoints intact), evaluates Muri (and all 7 headline
   stations) before vs after, and reports Muri's threshold & recall changes.
2. Gopiballavpur baseline drift verification (June medians year by year) +
   7-station vs 5-station (excluding Muri & Gopiballavpur) sensitivity table
   for Mode A Full, Mode A 2025, and Mode B 2025.
"""

import os
import sys
import pickle
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

BASE_DIR    = Path("F:/MINOR PROJECT/halo")
SCRIPTS_DIR = BASE_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from train_lstm_ae import HALOLSTMAutoencoder
from preprocess_cwc import (
    RAW_CWC_PATH, EXCLUDED_DAM_STATIONS,
    process_cwc_station, sanitize_station_name
)
from eval_cwc_complete import (
    HEADLINE_STATIONS, M_10002, IQR_10002, CAMELS_TAU_P99,
    build_continuous_windows, compute_model_mse
)

CLEAN_005_DIR = BASE_DIR / "data" / "clean_floor005"
WIN_DIR       = BASE_DIR / "data" / "windows"
CKPT_DIR      = BASE_DIR / "checkpoints"
CKPT_005_DIR  = CKPT_DIR / "cwc_floor005"
REP_DIR       = BASE_DIR / "reports"

os.makedirs(CLEAN_005_DIR, exist_ok=True)
os.makedirs(CKPT_005_DIR, exist_ok=True)
torch.set_num_threads(6)


def compute_auprc(y_true, y_score):
    p_prec, p_rec, _ = precision_recall_curve(y_true, y_score)
    return float(auc(p_rec, p_prec))


def eval_mode_a_df(df: pd.DataFrame, st_name: str, camels_model, camels_scaler):
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["year"] = df["timestamp"].dt.year

    norm_wl = df.loc[df["is_normal"] == 1, "water_level"].values
    m_ind = float(np.median(norm_wl))
    q25, q75 = np.percentile(norm_wl, [25, 75])
    iqr_ind = float(q75 - q25) if (q75 - q25) > 0 else 0.50

    wl = df["water_level"].values
    mapped_wl = (wl - m_ind) / iqr_ind * IQR_10002 + M_10002
    mapped_roc = np.diff(mapped_wl, prepend=mapped_wl[0])

    x0 = (mapped_wl - camels_scaler.mean_[0]) / camels_scaler.scale_[0]
    x1 = mapped_roc / camels_scaler.scale_[0]
    X_all = np.stack([x0, x1], axis=1)

    wins_X, wins_hw, wins_norm, wins_ts = build_continuous_windows(
        X_all, df["timestamp"].values, df["high_water_event"].values, df["is_normal"].values, W=48
    )
    errors = compute_model_mse(camels_model, wins_X)
    local_tau = float(np.percentile(errors[wins_norm == 1], 99.0))

    # Full record
    auroc_full = float(roc_auc_score(wins_hw, errors))
    auprc_full = compute_auprc(wins_hw, errors)
    rec_loc_full = float((errors[wins_hw == 1] >= local_tau).mean() * 100)
    far_loc_full = float((errors[wins_norm == 1] >= local_tau).mean() * 100)
    rec_cam_full = float((errors[wins_hw == 1] >= CAMELS_TAU_P99).mean() * 100)
    far_cam_full = float((errors[wins_norm == 1] >= CAMELS_TAU_P99).mean() * 100)

    # 2025 slice
    m25 = (pd.DatetimeIndex(wins_ts).year.values == 2025)
    e25, hw25, n25 = errors[m25], wins_hw[m25], wins_norm[m25]
    auroc_25 = float(roc_auc_score(hw25, e25))
    auprc_25 = compute_auprc(hw25, e25)
    rec_loc_25 = float((e25[hw25 == 1] >= local_tau).mean() * 100)
    far_loc_25 = float((e25[n25 == 1] >= local_tau).mean() * 100)
    rec_cam_25 = float((e25[hw25 == 1] >= CAMELS_TAU_P99).mean() * 100)
    far_cam_25 = float((e25[n25 == 1] >= CAMELS_TAU_P99).mean() * 100)

    return {
        "full": dict(auroc=auroc_full, auprc=auprc_full, local_tau=local_tau,
                     rec_loc=rec_loc_full, far_loc=far_loc_full,
                     rec_cam=rec_cam_full, far_cam=far_cam_full,
                     n_win=len(errors), n_evt=int(wins_hw.sum())),
        "y2025": dict(auroc=auroc_25, auprc=auprc_25, local_tau=local_tau,
                      rec_loc=rec_loc_25, far_loc=far_loc_25,
                      rec_cam=rec_cam_25, far_cam=far_cam_25,
                      n_win=len(e25), n_evt=int(hw25.sum())),
    }


def eval_mode_b_df(df: pd.DataFrame, st_name: str, slug: str, camels_ckpt_path: Path, epochs: int = 10):
    torch.manual_seed(42)
    np.random.seed(42)

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["year"] = df["timestamp"].dt.year

    train_norm_wl = df.loc[(df["year"] <= 2023) & (df["is_normal"] == 1), "water_level"].values.reshape(-1, 1)
    scaler = StandardScaler()
    scaler.fit(train_norm_wl)
    scaler_out = WIN_DIR / f"scaler_cwc_floor005_{slug}.pkl"
    with open(scaler_out, "wb") as f:
        pickle.dump(scaler, f)

    wl = df["water_level"].values
    roc = np.diff(wl, prepend=wl[0])
    X_all = np.stack([(wl - scaler.mean_[0]) / scaler.scale_[0], roc / scaler.scale_[0]], axis=1)

    ts = df["timestamp"].values
    hw = df["high_water_event"].values
    is_n = df["is_normal"].values
    year = df["year"].values
    req = np.timedelta64(47, "h")

    wins = {"train": [], "val": [], "test": []}
    meta = {"train": [], "val": [], "test": []}
    for i in range(len(df) - 48 + 1):
        if ts[i + 47] - ts[i] == req:
            sp = "train" if year[i + 47] <= 2023 else ("val" if year[i + 47] == 2024 else "test")
            wins[sp].append(X_all[i:i+48])
            meta[sp].append((int(hw[i:i+48].any()), int(is_n[i:i+48].all())))

    for sp in wins:
        wins[sp] = np.array(wins[sp], dtype=np.float32)
        meta[sp] = np.array(meta[sp], dtype=object)

    X_train_norm = wins["train"][np.where(meta["train"][:, 1] == 1)[0]]
    X_val_norm   = wins["val"][np.where(meta["val"][:, 1] == 1)[0]]

    model = HALOLSTMAutoencoder(input_dim=2, latent_dim=32, W=48, dropout_rate=0.1)
    ckpt = torch.load(camels_ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    crit = nn.MSELoss()
    tr_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(X_train_norm)), batch_size=128, shuffle=True)
    va_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(X_val_norm)), batch_size=256, shuffle=False)

    best_val = float("inf")
    best_sd = None
    for _ in range(epochs):
        model.train()
        for (bx,) in tr_loader:
            opt.zero_grad()
            loss = crit(model(bx), bx)
            loss.backward()
            opt.step()
        model.eval()
        vl, nv = 0.0, 0
        with torch.no_grad():
            for (bx,) in va_loader:
                vl += crit(model(bx), bx).item() * len(bx)
                nv += len(bx)
        if vl / nv < best_val:
            best_val = vl / nv
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_sd)
    model.eval()
    ckpt_out = CKPT_005_DIR / f"checkpoint_cwc_floor005_{slug}_finetuned.pt"
    torch.save({"station": st_name, "slug": slug, "mad_floor": 0.05, "model_state_dict": model.state_dict()}, ckpt_out)

    val_errs = compute_model_mse(model, X_val_norm)
    tau_val = float(np.percentile(val_errs, 99.0))

    test_X = wins["test"]
    test_hw = meta["test"][:, 0].astype(int)
    test_norm = meta["test"][:, 1].astype(int)
    test_errs = compute_model_mse(model, test_X)

    return dict(
        auroc=float(roc_auc_score(test_hw, test_errs)),
        auprc=compute_auprc(test_hw, test_errs),
        tau_val=tau_val,
        rec=float((test_errs[test_hw == 1] >= tau_val).mean() * 100),
        far=float((test_errs[test_norm == 1] >= tau_val).mean() * 100),
        alerts=int((test_errs >= tau_val).sum()),
        n_win=len(test_X),
        n_evt=int(test_hw.sum()),
        n_norm=int(test_norm.sum()),
        val_p95=float(np.percentile(val_errs, 95.0)),
    )


def main():
    print("=" * 80)
    print("PART 1: HAMPEL FILTER SENSITIVITY (mad_floor = 0.05m across ALL 15 stations)")
    print("=" * 80)
    raw_df = pd.read_csv(RAW_CWC_PATH)
    orig_dq = pd.read_csv(REP_DIR / "cwc_stations_data_quality.csv").set_index("station")

    candidates = [s for s in raw_df["Station"].unique() if s not in EXCLUDED_DAM_STATIONS]
    prep_rows = []
    clean_005_dfs = {}

    for st in candidates:
        slug = sanitize_station_name(st)
        clean_df, _, stats = process_cwc_station(raw_df, st, mad_floor=0.05)
        if len(clean_df) > 0:
            clean_df.to_csv(CLEAN_005_DIR / f"cwc_{slug}_clean.csv", index=False)
            clean_005_dfs[slug] = clean_df

        orig_out = int(orig_dq.loc[st, "outliers"])
        orig_win = int(orig_dq.loc[st, "usable_windows_W48"])
        orig_evt = int(orig_dq.loc[st, "event_hours"])
        new_out  = int(stats["outliers"])
        new_win  = int(stats["usable_windows_W48"])
        new_evt  = int(stats.get("event_hours", 0))
        prep_rows.append({
            "Station": st,
            "Outliers_Floor_0.15m": orig_out,
            "Outliers_Floor_0.05m": new_out,
            "Delta_Outliers": new_out - orig_out,
            "Windows_Floor_0.15m": orig_win,
            "Windows_Floor_0.05m": new_win,
            "EventHours_0.15m": orig_evt,
            "EventHours_0.05m": new_evt,
        })

    df_prep = pd.DataFrame(prep_rows)
    print(df_prep.to_string(index=False))
    df_prep.to_csv(REP_DIR / "cwc_hampel_floor005_preprocessing.csv", index=False)

    # Check specifically Muri 2024-08-02 15:00..21:00 before vs after
    muri_orig = pd.read_csv(BASE_DIR / "data" / "clean" / "cwc_muri_clean.csv")
    muri_005  = clean_005_dfs["muri"]
    print("\n--- Muri 2024-08-02 15:00..21:00 BEFORE vs AFTER (floor=0.05m) ---")
    cols_show = ["timestamp", "water_level", "suspect_value", "was_filled", "is_normal"]
    print("BEFORE (floor=0.15m):")
    print(muri_orig[muri_orig["timestamp"].between("2024-08-02 15:00:00", "2024-08-02 21:00:00")][cols_show].to_string(index=False))
    print("AFTER  (floor=0.05m):")
    print(muri_005[muri_005["timestamp"].between("2024-08-02 15:00:00", "2024-08-02 21:00:00")][cols_show].to_string(index=False))

    # Load frozen CAMELS model & scaler
    camels_ckpt = CKPT_DIR / "W48" / "checkpoint_best.pt"
    ckpt = torch.load(camels_ckpt, map_location="cpu", weights_only=False)
    camels_model = HALOLSTMAutoencoder(input_dim=2, latent_dim=32, W=48, dropout_rate=0.1)
    camels_model.load_state_dict(ckpt["model_state_dict"])
    camels_model.eval()
    with open(WIN_DIR / "scaler_10002.pkl", "rb") as f:
        camels_scaler = pickle.load(f)

    # Evaluate Mode A & Mode B for ALL 7 headline stations on floor=0.05m!
    print("\n--- Evaluating Mode A & Mode B on floor=0.05m across all 7 headline stations ---")
    df_orig_res = pd.read_csv(REP_DIR / "cwc_evaluation_results.csv")
    df_orig_a25 = pd.read_csv(REP_DIR / "cwc_mode_a_2025_results.csv")
    df_orig_af  = pd.read_csv(REP_DIR / "cwc_mode_a_fullrecord_results.csv")

    hl_005_rows = []
    for st_name, slug in HEADLINE_STATIONS:
        df005 = clean_005_dfs[slug]
        res_a = eval_mode_a_df(df005, st_name, camels_model, camels_scaler)
        res_b = eval_mode_b_df(df005, st_name, slug, camels_ckpt, epochs=10)

        ob = df_orig_res[(df_orig_res["Station"] == st_name) & (df_orig_res["Mode"] == "Mode B (Fine-Tuned)")].iloc[0]
        oa25 = df_orig_a25[df_orig_a25["Station"] == st_name].iloc[0]
        oaf  = df_orig_af[df_orig_af["Station"] == st_name].iloc[0]

        hl_005_rows.append({
            "Station": st_name,
            "ModeA_Full_AUROC_015": round(oaf["AUROC"], 4),
            "ModeA_Full_AUROC_005": round(res_a["full"]["auroc"], 4),
            "ModeA_2025_AUROC_015": round(oa25["AUROC"], 4),
            "ModeA_2025_AUROC_005": round(res_a["y2025"]["auroc"], 4),
            "ModeB_AUROC_015": round(float(ob["AUROC"]), 4),
            "ModeB_AUROC_005": round(res_b["auroc"], 4),
            "ModeB_AUPRC_015": round(float(ob["AUPRC"]), 4),
            "ModeB_AUPRC_005": round(res_b["auprc"], 4),
            "ModeB_Tau_015":   round(float(ob["Threshold_Value"]), 6),
            "ModeB_Tau_005":   round(res_b["tau_val"], 6),
            "ModeB_Recall_015": round(float(ob["Event_Recall_Pct"]), 2),
            "ModeB_Recall_005": round(res_b["rec"], 2),
            "ModeB_FAR_015":    round(float(ob["Normal_False_Alert_Pct"]), 2),
            "ModeB_FAR_005":    round(res_b["far"], 2),
        })
        print(f"  [{st_name:14s}] Mode B Tau: {ob['Threshold_Value']:.6f} -> {res_b['tau_val']:.6f} | "
              f"Recall: {ob['Event_Recall_Pct']:.2f}% -> {res_b['rec']:.2f}% | "
              f"AUROC: {ob['AUROC']:.4f} -> {res_b['auroc']:.4f}")

    df_005_cmp = pd.DataFrame(hl_005_rows)
    df_005_cmp.to_csv(REP_DIR / "cwc_floor005_before_after_headline.csv", index=False)

    # Focused Muri before/after summary (Mode A Full, Mode A 2025, Mode B 2025)
    m_df = df_005_cmp[df_005_cmp["Station"] == "Muri"].iloc[0]
    m_a_005 = eval_mode_a_df(clean_005_dfs["muri"], "Muri", camels_model, camels_scaler)
    m_oaf = df_orig_af[df_orig_af["Station"] == "Muri"].iloc[0]
    m_oa25 = df_orig_a25[df_orig_a25["Station"] == "Muri"].iloc[0]
    muri_ba = pd.DataFrame([
        {
            "Regime": "Mode A (Full Record, local tau)",
            "Tau_Before_015": round(float(m_oaf["Local_Tau_p99"]), 6),
            "Tau_After_005":  round(m_a_005["full"]["local_tau"], 6),
            "Recall_Before_015": round(float(m_oaf["Local_Event_Recall_Pct"]), 2),
            "Recall_After_005":  round(m_a_005["full"]["rec_loc"], 2),
            "FAR_Before_015":    round(float(m_oaf["Local_Normal_FAR_Pct"]), 2),
            "FAR_After_005":     round(m_a_005["full"]["far_loc"], 2),
            "AUROC_Before_015":  round(float(m_oaf["AUROC"]), 4),
            "AUROC_After_005":   round(m_a_005["full"]["auroc"], 4),
            "AUPRC_Before_015":  round(float(m_oaf["AUPRC"]), 4),
            "AUPRC_After_005":   round(m_a_005["full"]["auprc"], 4),
        },
        {
            "Regime": "Mode A (2025 Test Slice, local tau)",
            "Tau_Before_015": round(float(m_oa25["Local_Tau_p99"]), 6),
            "Tau_After_005":  round(m_a_005["y2025"]["local_tau"], 6),
            "Recall_Before_015": round(float(m_oa25["Local_Event_Recall_Pct"]), 2),
            "Recall_After_005":  round(m_a_005["y2025"]["rec_loc"], 2),
            "FAR_Before_015":    round(float(m_oa25["Local_Normal_FAR_Pct"]), 2),
            "FAR_After_005":     round(m_a_005["y2025"]["far_loc"], 2),
            "AUROC_Before_015":  round(float(m_oa25["AUROC"]), 4),
            "AUROC_After_005":   round(m_a_005["y2025"]["auroc"], 4),
            "AUPRC_Before_015":  round(float(m_oa25["AUPRC"]), 4),
            "AUPRC_After_005":   round(m_a_005["y2025"]["auprc"], 4),
        },
        {
            "Regime": "Mode B (Fine-Tuned, 2025 Test Slice)",
            "Tau_Before_015": m_df["ModeB_Tau_015"],
            "Tau_After_005":  m_df["ModeB_Tau_005"],
            "Recall_Before_015": m_df["ModeB_Recall_015"],
            "Recall_After_005":  m_df["ModeB_Recall_005"],
            "FAR_Before_015":    m_df["ModeB_FAR_015"],
            "FAR_After_005":     m_df["ModeB_FAR_005"],
            "AUROC_Before_015":  m_df["ModeB_AUROC_015"],
            "AUROC_After_005":   m_df["ModeB_AUROC_005"],
            "AUPRC_Before_015":  m_df["ModeB_AUPRC_015"],
            "AUPRC_After_005":   m_df["ModeB_AUPRC_005"],
        },
    ])
    print("\n--- MURI BEFORE vs AFTER (mad_floor 0.15m -> 0.05m) ---")
    print(muri_ba.to_string(index=False))
    muri_ba.to_csv(REP_DIR / "cwc_muri_floor005_before_after.csv", index=False)

    # ── PART 2: 7-Station vs 5-Station (excluding Muri & Gopiballavpur) Sensitivity ──
    print("\n" + "=" * 80)
    print("PART 2: HEADLINE SENSITIVITY — ALL 7 STATIONS vs 5 STATIONS (EX MURI & GOPIBALLAVPUR)")
    print("=" * 80)

    FIVE_SLUGS = {"adityapur", "ghatsila", "jamshedpur", "jamsholaghat", "rajghat"}
    FIVE_NAMES = {"Adityapur", "Ghatsila", "Jamshedpur", "Jamsholaghat", "Rajghat"}

    df_af_7  = df_orig_af[df_orig_af["Group"] == "Headline"]
    df_af_5  = df_af_7[df_af_7["Slug"].isin(FIVE_SLUGS)]
    df_a25_7 = df_orig_a25[df_orig_a25["Group"] == "Headline"]
    df_a25_5 = df_a25_7[df_a25_7["Slug"].isin(FIVE_SLUGS)]
    df_b_7   = df_orig_res[(df_orig_res["Group"] == "Headline") & (df_orig_res["Mode"] == "Mode B (Fine-Tuned)")]
    df_b_5   = df_b_7[df_b_7["Station"].isin(FIVE_NAMES)]

    # Pooled Mode B on 5 stations (compute from saved checkpoints on original clean CSVs)
    from eval_cwc_refined import load_clean_data
    def pooled_b(names_slugs):
        errs_l, hw_l, n_l = [], [], []
        rec_c, far_c = 0, 0
        for st_n, sl in names_slugs:
            d = load_clean_data(sl)
            with open(WIN_DIR / f"scaler_cwc_{sl}.pkl", "rb") as f: sc = pickle.load(f)
            ck = torch.load(CKPT_DIR / "cwc" / f"checkpoint_cwc_{sl}_finetuned.pt", map_location="cpu", weights_only=False)
            m = HALOLSTMAutoencoder(input_dim=2, latent_dim=32, W=48, dropout_rate=0.1)
            m.load_state_dict(ck["model_state_dict"]); m.eval()
            wl = d["water_level"].values; roc = np.diff(wl, prepend=wl[0])
            Xa = np.stack([(wl - sc.mean_[0])/sc.scale_[0], roc/sc.scale_[0]], axis=1)
            ts, hw, isn, yr = d["timestamp"].values, d["high_water_event"].values, d["is_normal"].values, d["year"].values
            req = np.timedelta64(47, "h")
            tX, thw, tn = [], [], []
            for i in range(len(d) - 48 + 1):
                if ts[i+47] - ts[i] == req and yr[i+47] == 2025:
                    tX.append(Xa[i:i+48]); thw.append(int(hw[i:i+48].any())); tn.append(int(isn[i:i+48].all()))
            tX = np.array(tX, dtype=np.float32); thw = np.array(thw); tn = np.array(tn)
            er = compute_model_mse(m, tX)
            tau = float(df_orig_res[(df_orig_res["Station"]==st_n) & (df_orig_res["Mode"]=="Mode B (Fine-Tuned)")]["Threshold_Value"].iloc[0])
            errs_l.append(er); hw_l.append(thw); n_l.append(tn)
            rec_c += int((er[thw==1] >= tau).sum())
            far_c += int((er[tn==1]  >= tau).sum())
        ae, ah, an = np.concatenate(errs_l), np.concatenate(hw_l), np.concatenate(n_l)
        return round(float(roc_auc_score(ah, ae)), 4), round(compute_auprc(ah, ae), 4), round(rec_c/ah.sum()*100, 2), round(far_c/an.sum()*100, 2), len(ae), int(ah.sum())

    pb7 = pooled_b(HEADLINE_STATIONS)
    pb5 = pooled_b([(s, sl) for s, sl in HEADLINE_STATIONS if sl in FIVE_SLUGS])

    # Load existing headline summary comparison for 7 stations
    df_sum7 = pd.read_csv(REP_DIR / "cwc_headline_summary_comparison.csv")

    sens_rows = [
        # Mode A Full Local
        dict(Subset="All 7 Headline", Regime="Mode A Full (local tau)",
             Windows=int(df_af_7["Total_Windows"].sum()), Events=int(df_af_7["Event_Windows"].sum()),
             Macro_AUROC=round(df_af_7["AUROC"].mean(), 4), Macro_AUPRC=round(df_af_7["AUPRC"].mean(), 4),
             Macro_Recall_Pct=round(df_af_7["Local_Event_Recall_Pct"].mean(), 2), Macro_FAR_Pct=round(df_af_7["Local_Normal_FAR_Pct"].mean(), 2)),
        dict(Subset="5 Clean (ex Muri & Gopib)", Regime="Mode A Full (local tau)",
             Windows=int(df_af_5["Total_Windows"].sum()), Events=int(df_af_5["Event_Windows"].sum()),
             Macro_AUROC=round(df_af_5["AUROC"].mean(), 4), Macro_AUPRC=round(df_af_5["AUPRC"].mean(), 4),
             Macro_Recall_Pct=round(df_af_5["Local_Event_Recall_Pct"].mean(), 2), Macro_FAR_Pct=round(df_af_5["Local_Normal_FAR_Pct"].mean(), 2)),
        # Mode A 2025 True Zero Shot
        dict(Subset="All 7 Headline", Regime="Mode A 2025 True Zero-Shot (CAMELS tau)",
             Windows=int(df_a25_7["Total_Windows_2025"].sum()), Events=int(df_a25_7["Event_Windows_2025"].sum()),
             Macro_AUROC=round(df_a25_7["AUROC"].mean(), 4), Macro_AUPRC=round(df_a25_7["AUPRC"].mean(), 4),
             Macro_Recall_Pct=round(df_a25_7["CAMELS_ZeroShot_Recall_Pct"].mean(), 2), Macro_FAR_Pct=round(df_a25_7["CAMELS_ZeroShot_Normal_FAR_Pct"].mean(), 2)),
        dict(Subset="5 Clean (ex Muri & Gopib)", Regime="Mode A 2025 True Zero-Shot (CAMELS tau)",
             Windows=int(df_a25_5["Total_Windows_2025"].sum()), Events=int(df_a25_5["Event_Windows_2025"].sum()),
             Macro_AUROC=round(df_a25_5["AUROC"].mean(), 4), Macro_AUPRC=round(df_a25_5["AUPRC"].mean(), 4),
             Macro_Recall_Pct=round(df_a25_5["CAMELS_ZeroShot_Recall_Pct"].mean(), 2), Macro_FAR_Pct=round(df_a25_5["CAMELS_ZeroShot_Normal_FAR_Pct"].mean(), 2)),
        # Mode A 2025 Local Tau
        dict(Subset="All 7 Headline", Regime="Mode A 2025 Local Tau",
             Windows=int(df_a25_7["Total_Windows_2025"].sum()), Events=int(df_a25_7["Event_Windows_2025"].sum()),
             Macro_AUROC=round(df_a25_7["AUROC"].mean(), 4), Macro_AUPRC=round(df_a25_7["AUPRC"].mean(), 4),
             Macro_Recall_Pct=round(df_a25_7["Local_Event_Recall_Pct"].mean(), 2), Macro_FAR_Pct=round(df_a25_7["Local_Normal_FAR_Pct"].mean(), 2)),
        dict(Subset="5 Clean (ex Muri & Gopib)", Regime="Mode A 2025 Local Tau",
             Windows=int(df_a25_5["Total_Windows_2025"].sum()), Events=int(df_a25_5["Event_Windows_2025"].sum()),
             Macro_AUROC=round(df_a25_5["AUROC"].mean(), 4), Macro_AUPRC=round(df_a25_5["AUPRC"].mean(), 4),
             Macro_Recall_Pct=round(df_a25_5["Local_Event_Recall_Pct"].mean(), 2), Macro_FAR_Pct=round(df_a25_5["Local_Normal_FAR_Pct"].mean(), 2)),
        # Mode B 2025
        dict(Subset="All 7 Headline", Regime="Mode B Fine-Tuned (2025 Test Slice)",
             Windows=pb7[4], Events=pb7[5],
             Macro_AUROC=round(df_b_7["AUROC"].mean(), 4), Macro_AUPRC=round(df_b_7["AUPRC"].mean(), 4),
             Pooled_AUROC=pb7[0], Pooled_AUPRC=pb7[1],
             Macro_Recall_Pct=round(df_b_7["Event_Recall_Pct"].mean(), 2), Macro_FAR_Pct=round(df_b_7["Normal_False_Alert_Pct"].mean(), 2),
             Pooled_Recall_Pct=pb7[2], Pooled_FAR_Pct=pb7[3]),
        dict(Subset="5 Clean (ex Muri & Gopib)", Regime="Mode B Fine-Tuned (2025 Test Slice)",
             Windows=pb5[4], Events=pb5[5],
             Macro_AUROC=round(df_b_5["AUROC"].mean(), 4), Macro_AUPRC=round(df_b_5["AUPRC"].mean(), 4),
             Pooled_AUROC=pb5[0], Pooled_AUPRC=pb5[1],
             Macro_Recall_Pct=round(df_b_5["Event_Recall_Pct"].mean(), 2), Macro_FAR_Pct=round(df_b_5["Normal_False_Alert_Pct"].mean(), 2),
             Pooled_Recall_Pct=pb5[2], Pooled_FAR_Pct=pb5[3]),
    ]
    df_sens = pd.DataFrame(sens_rows)
    print(df_sens.to_string(index=False))
    df_sens.to_csv(REP_DIR / "cwc_headline_7vs5_sensitivity.csv", index=False)

    print("\nAll sensitivity outputs saved cleanly.")


if __name__ == "__main__":
    main()
