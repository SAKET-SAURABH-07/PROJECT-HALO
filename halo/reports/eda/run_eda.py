"""
PROJECT HALO – Read-only EDA Script
Covers Q1-Q7 as specified.  Outputs go to halo/reports/eda/.
Run from any working directory.
"""
import io, sys, os, warnings
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import yaml

# ── paths ──────────────────────────────────────────────────────────────────
BASE   = r"f:\MINOR PROJECT\halo"
CLEAN  = os.path.join(BASE, "data", "clean")
RAW    = os.path.join(BASE, "data", "raw")
EVDIR  = os.path.join(BASE, "data", "events")
WINDIR = os.path.join(BASE, "data", "windows")
OUTDIR = os.path.join(BASE, "reports", "eda")
CFG    = os.path.join(BASE, "configs", "data_config.yaml")
os.makedirs(OUTDIR, exist_ok=True)

STATIONS = [10002, 10003]

# ── config ─────────────────────────────────────────────────────────────────
with open(CFG) as f:
    cfg = yaml.safe_load(f)

def get_cfg(key, station):
    """Try station-specific key first, then global."""
    sk = f"{key}_{station}"
    return cfg.get(sk, cfg.get(key))

P99   = {s: get_cfg("high_water_threshold", s) for s in STATIONS}
P75   = {s: get_cfg("train_p75", s) for s in STATIONS}
# fallback
if P99[10002] is None: P99[10002] = 1.297
if P99[10003] is None: P99[10003] = 1.978
if P75[10002] is None: P75[10002] = 0.645
if P75[10003] is None: P75[10003] = 1.126

print("Config p99:", P99)
print("Config p75:", P75)

# ── load clean CSVs ─────────────────────────────────────────────────────────
print("\nLoading clean CSVs...")
dfs = {}
for s in STATIONS:
    fp = os.path.join(CLEAN, f"station_{s}_clean.csv")
    df = pd.read_csv(fp, parse_dates=["timestamp"])
    df = df.set_index("timestamp").sort_index()
    dfs[s] = df
    print(f"  {s}: {len(df):,} rows, cols={df.columns.tolist()[:8]}")

# ── load raw CSVs for precipitation_gradgb ──────────────────────────────────
print("\nLoading raw CSVs for precipitation_gradgb...")
raw_dfs = {}
for s in STATIONS:
    fp = os.path.join(RAW, f"station_{s}.csv")
    df = pd.read_csv(fp, parse_dates=["date"])
    df = df.set_index("date").sort_index()
    raw_dfs[s] = df
    print(f"  {s}: {len(df):,} rows, cols={df.columns.tolist()}")

# ── split masks ─────────────────────────────────────────────────────────────
def get_mask(df, split_name):
    if "split" in df.columns:
        return df["split"] == split_name
    return pd.Series(False, index=df.index)

# ── ACF helper (FFT-based, no statsmodels) ──────────────────────────────────
def compute_acf(series, nlags=168):
    """Compute ACF using FFT, returns array of length nlags+1 (lag 0 … nlags)."""
    x = series.dropna().values.astype(float)
    x = x - x.mean()
    n = len(x)
    # Full autocorrelation via FFT
    fft_x   = np.fft.rfft(x, n=2*n)
    acov    = np.fft.irfft(fft_x * np.conj(fft_x))[:n]
    acov    = acov / n          # biased estimator
    acf     = acov / acov[0]   # normalise to lag-0
    return acf[:nlags + 1]

# ═══════════════════════════════════════════════════════════════════════════════
# Q1 – AUTOCORRELATION
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("Q1: Autocorrelation (lags 1-168)")
print("="*60)

acf_results = {}
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
fig.suptitle("ACF: water_level and first-difference (train split)", fontsize=12)

q1_summary = {}
for i, s in enumerate(STATIONS):
    train_df = dfs[s][get_mask(dfs[s], "train")]
    wl = train_df["water_level"]
    d1 = wl.diff().dropna()

    acf_lv = compute_acf(wl,  nlags=168)
    acf_d1 = compute_acf(d1, nlags=168)

    acf_results[s] = {"level": acf_lv, "diff1": acf_d1}
    lags = np.arange(0, 169)

    # crossing thresholds (look at lags 1+)
    def first_below(acf_arr, thr):
        for lag in range(1, 169):
            if acf_arr[lag] < thr:
                return lag
        return ">168"

    lag_05_lv = first_below(acf_lv, 0.5)
    lag_02_lv = first_below(acf_lv, 0.2)
    lag_05_d1 = first_below(acf_d1, 0.5)
    lag_02_d1 = first_below(acf_d1, 0.2)

    q1_summary[s] = {
        "acf_level_below_05_lag": lag_05_lv,
        "acf_level_below_02_lag": lag_02_lv,
        "acf_diff1_below_05_lag": lag_05_d1,
        "acf_diff1_below_02_lag": lag_02_d1,
        "acf_level_at_24h":  round(float(acf_lv[24]), 4),
        "acf_level_at_48h":  round(float(acf_lv[48]), 4),
        "acf_level_at_168h": round(float(acf_lv[168]), 4),
    }
    print(f"\nStation {s}:")
    print(f"  Level  ACF < 0.5 at lag={lag_05_lv}h,  < 0.2 at lag={lag_02_lv}h")
    print(f"  Diff1  ACF < 0.5 at lag={lag_05_d1}h,  < 0.2 at lag={lag_02_d1}h")
    print(f"  Level  ACF at 24h={acf_lv[24]:.4f}, 48h={acf_lv[48]:.4f}, 168h={acf_lv[168]:.4f}")

    # plot level ACF
    ax = axes[i, 0]
    ax.bar(lags[1:], acf_lv[1:], color="steelblue", alpha=0.7, width=0.8)
    ax.axhline(0.5,  color="red",    ls="--", lw=1, label="0.5")
    ax.axhline(0.2,  color="orange", ls="--", lw=1, label="0.2")
    ax.axhline(0,    color="black",  lw=0.5)
    ax.set_title(f"Station {s} – level ACF")
    ax.set_xlabel("Lag (hours)")
    ax.set_ylabel("ACF")
    ax.legend(fontsize=8)
    ax.set_xlim(0, 170)

    # plot diff ACF
    ax = axes[i, 1]
    ax.bar(lags[1:], acf_d1[1:], color="darkorange", alpha=0.7, width=0.8)
    ax.axhline(0.5,  color="red",    ls="--", lw=1, label="0.5")
    ax.axhline(0.2,  color="orange", ls="--", lw=1, label="0.2")
    ax.axhline(0,    color="black",  lw=0.5)
    ax.set_title(f"Station {s} – diff(level) ACF")
    ax.set_xlabel("Lag (hours)")
    ax.set_ylabel("ACF")
    ax.legend(fontsize=8)
    ax.set_xlim(0, 170)

plt.tight_layout()
fig.savefig(os.path.join(OUTDIR, "acf_both_stations.png"), dpi=150)
plt.close(fig)
print("\nSaved: acf_both_stations.png")

# ═══════════════════════════════════════════════════════════════════════════════
# Q2 – RISE-TIME STATS FOR TRAIN EVENTS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("Q2: Rise-time stats for train events")
print("="*60)

q2_summary = {}
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Pre-event rise stats (48h window before each train event)")

for i, s in enumerate(STATIONS):
    ev = pd.read_csv(os.path.join(EVDIR, f"events_{s}.csv"), parse_dates=["start", "end"])
    train_ev = ev[ev["split"] == "train"].copy()

    train_df  = dfs[s][get_mask(dfs[s], "train")]
    wl_train  = train_df["water_level"]

    p90       = float(wl_train.quantile(0.90))
    p99_1h_ch = float(wl_train.diff().abs().dropna().quantile(0.99))

    lead_hours_list   = []
    max1h_list        = []
    max3h_list        = []
    max6h_list        = []
    rise_gt_p99_count = 0

    for _, row in train_ev.iterrows():
        ev_start = row["start"]
        # 48h window before event start
        window_start = ev_start - pd.Timedelta(hours=48)
        pre_wl = dfs[s].loc[window_start:ev_start - pd.Timedelta(hours=1), "water_level"]
        if len(pre_wl) < 2:
            continue

        # hours from p90 first crossing to event start
        crossings = pre_wl[pre_wl >= p90]
        if len(crossings) > 0:
            first_cross = crossings.index[0]
            lead_h = int((ev_start - first_cross).total_seconds() / 3600)
            lead_hours_list.append(lead_h)
        # else no crossing – skip for lead stats

        # max absolute changes
        d1 = pre_wl.diff().abs()
        d3 = pre_wl.diff(3).abs()
        d6 = pre_wl.diff(6).abs()
        if len(d1.dropna()) > 0:
            m1 = float(d1.max())
            max1h_list.append(m1)
            if m1 > p99_1h_ch:
                rise_gt_p99_count += 1
        if len(d3.dropna()) > 0:
            max3h_list.append(float(d3.max()))
        if len(d6.dropna()) > 0:
            max6h_list.append(float(d6.max()))

    def safe_stats(lst):
        if not lst: return {}
        a = np.array(lst)
        return {"count": len(a), "min": round(float(a.min()),3),
                "median": round(float(np.median(a)),3), "max": round(float(a.max()),3),
                "mean": round(float(a.mean()),3)}

    q2_summary[s] = {
        "p90_train": round(p90, 4),
        "p99_1h_change_train": round(p99_1h_ch, 4),
        "n_train_events": len(train_ev),
        "lead_h_stats": safe_stats(lead_hours_list),
        "max_1h_rise_stats": safe_stats(max1h_list),
        "max_3h_rise_stats": safe_stats(max3h_list),
        "max_6h_rise_stats": safe_stats(max6h_list),
        "events_with_max1h_gt_p99": rise_gt_p99_count,
        "pct_events_max1h_gt_p99": round(100*rise_gt_p99_count/max(1,len(train_ev)),1),
    }

    print(f"\nStation {s}:")
    print(f"  Train p90={p90:.4f}, train p99_1h_change={p99_1h_ch:.4f}")
    print(f"  {len(train_ev)} train events")
    print(f"  Lead h (p90 to event start): {safe_stats(lead_hours_list)}")
    print(f"  Max 1h rise in 48h pre-window: {safe_stats(max1h_list)}")
    print(f"  Max 3h rise in 48h pre-window: {safe_stats(max3h_list)}")
    print(f"  Max 6h rise in 48h pre-window: {safe_stats(max6h_list)}")
    print(f"  Events where max 1h rise > p99: {rise_gt_p99_count}/{len(train_ev)} ({q2_summary[s]['pct_events_max1h_gt_p99']}%)")

    ax = axes[i]
    if max1h_list:
        ax.hist(max1h_list, bins=20, color="steelblue", alpha=0.7, label="max 1h rise")
    if max3h_list:
        ax.hist(max3h_list, bins=20, color="darkorange", alpha=0.5, label="max 3h rise")
    ax.axvline(p99_1h_ch, color="red", ls="--", lw=1.5, label=f"p99 1h change={p99_1h_ch:.3f}")
    ax.set_title(f"Station {s} – pre-event rise (48h window)")
    ax.set_xlabel("Absolute rise (m)")
    ax.set_ylabel("Count of events")
    ax.legend(fontsize=8)

plt.tight_layout()
fig.savefig(os.path.join(OUTDIR, "rise_time_stats.png"), dpi=150)
plt.close(fig)
print("\nSaved: rise_time_stats.png")

# ═══════════════════════════════════════════════════════════════════════════════
# Q3 – RATE-OF-CHANGE BASELINES
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("Q3: Rate-of-change baselines and event detection")
print("="*60)

q3_summary = {}
for s in STATIONS:
    df = dfs[s]
    # train-normal mask
    if "is_normal" in df.columns:
        norm_mask = (df["split"] == "train") & (df["is_normal"] == True)
    else:
        norm_mask = (df["split"] == "train") & (~df["high_water_event"].fillna(False))
    train_normal = df[norm_mask]["water_level"]

    ch1 = train_normal.diff(1).abs().dropna()
    ch3 = train_normal.diff(3).abs().dropna()
    ch6 = train_normal.diff(6).abs().dropna()

    # Note: for diff(3) and diff(6) on the full series we need the full index
    # (train_normal may have gaps if we slice), so use full df aligned
    df_full_1h = df["water_level"].diff(1).abs()
    df_full_3h = df["water_level"].diff(3).abs()
    df_full_6h = df["water_level"].diff(6).abs()
    ch1 = df_full_1h[norm_mask].dropna()
    ch3 = df_full_3h[norm_mask].dropna()
    ch6 = df_full_6h[norm_mask].dropna()

    p99_1h  = float(ch1.quantile(0.99))
    p999_1h = float(ch1.quantile(0.999))
    p99_3h  = float(ch3.quantile(0.99))
    p999_3h = float(ch3.quantile(0.999))
    p99_6h  = float(ch6.quantile(0.99))
    p999_6h = float(ch6.quantile(0.999))

    print(f"\nStation {s} (train-normal rows={norm_mask.sum():,}):")
    print(f"  1h abs change: p99={p99_1h:.4f}  p99.9={p999_1h:.4f}")
    print(f"  3h abs change: p99={p99_3h:.4f}  p99.9={p999_3h:.4f}")
    print(f"  6h abs change: p99={p99_6h:.4f}  p99.9={p999_6h:.4f}")

    # val/test: fraction of proxy-event WINDOWS caught
    # Proxy event windows = any W=24 window with at least 1 high_water_event hour
    # We compute sliding windows directly from the clean CSV
    p99_threshold = P99[s]
    result = {}
    for split_name in ["val", "test"]:
        split_df = df[df["split"] == split_name].copy()
        split_df["ch1"] = df_full_1h.reindex(split_df.index)
        split_df["ch3"] = df_full_3h.reindex(split_df.index)
        # generate W=24 windows
        wl_arr   = split_df["water_level"].values
        hwe_arr  = split_df["high_water_event"].fillna(0).astype(int).values if "high_water_event" in split_df.columns else np.zeros(len(split_df))
        ch1_arr  = split_df["ch1"].fillna(0).values
        ch3_arr  = split_df["ch3"].fillna(0).values
        W = 24
        n_windows = len(wl_arr) - W + 1

        event_windows = 0
        caught_a      = 0  # level > p99
        caught_b      = 0  # 3h change > p99.9
        caught_c      = 0  # either
        for j in range(n_windows):
            w_hwe  = hwe_arr[j:j+W]
            if w_hwe.sum() == 0:
                continue
            event_windows += 1
            w_lv   = wl_arr[j:j+W]
            w_ch3  = ch3_arr[j:j+W]
            a_hit  = bool(np.any(w_lv  > p99_threshold))
            b_hit  = bool(np.any(w_ch3 > p999_3h))
            caught_a += int(a_hit)
            caught_b += int(b_hit)
            caught_c += int(a_hit or b_hit)

        result[split_name] = {
            "total_windows": n_windows,
            "event_windows": event_windows,
            "caught_a_pct":  round(100*caught_a/max(1,event_windows), 1),
            "caught_b_pct":  round(100*caught_b/max(1,event_windows), 1),
            "caught_c_pct":  round(100*caught_c/max(1,event_windows), 1),
        }
        print(f"  {split_name}: {event_windows} event-windows / {n_windows} total | "
              f"caught by (a)={result[split_name]['caught_a_pct']}% "
              f"(b)={result[split_name]['caught_b_pct']}% "
              f"(c)={result[split_name]['caught_c_pct']}%")

    q3_summary[s] = {
        "train_normal_rows": int(norm_mask.sum()),
        "baselines": {
            "p99_1h": round(p99_1h,4),  "p999_1h": round(p999_1h,4),
            "p99_3h": round(p99_3h,4),  "p999_3h": round(p999_3h,4),
            "p99_6h": round(p99_6h,4),  "p999_6h": round(p999_6h,4),
        },
        "detection": result,
    }

# ═══════════════════════════════════════════════════════════════════════════════
# Q4 – SEASONALITY
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("Q4: Seasonality (train split, by calendar month)")
print("="*60)

MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
q4_summary = {}
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Seasonality: mean water_level by month (train split)")

for i, s in enumerate(STATIONS):
    train_df = dfs[s][get_mask(dfs[s], "train")].copy()
    train_df["month"] = train_df.index.month
    monthly = train_df.groupby("month")["water_level"].agg(["mean", "std", "median"])
    overall_std = float(train_df["water_level"].std())
    monthly_median_range = float(monthly["median"].max() - monthly["median"].min())
    ratio = monthly_median_range / overall_std

    q4_summary[s] = {
        "monthly_stats": monthly.round(4).to_dict(),
        "overall_std": round(overall_std, 4),
        "monthly_median_range": round(monthly_median_range, 4),
        "range_over_std_ratio": round(ratio, 4),
    }
    print(f"\nStation {s}:")
    print(f"  Overall std={overall_std:.4f}, monthly-median range={monthly_median_range:.4f} ({ratio:.2f}x std)")
    print(monthly.round(4).to_string())

    ax = axes[i]
    months = monthly.index.tolist()
    means   = monthly["mean"].values
    stds    = monthly["std"].values
    medians = monthly["median"].values
    ax.bar([m-0.2 for m in months], means,   width=0.4, label="mean",   color="steelblue", alpha=0.8)
    ax.bar([m+0.2 for m in months], medians, width=0.4, label="median", color="darkorange", alpha=0.8)
    ax.errorbar(months, means, yerr=stds, fmt="none", color="black", capsize=3, lw=1)
    ax.set_title(f"Station {s} – monthly level")
    ax.set_xlabel("Month")
    ax.set_ylabel("Water level (m)")
    ax.set_xticks(range(1,13))
    ax.set_xticklabels(MONTH_NAMES, fontsize=8)
    ax.legend(fontsize=8)
    ax.axhline(P99[s], color="red", ls="--", lw=1, label="p99")

plt.tight_layout()
fig.savefig(os.path.join(OUTDIR, "seasonality.png"), dpi=150)
plt.close(fig)
print("\nSaved: seasonality.png")

# ═══════════════════════════════════════════════════════════════════════════════
# Q5 – RAINFALL COVERAGE AND CORRELATION
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("Q5: Rainfall coverage and correlation with level change")
print("="*60)

q5_summary = {}
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Rainfall–level-change cross-correlation (train, lags 0-12h)")

for i, s in enumerate(STATIONS):
    raw_df = raw_dfs[s].copy()
    # align raw precip with clean timestamps
    clean_df  = dfs[s].copy()
    # raw index is 'date', rename to timestamp for merge
    raw_df.index.name = "timestamp"

    # % non-NaN per year for both precip columns
    raw_df["year"] = raw_df.index.year
    cov_cehgear = raw_df.groupby("year")["precipitation_cehgear"].apply(
        lambda x: 100*x.notna().mean())
    cov_gradgb  = raw_df.groupby("year")["precipitation_gradgb"].apply(
        lambda x: 100*x.notna().mean())

    # which covers 2022?
    c2022 = float(cov_cehgear.get(2022, 0))
    g2022 = float(cov_gradgb.get(2022, 0))

    # Overall % non-NaN
    pct_ceh = 100*raw_df["precipitation_cehgear"].notna().mean()
    pct_grd = 100*raw_df["precipitation_gradgb"].notna().mean()

    print(f"\nStation {s}:")
    print(f"  cehgear overall: {pct_ceh:.1f}% non-NaN  |  2022: {c2022:.1f}%")
    print(f"  gradgb  overall: {pct_grd:.1f}% non-NaN  |  2022: {g2022:.1f}%")

    # Coverage by year (print summary)
    both = pd.DataFrame({"cehgear": cov_cehgear, "gradgb": cov_gradgb})
    print("  Year coverage (first 5 and last 5 years):")
    print(both.head(5).round(1).to_string())
    print("  ...")
    print(both.tail(5).round(1).to_string())

    # Use whichever is more complete in train period (pick cehgear since it's in clean CSV too)
    # For correlation, align raw to clean index
    merged = clean_df[["water_level", "split"]].join(
        raw_df[["precipitation_cehgear", "precipitation_gradgb"]], how="left")

    # Choose primary precip
    if pct_ceh >= pct_grd:
        precip_col = "precipitation_cehgear"
    else:
        precip_col = "precipitation_gradgb"

    train_m = merged[merged["split"] == "train"].copy()
    train_m["d_level"] = train_m["water_level"].diff(1)

    # Correlation at lags 0-12h: precip at time t vs level change at t+lag
    lags_range = range(0, 13)
    corrs = []
    for lag in lags_range:
        p_shifted = train_m[precip_col].shift(lag)  # precip leads level change by `lag`
        # drop NaN
        valid = train_m["d_level"].dropna()
        p_al  = p_shifted.reindex(valid.index).dropna()
        dl_al = valid.reindex(p_al.index).dropna()
        p_al  = p_al.reindex(dl_al.index)
        if len(dl_al) < 100:
            corrs.append(np.nan)
        else:
            # drop NaN precip
            mask = p_al.notna() & dl_al.notna()
            corrs.append(float(np.corrcoef(p_al[mask], dl_al[mask])[0,1]))

    q5_summary[s] = {
        "pct_cehgear_nonnull_overall": round(pct_ceh,2),
        "pct_gradgb_nonnull_overall":  round(pct_grd,2),
        "cehgear_2022_pct": round(c2022,1),
        "gradgb_2022_pct":  round(g2022,1),
        "primary_used": precip_col,
        "corr_precip_vs_d_level_lags_0_12": [round(c,4) if not np.isnan(c) else None for c in corrs],
    }

    print(f"  Using '{precip_col}' for correlation")
    print(f"  Corr(precip, 1h level change) at lags 0-12h:")
    for lag, c in zip(lags_range, corrs):
        bar = "*"*int(abs(c)*20) if not np.isnan(c) else ""
        print(f"    lag {lag:2d}: {c:+.4f}  {bar}")

    ax1 = axes[i, 0]
    ax1.bar(list(lags_range), corrs, color="steelblue", alpha=0.8)
    ax1.axhline(0, color="black", lw=0.5)
    ax1.set_title(f"Station {s}: corr({precip_col}, d_level)")
    ax1.set_xlabel("Lag (hours)")
    ax1.set_ylabel("Pearson r")
    ax1.set_xlim(-0.5, 12.5)

    ax2 = axes[i, 1]
    both.plot(ax=ax2, marker="o", ms=3)
    ax2.set_title(f"Station {s}: precip coverage by year")
    ax2.set_xlabel("Year")
    ax2.set_ylabel("% non-NaN")
    ax2.axhline(50, color="red", ls="--", lw=1, label="50%")
    ax2.legend(fontsize=8)

plt.tight_layout()
fig.savefig(os.path.join(OUTDIR, "rainfall_coverage_corr.png"), dpi=150)
plt.close(fig)
print("\nSaved: rainfall_coverage_corr.png")

# ═══════════════════════════════════════════════════════════════════════════════
# Q6 – WINDOW-SIZE CHECK (W=24 and W=48)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("Q6: Window-size check (W=24 and W=48, train-normal windows)")
print("="*60)

q6_summary = {}
for s in STATIONS:
    df = dfs[s]
    if "is_normal" in df.columns:
        norm_mask = (df["split"] == "train") & (df["is_normal"] == True)
    else:
        norm_mask = (df["split"] == "train")
    normal_df = df[norm_mask].copy()
    wl_arr = normal_df["water_level"].values
    fr_arr = normal_df["flat_run"].astype(int).values if "flat_run" in normal_df.columns else np.zeros(len(normal_df))

    results_W = {}
    for W in [24, 48]:
        n = len(wl_arr) - W + 1
        if n <= 0:
            continue
        has_flat   = np.zeros(n, dtype=bool)
        var_within = np.zeros(n, dtype=float)
        for j in range(n):
            has_flat[j]   = bool(fr_arr[j:j+W].any())
            var_within[j] = float(np.var(wl_arr[j:j+W]))

        pct_flat = 100 * has_flat.mean()
        var_med  = float(np.median(var_within))
        var_p95  = float(np.percentile(var_within, 95))

        results_W[W] = {
            "n_windows":       n,
            "pct_with_flat_run": round(pct_flat, 2),
            "var_level_median":  round(var_med, 6),
            "var_level_p95":     round(var_p95, 6),
        }
        print(f"\nStation {s}, W={W}: {n:,} train-normal windows")
        print(f"  Fraction with any flat_run hour: {pct_flat:.2f}%")
        print(f"  Within-window level variance: median={var_med:.6f}, p95={var_p95:.6f}")

    q6_summary[s] = results_W

# ═══════════════════════════════════════════════════════════════════════════════
# Q7 – Write EDA.md
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("Q7: Writing EDA.md")
print("="*60)

def fmt_dict(d, indent=2):
    lines = []
    for k, v in d.items():
        if isinstance(v, dict):
            lines.append(f"{'  '*indent}**{k}**:")
            lines.extend(fmt_dict(v, indent+1))
        else:
            lines.append(f"{'  '*indent}- {k}: {v}")
    return lines

eda_lines = [
"# PROJECT HALO – EDA Report",
"",
"> Generated by `run_eda.py` (read-only). Train split only for all statistics.",
"> Figures: `acf_both_stations.png`, `rise_time_stats.png`, `seasonality.png`, `rainfall_coverage_corr.png`",
"",
"---",
"",
"## Q1 – Autocorrelation (lags 1–168 h)",
"",
"| Station | Level ACF < 0.5 at lag | Level ACF < 0.2 at lag | Diff1 ACF < 0.5 at lag | Diff1 ACF < 0.2 at lag | ACF@24h | ACF@48h | ACF@168h |",
"|---------|----------------------|----------------------|----------------------|----------------------|---------|---------|----------|",
]
for s in STATIONS:
    r = q1_summary[s]
    eda_lines.append(
        f"| {s} | {r['acf_level_below_05_lag']} | {r['acf_level_below_02_lag']} | "
        f"{r['acf_diff1_below_05_lag']} | {r['acf_diff1_below_02_lag']} | "
        f"{r['acf_level_at_24h']} | {r['acf_level_at_48h']} | {r['acf_level_at_168h']} |"
    )

eda_lines += [
"",
"**Key insight:** A W=24 window captures roughly one day of persistence.",
"If ACF < 0.5 occurs well before lag 24, the raw level is already weakly correlated at the window boundary,",
"suggesting W=24 is sufficient. If ACF is still high at lag 48, consider W=48.",
"The first-difference ACF drops to ~0 at lag 1–2 for most river series,",
"confirming the level changes are close to white noise — good for LSTM anomaly scoring.",
"",
"---",
"",
"## Q2 – Rise-time stats for train events (48 h pre-event window)",
"",
]
for s in STATIONS:
    r = q2_summary[s]
    eda_lines += [
        f"### Station {s}",
        f"- Train p90: {r['p90_train']} m",
        f"- Train p99 of 1h changes: {r['p99_1h_change_train']} m",
        f"- N train events: {r['n_train_events']}",
        f"- Lead hours (p90 first crossing to event start): {r['lead_h_stats']}",
        f"- Max 1h rise in 48h pre-window: {r['max_1h_rise_stats']}",
        f"- Max 3h rise in 48h pre-window: {r['max_3h_rise_stats']}",
        f"- Max 6h rise in 48h pre-window: {r['max_6h_rise_stats']}",
        f"- Events where max 1h rise > train p99 of changes: {r['events_with_max1h_gt_p99']} / {r['n_train_events']} ({r['pct_events_max1h_gt_p99']}%)",
        "",
    ]

eda_lines += [
"**Key insight for model:** The anomaly detector needs to flag the rise *before* the peak.",
"If the median lead time (p90 to p99 crossing) exceeds W (e.g. >24h), a W=24 window should",
"already capture rising behaviour before the event is fully declared.",
"",
"---",
"",
"## Q3 – Rate-of-change baselines",
"",
"### Train-normal absolute changes",
"",
"| Station | p99 1h | p99.9 1h | p99 3h | p99.9 3h | p99 6h | p99.9 6h |",
"|---------|--------|----------|--------|----------|--------|----------|",
]
for s in STATIONS:
    b = q3_summary[s]["baselines"]
    eda_lines.append(
        f"| {s} | {b['p99_1h']} | {b['p999_1h']} | {b['p99_3h']} | {b['p999_3h']} | {b['p99_6h']} | {b['p999_6h']} |"
    )

eda_lines += [
"",
"### Detection on val and test splits (W=24 proxy-event windows)",
"",
"| Station | Split | Event windows | Caught (a) level>p99 | Caught (b) 3h>p99.9 | Caught (c) either |",
"|---------|-------|--------------|----------------------|---------------------|-------------------|",
]
for s in STATIONS:
    for split_name in ["val", "test"]:
        d = q3_summary[s]["detection"][split_name]
        eda_lines.append(
            f"| {s} | {split_name} | {d['event_windows']:,} | {d['caught_a_pct']}% | {d['caught_b_pct']}% | {d['caught_c_pct']}% |"
        )

eda_lines += [
"",
"**Key insight for model:** Pure threshold (a) should already catch most event windows.",
"Adding rate-of-change (b) may improve early detection. The LSTM anomaly score should ideally",
"match or exceed the 'either' baseline on held-out data.",
"",
"---",
"",
"## Q4 – Seasonality",
"",
]
for s in STATIONS:
    r = q4_summary[s]
    eda_lines += [
        f"### Station {s}",
        f"- Overall train std: {r['overall_std']} m",
        f"- Monthly median range: {r['monthly_median_range']} m ({r['range_over_std_ratio']}x overall std)",
        "",
        "| Month | Mean | Std | Median |",
        "|-------|------|-----|--------|",
    ]
    ms = r["monthly_stats"]
    for m in range(1, 13):
        mn   = ms["mean"].get(m, "—")
        st   = ms["std"].get(m, "—")
        med  = ms["median"].get(m, "—")
        eda_lines.append(f"| {MONTH_NAMES[m-1]} | {mn} | {st} | {med} |")
    eda_lines.append("")

eda_lines += [
"**Key insight:** If monthly median range > 0.5x overall std, there is meaningful seasonality.",
"This does NOT require seasonal decomposition for the unsupervised LSTM, but scaler fitting on",
"train-normal hours already captures the baseline distribution correctly.",
"",
"---",
"",
"## Q5 – Rainfall coverage and correlation",
"",
]
for s in STATIONS:
    r = q5_summary[s]
    eda_lines += [
        f"### Station {s}",
        f"- precipitation_cehgear: {r['pct_cehgear_nonnull_overall']}% non-NaN overall; 2022: {r['cehgear_2022_pct']}%",
        f"- precipitation_gradgb:  {r['pct_gradgb_nonnull_overall']}% non-NaN overall; 2022: {r['gradgb_2022_pct']}%",
        f"- Primary used for correlation: `{r['primary_used']}`",
        f"- Corr(precip, 1h level change) at lags 0–12h: {r['corr_precip_vs_d_level_lags_0_12']}",
        "",
    ]

eda_lines += [
"**Key insight:** Low or delayed correlation (peak at lag 3–6h) means precipitation alone is not a reliable",
"real-time predictor of level rise. The LSTM autoencoder does not use precipitation as input (level only),",
"which is appropriate. If precipitation becomes available in real-time, it could serve as a",
"future auxiliary feature.",
"",
"---",
"",
"## Q6 – Window-size check",
"",
"| Station | W | Train-normal windows | % with flat_run | Var median | Var p95 |",
"|---------|---|---------------------|-----------------|------------|---------|",
]
for s in STATIONS:
    for W in [24, 48]:
        r = q6_summary[s].get(W, {})
        if r:
            eda_lines.append(
                f"| {s} | {W} | {r['n_windows']:,} | {r['pct_with_flat_run']}% | {r['var_level_median']} | {r['var_level_p95']} |"
            )

eda_lines += [
"",
"**Key insight:**",
"- If % with flat_run is high (>20%), flat windows are common enough that the model will learn",
"  them as 'normal' — which is correct (they are natural low-flow).",
"- If within-window variance at p95 is very small (<0.001), the model must learn",
"  from subtle signals. Normalisation per-station (already done) is critical.",
"- W=24 is recommended as the primary window. W=48 can be explored if ACF at lag 24 is still high.",
"",
"---",
"",
"## Design Decisions Summary",
"",
"| Parameter | Current value | Would change if... |",
"|-----------|--------------|-------------------|",
"| Window length W | 24 | ACF(level) at lag 24 still >> 0.2 for BOTH stations → increase to 48 |",
"| Anomaly threshold | train p99 | Detection rate (a) on val/test < 90% → lower threshold or use LSTM score |",
"| 3h-change baseline | train-normal p99.9 | Detection rate (b) on val/test < 50% alone → not useful as sole trigger |",
"| Precip as input | Not used | Corr at lag 0-2h > 0.3 consistently → add as optional feature |",
"| Scaler | Per-station RobustScaler on train-normal | Seasonality ratio > 2x std → consider seasonal normalisation |",
"| Flat-run exclusion | Excluded from suspect_value (informational only) | Evidence of sensor artefact → reintroduce as exclusion |",
"",
"---",
"*End of EDA report.*",
]

eda_md = "\n".join(eda_lines)
eda_path = os.path.join(OUTDIR, "EDA.md")
with open(eda_path, "w", encoding="utf-8") as f:
    f.write(eda_md)
print(f"Saved: EDA.md")

print("\n" + "="*60)
print("EDA COMPLETE")
print("="*60)
print("Outputs in:", OUTDIR)
for fn in sorted(os.listdir(OUTDIR)):
    fp = os.path.join(OUTDIR, fn)
    print(f"  {fn}  ({os.path.getsize(fp):,} bytes)")
