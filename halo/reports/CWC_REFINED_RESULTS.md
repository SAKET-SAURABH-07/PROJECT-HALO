# PROJECT HALO — CWC (India) Final Evaluation Results & Sensitivity Analysis

> [!WARNING]
> **Proxy Label Disclaimer:** All `high_water_event` labels used in this evaluation are **stage-based statistical proxies** derived from each station's own **99th percentile** of usable hourly gauge height (`water_level`). They are **NOT** official CWC / Government of India flood danger or warning labels. Metrics quantify the model's ability to separate statistically extreme river stages from normal hydrological regimes.

**Primary configuration:** `mad_floor = 0.15 m` (Hampel filter). The `0.05 m` floor is a sensitivity check only (§6).

---

## 1. Headline Summary — All 7 Natural River Stations (`mad_floor = 0.15 m`)

Headline stations: **Adityapur, Ghatsila, Muri, Gopiballavpur, Jamshedpur, Jamsholaghat, Rajghat**.

> [!IMPORTANT]
> **Mode A — True Zero-Shot:** CAMELS τ = 0.0023615 is fully frozen (zero leakage).  
> **Mode A — Local τ:** threshold calibrated on the same CWC evaluation data — see §7 for leakage note.  
> **Mode B:** fine-tuned on 2021–2023, threshold calibrated on 2024 val (no 2025 leakage).

| Regime | Scope | Macro AUROC | Macro AUPRC | Macro Recall | Macro FAR | Notes |
|---|---|---:|---:|---:|---:|---|
| **Mode A — True Zero-Shot** (CAMELS τ = 0.0023615) | Full record | 0.9282 | 0.4682 | 67.1% | 10.3% | Zero leakage |
| **Mode A — Local τ** | Full record | 0.9282 | 0.4682 | 39.9% | 1.0% | Threshold leakage on eval data |
| **Mode A — True Zero-Shot** | 2025 test | 0.9395 | 0.7367 | 69.6% | 8.8% | Zero leakage |
| **Mode A — Local τ** | 2025 test | 0.9395 | 0.7367 | 39.4% | 0.6% | Threshold leakage on eval data |
| **Mode B — Fine-Tuned** (2024 val τ) | 2025 test | **0.9783** | **0.8269** | **66.2%** | **1.0%** | Primary Mode B result |

**6 stations excl. Gopiballavpur** (baseline drift; kept in headline but sensitivity shown in §2):

| Regime | Scope | Macro AUROC | Macro AUPRC | Macro Recall | Macro FAR |
|---|---|---:|---:|---:|---:|
| **Mode A — True Zero-Shot** | 2025 test | **0.9443** | 0.7619 | 76.8% | 10.3% |
| **Mode A — Local τ** | 2025 test | 0.9443 | 0.7619 | 41.7% | 0.7% |
| **Mode B — Fine-Tuned** | 2025 test | **0.9876** | **0.8905** | **73.7%** | **1.2%** |

Source: [cwc_headline_015_per_station.csv](file:///F:/MINOR%20PROJECT/halo/reports/cwc_headline_015_per_station.csv), [cwc_headline_015_agg.csv](file:///F:/MINOR%20PROJECT/halo/reports/cwc_headline_015_agg.csv).

---

## 2. Per-Station Results — 2025 Test Slice (`mad_floor = 0.15 m`)

| Station | Win (2025) | Events | A ZS AUROC | A ZS Recall / FAR | A Local τ | A Local Recall / FAR | B AUROC | B AUPRC | B τ | B Recall / FAR | Notes |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|---|---|
| **Adityapur** | 3,076 | 222 | 0.9892 | 94.1% / 5.1% | 0.041483 | 35.6% / 0.0% | **0.9974** | **0.9697** | 0.018270 | 72.5% / 0.1% | Headline |
| **Ghatsila** | 3,079 | 217 | 0.7615 | 65.0% / 28.6% | 0.015008 | 11.1% / 1.9% | **0.9697** | **0.8237** | 0.022183 | 70.5% / 2.2% | Headline |
| **Muri** | 3,079 | 291 | 0.9723 | 89.7% / 7.8% | 0.017866 | 28.2% / 0.1% | 0.9753 | 0.8374 | **0.139247** | **29.2% / 0.0%** | High B τ: 2024-08-02 dropout (see §3) |
| **Gopiballavpur** | 3,079 | 202 | 0.9105 | 26.7% / 0.1% | 0.002591 | 25.7% / 0.1% | 0.9219 | 0.4448 | 0.082200 | 21.3% / 0.0% | **Baseline drift (cause unverified)** (see §4) |
| **Jamshedpur** | 3,079 | 174 | 0.9791 | 94.3% / 8.5% | 0.015817 | 55.2% / 0.1% | **0.9937** | **0.9286** | 0.016474 | 79.3% / 0.5% | Headline |
| **Jamsholaghat** | 3,079 | 219 | **0.9993** | 100.0% / 11.8% | 0.012953 | 99.1% / 2.1% | 0.9991 | 0.9895 | 0.005748 | 100.0% / 4.2% | Headline |
| **Rajghat** | 3,079 | 221 | 0.9644 | 17.6% / 0.1% | 0.000757 | 20.8% / 0.1% | **0.9907** | **0.7942** | 0.000620 | 90.5% / 0.1% | Headline |
| **Macro (7)** | — | — | 0.9395 | 69.6% / 8.8% | — | 39.4% / 0.6% | **0.9783** | **0.8269** | — | **66.2% / 1.0%** | |
| **Macro (6, ex Gopi)** | — | — | 0.9443 | 76.8% / 10.3% | — | 41.7% / 0.7% | **0.9876** | **0.8905** | — | **73.7% / 1.2%** | |

Source: [cwc_mode_a_2025_results.csv](file:///F:/MINOR%20PROJECT/halo/reports/cwc_mode_a_2025_results.csv), [cwc_evaluation_results.csv](file:///F:/MINOR%20PROJECT/halo/reports/cwc_evaluation_results.csv).

---

## 3. Muri: Mode B Threshold Recalibration (Dropout Masked from Calibration Set)

**Problem:** The validation calibration window (p99 of normal val windows) was dominated by 51 windows that overlap the `2024-08-02 16:00–19:00` telemetry dropout (`2.91 → 2.06 → 2.21 → 3.26 m`). With `mad_floor = 0.15 m`, the `6 × 0.15 = 0.90 m` cutoff is too wide to flag the `−0.85 m` dip; the dropout passes as normal data, pushes MSE to `0.139–0.192`, and inflates τ to `0.139247`.

**Method:** Data unchanged (`mad_floor = 0.15 m` clean CSV and checkpoint). The 51 calibration windows that **overlap** the dropout period are **masked out** of the p99 computation only. No retraining.

Source: [muri_threshold_recalibration.csv](file:///F:/MINOR%20PROJECT/halo/reports/muri_threshold_recalibration.csv).

| Regime | Normal Val Windows Used | τ | Recall (2025) | Normal FAR (2025) | AUROC | AUPRC |
|---|---:|---:|---:|---:|---:|---:|
| **Before** (all 2,736 normal val windows) | 2,736 | **0.139247** | 29.21% | 0.00% | 0.9753 | 0.8374 |
| **After** (2,685 windows; dropout period masked) | 2,685 | **0.017244** | **62.20%** | **0.86%** | 0.9753 | 0.8374 |
| Δ | −51 windows | −0.122003 | **+32.99 pp** | +0.86 pp | 0.0000 | 0.0000 |

> [!NOTE]
> AUROC and AUPRC are identical because they depend only on the ranking of test-window MSEs, not on the threshold. The recalibrated τ (`0.017244`) is consistent with other headline stations (range `0.000620`–`0.022183`), confirming that the original τ was an artefact of the unmasked dropout rather than a genuine signal-difficulty issue.
>
> **This recalibration is NOT applied to the primary results in §1–§2** (which use the original `0.139247` as a faithful record of what the pipeline produces from unmodified data). It is reported here as a corrective reference showing what the threshold *should* be when the known bad calibration windows are excluded.

---

## 4. Forensics: Why Muri (τ = 0.1392) & Gopiballavpur (τ = 0.0822) Had 5–7× Higher Thresholds

Full 7-station validation diagnostics: [cwc_val_tau_diagnostics.csv](file:///F:/MINOR%20PROJECT/halo/reports/cwc_val_tau_diagnostics.csv).

1. **Muri (τ_val = 0.139247, yet p95 = 0.006745):**
   - All 28 top-1% validation normal windows straddle **one 2-hour telemetry dropout** on `2024-08-02` (`16:00 → 17:00 → 18:00 → 19:00`: `2.91 → 2.06 → 2.21 → 3.26 m`, cresting at `3.70 m < p99 = 4.30 m`).
   - Hampel MAD floor `0.15 m` → 6×MAD cutoff `0.90 m`; neighbouring points inflate local MAD so the dropout passes `outlier_mask`, `suspect_jump`, and `near_event` (`is_normal = 1`). Standardised by Muri's small train σ = 0.5036 m, the `+1.05 m/h` jump reaches `2.08 std/h`, pushing MSE to `0.139–0.192`.
   - **Fix:** mask those 51 calibration windows → τ = 0.017244, Recall +33 pp (§3).
2. **Gopiballavpur (τ_val = 0.082200) — *baseline drift (cause unverified)*:**
   - **99.9%** of top-1% validation error from Channel 0 (Stage Level).
   - Clean-segment **June median gauge height fell year-over-year**: `2.85 m (2021) → 1.84 m (2022) → 0.97 m (2023) → 0.48 m (2024)` (rising to `0.86 m` in 2025).
   - June–July 2024 dropped to `0.45–0.58 m` (z = −2.50 below 2021–2023 train mean `2.7054 m`), so > 5% of normal 2024 windows incur persistent level-offset MSE (`~0.080–0.084`). Labelled **"baseline drift (cause unverified)"** — the phenomenon persists under `mad_floor = 0.05 m`, ruling out outlier-filter artefact.

---

## 5. Mode A Full Record (2021–2025) — Reference Table (`mad_floor = 0.15 m`)

Source: [cwc_mode_a_fullrecord_results.csv](file:///F:/MINOR%20PROJECT/halo/reports/cwc_mode_a_fullrecord_results.csv).

| Station | Group | Windows | Events | AUROC | AUPRC | Local τ_p99 | Local Recall | Local Normal FAR | True ZS Recall (τ=0.0023615) | True ZS Normal FAR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Adityapur** | Headline | 17,325 | 443 | 0.9542 | 0.5604 | 0.041483 | 46.5% | 1.01% | 89.8% | 13.8% |
| **Ghatsila** | Headline | 16,803 | 426 | 0.8082 | 0.0983 | 0.015008 | 6.6% | 1.00% | 59.4% | 19.2% |
| **Muri** | Headline | 16,750 | 622 | 0.9325 | 0.3259 | 0.017866 | 24.4% | 1.01% | 92.0% | 18.0% |
| **Gopiballavpur** | Headline | 16,290 | 532 | 0.8777 | 0.2556 | 0.002591 | 19.9% | 1.00% | 21.2% | 1.1% |
| **Jamshedpur** | Headline | 15,898 | 398 | 0.9824 | 0.7867 | 0.015817 | 70.1% | 1.00% | 97.5% | 13.2% |
| **Jamsholaghat** | Headline | 15,571 | 419 | 0.9993 | 0.9799 | 0.012953 | 98.6% | 1.01% | 100.0% | 5.7% |
| **Rajghat** | Headline | 17,430 | 391 | 0.9434 | 0.2704 | 0.000757 | 13.0% | 1.00% | 10.0% | 0.9% |
| **Govindpur (NH5)** | Tidal | 17,404 | 456 | 0.5630 | 0.0969 | 0.102325 | 11.2% | 1.01% | 82.7% | 72.1% |
| **Balimundali** | Additional | 10,822 | 486 | 0.9475 | 0.5730 | 0.004718 | 42.4% | 1.00% | 69.3% | 4.1% |
| **Fekoghat** | Additional | 10,877 | 392 | 0.9913 | 0.8191 | 0.007997 | 71.2% | 1.01% | 94.6% | 2.6% |
| **Karkari Road Bridge** | Additional | 13,098 | 317 | 0.9124 | 0.2434 | 0.001483 | 30.6% | 1.00% | 25.2% | 0.8% |
| **Mathani Road Bridge** | Additional | 7,685 | 269 | 0.7559 | 0.1505 | 0.001380 | 11.2% | 1.01% | 7.8% | 0.7% |

---

## 6. Sensitivity: Hampel MAD Floor `0.15 m` → `0.05 m`

> [!CAUTION]
> **Peak-smoothing finding:** The `0.05 m` floor newly flags and interpolates **5 real flood-peak hours** across 2 stations. These are on rising limbs above each station's p95:
> - **Ghatsila 2025-08-23 05:00 & 06:00** — 8.56 m and 8.20 m (p95 = 7.00 m, below event threshold p99 = 9.00 m). No `high_water_event` label corruption, but the raw gauge signal is smoothed.
> - **Muri 2025-08-22 10:00–12:00** — 5.43, 5.24, 5.08 m (above p99 = 4.30 m; already `high_water_event = 1`). Interpolation does not change the event label, but smooths the peak amplitude.
>
> For these reasons **`mad_floor = 0.15 m` is the primary configuration.** The `0.05 m` results below are labelled sensitivity only.

Source: [cwc_flagged_peaks_audit.csv](file:///F:/MINOR%20PROJECT/halo/reports/cwc_flagged_peaks_audit.csv), [cwc_max_events_before_after.csv](file:///F:/MINOR%20PROJECT/halo/reports/cwc_max_events_before_after.csv), [cwc_headline_floor005_agg.csv](file:///F:/MINOR%20PROJECT/halo/reports/cwc_headline_floor005_agg.csv).

### 6a. Max Gauge Height & Event Count: Before vs. After `mad_floor = 0.05 m`

| Station | p95 (m) | p99 (m) | Max WL `0.15 m` | Max WL `0.05 m` | Δ Max | HWE Hours `0.15 m` | HWE Hours `0.05 m` | Δ HWE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Adityapur** | 5.54 | 8.00 | 13.60 | 13.60 | 0.00 | 177 | 176 | −1 |
| **Ghatsila** | 7.00 | 9.00 | 11.33 | 11.33 | 0.00 | 182 | 180 | **−2** ⚠ |
| **Muri** | 3.66 | 4.30 | 5.90 | 5.90 | 0.00 | 173 | 173 | 0 |
| **Gopiballavpur** | 4.84 | 6.12 | 7.60 | 7.60 | 0.00 | 169 | 169 | 0 |
| **Jamshedpur** | 8.54 | 11.10 | 14.36 | 14.36 | 0.00 | 183 | 183 | 0 |
| **Jamsholaghat** | 5.86 | 8.70 | 11.54 | 11.54 | 0.00 | 178 | 178 | 0 |
| **Rajghat** | 5.80 | 7.66 | 8.90 | 8.90 | 0.00 | 178 | 178 | 0 |

Maximum gauge heights are identical under both floors. Event-hour counts shift by ≤ 2 hours in Ghatsila and Adityapur.

### 6b. Sensitivity Headline Metrics: `0.15 m` (Primary) vs. `0.05 m` (Sensitivity), 2025 Scope

| Methodology | Station Set | Floor | Macro AUROC | Macro AUPRC | Macro Recall | Macro FAR |
|---|---|---|---:|---:|---:|---:|
| **Mode A — True ZS** | 7 stations | 0.15 m *(primary)* | 0.9395 | 0.7367 | 69.6% | 8.8% |
| **Mode A — True ZS** | 7 stations | 0.05 m *(sensitivity)* | 0.9361 | 0.7258 | 69.5% | 8.7% |
| **Mode A — Local τ** | 7 stations | 0.15 m *(primary)* | 0.9395 | 0.7367 | 39.4% | 0.6% |
| **Mode A — Local τ** | 7 stations | 0.05 m *(sensitivity)* | 0.9361 | 0.7258 | 38.6% | 0.7% |
| **Mode B — Fine-Tuned** | 7 stations | 0.15 m *(primary)* | **0.9783** | 0.8269 | 66.2% | 1.0% |
| **Mode B — Fine-Tuned** | 7 stations | 0.05 m *(sensitivity)* | **0.9783** | **0.8327** | **69.7%** | 1.1% |
| **Mode B — Fine-Tuned** | 6 (ex Gopi) | 0.15 m *(primary)* | 0.9876 | 0.8905 | 73.7% | 1.2% |
| **Mode B — Fine-Tuned** | 6 (ex Gopi) | 0.05 m *(sensitivity)* | **0.9887** | 0.9009 | 77.9% | 1.3% |

**Key takeaway:** Mode B Macro AUROC is identical (`0.9783`) under both floors. The only material change is Muri Mode B Recall (`29.21% → 64.60%`) under `0.05 m`, due to the 2024-08-02 dropout being caught. The `0.15 m` primary result instead uses the dropout-masked recalibration in §3 as the corrective reference.

### 6c. Station-Level Mode B Impact (`mad_floor: 0.15 m → 0.05 m`)

| Station | Outliers (0.15 → 0.05) | Mode B τ (0.15 → 0.05) | Mode B Recall (0.15 → 0.05) | Mode B Normal FAR | Mode B AUROC |
|---|---:|---|---|---|---|
| **Adityapur** | 5 → 25 | 0.018270 → 0.020053 | 72.52% → 70.59% | 0.11% → 0.11% | 0.9974 → 0.9956 |
| **Ghatsila** | 3 → 45 | 0.022183 → 0.022497 | 70.51% → 64.65% | 2.19% → 1.83% | 0.9697 → 0.9753 |
| **Muri** | 0 → 20 | **0.139247 → 0.016618** | **29.21% → 64.60%** | 0.00% → 0.93% | 0.9753 → 0.9755 |
| **Gopiballavpur** | 2 → 4 | 0.082200 → 0.085514 | 21.29% → 20.30% | 0.00% → 0.00% | 0.9219 → 0.9153 |
| **Jamshedpur** | 2 → 13 | 0.016474 → 0.015742 | 79.31% → 78.95% | 0.53% → 0.85% | 0.9937 → 0.9946 |
| **Jamsholaghat** | 0 → 7 | 0.005748 → 0.005573 | 100.00% → 100.00% | 4.16% → 4.12% | 0.9991 → 0.9991 |
| **Rajghat** | 0 → 6 | 0.000620 → 0.000639 | 90.50% → 88.69% | 0.14% → 0.14% | 0.9907 → 0.9923 |

---

## 7. `high_water_event` p99 Definition & Label Leakage Audit

1. **CWC rule:** In [preprocess_cwc.py](file:///F:/MINOR%20PROJECT/halo/scripts/preprocess_cwc.py), `p99_thr = np.percentile(clean_df['water_level'], 99.0)` is computed over each station's **full continuous-segment record (2021–2025)** (`split = 'test'`). By contrast, CAMELS-GB Station 10002 in [prepare_data.py](file:///F:/MINOR%20PROJECT/halo/scripts/prepare_data.py) used the **train split only**.

2. **Leakage summary:**
   - **Mode A — True Zero-Shot** (τ = 0.0023615): **No calibration leakage.** Model weights, scaler, and threshold are all frozen CAMELS artefacts; zero CWC data was seen during their derivation.
   - **Mode A — Local τ:** The local threshold (τ_local = p99 of normal-window MSEs) is **calibrated on the same CWC evaluation dataset (all years 2021–2025)**, constituting **threshold calibration leakage on the evaluation split**. The model weights and scaler remain frozen CAMELS artefacts; only the threshold is fitted to the CWC data being evaluated. This regime is an upper bound on what a locally tuned CAMELS model can achieve, not a leakage-free zero-shot result.
   - **Mode B:** Train scalers/weights (2021–2023) and validation τ (2024) have **no hard data leakage** from 2025. However, the binary proxy label threshold (p99) uses all years (2021–2025), so there is **soft proxy-label threshold leakage** on which 2025 hours cross the cutoff.

---

## 8. Non-Evaluated Stations Breakdown

Source: [cwc_non_evaluated_stations.csv](file:///F:/MINOR%20PROJECT/halo/reports/cwc_non_evaluated_stations.csv).

| Station | Group | Train Win (Evt) | Val Win (Evt) | Test Win (Evt) | Mode A AUROC | Reason Excluded from Mode B Headline |
|---|---|---:|---:|---:|---:|---|
| **Balimundali** | Additional | 10,822 (486) | 0 (0) | **0 (0)** | 0.9475 | **0 usable windows in 2024 & 2025** (no W=48 continuous segments) |
| **Fekoghat** | Additional | 10,877 (392) | 0 (0) | **0 (0)** | 0.9913 | **0 usable windows in 2024 & 2025** (no continuous hourly data after 2023) |
| **Karkari Road Bridge** | Additional | 7,251 (217) | 2,768 (100) | **3,079 (0)** | 0.9124 | **0 event windows in 2025 test split** (below full-record p99 = 11.2 m; AUROC undefined) |
| **Mathani Road Bridge** | Additional | 6,773 (130) | 127 (29) | **785 (110)** | 0.7559 | **Severely fragmented record** (127 val / 785 test windows; Mode B AUROC = 0.6208) |
| **Govindpur (NH5)** | Tidal | — | — | 3,079 (0) | 0.5630 | **Tidal contamination** (semi-diurnal M2 cycle; 0 events in 2025) |
| **Baripada, Chandanpur, Jeypore** | Excluded | — | — | — | — | **Excluded: datum issue** (persistent negative gauge heights) |
| **Chandil Dam, Galudih Barrage, Getalsud Reservoir, Rd.Bridge D/S of Chandil Dam** | Excluded | — | — | — | — | **Excluded: reservoir/dam structure** |

---

## 9. Dashboard Changes (`halo/app/`) & Terminal Commands

*(Note: `F:\MINOR PROJECT\halo` is not a git repository; changes documented from direct inspection.)*

- [replay.py](file:///F:/MINOR%20PROJECT/halo/app/replay.py): Added 8 `cwc_*` streams + `stream_meta` + `get_station_info()`; CAMELS streams untouched.
- [inference.py](file:///F:/MINOR%20PROJECT/halo/app/inference.py): Added `cwc_thresholds` + `load_stream_config(stream_name)` to load station scaler/checkpoint/τ and restore CAMELS on switchback.
- [main.py](file:///F:/MINOR%20PROJECT/halo/app/main.py): `/api/status` and `STATUS_UPDATE` return `station_name`, `river_name`, `basin_name`, `tau_p99`; both `/api/replay/control` and WebSocket `set_stream` switch config, prefill W−1 samples, and broadcast an immediate `TELEMETRY_FRAME`.
- [index.html](file:///F:/MINOR%20PROJECT/halo/app/templates/index.html) & [dashboard.js](file:///F:/MINOR%20PROJECT/halo/app/static/js/dashboard.js): Added CWC dropdown group, updated titles/τ on `STATUS_UPDATE`, and enabled dynamic hydrograph/gauge y-axis scaling strictly for `cwc_*` streams (CAMELS stays 0.0–2.6 m).

### Exact Run Commands (saved in [RUN_COMMANDS.md](file:///F:/MINOR%20PROJECT/halo/reports/RUN_COMMANDS.md))
```powershell
# 1. Start live FastAPI + WebSocket dashboard (open http://127.0.0.1:8000)
cd "F:\MINOR PROJECT\halo\app"
python -m uvicorn main:app --host 127.0.0.1 --port 8000

# 2. Run automated stream-switching check (CAMELS -> CWC -> CAMELS)
python -u "F:\MINOR PROJECT\halo\scripts\test_dashboard_fast.py"
```
