# PROJECT HALO — Current Project Report

**Hydrological Anomaly and Live Alert Observatory**
*State of the repository as inspected on 7 December 2026*

---

## 1. What this project is

Project HALO is an end-to-end system for detecting unusual behaviour in river-level
(hydrometric) time series. It has three connected parts:

1. **A data engineering pipeline** that turns raw government hydrometric CSVs into
   cleaned, quality-flagged, chronologically split, normalized sliding-window tensors.
2. **An unsupervised LSTM autoencoder** that learns what "normal" river behaviour looks
   like and flags anything it cannot reconstruct well.
3. **A live dashboard** (FastAPI + WebSocket) that replays river records hour by hour,
   runs real model inference on every frame, and shows alerts, reconstruction error,
   gauge readings, and injected fault demos.

The system has been built in two data domains:

| Domain | Source | Role |
|---|---|---|
| **UK (CAMELS-GB v2)** | UKCEH / EA / NRW / SEPA / BGS, stations 10002 and 10003 | Original development, training, and benchmark evaluation |
| **India (CWC)** | Central Water Commission manual hourly gauge data, 2021–2025 | Cross-domain transfer / generalization testing and dashboard demo streams |

> **Important label caveat:** There are **no official flood labels** anywhere in this
> project. Every "event" is a *statistical proxy*: hours where the river level exceeds
> that station's own **99th percentile** (p99). Metrics therefore measure separation of
> statistically extreme stage from normal stage — not verified flood damage or official
> warnings.

---

## 2. Repository at a glance

```
MINOR PROJECT/
├── camels_gb_v2_hydromet_hourly_timeseries_10002_19901001-20221001.csv   raw input (UK)
├── camels_gb_v2_hydromet_hourly_timeseries_10003_19901001-20221001.csv   raw input (UK)
├── camels_gb_v2_hydromet_hourly_timeseries_1001_19901001-20221001.csv    rejected input
├── camels_gb_v2_hydromet_hourly_timeseries_101002_19901001-20221001.csv  rejected input
├── PROJECT_HALO_Dashboard_Portable.zip                                   shareable dashboard bundle
└── halo/                                                                 main project
    ├── README.md                  quick orientation
    ├── DATA_SOURCE.md             dataset citation, licence (OGL), attribution
    ├── requirements.txt           Python dependencies
    ├── start_dashboard.sh / .bat  one-click launchers
    ├── configs/data_config.yaml   generated data manifest (splits, thresholds, scalers)
    ├── data/                      raw, clean, events, windows, replay, master CSV
    ├── checkpoints/               trained PyTorch weights + configs
    ├── scripts/                   pipeline, training, evaluation, and test scripts
    ├── reports/                   metrics, CSVs, figures, and written reports
    └── app/                       FastAPI backend, HTML template, CSS, JS
```

**Size/scale:** ~289 indexed project files, 7 test-style files, the master dataset is
~80 MB, the CAMELS clean CSVs are ~24 MB and ~23 MB each, and the Indian raw CSV is
~51 MB / 295,880 rows.

There is **no git repository** here: version history is not tracked. Several scripts
also hard-code the absolute path `F:\MINOR PROJECT\halo\...`, so they are tied to this
machine's folder layout.

---

## 3. The data, explained

### 3.1 UK source — CAMELS-GB v2

**Dataset:** *Catchment boundaries, daily and sub-daily hydrometeorological time series,
groundwater level time series and attributes for 671 catchments in Great Britain
(CAMELS-GB v2)*, Coxon et al., NERC EIDC, DOI `10.5285/9a46d428-958f-4ac1-86eb-94eee70c0955`.

- **Licence:** Open Government Licence (OGL). The mandatory attribution statement is in
  `DATA_SOURCE.md`.
- **Resolution:** hourly, 1 Oct 1990 09:00 UTC – 1 Oct 2022 08:00 UTC.
- **Unit of `level`:** metres above river bed (river stage). Timestamps are UTC. Each
  hourly value is the mean of the previous hour's four 15-minute readings.
- **Raw columns:** `date`, `precipitation_cehgear`, `precipitation_gradgb`,
  `discharge_spec`, `discharge_vol`, `discharge_flag`, `level`, `level_flag`.
- **Only `level` is used as a model feature.** Precipitation was investigated but not
  used (see §3.4). Discharge is not used.

**Station audit (original 4 files):**

| Station | Rows | Valid level | Verdict | Role |
|---|---:|---:|---|---|
| **10002** | 280,512 | 100.00% | Passed | Primary: training + in-domain evaluation |
| **10003** | 280,512 | 99.998% | Passed | Held-out generalization station |
| 1001 | 280,512 | 83.99% | Rejected (<95% rule) | Moved to `data/raw/excluded/` |
| 101002 | 280,512 | 0.00% | Rejected (all NaN) | Moved to `data/raw/excluded/` |

The 6 missing hours in station 10003 (1995-10-18) were linearly interpolated and marked
`was_filled`.

### 3.2 Data-quality decisions

- **Flat runs** (identical level for ≥6 consecutive hours) were investigated and found
  to be **natural low-flow plateaus**, not broken sensors: discharge still varied in
  ~87% of runs, 64% occurred in May–September, none occurred above the flood threshold,
  and run lengths decayed smoothly (no logger-like 24/48/72 h clustering). They are kept
  in training and only marked with an informational `flat_run` flag.
- **Suspect jumps** (hourly change > 5 × the p99.9 change) remove only 1 hour at station
  10002 (`2009-11-02 06:00`, inside a real flood event) and 0 at station 10003.
- **Split:** strictly chronological 60/20/20 — no shuffling and no k-fold, to avoid
  temporal leakage.

| Split | Period | Hours (per station) |
|---|---|---:|
| Train | 1990-10-01 09:00 → 2009-12-13 03:00 | 168,307 |
| Validation | 2009-12-13 04:00 → 2016-05-07 17:00 | 56,102 |
| Test | 2016-05-07 18:00 → 2022-10-01 08:00 | 56,103 |

### 3.3 Proxy events and the "normal" mask

- High-water event = `level > p99 of the train split`.
  - Station 10002: p99 = **1.297 m** (train p75 = 0.645 m).
  - Station 10003: p99 = **1.978 m** (train p75 = 1.126 m).
- Excursions separated by ≤ 24 h are merged into one event (multi-peak storms).
- The **24 hours before every event** are marked `near_event`; this stops the model from
  learning the storm rising limb as "normal".
- Normal hour = not in an event, not in a lead-up buffer, not a suspect jump.

Training window counts (W=24, stride 1) per station:

| Station | Total train windows | Kept normal | Removed by events | Removed by lead-up |
|---|---:|---:|---:|---:|
| 10002 | 168,284 | 163,765 | 3,079 | 1,440 |
| 10003 | 168,284 | 163,872 | 3,064 | 1,348 |

### 3.4 EDA findings that shaped the design

The read-only EDA (`reports/eda/EDA.md`) established:

- **Level is highly persistent:** ACF at 24 h = 0.86 (10002) / 0.88 (10003); still 0.74 /
  0.80 at 48 h and >0.5 even at 168 h. This motivated 48-hour windows.
- **Flood rise is gradual:** median lead time from p90 to p99 is ~29 h (10002) and ~27 h
  (10003), so a 24–48 h window can see the rise before the peak.
- **A simple level threshold already catches 100% of proxy-event windows**, but it cannot
  catch sensor faults or sub-threshold anomalies. Rate-of-change alone catches only
  ~24–43%, and misses sustained high water. This is the gap the autoencoder fills.
- **Strong seasonality:** monthly median range is 1.45× (10002) and 1.56× (10003) the
  overall standard deviation; a per-station StandardScaler handles it adequately.
- **Precipitation is not usable across the full record:** `precipitation_cehgear` stops in
  2017, `precipitation_gradgb` only starts around 2006. Rainfall–level correlation peaks
  at a 4–8 h lag (r ≈ 0.44–0.53). Hence precipitation is excluded and the model uses
  level + rate of change only.
- **W=48 wins:** 48-hour windows have ~4× the median within-window variance of 24-hour
  windows and give the model a fuller rise-and-recession shape.

### 3.5 Window tensors (the model's actual input)

All window files are `.npz` arrays in `data/windows/`. A window is built from two channels:

- **Channel 0:** water level, standardized as `(level − mean) / scale`.
- **Channel 1:** 1-hour rate of change, divided by the same scale.

Keys in every file: `X` `(N, W, 2)`, `y_window` (proxy label, evaluation only),
`end_timestamp`, `is_normal_window`, `has_jump`. Synthetic files add `anomaly_type` and
`magnitude`. Full schema: `data/windows/DATASET_SCHEMA.md`.

| Tensors | Station 10002 | Station 10003 |
|---|---:|---:|
| Train-normal W24 | 163,765 | 163,872 |
| Train-normal W48 | 162,346 | 162,553 |
| Validation W24 / W48 | 56,079 / 56,055 | 56,079 / 56,055 |
| Test W24 / W48 | 56,080 / 56,056 | 56,080 / 56,056 |

Scalers (StandardScaler, fitted on train-normal hours only):
`scaler_10002.pkl` (mean 0.5361 m, scale 0.1870 m),
`scaler_10003.pkl` (mean 0.9855 m, scale 0.2374 m).

**Synthetic benchmark sets** (seed 42, ~10% of test windows, injected only into verified
normal windows in the v2 hard sets):

- *Headline*: `spike`, `rapid_rise`, `level_shift`.
- *Hard*: `flatline` (sensor freeze), `flat_high`.

Each type has ~1,800–2,800 injected windows per station. The `_v2` hard-anomaly files are
the active evaluation versions; older hard files are marked superseded in the schema doc.

### 3.6 India source — CWC manual hourly data

`INDIAN DATASET TO BE TESTED/rwl_manual_hr_cwc_003_2021_2025.csv` contains 295,880 rows
of Central Water Commission manual hourly river water level for 2021–2025 across
Subarnarekha and Burhabalang basin stations. Columns include station metadata (state,
district, river, basin, latitude/longitude, zero-gauge datum) and
`River Water Level Manual Hourly (meter)`.

`scripts/preprocess_cwc.py` cleans each station (datum correction, duplicate removal,
Hampel outlier handling, segmenting, event derivation, scaling, checkpoints). The main
configuration uses a **Hampel MAD floor of 0.15 m**; 0.05 m exists only as a sensitivity
check.

**15 candidate stations were processed; 12 were evaluated:**

| Group | Stations |
|---|---|
| Headline (7) | Adityapur, Ghatsila, Muri, Gopiballavpur, Jamshedpur, Jamsholaghat, Rajghat |
| Tidal (1) | Govindpur (NH5 Road Bridge) — semi-diurnal tide dominates; poor detector fit |
| Additional (4) | Balimundali, Fekoghat, Karkari Road Bridge, Mathani Road Bridge |
| Excluded — datum issue | Baripada, Chandanpur, Jeypore (persistent negative gauge heights) |
| Excluded — reservoir/dam | Chandil Dam, Galudih Barrage, Getalsud Reservoir, Rd. Bridge D/S of Chandil Dam |

Unlike the UK stations, CWC p99 is computed over each station's **full 2021–2025 record**
(not train only), which is a soft label-threshold leakage acknowledged in
`reports/CWC_REFINED_RESULTS.md`.

---

## 4. The model

**Class:** `HALOLSTMAutoencoder` in `scripts/train_lstm_ae.py`.

```
Input (B, W, 2)
  → Encoder LSTM(64) → Dropout(0.1)
  → Encoder LSTM(latent=32) → final hidden state = latent vector (B, 32)
  → RepeatVector(W)
  → Decoder LSTM(32) → Decoder LSTM(64) → Linear(64 → 2)
  → Reconstruction (B, W, 2)
```

- **Loss:** mean squared error between input and reconstruction.
- **Optimizer:** Adam, lr 1e-3, cosine decay to 1e-5.
- **Training:** max 50 epochs, batch 128, early stopping (patience 7 for the main run),
  seed 42. Only normal training windows are used.
- **Anomaly score:** window MSE. The decision threshold **τ** is the p99 of reconstruction
  errors on *normal validation windows*.
- **Why an autoencoder:** floods are rare, labels are absent, and novel faults cannot be
  learned supervised. The model learns normal physics only; anything outside that manifold
  reconstructs badly.

### Checkpoints present

| Folder | What it is |
|---|---|
| `checkpoints/W48/` | **Main model** — W=48, latent 32, 2 channels |
| `checkpoints/W24/`, `W24_full/` | 24-hour window models (W24_full trained all 50 epochs) |
| `checkpoints/abl_level_only/` | Ablation: level-only input (1 channel) |
| `checkpoints/abl_latent16/`, `abl_latent64/` | Ablation: bottleneck capacity 16 / 64 |
| `checkpoints/cwc/` | 12 per-station fine-tuned CWC models (Mode B), MAD floor 0.15 m |
| `checkpoints/cwc_floor005/` | 7 fine-tuned models for the 0.05 m sensitivity check |

Each folder also stores `config.json` and `checkpoint_best.pt` / `checkpoint_latest.pt`;
training curves and logs are in `reports/`.

### UK results (CAMELS, Phase 2)

**Main W=48 model** (stopped at 50 epochs, best val loss **1.439 × 10⁻⁴**):

| Metric | Value |
|---|---|
| Calibrated τ (p99) | 0.0023615 |
| Clean-test false-positive rate | 1.12% |
| False alert episodes | ~5.0 per year |
| Proxy event recall (test) | **84.6%** (22 of 26 events) |
| Median lead time to peak | **13 h** |
| Synthetic headline AUROC (spike / rapid rise / level shift) | 1.000 / 1.000 / 1.000 |
| Synthetic hard AUROC (flatline / flat-high) | 0.666 / 0.945 |

**W=24 full model:** val loss 7.87 × 10⁻⁵, τ 0.0010942, event recall **92.3%**
(24/26), median lead time 20.5 h, headline mean AUROC 0.995, hard mean AUROC 0.863.

**Ablation comparison** (`reports/phase2/ablation_comparison_table.csv`):

| Model | Val loss | Headline AUROC | Hard AUROC | Event recall | Lead time |
|---|---:|---:|---:|---:|---:|
| W48 main | 1.439e-4 | 1.000 | 0.805 | 84.6% | 13.0 h |
| W24 full | 7.871e-5 | 0.995 | 0.863 | 92.3% | 20.5 h |
| Level-only (1 channel) | 3.176e-4 | 0.99998 | 0.623 | 84.6% | 18.0 h |
| Latent-16 | 2.104e-4 | 1.000 | 0.796 | 84.6% | 15.5 h |
| Latent-64 | 1.207e-4 | 1.000 | 0.814 | 88.5% | 15.0 h |

Interpretation: the rate-of-change channel matters most for the *hard* faults (0.805 vs
0.623 hard AUROC when it is removed). Headline injected anomalies are easy for every
variant; flatlines are the genuinely hard case. W24 and W48 trade recall/lead time against
each other rather than one clearly winning.

### CWC (India) transfer results

Two evaluation modes:

- **Mode A — true zero-shot:** the UK CAMELS model, scaler, and τ = 0.0023615 are used
  unchanged on Indian data. No Indian data influenced any artifact.
- **Mode A — local τ:** same frozen model, but the threshold is recalibrated on the CWC
  data being evaluated (threshold leakage, upper bound only).
- **Mode B — fine-tuned:** each station's model is fine-tuned on 2021–2023, τ is
  calibrated on 2024 normal windows, and 2025 is the held-out test slice.

**Headline 7-station macro metrics** (MAD floor 0.15 m):

| Regime | Scope | AUROC | AUPRC | Recall | Normal FAR |
|---|---|---:|---:|---:|---:|
| Mode A true zero-shot | Full 2021–2025 | 0.9282 | 0.4682 | 67.1% | 10.3% |
| Mode A true zero-shot | 2025 test | 0.9395 | 0.7367 | 69.6% | 8.8% |
| Mode A local τ | 2025 test | 0.9395 | 0.7367 | 39.4% | 0.6% |
| **Mode B fine-tuned** | **2025 test** | **0.9783** | **0.8269** | **66.2%** | **1.0%** |
| Mode B, excluding Gopiballavpur (6) | 2025 test | **0.9876** | **0.8905** | **73.7%** | **1.2%** |

Per-station 2025 Mode B highlights: Jamsholaghat 0.9991 AUROC / 100% recall; Adityapur
0.9974 / 72.5%; Jamshedpur 0.9937 / 79.3%; Rajghat 0.9907 / 90.5%. Weak cases: Muri
(0.9753 AUROC but 29.2% recall due to an inflated threshold), Gopiballavpur (0.9219,
21.3% recall, unexplained baseline drift).

Two forensic findings documented in `reports/CWC_REFINED_RESULTS.md`:

1. **Muri:** one 2-hour telemetry dropout on 2024-08-02 contaminated the 2024 validation
   calibration set, inflating τ from the expected ~0.017 to 0.139. Masking those 51
   calibration windows raises 2025 recall from 29.2% to 62.2%. The correction is reported
   separately, not applied to the headline table.
2. **Gopiballavpur:** June median stage fell 2.85 → 1.84 → 0.97 → 0.48 m from 2021 to
   2024, so normal 2024 windows carry a persistent level offset and inflate τ. Marked
   "baseline drift (cause unverified)".
3. **0.05 m sensitivity:** slightly smooths real flood peaks at Ghatsila and Muri, so
   0.15 m remains the primary configuration.

---

## 5. The live dashboard

**Stack:** FastAPI + Uvicorn, Jinja2 HTML template, vanilla JS + canvas charts, WebSocket
telemetry, PyTorch CPU inference. No frontend build step and no database.

### Backend files

| File | Responsibility |
|---|---|
| `app/main.py` | FastAPI app, WebSocket broadcast loop, REST endpoints, startup prefill |
| `app/inference.py` | Loads checkpoint + scaler, maintains the rolling 48-hour buffer, runs the model, computes MSE / anomaly index / warning level / text diagnosis |
| `app/replay.py` | Loads replay and clean streams, applies play/pause/reset/speed, and injects synthetic faults on the fly |

**REST/WS API:**

- `GET /` — dashboard page.
- `GET /api/status` — current stream, station/river/basin, index, τ, model checkpoint.
- `POST /api/replay/control` — `start`, `pause`, `reset`, `step`, `set speed`, `set stream`.
- `POST /api/replay/inject` — `spike`, `rapid_rise`, `level_shift`, `flatline`.
- `POST /api/model/switch` — switch between `W48` and `W24` checkpoints.
- `WS /ws/telemetry` — handshake, then one `TELEMETRY_FRAME` per tick.

### How inference works per tick

1. New level arrives; rate of change = level − previous level.
2. Both are scaled with the active station's scaler; the 48-hour ring buffer updates.
3. If the buffer is not full, it reports "initializing" with zero error.
4. Otherwise a `(1, 48, 2)` tensor goes through the autoencoder.
5. Window MSE is computed; an **anomaly index** maps MSE/τ through a sigmoid
   (index 0.5 exactly at τ).
6. Warning level thresholds: NORMAL < 0.5 τ, LOW < τ, MODERATE < 2 τ, HIGH < 4 τ,
   CRITICAL ≥ 4 τ.
7. The response also returns the last 48 actual and reconstructed levels for the hydrograph
   twin trace, plus a short natural-language diagnosis.

### Streams available

- CAMELS: `event` (Event #80 high water), `normal`, `synthetic`, `continuous` (full test split).
- CWC: `cwc_adityapur`, `cwc_ghatsila`, `cwc_rajghat`, `cwc_gopiballavpur`,
  `cwc_jamshedpur`, `cwc_muri`, `cwc_jamsholaghat`, `cwc_govindpur`.
- Switching a stream reloads that station's scaler, weights, τ, and prefills W−1 samples;
  switching back to CAMELS restores the station-10002 artifacts.

### Dashboard panels

Current River Stage gauge and ROC, Window MSE / MSE-to-τ ratio / threshold, Anomaly Index
and warning badge, Model Benchmark KPIs, Live Stream Status, Window Status Mix donut,
River Stage hydrograph with reconstruction overlay, 48h Error Polar Rose, Synthetic Fault
Injection buttons, Hourly Residual MSE spectrum, threshold calibration/trend, Phase 2
detection performance, CWC Mode B AUROC comparison, and a live telemetry log.

### Running it

```bash
# Windows: double-click start_dashboard.bat
# macOS/Linux: ./start_dashboard.sh
# Manual:
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
# then open http://127.0.0.1:8000
```

The launchers create a local `.venv` and install `requirements.txt` on first run.
Automated checks: `scripts/test_dashboard_fast.py` (live server stream switching) and
`scripts/test_dashboard_inprocess.py` (FastAPI TestClient, CAMELS → CWC → CAMELS,
bit-exact CAMELS MSE reproducibility).

---

## 6. Complete inventory

### 6.1 Scripts (`halo/scripts/`)

| Script | Purpose |
|---|---|
| `prepare_data.py` | Main CAMELS data engineering: audits, flags, splits, events, scalers, windows, synthetic sets, config |
| `finalize_dataset.py` | W48 windows, schema assertions, consolidated master CSV; idempotent |
| `train_lstm_ae.py` | Configurable LSTM-autoencoder training (W, channels, latent size, epochs, resume) |
| `eval_phase1.py` | Loss curves, reconstruction samples, ROC, error summaries |
| `eval_phase2_complete.py` | AUROC/AUPRC, threshold calibration, event recall, lead time, baseline comparisons |
| `run_phase2_pipeline.py` | Orchestrates Phase 2 training/evaluation and ablation runs |
| `quick_score_w48_w24.py` | Lightweight standalone scoring of W48 and W24 checkpoints |
| `preprocess_cwc.py` | CWC India cleaning, outlier handling, events, windows, per-station training prep |
| `eval_cwc_complete.py` | Main CWC Mode A / Mode B evaluation and plots |
| `eval_cwc_refined.py` | 2025 slice, true zero-shot, macro averages, τ forensics |
| `eval_headline_015.py` | Rebuilds the primary 0.15 m headline table (7 and 6 stations) |
| `eval_headline_floor005.py` | 0.05 m sensitivity headline table |
| `eval_sensitivity_followups.py` | Reprocesses all 15 CWC stations at 0.05 m; 7-vs-5 station sensitivity |
| `recalibrate_muri_mode_b.py` | Masks the 2024-08-02 dropout windows and recalibrates Muri τ |
| `audit_flagged_peaks.py` | Compares 0.15 m vs 0.05 m clean CSVs to audit smoothed flood peaks |
| `test_dashboard_fast.py` | Live dashboard stream-switch integration test |
| `test_dashboard_inprocess.py` | In-process TestClient regression test |
| `_probe_ckpt.py` | Debug helper for checkpoint compatibility |

### 6.2 Generated data (`halo/data/`)

- `raw/` — untouched station 10002 and 10003 files; `raw/excluded/` holds 1001 and 101002.
- `clean/` — 2 CAMELS + 15 CWC cleaned hourly CSVs with quality flags, splits, event IDs,
  scaled columns.
- `clean_floor005/` — 15 CWC CSVs for the MAD-floor sensitivity experiment.
- `events/` — 17 discrete proxy-event tables.
- `windows/` — train/val/test and synthetic `.npz` tensors for both stations, 21 scalers,
  `loader.py`, and `DATASET_SCHEMA.md`.
- `replay/` — `replay_event.csv`, `replay_normal.csv`, `replay_synthetic.csv` (30-day
  dashboard segments).
- `halo_master_dataset.csv` — 561,024 rows × 21 columns, ~80 MB, both UK stations merged
  with raw, scaled, flag, event, and split columns.
- `_archive_old_processed/` — superseded Phase 1 clean CSVs, not read by the pipeline.

### 6.3 Results and reports (`halo/reports/`)

**Written reports**

| File | Contents |
|---|---|
| `PROJECT_HALO_MASTER_REPORT.md` | Detailed October 2026 report on the data engineering, forensics, EDA, and architecture rationale; stops before model results |
| `CWC_REFINED_RESULTS.md` | Full India evaluation, per-station tables, leakage audit, Muri/Gopiballavpur forensics, sensitivity |
| `DATA_REPORT.md` | Auto-generated data-engineering verification audit |
| `data_quality.md` | Initial per-station quality table |
| `RUN_COMMANDS.md` | Reproducibility commands for dashboard and CWC scripts |
| `eda/EDA.md` | Six-question EDA report with figures |
| **`PROJECT_REPORT.md`** | **This document — the current consolidated state** |

**Key metric/config artifacts**

- `project_halo_metrics.json` — machine-readable dump of every data parameter.
- `phase2/phase2_master_summary.json` — best losses, τ values, recall, lead time.
- `phase2/ablation_comparison_table.csv`, `threshold_calibration_w48.csv`,
  `baseline_comparison_*`, `synthetic_detection_all.csv`, `event_peaks_*`.
- `cwc_evaluation_results.csv` — all CWC Mode A/B rows per station.
- `cwc_headline_015_*.csv/txt`, `cwc_headline_floor005_*`,
  `cwc_mode_a_2025_results.csv`, `cwc_mode_a_fullrecord_results.csv`,
  `cwc_non_evaluated_stations.csv`, `cwc_val_tau_diagnostics.csv`,
  `cwc_stations_data_quality.csv`, `muri_threshold_recalibration.csv`.
- `rec_error_summary_W24.csv` / `W48.csv` — error distributions per anomaly type.

**Figures**

- `loss_curves_W24.png`, `loss_curves_W48.png`, `roc_curves_all.png`,
  `score_histograms.png`, `ablation_comparison.png`, `rec_error_by_type_W24/W48.png`,
  `val_reconstruction_samples_W24/W48.png`, `event_plots_sample.png`.
- `eda/`: autocorrelation, rise-time, seasonality, rainfall-coverage figures.
- `figs/`: per-CWC-station evaluation plots, mode A/B comparison, Govindpur tidal
  analysis, Muri/Gopiballavpur validation investigations, UK station series/histograms.

**Training logs:** `train_W48.log`, `train_W24.log`, `train_W24_full.log`,
`train_abl_level_only.log`, `train_abl_latent16.log`, `train_abl_latent64.log`.

### 6.4 Application (`halo/app/`)

- `main.py` (10.8 KB), `inference.py` (10.2 KB), `replay.py` (8.1 KB).
- `templates/index.html` (29.6 KB), `static/js/dashboard.js` (62.8 KB, ~1,900 lines),
  `static/css/style.css` (26.4 KB).
- `app_backup_before_cwc/` — the pre-India copy of the app, kept as a rollback reference.

---

## 7. Strengths of the current state

- **End-to-end and reproducible:** raw CSV → clean → flagged → split → window → train →
  evaluate → serve, with every parameter stored in `data_config.yaml`.
- **Leakage-aware dataset design:** chronological splits, scaler fitted on train-normal
  only, 24 h pre-event exclusion buffer, explicit leakage audit for CWC.
- **Evidence-based preprocessing:** the flat-run and jump decisions were investigated
  rather than assumed.
- **Controlled evaluation:** both natural proxy-event metrics and injected synthetic
  faults, plus ablations for window size, channel set, and latent capacity.
- **Real cross-domain test:** the UK-trained model transfers to Indian rivers at 0.93–0.94
  macro AUROC without any Indian data, and 0.98 after per-station fine-tuning.
- **Working operational demo:** a real (not mocked) PyTorch model behind a live WebSocket
  dashboard with stream switching, fault injection, and model switching.
- **Honest reporting:** proxy-label disclaimer, zero-shot vs local-threshold distinction,
  Muri correction shown separately, Gopiballavpur drift flagged as unexplained.

---

## 8. Known gaps, inconsistencies, and risks

1. **Proxy labels only.** No official flood/danger levels are used. "Recall" means
   detection of top-1% stage hours, not real flood events.
2. **Not a git repository.** No commit history or diff-based provenance.
3. **Hard-coded absolute paths.** Training and evaluation scripts reference
   `F:\MINOR PROJECT\halo\...`; they will fail if the folder is moved.
4. **README drift.** `README.md` still describes `station_10002_replay_30d.csv` and
   `station_10003_replay_30d.csv`, but the replay folder actually contains
   `replay_event.csv`, `replay_normal.csv`, and `replay_synthetic.csv`. It also documents
   only the CAMELS pipeline, not the CWC extension.
5. **Model trained on one UK station only.** Station 10003 is a genuine held-out test,
   but there is no multi-station pooled training.
6. **CWC label threshold leakage (soft).** CWC p99 uses all years including 2025, so Mode B
   still has proxy-threshold leakage even though weights and τ are temporally clean.
7. **Weak CWC cases are unresolved.** Govindpur is tidal-contaminated (AUROC 0.56);
   Gopiballavpur has unexplained baseline drift; Muri, Balimundali, Fekoghat, Karkari and
   Mathani have data-coverage limitations.
8. **Synthetic headline AUROC ≈ 1.0.** This indicates the injected headline faults are very
   easy, so that benchmark should not be presented as evidence of real-world flood skill.
   The hard flatline set (AUROC ~0.62–0.86) is the more informative stress test.
9. **Dashboard is demo-oriented.** It is single-process, CPU-only, in-memory, HTTP/WebSocket
   without auth, and not designed for production alerting or multi-user deployment.
10. **Raw UK CSVs are duplicated at the repository root and under `data/raw/`.** This is
    intentional provenance but doubles disk usage.
11. **The portable ZIP** (`PROJECT_HALO_Dashboard_Portable.zip`, 7.6 MB) sits outside
    `halo/`; it is a snapshot artifact, not the live source of truth.

---

## 9. Suggested next steps

1. **Write the CWC and model phases into `README.md`** so the entry point matches reality.
2. **Replace hard-coded `F:\...` paths** with paths derived from `__file__` (the app already
   does this correctly) so the pipeline is portable.
3. **Add a single `run_all.py` / Makefile** that reproduces the pipeline in order.
4. **Resolve the weak CWC stations:** inspect Govindpur's tidal signal (consider harmonic
   detrending) and investigate Gopiballavpur's datum/baseline drift.
5. **Strengthen the evaluation:** report precision/recall/F1 alongside AUROC, add real-world
   event annotations if any become available, and treat synthetic headline results as a
   sanity check rather than a headline claim.
6. **Upgrade the dashboard** with authenticated deployment, persisted alert history, and
   an explicit "demo / not for operational warning" banner.

---

## 10. One-paragraph summary

Project HALO is a working, research-grade anomaly-detection system for river level. It
turns 32 years of UK CAMELS-GB hourly stage data and 5 years of Indian CWC gauge data into
leakage-controlled window tensors, trains an unsupervised two-channel LSTM autoencoder on
normal behaviour, and detects anomalies by reconstruction error. On UK data the main W=48
model reaches 84.6% proxy-event recall with a 13-hour median lead and ~5 false episodes per
year, while the W=24 variant reaches 92.3% recall with a 20.5-hour lead; rate-of-change
input is what makes hard sensor faults detectable. On Indian rivers the UK model transfers
zero-shot at 0.93–0.94 macro AUROC and reaches 0.98 after fine-tuning with 1% false-alert
rate. A FastAPI/WebSocket dashboard replays all of these streams live with real PyTorch
inference, warning levels, and fault injection. The main limitations are proxy (not
official) labels, single-station UK training, a few unresolved Indian stations, hard-coded
paths, and a README that predates the India phase.
