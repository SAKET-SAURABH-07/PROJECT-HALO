# Project HALO — Hydrological Anomaly and Live Alert Observatory

An end-to-end system for detecting unusual behaviour in river-level time series using an
**unsupervised LSTM autoencoder**, with a complete data-engineering pipeline and a live
FastAPI + WebSocket dashboard.

HALO learns what *normal* river behaviour looks like from verified normal hours only.
When a window of incoming stage data cannot be reconstructed well, the reconstruction
error becomes an anomaly score — catching flash rises, sensor spikes, level shifts, and
stuck gauges without needing labelled floods.

> **Label disclaimer:** All "events" in this project are **statistical proxies** (hours
> above each station's 99th-percentile stage). They are **not** official flood warnings
> or verified disaster records.

---

## Highlights

- **Two data domains:** UK CAMELS-GB v2 hourly stage data (1990–2022) and Indian CWC
  manual hourly gauge data (2021–2025).
- **Leakage-aware pipeline:** chronological 60/20/20 splits, scalers fitted only on
  train-normal hours, and a 24-hour pre-event buffer excluded from training.
- **Benchmarked model:** W=48 model reaches **84.6% proxy-event recall** with a
  **13-hour median lead time** and ~5 false alert episodes/year on held-out UK test data.
- **Cross-domain transfer:** the UK-trained model scores **0.93–0.94 macro AUROC**
  zero-shot on Indian rivers, rising to **0.978** after per-station fine-tuning.
- **Live demo:** replays 12 river streams through real PyTorch inference with warning
  levels, hydrograph reconstruction, and synthetic fault injection.

---

## Repository layout

```
.
├── README.md                  ← this file
├── halo/                      main project
│   ├── PROJECT_REPORT.md      full current-state technical report
│   ├── README.md              original project README
│   ├── DATA_SOURCE.md         CAMELS-GB citation, licence, attribution
│   ├── configs/               generated data manifest
│   ├── data/                  raw, clean, events, window tensors, replay
│   ├── checkpoints/           trained PyTorch weights
│   ├── scripts/               data prep, training, evaluation, tests
│   ├── reports/               metrics, CSVs, figures, EDA, written reports
│   └── app/                   FastAPI backend + dashboard frontend
├── camels_gb_v2_*.csv         original UK input files
└── PROJECT_HALO_Dashboard_Portable.zip
```

---

## Quick start

### Run the dashboard

```bash
# Windows
halo\start_dashboard.bat

# macOS / Linux
./halo/start_dashboard.sh
```

Or manually:

```bash
pip install -r halo/requirements.txt
python -m uvicorn halo.app.main:app --host 127.0.0.1 --port 8000
```

Then open <http://127.0.0.1:8000>.

### Load the training data

```python
import sys
sys.path.insert(0, "halo/data")
from windows.loader import load_halo

X_train, X_val, X_test, y_val, y_test, scaler, meta = load_halo(station=10002, W=48)
# X_train: (162346, 48, 2) — scaled level + scaled 1-hour rate of change
```

### Train the model

```bash
python halo/scripts/train_lstm_ae.py --W 48 --input_dim 2 --latent_dim 32 \
  --checkpoint_dir halo/checkpoints/W48 --log_file halo/reports/train_W48.log
```

---

## Model at a glance

```
Input (B, 48, 2)
  → LSTM(64) → Dropout(0.1)
  → LSTM(32)                    # latent bottleneck
  → RepeatVector(48)
  → LSTM(32) → LSTM(64) → Linear(2)
  → Reconstruction (B, 48, 2)
```

- **Input channels:** standardized water level and 1-hour rate of change.
- **Trained on:** normal training windows only (no events, no 24 h lead-up, no jumps).
- **Anomaly score:** window MSE; threshold τ = p99 of normal validation error.
- **Why it works:** rate-of-change input makes hard sensor faults (flatlines) detectable;
  the autoencoder learns joint level-and-momentum dynamics rather than a static cutoff.

---

## Results summary

### UK CAMELS-GB (held-out test split)

| Metric | W=48 (main) | W=24 (full) |
|---|---:|---:|
| Proxy-event recall | 84.6% (22/26) | 92.3% (24/26) |
| Median lead time to peak | 13.0 h | 20.5 h |
| Clean-test false-positive rate | 1.12% | — |
| Synthetic headline AUROC | 1.000 | 0.995 |
| Synthetic hard AUROC | 0.805 | 0.863 |

### India CWC (2025 test slice, 7 headline stations)

| Regime | Macro AUROC | Macro AUPRC | Recall | Normal FAR |
|---|---:|---:|---:|---:|
| Zero-shot (frozen UK model + τ) | 0.9395 | 0.7367 | 69.6% | 8.8% |
| Fine-tuned (Mode B) | **0.9783** | **0.8269** | 66.2% | 1.0% |

Detailed per-station tables and the threshold-leakage audit are in
[`halo/reports/CWC_REFINED_RESULTS.md`](halo/reports/CWC_REFINED_RESULTS.md).

---

## Documentation

| Document | What it covers |
|---|---|
| **[`halo/PROJECT_REPORT.md`](halo/PROJECT_REPORT.md)** | **Complete current-state report: data, model, results, dashboard, inventory, gaps** |
| [`halo/reports/PROJECT_HALO_MASTER_REPORT.md`](halo/reports/PROJECT_HALO_MASTER_REPORT.md) | Data engineering, forensics, EDA, and architecture rationale |
| [`halo/reports/CWC_REFINED_RESULTS.md`](halo/reports/CWC_REFINED_RESULTS.md) | Full India evaluation and sensitivity analysis |
| [`halo/data/windows/DATASET_SCHEMA.md`](halo/data/windows/DATASET_SCHEMA.md) | Window tensor keys, shapes, and loading examples |
| [`halo/reports/eda/EDA.md`](halo/reports/eda/EDA.md) | Autocorrelation, rise times, seasonality, rainfall analysis |
| [`halo/DATA_SOURCE.md`](halo/DATA_SOURCE.md) | Dataset citation, OGL licence, and attribution |
| [`halo/reports/RUN_COMMANDS.md`](halo/reports/RUN_COMMANDS.md) | Reproducibility commands |

---

## Data attribution

Contains data supplied by UK Centre for Ecology & Hydrology, British Geological Survey,
Environment Agency, Natural Resources Wales and Scottish Environmental Protection Agency.
CAMELS-GB v2 is published by NERC EIDS under the Open Government Licence. See
[`halo/DATA_SOURCE.md`](halo/DATA_SOURCE.md) for the full citation and required
attribution statement.

Indian gauge data is sourced from Central Water Commission manual hourly records and is
included for research/evaluation only.

---

## Status and limitations

This is a research-grade project, not an operational warning system. Key limitations:

- Proxy (not official) flood labels.
- The UK model is trained on a single station (10002); station 10003 is held out.
- Some Indian stations are unresolved (tidal contamination, baseline drift, sparse records).
- The dashboard is a single-process demo without authentication or persistent storage.
- Data and checkpoints are committed directly; the largest file is ~76 MB.

See [`halo/PROJECT_REPORT.md`](halo/PROJECT_REPORT.md) §8 for the complete gap analysis.
