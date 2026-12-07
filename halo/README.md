# PROJECT HALO: Hydrological Anomaly and Live Alert Observatory

LSTM-autoencoder anomaly detection on river-level time series.

## Documentation & Attribution

* [**`DATA_SOURCE.md`**](file:///f:/MINOR%20PROJECT/halo/DATA_SOURCE.md): Full dataset metadata, citation (Coxon et al., 2025/2026), mandatory UKCEH/EA/NRW/SEPA/BGS attribution statement, Open Government Licence (OGL), author directory, and EIDC access instructions.
* [**`DATASET_SCHEMA.md`**](file:///f:/MINOR%20PROJECT/halo/data/windows/DATASET_SCHEMA.md): Complete window schema, array keys, shapes, feature definitions, and usage examples.
* [**`reports/eda/EDA.md`**](file:///f:/MINOR%20PROJECT/halo/reports/eda/EDA.md): Exploratory data analysis for model design (autocorrelation, pre-event rise times, rate-of-change baselines, seasonality, rainfall correlation, and window-size analysis).
* [**`reports/DATA_REPORT.md`**](file:///f:/MINOR%20PROJECT/halo/reports/DATA_REPORT.md): Data engineering pipeline audit and diagnostic report.

## Folder Layout

```
halo/
  DATA_SOURCE.md             Dataset attribution, licensing (OGL), citation, and provenance
  configs/
    data_config.yaml         All data parameters, thresholds, scalers, split dates, seeds, paths
  data/
    raw/                     Original renamed station CSVs (untouched).
    raw/excluded/            Files rejected during quality audit (e.g. station_1001, station_101002).
    _archive_old_processed/  Archived initial processed CSVs from Phase 1. Not read by pipeline scripts.
    clean/                   Cleaned hourly CSVs with all flags (is_normal, flat_run, suspect_jump, etc.).
    events/                  Discrete proxy flood event tables (events_<station>.csv).
    windows/                 Sliding window arrays (.npz), per-station scalers (scaler_10002.pkl, scaler_10003.pkl),
                             headline synthetic anomalies (station_<sid>_test_synthetic_W24/W48.npz),
                             hard synthetic anomalies (station_<sid>_test_synthetic_hard.npz),
                             loader.py (dataset loader module), and DATASET_SCHEMA.md.
    replay/                  30-day replay CSV segments for the Phase 2 live demo backend.
  reports/
    DATA_REPORT.md           Comprehensive data verification and engineering report.
    data_quality.md          Station audit table from initial Phase 1 quality check.
    figs/                    Time-series and histogram figures per station.
    eda/                     Model design EDA: EDA.md + autocorrelation, rise-time, seasonality, rainfall plots.
  scripts/
    prepare_data.py          Full deterministic, re-runnable data preparation script.
    finalize_dataset.py      Dataset finalizer & schema assertion validator.
    run_eda.py               (in reports/eda/) Reproducible EDA generation script.
```

## Quick Start: Loading Data for Training

Use the standard Python loader [`loader.py`](file:///f:/MINOR%20PROJECT/halo/data/windows/loader.py):

```python
import sys
sys.path.insert(0, "halo/data")
from windows.loader import load_halo, load_synthetic

# Load Station 10002 data with W=48 (recommended by EDA) or W=24:
X_train, X_val, X_test, y_val, y_test, scaler, meta = load_halo(station=10002, W=48)

# X_train shape: (162346, 48, 2)  [unsupervised normal windows only]
# Channel 0: Scaled water_level
# Channel 1: Scaled 1-hour rate-of-change
```

## Station Roles

* **Station 10002**: Primary station; train split used for model training and normalization.
* **Station 10003**: Generalization test station; evaluated independently using its own train-normal scaler (`scaler_10003.pkl`).
