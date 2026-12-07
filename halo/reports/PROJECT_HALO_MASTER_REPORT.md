# PROJECT HALO: Hydrological Anomaly and Live Alert Observatory
## Comprehensive Technical Progress Report & Model Design Research
**B.Tech Minor Project | Data Engineering, Forensics, EDA & Deep Learning Architecture**
*Date: October 2026 | Repository: Project HALO*

---

## 1. Executive Summary & Mission Overview

### 1.1 Project Mandate
**Project HALO (Hydrological Anomaly and Live Alert Observatory)** is an end-to-end machine learning and operational telemetry pipeline designed to detect anomalous hydrological events—ranging from flash floods and rapid storm runoff to unphysical gauge malfunctions (spikes, sensor freezes, and step shifts)—in high-frequency river level time series. 

The core architecture is an **Unsupervised LSTM (Long Short-Term Memory) Autoencoder**. Rather than relying on rigid, static threshold heuristics or brittle supervised binary classifiers, HALO trains a neural temporal autoencoder exclusively on verified "normal" hydrological behaviour. The model learns the continuous temporal dynamics, seasonal patterns, and hydraulic recession limbs of river flow. When anomalous or hazardous hydrographs enter the analysis window, the model's inability to compress and reconstruct the unobserved dynamics yields high **reconstruction error**, serving as an early, adaptive anomaly alert score.

### 1.2 Pipeline Summary
Starting strictly from four raw, unverified hydrometric CSV files from the UK Centre for Ecology & Hydrology (CAMELS-GB v2 dataset), the data engineering phase has progressed through:
1. **Cryptographic deduplication** and directory standardisation.
2. **Quality auditing** against strict inclusion/exclusion rules.
3. **Forensic hydrologic investigation** into sensor resolution artifacts (low-flow flat runs vs. mechanical sensor freezes).
4. **Chronological train/validation/test partitioning** strictly guarding against temporal leakage.
5. **Proxy flood event derivation** with 24-hour inter-event merging and 24-hour pre-flood lead-up exclusion buffers.
6. **Station-specific normalisation** (`StandardScaler` fitted on strictly verified normal training hours).
7. **Multi-channel sliding window generation** (hydrostatic level + kinetic rate-of-change) for both $W=24$ and $W=48$ context lengths.
8. **Synthetic anomaly generation** (headline: spikes, rapid rises, level shifts; hard: low-flow flatlines, high-water flatlines) for controlled benchmark evaluation.
9. **Rigorous exploratory data analysis (EDA)** assessing autocorrelation, pre-event rise times, baseline performance, seasonality, and rainfall coverage.
10. **A production-ready data loader module** and a unified master data archive.

---

## 2. The Genesis: From 4 Raw CSV Files to Standardized Raw Store

### 2.1 Initial Raw Inputs
The project began with four CSV files placed in the workspace, originating from the UK CAMELS-GB v2 hourly hydrometeorological timeseries collection:
1. `camels_gb_v2_hydromet_hourly_timeseries_10002_19901001-20221001.csv`
2. `camels_gb_v2_hydromet_hourly_timeseries_10002_19901001-20221001_1.csv`
3. `camels_gb_v2_hydromet_hourly_timeseries_10003_19901001-20221001.csv`
4. `camels_gb_v2_hydromet_hourly_timeseries_1001_19901001-20221001.csv` (and station `101002`)

Each file contained 8 columns:
* `date`: ISO timestamp (UTC)
* `precipitation_cehgear`: Hourly catchment-average precipitation (CEH-GEAR product) [mm/h]
* `precipitation_gradgb`: Hourly catchment-average precipitation (GRAD-GB product) [mm/h]
* `discharge_spec`: Specific catchment runoff [mm/h]
* `discharge_vol`: Volumetric river flow [$\text{m}^3/\text{s}$]
* `discharge_flag`: Discharge quality flag ($0 = \text{valid}$, $100 = \text{estimated/unverified}$)
* `level`: River stage / water level [metres above bed]
* `level_flag`: Level quality flag ($0 = \text{valid}$)

### 2.2 Step 1: Directory Architecture Setup
To enforce modularity, re-runnability, and full provenance tracking, the repository directory hierarchy was established:
```
halo/
  DATA_SOURCE.md             (Attribution, licensing, citation, access token documentation)
  configs/
    data_config.yaml         (Central declarative configuration for all pipelines)
  data/
    raw/                     (Untouched original station files renamed to station_<ID>.csv)
    raw/excluded/            (Stations failing quality audit criteria)
    clean/                   (Engineered, flagged, and split-annotated hourly data)
    events/                  (Discrete proxy flood event catalogues)
    windows/                 (Sliding window .npz tensors, scalers, loader.py, schema docs)
    replay/                  (Continuous 30-day simulated streaming feed for live dashboard)
    halo_master_dataset.csv  (Consolidated master dataset containing all stations & flags)
  reports/
    DATA_REPORT.md           (Initial pipeline audit and diagnostic report)
    data_quality.md          (Station-by-station initial data quality assessment)
    PROJECT_HALO_MASTER_REPORT.md (This comprehensive report)
    project_halo_metrics.json (Machine-readable metrics and parameter dump)
    eda/                     (EDA.md and 4 publication-grade analytical figures)
    figs/                    (Initial time series and distribution figures)
  scripts/
    prepare_data.py          (Full idempotent Phase 2b data engineering pipeline)
    finalize_dataset.py      (Dataset finalizer, W48 window generator, and schema validator)
```

### 2.3 Step 2: Cryptographic Deduplication
* An MD5 checksum audit was executed across all raw inputs.
* The file `camels_gb_v2_hydromet_hourly_timeseries_10002_19901001-20221001_1.csv` was found to be bit-for-bit identical to `camels_gb_v2_hydromet_hourly_timeseries_10002_19901001-20221001.csv` (`MD5: b74b45501baae848ba3e6a2ebbe03125`).
* The redundant clone was permanently deleted, leaving one pristine copy renamed to `halo/data/raw/station_10002.csv`.
* All retained files were renamed to standard canonical names: `station_10002.csv`, `station_10003.csv`, `station_1001.csv`, and `station_101002.csv`.

### 2.4 Step 3: Strict Quality Audit & Inclusion Rules
The university ML project specification imposed an unyielding quality threshold:
$$\text{Inclusion Criterion: } \ge 95.0\% \text{ of level records must be non-NaN AND have } \text{level\_flag} == 0, \text{ with an unbroken hourly time grid.}$$

| Station ID | Total Rows | Date Range (UTC) | Missing / NaN Level | Level Flag $\ne 0$ | Valid Level % | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **10002** | 280,512 | 1990-10-01 09:00 to 2022-10-01 08:00 | 0 (0.000%) | 0 (0.000%) | **100.00%** | **PASSED (Primary Station)** |
| **10003** | 280,512 | 1990-10-01 09:00 to 2022-10-01 08:00 | 6 (0.002%) | 0 (0.000%) | **99.998%** | **PASSED (Generalization Station)** |
| **1001** | 280,512 | 1990-10-01 09:00 to 2022-10-01 08:00 | 44,912 (16.01%) | 0 | **83.99%** | **REJECTED (Failed $\ge 95\%$ rule)** |
| **101002** | 280,512 | 1990-10-01 09:00 to 2022-10-01 08:00 | 280,512 (100.0%) | 0 | **0.00%** | **REJECTED (100% NaN)** |

* The 6 missing consecutive hours in Station 10003 (occurring on 1995-10-18 between 09:00 and 14:00) were cleanly interpolated using linear interpolation, with each row flagged `was_filled = True`.
* Stations 1001 and 101002 were isolated into `halo/data/raw/excluded/` to prevent contamination.

---

## 3. Data Forensics & Quality Audits

### 3.1 Native Time-Step Verification
An initial suspicion was that the unbroken 32-year record was an artifact of synthetic resamplers. We audited the raw timestamps:
* Exactly 280,512 hourly records per station.
* Consecutive timestamp delta value counts:
  $$\Delta t = 1 \text{ hour} : 280,511 \text{ occurrences } (100.00\%)$$
  $$\text{Other deltas} : 0 \text{ occurrences}$$
* The CAMELS-GB v2 hourly gauge stage is natively hourly (aggregated as the temporal mean of preceding 15-minute observations by UK hydrometric authorities).

### 3.2 The Flat-Run Mystery: Low-Flow Plateaus vs. Sensor Freezes
During initial screening, an apparent anomaly emerged: Station 10002 had 459 runs where the water level remained completely identical for 6 or more consecutive hours (totalling 29,771 hours). Station 10003 had 506 runs (29,277 hours).
If these were mechanical float-gauge jamming or dead data loggers forward-filling stale values, training on them would corrupt the autoencoder.

We conducted a forensic hydrologic diagnostic (Step 0b):
1. **Hydraulic Independence:** In **87.2%** of these runs, volumetric discharge (`discharge_vol`) continuously fluctuated while the recorded level remained constant.
2. **Sensor Resolution Physics:** CAMELS-GB records river stage in metres to 3 decimal places (1 millimetre resolution, $0.001\,\text{m}$). During prolonged UK summer baseflow, the rate of stage decline in broad lowland channels is on the order of fractions of a millimetre per day. A river dropping $0.4\,\text{mm}$ in 24 hours will legitimately read the exact same millimetre digit.
3. **Climatological Seasonality:** **64%** of all flat runs occurred strictly during the dry summer season (May to September).
4. **Hydraulic Level Distribution:** Not a single flat run hour occurred above the train $p_{99}$ flood threshold. They were entirely concentrated below median flow.
5. **Run-Length Decay:** Flat run lengths decayed exponentially without artificial spikes at 24h, 48h, or 72h (which would occur if daily loggers hung).

**Conclusion:** Flat runs are legitimate physical manifestations of summer low-flow baseflow plateaus under 1 mm sensor discretization.
**Action:** The flat-line criterion was removed from the error exclusion mask (`suspect_value`). Instead, an informational column `flat_run = True` was retained, and normal flat-flow hours were kept in the training set.

### 3.3 Physical Jump Detection
We screened for unphysical instantaneous gauge discontinuities ($\Delta h > 5 \times p_{99.9}$ of 1-hour changes):
* Station 10002: Exactly 1 suspect jump detected: a drop of $0.650\,\text{m}$ in a single hour on 2009-11-02 06:00:00. This fell squarely inside an extreme multi-peak winter flood event (likely sudden sluice gate operation or debris dam clearance). Flagged with `suspect_jump = True` and excluded from normal training windows.
* Station 10003: Exactly 0 suspect jumps detected across the entire 32-year timeline.

---

## 4. Chronological Splitting & Leakage Prevention

To ensure strict zero-leakage evaluation, temporal splitting was executed strictly chronologically (no random shuffles or k-fold CV, which corrupt time series causality).

### 4.1 Split Allocations (60% / 20% / 20%)
Both stations share the identical chronological boundaries:
* **Train Split (60%):** `1990-10-01 09:00:00` to `2009-12-13 03:00:00` (168,307 hours / 19.2 years)
* **Validation Split (20%):** `2009-12-13 04:00:00` to `2016-05-07 17:00:00` (56,102 hours / 6.4 years)
* **Test Split (20%):** `2016-05-07 18:00:00` to `2022-10-01 08:00:00` (56,103 hours / 6.4 years)

### 4.2 Station Generalization Architecture
* **Station 10002 (Primary In-Domain Catchment):** Train split used to establish normal hydrological baseline, fit the scaler, and optimize the autoencoder. Val and test splits evaluate temporal generalization.
* **Station 10003 (Unseen Out-of-Domain Catchment):** Entirely held out from model training. Evaluated using its own independent scaler (`scaler_10003.pkl`) to test how the autoencoder topology generalizes to an unseen river catchment with differing baseflow elevation and channel geometry.

---

## 5. Event Modeling & Pre-Flood Buffer Engineering

### 5.1 Proxy Flood Event Derivation
Because CAMELS-GB does not supply human disaster annotations, high-water flood proxies were derived strictly from the **99th percentile ($p_{99}$) of water level on the training split**:
* Station 10002: $p_{99} = 1.2970\,\text{m}$ (train $p_{75} = 0.6450\,\text{m}$)
* Station 10003: $p_{99} = 1.9780\,\text{m}$ (train $p_{75} = 1.1260\,\text{m}$)

### 5.2 24-Hour Inter-Event Merging
Rivers in flood exhibit multi-peak hydrographs as consecutive storm bands cross the catchment. Excursions above $p_{99}$ separated by $\le 24$ hours are merged into single unified events to prevent artificial event fragmentation.

### 5.3 Pre-Event Buffer (`near_event`): Preventing Training Contamination
A critical pitfall in unsupervised anomaly detection is that training an autoencoder on the rising limb immediately preceding a flood teaches the network that pre-flood storm runoff is "normal."
* To eliminate this risk, the **24 hours immediately preceding every event start** were marked as `near_event = 1`.
* The composite normal mask was defined as:
  $$\text{is\_normal} = (\text{high\_water\_event} == 0) \land (\text{near\_event} == 0) \land (\neg \text{suspect\_jump})$$

| Station | Total Train Hours | Normal Train Hours Kept | Event Hours Removed | Lead-Up Hours Removed | Jump Hours Removed |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **10002** | 168,307 | **165,168 (98.13%)** | 1,699 | 1,440 | 1 (inside event) |
| **10003** | 168,307 | **165,185 (98.15%)** | 1,730 | 1,392 | 0 |

---

## 6. The Scientific Research & Rationale: Why the LSTM Autoencoder?

### 6.1 The Nature of River Level Dynamics
River level $h(t)$ is the observable hydrostatic head resulting from an integrated, non-linear, dissipative dynamical system:
$$\frac{dS}{dt} = P(t) - Q(h) - ET(t)$$
where $S$ is catchment water storage, $P$ is rainfall, $Q(h)$ is non-linear rating-curve discharge ($Q = a(h - h_0)^b$), and $ET$ is evapotranspiration.

Rivers possess **deep temporal memory**. Channel baseflow, groundwater percolation, and bank storage produce long, autoregressive recession limbs. As demonstrated in our autocorrelation analysis (Section 7.1), the level series maintains an ACF exceeding $0.80$ at a 48-hour lag.

### 6.2 Why Unsupervised Anomaly Detection Over Supervised Classification?
1. **Severe Class Imbalance:** Verified flood events comprise less than $1\%$ of the timeline. Supervised binary classifiers (e.g. XGBoost, Random Forests, standard supervised LSTMs) suffer from severe minority class starvation.
2. **Non-Stationarity & Novelty:** Supervised classifiers are fundamentally bounded by historical patterns. They cannot flag unprecedented anomaly topologies—such as sudden dam gate closures, structural debris blockages, novel flash hydrographs under extreme convection, or gradual sensor drift.
3. **Absence of Official Flood Disaster Ground Truth:** Hydrometric gauges record water height, not economic impact or flood inundation. Training an unsupervised model on *normal physics* bypasses the need for subjective flood labeling.

### 6.3 Why an Autoencoder Over Simple Threshold Baselines?
* **Static Thresholds ($h > \text{threshold}$):** Completely blind to sub-threshold anomalies. For example, a sudden $0.5\,\text{m}$ surge occurring in mid-summer low flow is a severe flash flood signal, yet static thresholds set to winter flood peaks fail to trigger. Furthermore, static thresholds cannot detect stuck sensors, sudden step shifts, or unphysical square waves.
* **Derivative / Rate-of-Change Thresholds ($|\Delta h| > \tau$):** Blind to absolute water head. While they detect steep rising limbs, they miss gradual high-water saturation, level shifts, and sensor flatlines, and produce false alarms during normal steep hydrograph recessions.
* **The Autoencoder Solution:** An autoencoder models the **joint manifold of level, momentum, and temporal trajectory**. It triggers whenever the trajectory violates physical catchment dynamics, regardless of absolute height.

### 6.4 Architecture Trade-Offs: Why LSTM Over Alternatives?

```
                     Comparison of Anomaly Detection Architectures
┌──────────────────┬─────────────────┬─────────────────┬──────────────────┬─────────────────┐
│ Metric / Feature │   Vanilla MLP   │    1D-CNN/TCN   │   Transformer    │ LSTM Autoencoder│
├──────────────────┼─────────────────┼─────────────────┼──────────────────┼─────────────────┤
│ Sequence Order   │ Collapsed       │ Local window    │ Positional enc.  │ Native gating   │
│ Temporal Memory  │ Poor (fixed)    │ Receptive field │ Full pairwise    │ Recurrent state │
│ Hydrologic Fit   │ Unrealistic     │ Moderate        │ Over-parametered │ Natural decay   │
│ Compute Footprint│ Very Low        │ Low             │ High ($O(W^2)$)  │ Moderate ($O(W)$│
│ Edge/Live Replay │ Instant         │ Fast            │ High latency     │ Microsecond     │
│ Sample Efficiency│ Low             │ Moderate        │ Low (needs data) │ High            │
└──────────────────┴─────────────────┴─────────────────┴──────────────────┴─────────────────┘
```

1. **MLP Autoencoders:** Flatten the $W \times C$ window into a static vector. They destroy temporal order, lack translation invariance, and cannot capture the fluid differential dynamics of river hydrographs.
2. **1D-CNN / Temporal Convolutional Networks (TCN):** While 1D convolutions capture local wavelets efficiently, modeling the prolonged 48-hour asymmetric hydrograph (steep rise, protracted exponential decay) requires deep stacks of dilated convolutions with high hyperparameter sensitivity.
3. **Transformers (e.g., Anomaly Transformer, PatchTST):** While attention mechanisms excel on high-dimensional text or multivariate financial series, applying self-attention to smooth, low-channel physical signals often leads to overfitting, high memory overhead ($O(W^2)$), and unacceptable inference latency in streaming IoT gauge backends.
4. **The LSTM Autoencoder (The Chosen Architecture):**
   * **Recurrent Gating:** The LSTM's forget gate ($f_t$), input gate ($i_t$), and cell state ($C_t$) naturally emulate physical water storage and release dynamics. The cell state acts as an analog accumulator of catchment saturation.
   * **Sequence-to-Sequence Bottleneck:** The **Encoder** consumes the input trajectory $X = \{x_1, x_2, \dots, x_W\}$ and compresses it into a compact latent vector $z = h_W$. The **Decoder** reconstructs the expected trajectory $\hat{X} = \{\hat{x}_1, \dots, \hat{x}_W\}$.
   * **Reconstruction Error as Anomaly Score:**
     $$\mathcal{L}_{\text{window}} = \frac{1}{W \cdot C} \sum_{t=1}^{W} \sum_{c=1}^{C} \left( x_{t,c} - \hat{x}_{t,c} \right)^2$$
     Normal sequences reconstruct with minimal MSE. When an anomalous profile enters the window, the latent space—trained purely on normal hydrological dynamics—fails to reconstruct the abnormal pattern, producing an immediate spike in reconstruction error.

### 6.5 Multi-Channel Design: Hydrostatic Head + Kinetic Momentum
HALO's windows provide **two complementary channels**:
* **Channel 0 ($h_t$):** Scaled water level (hydrostatic elevation).
* **Channel 1 ($\Delta h_t / \Delta t$):** Scaled 1-hour rate of change (kinetic momentum).
* **Why both?** A water level of $1.1\,\text{m}$ has entirely different physical implications if the river is rising at $+0.15\,\text{m/h}$ (active flash flood surge) versus falling at $-0.01\,\text{m/h}$ (quiescent post-storm drainage). Providing $\Delta h$ allows the LSTM cell state to immediately condition on trajectory velocity without having to estimate numerical derivatives internally.

---

## 7. Empirical Findings from the Read-Only EDA

To ground all modeling decisions in empirical evidence, a read-only exploratory data analysis was conducted on the clean train data.

### 7.1 Q1: Autocorrelation (ACF) Analysis (Lags 1 to 168 Hours)
* **Water Level Persistence:** The ACF of raw water level **never drops below 0.5 within a full week (168 hours)** for either station!
  * Station 10002: $\text{ACF}(24\text{h}) = 0.8641$, $\text{ACF}(48\text{h}) = 0.7419$, $\text{ACF}(168\text{h}) = 0.5903$
  * Station 10003: $\text{ACF}(24\text{h}) = 0.8844$, $\text{ACF}(48\text{h}) = 0.8027$, $\text{ACF}(168\text{h}) = 0.6616$
* **First Difference:** The ACF of $\Delta h$ drops below $0.5$ at lag 7h (10002) and lag 5h (10003), and below $0.2$ at lag 12h and lag 8h.
* **Model Impact:** Because 24-hour correlation remains as high as $0.88$, a window length of **$W=48$ hours** is strongly recommended to give the LSTM sufficient temporal context to observe complete rising and recession limbs.

### 7.2 Q2: Pre-Event Rise-Time Characteristics
Examining the 48-hour pre-event window for all training events:
* **Lead Time ($p_{90}$ to $p_{99}$ Crossing):**
  * Station 10002: Median = **29.0 hours** (range: 8 to 48 hours).
  * Station 10003: Median = **27.0 hours** (range: 5 to 48 hours).
* **Maximum 1-Hour Rise:**
  * In **80.0%** (10002) and **98.3%** (10003) of training events, the maximum 1-hour rise inside the 48h pre-window exceeded the train-normal 99th percentile of hourly changes ($0.030\,\text{m}$ and $0.042\,\text{m}$).
* **Model Impact:** Because the median rise lead time is 27–29 hours, an LSTM autoencoder operating on a 24h or 48h window will exhibit elevated reconstruction errors approximately **one day before the river stage reaches peak flood levels**.

### 7.3 Q3: Rate-of-Change Baselines vs. Level Thresholds
We evaluated sliding window detection rates on held-out validation and test sets:
* **Train-Normal Absolute Change Percentiles:**
  * Station 10002: 1h $p_{99.9} = 0.048\,\text{m}$, 3h $p_{99.9} = 0.137\,\text{m}$, 6h $p_{99.9} = 0.254\,\text{m}$
  * Station 10003: 1h $p_{99.9} = 0.087\,\text{m}$, 3h $p_{99.9} = 0.251\,\text{m}$, 6h $p_{99.9} = 0.434\,\text{m}$
* **Held-Out Event Window Detection:**
  * Baseline (a) [Level $> p_{99}$]: Catches **100.0%** of proxy-event windows across both validation and test splits.
  * Baseline (b) [3h Change $> p_{99.9}$]: Catches only **24.2% to 43.4%** of event windows.
* **Model Impact:** Rapid rate-of-change is an effective early trigger, but it cannot serve as a solitary anomaly detector because broad, sustained high-water crests have near-zero $\Delta h$. The LSTM autoencoder must match or exceed Baseline (a) while firing earlier during the rising limb.

### 7.4 Q4: Climatological Seasonality
* Station 10002: Overall $\sigma = 0.2155\,\text{m}$; monthly median range = $0.3130\,\text{m}$ (**1.45×** overall std).
* Station 10003: Overall $\sigma = 0.2750\,\text{m}$; monthly median range = $0.4280\,\text{m}$ (**1.56×** overall std).
* Both stations exhibit classic UK pluvial regimes: high water from November to January (median $\approx 0.64\,\text{m}$ / $1.15\,\text{m}$) and low baseflow from July to August (median $\approx 0.36\,\text{m}$ / $0.78\,\text{m}$).
* **Model Impact:** Seasonality is substantial but continuous. Fitting a station-specific `StandardScaler` on normal training hours successfully normalises the distribution without requiring complex seasonal differencing.

### 7.5 Q5: Rainfall Analysis & The Missing Data Discovery
A crucial discovery was made regarding the two precipitation columns in the raw data:
* **`precipitation_cehgear`:** 100% complete from 1990 to 2017; **0.0% coverage from 2018 to 2022**.
* **`precipitation_gradgb`:** 0.0% coverage from 1990 to 2005; **94.1% to 99.6% coverage from 2006 to 2022**.
* The two products are **mutually exclusive** across the 32-year timeline. No single precipitation product covers the full period without a complex, uncalibrated hybrid stitch.
* **Cross-Correlation (Rainfall $\rightarrow \Delta h$):**
  * Station 10002: Correlation peaks at **lag 7–8 hours** ($r = +0.4367$).
  * Station 10003: Correlation peaks at **lag 4–5 hours** ($r = +0.5252$).
* **Model Impact:** Because catchment response is lagged (4–8h) and precipitation data is disjoint across years, **relying strictly on river stage and its velocity is the only robust, production-viable solution** for Phase 1.

### 7.6 Q6: Window-Size Optimization ($W=24$ vs. $W=48$)
We audited 165,000+ normal training windows for both context sizes:
* **Flat-Run Hours Presence:**
  * $W=24$: **30.3%** (10002) and **29.8%** (10003) of normal windows contain at least one flat-run hour.
  * $W=48$: **40.9%** (10002) and **40.6%** (10003) of normal windows contain flat-run hours.
* **Within-Window Level Variance:**
  * $W=24$: Median variance is very small ($3.1 \times 10^{-5}$ to $3.6 \times 10^{-5}\,\text{m}^2$; $p_{95} \approx 0.005$ to $0.007\,\text{m}^2$).
  * $W=48$: Median variance quadruples ($1.1 \times 10^{-4}$ to $1.4 \times 10^{-4}\,\text{m}^2$; $p_{95} \approx 0.014$ to $0.019\,\text{m}^2$).
* **Model Impact:** $W=48$ exhibits substantially richer internal variance and provides the autoencoder with enough historical trajectory to differentiate between diurnal noise and true hydrologic surges.

---

## 8. Current State & Deliverables Inventory

All data engineering, verification, and artifact compilation are complete. Below is the verified catalog of deliverables:

### 8.1 Primary Machine Learning Windows (`halo/data/windows/`)
All tensor files have been verified with complete schemas (`X`, `y_window`, `end_timestamp`, `is_normal_window`, `has_jump`):

| File Name | Window ($W$) | Split | Tensor Shape ($N, W, C$) | Anomaly Windows | Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `station_10002_train_normal_W24.npz` | 24 | Train | $(163765, 24, 2)$ | 0 | Baseline training set ($W=24$) |
| `station_10002_train_normal_W48.npz` | 48 | Train | $(162346, 48, 2)$ | 0 | **Recommended training set ($W=48$)** |
| `station_10002_val_W24.npz` | 24 | Val | $(56079, 24, 2)$ | 1,153 | In-domain validation ($W=24$) |
| `station_10002_val_W48.npz` | 48 | Val | $(56055, 48, 2)$ | 1,590 | **Recommended validation set ($W=48$)** |
| `station_10002_test_W24.npz` | 24 | Test | $(56080, 24, 2)$ | 1,324 | In-domain test ($W=24$) |
| `station_10002_test_W48.npz` | 48 | Test | $(56056, 48, 2)$ | 1,918 | **Recommended test set ($W=48$)** |
| `station_10003_train_normal_W24.npz` | 24 | Train | $(163872, 24, 2)$ | 0 | Held-out station train-normal ($W=24$) |
| `station_10003_train_normal_W48.npz` | 48 | Train | $(162553, 48, 2)$ | 0 | Held-out station train-normal ($W=48$) |
| `station_10003_val_W24.npz` | 24 | Val | $(56079, 24, 2)$ | 1,254 | Generalization validation ($W=24$) |
| `station_10003_val_W48.npz` | 48 | Val | $(56055, 48, 2)$ | 1,758 | Generalization validation ($W=48$) |
| `station_10003_test_W24.npz` | 24 | Test | $(56080, 24, 2)$ | 721 | Generalization test ($W=24$) |
| `station_10003_test_W48.npz` | 48 | Test | $(56056, 48, 2)$ | 1,105 | Generalization test ($W=48$) |

### 8.2 Synthetic Test Sets (`halo/data/windows/`)
Controlled anomaly injection benchmarks (seed 42, 10% injection rate into normal test windows):
* `station_10002_test_synthetic_W24.npz` & `W48.npz`: Headline anomalies (`spike`, `rapid_rise`, `level_shift`).
* `station_10003_test_synthetic_W24.npz` & `W48.npz`: Generalization headline synthetic anomalies.
* `station_10002_test_synthetic_hard.npz`: Hard anomalies (`flatline` and `flat_high`).
* `station_10003_test_synthetic_hard.npz`: Generalization hard synthetic anomalies.

### 8.3 Station Scalers (`halo/data/windows/`)
* `scaler_10002.pkl`: `StandardScaler` ($\mu = 0.536062\,\text{m}$, $\sigma = 0.186967\,\text{m}$) fitted on 165,168 train-normal hours.
* `scaler_10003.pkl`: `StandardScaler` ($\mu = 0.985457\,\text{m}$, $\sigma = 0.237426\,\text{m}$) fitted on 165,185 train-normal hours.

### 8.4 Consolidated Master Raw Dataset (`halo/data/halo_master_dataset.csv`)
* **Size:** 76.57 MB | **Rows:** 561,024 hourly timestamps | **Columns:** 21
* Merges both Station 10002 and Station 10003 across their full 32-year record.
* Includes all raw features, scaled features, rate-of-change channels, quality flags, event IDs, near-event buffers, and normal masks.

### 8.5 Live Feed Replay Segments (`halo/data/replay/`)
* `station_10002_replay_30d.csv` & `station_10003_replay_30d.csv`: Pristine 720-hour continuous test segments for streaming replay into the Phase 2 live dashboard.

### 8.6 Developer Loader Module (`halo/data/windows/loader.py`)
```python
import sys
sys.path.insert(0, "halo/data")
from windows.loader import load_halo, load_synthetic

# One-liner loading:
X_train, X_val, X_test, y_val, y_test, scaler, meta = load_halo(station=10002, W=48)
# X_train: (162346, 48, 2)  float32
```

---

## 9. Next Steps: LSTM Autoencoder Architecture Specification

With dataset preparation 100% complete and verified, the next phase is model construction. The recommended initial model configuration derived from our findings is:

1. **Input Shape:** `(batch_size, 48, 2)` (48 hours, 2 channels: scaled level, scaled $\Delta h$).
2. **Encoder Architecture:**
   * `LSTM(units=64, return_sequences=True)` + `Dropout(0.1)`
   * `LSTM(units=32, return_sequences=False)` $\rightarrow$ Latent Bottleneck: vector of size 32.
3. **Decoder Architecture:**
   * `RepeatVector(48)`
   * `LSTM(units=32, return_sequences=True)`
   * `LSTM(units=64, return_sequences=True)`
   * `TimeDistributed(Dense(2))` $\rightarrow$ Reconstructed sequence `(batch_size, 48, 2)`.
4. **Loss Function:** Masked Mean Squared Error (MSE) or Huber Loss (robust to boundary noise).
5. **Optimizer:** Adam ($\text{lr} = 10^{-3}$, cosine decay schedule).
6. **Threshold Calibration:** Fit reconstruction error threshold $\tau$ on the validation normal reconstruction error distribution ($\tau = \mu_{\text{val\_normal}} + 3 \sigma_{\text{val\_normal}}$ or 99.5th percentile).

*This concludes the complete data engineering, quality verification, and research phase for Project HALO.*
