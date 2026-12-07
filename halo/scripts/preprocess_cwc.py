"""
PROJECT HALO - CWC (India) River Water Level Preprocessing Pipeline
===================================================================
Script: preprocess_cwc.py
Author: Saket / Project HALO
Description:
    Ingests raw Central Water Commission (CWC) hourly river water level telemetry
    for 19 stations in the Subarnarekha and Burhabalang river basins (2021-2025).
    Cleans, quality-checks, reindexes to a strict 1-hour grid, extracts valid
    continuous segments, identifies flood events, and exports clean CSVs matching
    the exact schema, column order, and dtypes of CAMELS-GB station_10002_clean.csv.

Defense / Viva Justifications:
------------------------------
1. Reservoir vs River Station Exclusion:
   - Stations located at dams/barrages (Chandil Dam, Galudih Barrage, Getalsud Reservoir,
     Rd.Bridge D/S of Chandil Dam) are governed by artificial gate operations and
     controlled storage rather than natural catchment rainfall-runoff kinematics.
     They are excluded to test natural river anomaly detection.
2. Absolute Reduced Level (RL) to Gauge Height:
   - CWC raw measurements are absolute Reduced Levels (RL in meters above MSL).
   - In hydrology and for machine learning models, stage is measured as gauge height
     relative to the river bed zero gauge (water_level = raw_level - zero_gauge).
3. Negative Gauge Heights & Datum Issues:
   - Gauge height cannot physically be negative under normal open-channel flow.
   - Negative values indicate sensor zero-offset drift, dry riverbed, or datum discrepancy
     (e.g., Baripada where 93% of readings are below the nominal zero-gauge).
     These are flagged as suspect_value and excluded from modeling.
4. Robust Outlier Filtering (Hampel Filter):
   - Rather than simple standard deviations which are skewed by massive flood waves,
     we employ a localized Hampel identifier (|x - median_7| > 6 * MAD_7).
     A 7-hour centered window (3h past, 3h future) distinguishes true non-physical
     impulse spikes from smooth, rapid flood rises (such as Cyclone Yaas in May 2021).
     A scale floor (0.15m) prevents zero-MAD false alarms during steady low-flow periods.
5. Strict 1-Hour Grid & Gap Interpolation Policy:
   - CWC telemetry is hourly during monsoon (Jun-Oct) but has only ~3 readings/day
     (08:00, 13:00, 18:00) during lean months.
   - Only short sensor dropouts (<= 3 consecutive hours) are linearly interpolated.
   - Long gaps (> 3 hours) are NOT interpolated, because linear interpolation across
     14+ hour gaps fabricates fictitious hydrographs.
   - Windows of length W=48 must never cross a gap boundaries.
6. Event Labeling:
   - High-water events are identified using the station's 99th percentile gauge height.
   - Clusters of high water separated by < 24 hours are merged into single flood episodes.
   - A 24-hour lead-up window prior to each event is labeled as near_event.
   - Normal flow mask is defined as is_normal = (~high_water_event) & (~near_event) & (~suspect_jump).
"""

import os
import re
import sys
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CLEAN_DIR = DATA_DIR / "clean"
EVENTS_DIR = DATA_DIR / "events"
RAW_CWC_PATH = BASE_DIR / "INDIAN DATASET TO BE TESTED" / "rwl_manual_hr_cwc_003_2021_2025.csv"

# Stations to drop: dams, reservoirs, barrage structures
EXCLUDED_DAM_STATIONS = [
    "Chandil Dam",
    "Galudih Barrage",
    "Getalsud Reservoir",
    "Rd.Bridge D/S of Chandil Dam"
]

# Reference columns in exact order matching station_10002_clean.csv
REFERENCE_COLUMNS = [
    "timestamp",
    "precip",
    "precipitation_gradgb",
    "discharge_spec",
    "discharge",
    "discharge_flag",
    "water_level",
    "level_flag",
    "was_filled",
    "flat_run",
    "suspect_jump",
    "suspect_value",
    "split",
    "high_water_event",
    "event_id",
    "near_event",
    "is_normal"
]


def sanitize_station_name(name: str) -> str:
    """Convert station name to a safe, clean snake_case filename slug."""
    s = name.strip().lower()
    s = re.sub(r'[\(\)\.]', '', s)
    s = re.sub(r'[\s\-]+', '_', s)
    s = re.sub(r'_+', '_', s)
    return s.strip('_')


def build_events_and_labels(df: pd.DataFrame, p99_thr: float, merge_gap_h: int = 24, lead_hours: int = 24):
    """
    Applies HALO's exact flood event clustering and near-event labeling:
      1. over = (water_level > p99_thr)
      2. merge runs separated by < merge_gap_h (24h)
      3. assign integer event_id
      4. flag near_event (24h lead-up)
      5. compute is_normal mask
    """
    wl = df["water_level"].to_numpy()
    n = len(df)
    
    # Check exceedance of p99 threshold
    over = (wl > p99_thr).astype(int)
    
    # Merge event runs separated by < merge_gap_h
    in_event = False
    last_end = -1
    for i in range(n):
        if over[i] == 1:
            if not in_event:
                if last_end >= 0 and (i - last_end) < merge_gap_h:
                    over[last_end:i] = 1
                in_event = True
        else:
            if in_event:
                last_end = i
                in_event = False

    df["high_water_event"] = over

    # Assign event IDs
    event_id_arr = np.full(n, np.nan)
    events_list = []
    eid = 0
    in_evt = False
    start_i = None

    for i in range(n):
        if over[i] == 1:
            if not in_evt:
                in_evt = True
                start_i = i
                eid += 1
            event_id_arr[i] = eid
        else:
            if in_evt:
                end_i = i - 1
                events_list.append({
                    "event_id": eid,
                    "start": str(df["timestamp"].iloc[start_i]),
                    "end": str(df["timestamp"].iloc[end_i]),
                    "duration_h": end_i - start_i + 1,
                    "peak_level": float(df["water_level"].iloc[start_i:end_i+1].max()),
                    "split": df["split"].iloc[start_i]
                })
                in_evt = False

    if in_evt:
        end_i = n - 1
        events_list.append({
            "event_id": eid,
            "start": str(df["timestamp"].iloc[start_i]),
            "end": str(df["timestamp"].iloc[end_i]),
            "duration_h": end_i - start_i + 1,
            "peak_level": float(df["water_level"].iloc[start_i:end_i+1].max()),
            "split": df["split"].iloc[start_i]
        })

    df["event_id"] = event_id_arr
    events_df = pd.DataFrame(events_list) if events_list else pd.DataFrame(
        columns=["event_id", "start", "end", "duration_h", "peak_level", "split"]
    )

    # 24h lead-up
    near = np.zeros(n, dtype=bool)
    ts_series = df["timestamp"]
    for _, row in events_df.iterrows():
        ev_start_ts = pd.Timestamp(row["start"])
        lead_start = ev_start_ts - pd.Timedelta(hours=lead_hours)
        mask = (ts_series >= lead_start) & (ts_series < ev_start_ts)
        near[mask.to_numpy()] = True
    df["near_event"] = near.astype(int)

    # is_normal mask: not in event, not in leadup, not a suspect jump
    is_norm = (
        (df["high_water_event"] == 0) &
        (df["near_event"] == 0) &
        (~df["suspect_jump"])
    )
    df["is_normal"] = is_norm.astype(int)

    return df, events_df


def process_cwc_station(raw_df: pd.DataFrame, station_name: str, min_segment_hours: int = 48, mad_floor: float = 0.15) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Cleans and standardizes telemetry for a single CWC station.
    """
    sub = raw_df[raw_df['Station'] == station_name].copy()
    
    # 1. Rename columns
    sub = sub.rename(columns={
        'Station': 'station',
        'Data Acquisition Time': 'timestamp',
        'River Water Level Manual Hourly (meter)': 'raw_level',
        'RL_of_zeroGauge': 'zero_gauge'
    })

    # 2. Parse timestamp explicitly (dd-mm-yyyy HH:MM)
    sub['timestamp'] = pd.to_datetime(sub['timestamp'], format='%d-%m-%Y %H:%M')

    # 3. Deduplicate and sort
    n_raw = len(sub)
    sub = sub.drop_duplicates(subset=['timestamp']).sort_values('timestamp').reset_index(drop=True)
    n_dups = n_raw - len(sub)

    # 4. Convert absolute RL to gauge height (meters)
    zg = float(sub['zero_gauge'].iloc[0])
    sub['water_level'] = sub['raw_level'] - zg

    # 5. Quality Control: Bad values & Outliers
    # A) Negative gauge heights
    neg_mask = sub['water_level'] < 0
    n_neg = int(neg_mask.sum())

    # B) Robust Hampel outlier filter: |x - rolling_med| > 6 * MAD
    wl_clean = sub['water_level'].copy()
    wl_clean[neg_mask] = np.nan

    # Centered 7-step window (prevents flagging real smooth flood rises)
    roll_med = wl_clean.rolling(7, center=True, min_periods=3).median()
    diff = (wl_clean - roll_med).abs()
    roll_mad = diff.rolling(7, center=True, min_periods=3).median()
    scale = roll_mad.clip(lower=mad_floor)  # Scale floor avoids zero-mad division on flat stretches
    outlier_mask = diff > 6 * scale
    n_outliers = int(outlier_mask.sum())

    # Set suspect_value flag and replace bad values with NaN
    suspect_value = neg_mask | outlier_mask
    sub['suspect_value'] = suspect_value
    sub.loc[suspect_value, 'water_level'] = np.nan

    # 6. Reindex to strict 1-hour grid
    start_ts = sub['timestamp'].min()
    end_ts = sub['timestamp'].max()
    full_idx = pd.date_range(start_ts, end_ts, freq='1h')
    grid_df = pd.DataFrame({'timestamp': full_idx})
    
    merged = pd.merge(grid_df, sub[['timestamp', 'water_level', 'suspect_value']], on='timestamp', how='left')
    merged['suspect_value'] = merged['suspect_value'].infer_objects(copy=False).fillna(False).astype(bool)

    # 7. Interpolate gaps <= 3 consecutive hours only
    is_nan = merged['water_level'].isna()
    run_id = (is_nan != is_nan.shift()).cumsum()
    run_lengths = is_nan.groupby(run_id).transform('sum')
    short_gap = is_nan & (run_lengths <= 3)

    interp_wl = merged['water_level'].interpolate(method='linear', limit=3, limit_direction='forward')
    merged['water_level_filled'] = np.where(short_gap, interp_wl, merged['water_level'])
    merged['was_filled'] = short_gap

    # 8. Extract continuous hourly segments
    valid = ~merged['water_level_filled'].isna()
    seg_blocks = (valid != valid.shift()).cumsum()
    seg_lengths = valid.groupby(seg_blocks).transform('sum')

    # Filter: retain rows that belong to valid continuous segments of at least min_segment_hours (48h)
    usable_mask = valid & (seg_lengths >= min_segment_hours)
    clean_df = merged[usable_mask].copy().reset_index(drop=True)

    if len(clean_df) == 0:
        return pd.DataFrame(), pd.DataFrame(), {
            "station": station_name,
            "usable_windows": 0,
            "hourly_days": 0,
            "negatives": n_neg,
            "outliers": n_outliers,
            "error": "No continuous segments >= 48 hours"
        }

    clean_df['water_level'] = clean_df['water_level_filled']

    # 9. Compute Informational Flags: flat_run & suspect_jump
    # flat_run: run of identical consecutive values >= 6 hours
    val_change = (clean_df['water_level'] != clean_df['water_level'].shift())
    flat_run_id = val_change.cumsum()
    flat_lens = clean_df.groupby(flat_run_id)['water_level'].transform('count')
    clean_df['flat_run'] = flat_lens >= 6

    # suspect_jump: hourly change > 5 * p99.9 hourly change
    chg = clean_df['water_level'].diff().abs()
    p999_chg = float(np.nanpercentile(chg.dropna(), 99.9)) if len(chg.dropna()) else 0.1
    clean_df['suspect_jump'] = chg > 5.0 * p999_chg

    # 10. Split assignment: all rows set to 'test' as required for zero-shot testing
    clean_df['split'] = 'test'

    # 11. Event Labels & Normal Mask (using station's own 99th percentile)
    p99_thr = float(np.percentile(clean_df['water_level'], 99.0))
    p75_thr = float(np.percentile(clean_df['water_level'], 75.0))
    clean_df, events_df = build_events_and_labels(clean_df, p99_thr=p99_thr, merge_gap_h=24, lead_hours=24)

    # 12. Complete schema with placeholder columns
    clean_df['precip'] = np.nan
    clean_df['precipitation_gradgb'] = np.nan
    clean_df['discharge_spec'] = np.nan
    clean_df['discharge'] = np.nan
    clean_df['discharge_flag'] = 100
    clean_df['level_flag'] = np.where(clean_df['suspect_value'], 1, np.where(clean_df['was_filled'], 2, 0))

    # Format timestamp as string 'YYYY-MM-DD HH:MM:SS'
    clean_df['timestamp'] = clean_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')

    # Select and reorder columns to match station_10002_clean.csv exactly
    final_df = clean_df[REFERENCE_COLUMNS].copy()

    # Calculate segment metrics
    # Re-identify continuous segments within final_df to count usable windows
    ts_p = pd.to_datetime(final_df['timestamp'])
    gap_after = (ts_p.diff().dt.total_seconds() != 3600).astype(int)
    seg_ids = gap_after.cumsum()
    segment_counts = final_df.groupby(seg_ids).size()
    usable_windows = int(sum(max(0, l - 48 + 1) for l in segment_counts))

    min_lvl = float(final_df['water_level'].min())
    max_lvl = float(final_df['water_level'].max())

    stats = {
        "station": station_name,
        "zero_gauge": zg,
        "raw_rows": n_raw,
        "duplicates": n_dups,
        "negatives": n_neg,
        "outliers": n_outliers,
        "hourly_days": round(len(final_df) / 24.0, 1),
        "continuous_segments_ge_48": len(segment_counts),
        "usable_windows_W48": usable_windows,
        "p99_threshold": round(p99_thr, 3),
        "p75_threshold": round(p75_thr, 3),
        "level_min": round(min_lvl, 2),
        "level_max": round(max_lvl, 2),
        "level_range": round(max_lvl - min_lvl, 2),
        "total_events": len(events_df),
        "normal_hours": int(final_df['is_normal'].sum()),
        "event_hours": int(final_df['high_water_event'].sum())
    }

    return final_df, events_df, stats


def main():
    parser = argparse.ArgumentParser(description="Preprocess CWC Indian river dataset to HALO format")
    parser.add_argument("--input", type=str, default=str(RAW_CWC_PATH), help="Path to raw CWC CSV")
    parser.add_argument("--output_dir", type=str, default=str(CLEAN_DIR), help="Output directory for clean CSVs")
    parser.add_argument("--events_dir", type=str, default=str(EVENTS_DIR), help="Output directory for events CSVs")
    parser.add_argument("--mad_floor", type=float, default=0.15, help="Minimum MAD scale floor in meters for Hampel filter")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.events_dir, exist_ok=True)

    print("=" * 80)
    print("PROJECT HALO - CWC (INDIA) RIVER DATASET PREPROCESSING")
    print("=" * 80)
    print(f"Reading raw data: {args.input}")
    
    df = pd.read_csv(args.input)
    all_stations = df['Station'].unique()
    print(f"Found {len(all_stations)} total stations in dataset.")
    print(f"Dropping reservoir/dam stations: {EXCLUDED_DAM_STATIONS}")

    candidate_stations = [s for s in all_stations if s not in EXCLUDED_DAM_STATIONS]
    print(f"Processing {len(candidate_stations)} river stations...\n")

    summary_stats = []

    for st in candidate_stations:
        clean_df, events_df, stats = process_cwc_station(df, st, mad_floor=args.mad_floor)
        summary_stats.append(stats)

        if len(clean_df) > 0:
            slug = sanitize_station_name(st)
            out_csv = Path(args.output_dir) / f"cwc_{slug}_clean.csv"
            clean_df.to_csv(out_csv, index=False)

            events_csv = Path(args.events_dir) / f"events_cwc_{slug}.csv"
            events_df.to_csv(events_csv, index=False)
            print(f"[{st:28s}] Saved: {out_csv.name:28s} | {stats['hourly_days']:6.1f} days | {stats['usable_windows_W48']:5d} W48 windows | Range: {stats['level_min']:5.2f}m - {stats['level_max']:5.2f}m")
        else:
            print(f"[{st:28s}] SKIPPED: Insufficient continuous hourly data ({stats.get('error', '')})")

    # Save summary report table
    df_summary = pd.DataFrame(summary_stats)
    summary_csv = BASE_DIR / "reports" / "cwc_stations_data_quality.csv"
    os.makedirs(summary_csv.parent, exist_ok=True)
    df_summary.to_csv(summary_csv, index=False)

    print("\n" + "=" * 80)
    print("PER-STATION CWC DATA QUALITY & CONTINUOUS SEGMENT SUMMARY")
    print("=" * 80)
    print(df_summary.to_string(index=False))
    print(f"\nSaved full data quality summary table to: {summary_csv}")


if __name__ == "__main__":
    main()
