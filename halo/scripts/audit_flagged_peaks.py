"""
audit_flagged_peaks.py
======================
For each of the 7 headline CWC stations, compare the original (mad_floor=0.15)
clean CSVs against the sensitivity (mad_floor=0.05) clean CSVs:

1. Max gauge height before vs after
2. Count of high_water_event hours before vs after
3. For every point newly flagged suspect under 0.05 m (but NOT under 0.15 m):
   - Is it on a rising limb?  (previous 6 hours show net upward trend)
   - Does it lie above p95?   (would be a real flood peak)
   Both conditions together = "potential flood-peak suppression" (the dangerous case).

Outputs:
  reports/cwc_flagged_peaks_audit.csv    — per-flagged-point detail
  reports/cwc_max_events_before_after.csv — per-station max/event summary
"""

import os, sys
import pandas as pd
import numpy as np

BASE = r"F:\MINOR PROJECT\halo"
CLEAN_015 = os.path.join(BASE, "data", "clean")           # mad_floor=0.15
CLEAN_005 = os.path.join(BASE, "data", "clean_floor005")  # mad_floor=0.05
REPORTS   = os.path.join(BASE, "reports")
os.makedirs(REPORTS, exist_ok=True)

HEADLINE_STATIONS = {
    "Adityapur":    "adityapur",
    "Ghatsila":     "ghatsila",
    "Muri":         "muri",
    "Gopiballavpur":"gopiballavpur",
    "Jamshedpur":   "jamshedpur",
    "Jamsholaghat": "jamsholaghat",
    "Rajghat":      "rajghat",
}

def load_clean(folder, slug):
    """Load cwc_{slug}_clean.csv from folder. Parse timestamp."""
    path = os.path.join(folder, f"cwc_{slug}_clean.csv")
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df

rows_audit   = []
rows_summary = []

for station, slug in HEADLINE_STATIONS.items():
    print(f"\n=== {station} ===")

    # ------------------------------------------------------------------ #
    # Load both versions
    # ------------------------------------------------------------------ #
    df15 = load_clean(CLEAN_015, slug)
    df05 = load_clean(CLEAN_005, slug)

    wl15 = df15["water_level"]
    wl05 = df05["water_level"]

    # ------------------------------------------------------------------ #
    # Per-station percentiles from original (0.15 m) clean data
    # (use all non-NaN rows)
    # ------------------------------------------------------------------ #
    p95 = float(np.nanpercentile(wl15.dropna(), 95))
    p99 = float(np.nanpercentile(wl15.dropna(), 99))

    max_wl_015 = float(np.nanmax(wl15))
    max_wl_005 = float(np.nanmax(wl05))

    # high_water_event count
    hwe_015 = int(df15["high_water_event"].sum()) if "high_water_event" in df15.columns else 0
    hwe_005 = int(df05["high_water_event"].sum()) if "high_water_event" in df05.columns else 0

    rows_summary.append({
        "station": station,
        "p95_m":   round(p95, 3),
        "p99_m":   round(p99, 3),
        "max_wl_015_m": round(max_wl_015, 3),
        "max_wl_005_m": round(max_wl_005, 3),
        "max_wl_change_m": round(max_wl_005 - max_wl_015, 3),
        "hwe_count_015": hwe_015,
        "hwe_count_005": hwe_005,
        "hwe_change": hwe_005 - hwe_015,
    })

    print(f"  p95={p95:.3f} m  p99={p99:.3f} m")
    print(f"  max_wl  0.15={max_wl_015:.3f}  0.05={max_wl_005:.3f}")
    print(f"  hwe     0.15={hwe_015}  0.05={hwe_005}")

    # ------------------------------------------------------------------ #
    # Find rows newly flagged under 0.05 m but NOT under 0.15 m
    # ------------------------------------------------------------------ #
    # Both CSVs are on the same 1-hr grid; merge on timestamp
    merged = pd.merge(
        df15[["timestamp", "water_level", "suspect_value", "was_filled",
              "high_water_event"]].rename(columns={
                  "water_level":   "wl_015",
                  "suspect_value": "sv_015",
                  "was_filled":    "wf_015",
                  "high_water_event": "hwe_015"}),
        df05[["timestamp", "water_level", "suspect_value", "was_filled",
              "high_water_event"]].rename(columns={
                  "water_level":   "wl_005",
                  "suspect_value": "sv_005",
                  "was_filled":    "wf_005",
                  "high_water_event": "hwe_005"}),
        on="timestamp", how="inner"
    )

    # Newly flagged = suspect under 0.05 but NOT under 0.15
    # (was_filled may differ too; use suspect_value as the primary flag)
    sv015 = merged["sv_015"].fillna(False).astype(bool)
    sv005 = merged["sv_005"].fillna(False).astype(bool)
    newly_flagged = merged[sv005 & ~sv015].copy()

    print(f"  Newly flagged under 0.05 m floor: {len(newly_flagged)} rows")

    if len(newly_flagged) == 0:
        continue

    # ------------------------------------------------------------------ #
    # For each newly flagged row, check rising limb + p95 exceedance
    # We look at the RAW value from df15 (the pre-filter series) —
    # but df15 already has suspect rows set to NaN/interpolated.
    # So use df05["wl_005"] as the interpolated value, and check whether
    # the RAW value (before flagging) exceeded p95.
    # 
    # Heuristic for "raw value":
    #   Under 0.15 m the point was NOT flagged, so wl_015 = raw value.
    #   (If wl_015 is NaN it was flagged for a different reason.)
    # ------------------------------------------------------------------ #
    # Build a full timestamp-indexed series of wl_015 for neighbour lookup
    ts_to_wl015 = df15.set_index("timestamp")["water_level"]

    for _, row in newly_flagged.iterrows():
        ts       = row["timestamp"]
        raw_wl   = row["wl_015"]   # this is what the HALO 0.15 version kept
        interp_wl = row["wl_005"]  # what 0.05 version replaced it with

        # Rising limb: previous 6 hours upward trend
        prev_ts = [ts - pd.Timedelta(hours=h) for h in range(1, 7)]
        prev_vals = [ts_to_wl015.get(t, np.nan) for t in prev_ts]
        prev_valid = [(v, h) for h, v in zip(range(1, 7), prev_vals) if not np.isnan(v)]

        if len(prev_valid) >= 2:
            # Rising limb: slope of linear fit over previous values
            xs = np.array([h for _, h in prev_valid])
            ys = np.array([v for v, _ in prev_valid])
            # Note: h=1 is closest to ts; h=6 is furthest back
            # Positive slope from h=6 to h=1 means rising
            slope = np.polyfit(xs, ys, 1)[0]  # negative slope = rising (larger h = earlier)
            is_rising = bool(slope < 0)        # earlier hours have smaller values
        else:
            is_rising = False
            slope = np.nan

        above_p95  = bool(not np.isnan(raw_wl) and raw_wl > p95)
        is_dangerous = is_rising and above_p95

        hwe_label = bool(row.get("hwe_015", False))

        rows_audit.append({
            "station":        station,
            "timestamp":      ts,
            "raw_wl_015_m":   round(raw_wl, 3)   if not np.isnan(raw_wl) else None,
            "interp_wl_005_m":round(interp_wl, 3) if not np.isnan(interp_wl) else None,
            "p95_m":          round(p95, 3),
            "p99_m":          round(p99, 3),
            "above_p95":      above_p95,
            "is_rising_limb": is_rising,
            "rising_slope_coeff": round(float(slope), 4) if not np.isnan(slope) else None,
            "hwe_label_before": hwe_label,
            "is_dangerous":   is_dangerous,
            "note": ("PEAK SUPPRESSION RISK" if is_dangerous
                     else ("above p95 but not rising" if above_p95
                           else ("rising but below p95" if is_rising
                                 else "below p95, not rising")))
        })

        flag = "*** PEAK SUPPRESSION RISK ***" if is_dangerous else ""
        print(f"    {ts}  raw={raw_wl:.3f}  above_p95={above_p95}  "
              f"rising={is_rising}  {flag}")

# ------------------------------------------------------------------ #
# Save outputs
# ------------------------------------------------------------------ #
df_summary = pd.DataFrame(rows_summary)
df_audit   = pd.DataFrame(rows_audit)

summary_path = os.path.join(REPORTS, "cwc_max_events_before_after.csv")
audit_path   = os.path.join(REPORTS, "cwc_flagged_peaks_audit.csv")

df_summary.to_csv(summary_path, index=False)
df_audit.to_csv(audit_path, index=False)

print(f"\n\n{'='*60}")
print("SUMMARY: Max gauge height and event count before vs after")
print('='*60)
print(df_summary.to_string(index=False))

print(f"\n\n{'='*60}")
print(f"AUDIT: Newly flagged rows under mad_floor=0.05  ({len(df_audit)} total)")
print('='*60)
if len(df_audit) > 0:
    dangerous = df_audit[df_audit["is_dangerous"]]
    print(f"\n  Rows on rising limb AND above p95 (potential flood-peak suppression): {len(dangerous)}")
    if len(dangerous) > 0:
        print(dangerous[["station","timestamp","raw_wl_015_m","p95_m","is_rising_limb","hwe_label_before"]].to_string(index=False))
    else:
        print("  NONE — no newly flagged points lie on a rising limb above p95.")
    print(f"\n  Full audit saved to: {audit_path}")
else:
    print("  No newly flagged points under 0.05 m floor across all 7 stations.")

print(f"\n  Summary saved to: {summary_path}")
print("\nDONE.")
