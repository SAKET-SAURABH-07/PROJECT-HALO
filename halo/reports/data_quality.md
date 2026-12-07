# Data Quality Report

Inclusion rule: `level_valid_pct >= 95.0%` AND `time-grid gap_count == 0`.

## Station 10002  PASS

| Metric | Value |
| --- | --- |
| Rows | 280,512 |
| Date range | 1990-10-01 09:00:00 -> 2022-10-01 08:00:00 |
| Hourly grid regular | True |
| Time-grid gaps | 0 gaps, 0 h total |
| Duplicate timestamps | 0 |
| level NaN | 0 (0.0%) |
| discharge_vol NaN | 0 (0.0%) |
| precipitation_cehgear NaN | 50,385 (17.96%) |
| level_flag != 0 | 0 |
| discharge_flag != 0 | 27,580 |
| level valid (non-NaN & flag=0) % | 100.0% |
| level min | 0.1810 |
| level median | 0.4890 |
| level p99 | 1.3220 |
| level max | 2.6700 |

## Station 10003  PASS

| Metric | Value |
| --- | --- |
| Rows | 280,512 |
| Date range | 1990-10-01 09:00:00 -> 2022-10-01 08:00:00 |
| Hourly grid regular | True |
| Time-grid gaps | 0 gaps, 0 h total |
| Duplicate timestamps | 0 |
| level NaN | 0 (0.0%) |
| discharge_vol NaN | 150,186 (53.54%) |
| precipitation_cehgear NaN | 50,385 (17.96%) |
| level_flag != 0 | 6 |
| discharge_flag != 0 | 159,675 |
| level valid (non-NaN & flag=0) % | 100.0% |
| level min | 0.5970 |
| level median | 0.9420 |
| level p99 | 1.9750 |
| level max | 4.4550 |

## Station 1001  FAIL

> **Exclusion reason:** level valid% = 84.04% < 95.0%

| Metric | Value |
| --- | --- |
| Rows | 280,512 |
| Date range | 1990-10-01 09:00:00 -> 2022-10-01 08:00:00 |
| Hourly grid regular | True |
| Time-grid gaps | 0 gaps, 0 h total |
| Duplicate timestamps | 0 |
| level NaN | 44,763 (15.96%) |
| discharge_vol NaN | 44,763 (15.96%) |
| precipitation_cehgear NaN | 50,385 (17.96%) |
| level_flag != 0 | 44,763 |
| discharge_flag != 0 | 45,570 |
| level valid (non-NaN & flag=0) % | 84.04% |
| level min | 0.4130 |
| level median | 0.7350 |
| level p99 | 1.7900 |
| level max | 3.0760 |

## Station 101002  FAIL

> **Exclusion reason:** level valid% = 0.00% < 95.0%

| Metric | Value |
| --- | --- |
| Rows | 280,512 |
| Date range | 1990-10-01 09:00:00 -> 2022-10-01 08:00:00 |
| Hourly grid regular | True |
| Time-grid gaps | 0 gaps, 0 h total |
| Duplicate timestamps | 0 |
| level NaN | 280,512 (100.0%) |
| discharge_vol NaN | 57,060 (20.34%) |
| precipitation_cehgear NaN | 50,385 (17.96%) |
| level_flag != 0 | 280,512 |
| discharge_flag != 0 | 56,340 |
| level valid (non-NaN & flag=0) % | 0.0% |
| level min | nan |
| level median | nan |
| level p99 | nan |
| level max | nan |

