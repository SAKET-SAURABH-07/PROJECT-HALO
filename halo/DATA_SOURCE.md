# Data Source – CAMELS-GB v2

> This file documents the origin, licensing, citation and access details for the dataset
> used in **Project HALO**. Keep this file with the repository at all times.
> Last recorded: 2026-10-27

---

## Dataset Identity

| Field | Value |
|-------|-------|
| **Full title** | Catchment boundaries, daily and sub-daily hydrometeorological time series, groundwater level time series and attributes for 671 catchments in Great Britain (CAMELS-GB v2) |
| **Short name** | CAMELS-GB v2 |
| **DOI** | [10.5285/9a46d428-958f-4ac1-86eb-94eee70c0955](https://doi.org/10.5285/9a46d428-958f-4ac1-86eb-94eee70c0955) |
| **Publisher** | NERC EDS Environmental Information Data Centre (EIDC) |
| **Publication date** | 2025-10-21 |
| **Last updated** | 2026-09-01 |
| **Catalogue record** | https://catalogue.ceh.ac.uk/documents/9a46d428-958f-4ac1-86eb-94eee70c0955 |
| **Direct file access** | https://catalogue.ceh.ac.uk/download/9a46d428-958f-4ac1-86eb-94eee70c0955 |

---

## Mandatory Citation

> **Always cite this dataset in any publication, report or presentation that uses the data.**

```
Coxon, G.; Zheng, Y.; Barbedo, R.; Cooper, H.; Fileni, F.; Fowler, H.; Fry, M.;
Green, A.; Gribbin, T.; Harfoot, H.; Lewis, E.; Qiu, X.; Salwey, S.; Wendt, D.E.;
Ribeiro Neto, G. (2025). Catchment boundaries, daily and sub-daily hydrometeorological
time series, groundwater level time series and attributes for 671 catchments in Great
Britain (CAMELS-GB v2). NERC EDS Environmental Information Data Centre.
https://doi.org/10.5285/9a46d428-958f-4ac1-86eb-94eee70c0955
```

### Companion Research Paper

Coxon et al., *CAMELS-GB v2: Hydrometeorological time series and landscape attributes
for 671 catchments in Great Britain*, **Earth System Science Data (ESSD)**.
Available at: https://www.earth-system-science-data.net/

---

## Mandatory Attribution Statement

The following statement **must appear** in any work that uses this dataset:

> "Contains data supplied by UK Centre for Ecology & Hydrology, British Geological Survey,
> Environment Agency, Natural Resources Wales and Scottish Environmental Protection Agency."

Additional notices:

- Contains Natural Resources Wales information © Natural Resources Wales and database right. All rights reserved.
- © UK Centre for Ecology & Hydrology
- © University of Bristol
- Contains Environment Agency information © Environment Agency
- Derived from UK bedrock hydrogeological mapping and UK superficial productivity mapping, BGS © UKRI

---

## Licence

This dataset is available under the **Open Government Licence (OGL)**.

- Licence text: https://eidc.ac.uk/licences/ogl/plain
- Under OGL you may use, adapt and redistribute the data for any purpose
  (commercial or non-commercial) provided the attribution statement above is included.

---

## Dataset Description

CAMELS-GB v2 provides hydro-meteorological timeseries and catchment attributes for
**671 catchments across Great Britain**. It collates:

- River flows
- River levels
- Groundwater levels
- Precipitation
- Potential evapotranspiration
- Temperature

### Temporal Coverage

| Timescale | Period |
|-----------|--------|
| Daily | 1 Oct 1970 – 30 Sep 2022 |
| **Hourly** | **1 Oct 1990 09:00 – 1 Oct 2022 08:00 (UTC)** |
| Groundwater | Variable (7–72 years; earliest records from 1950s) |

> **Project HALO uses the hourly timeseries only** (stations 10002 and 10003).

### Spatial Coverage

- Study area: Great Britain
- Spatial reference system: OSGB 1936 / British National Grid
- Spatial representation: Vector + Tabular (CSV)
- Format: Comma-separated values (CSV), Shapefile

### Catchment Attributes Provided

Topography, climate, hydrology, land cover, soils, hydrogeology, hydrometry,
and human influences.

---

## Stations Used in Project HALO

| Station ID | Quality status | Rows | Period | Level validity |
|------------|---------------|------|--------|---------------|
| **10002** | PASSED | 280,512 | 1990-10-01 09:00 – 2022-10-01 08:00 UTC | 100% |
| **10003** | PASSED | 280,512 | 1990-10-01 09:00 – 2022-10-01 08:00 UTC | 100% |
| 1001 | FAILED (84% valid) | — | — | — |
| 101002 | FAILED (all NaN) | — | — | — |

Raw files retained (unmodified) at: `halo/data/raw/station_10002.csv`, `halo/data/raw/station_10003.csv`

### Hourly CSV Columns (raw files)

| Column | Description |
|--------|-------------|
| `date` | UTC timestamp (hourly) |
| `precipitation_cehgear` | Precipitation – CEH-GEAR product (mm/h). Available ~1990–2017; NaN after 2018. |
| `precipitation_gradgb` | Precipitation – GRAD-GB product (mm/h). Available ~2006–2022; NaN before 2006. |
| `discharge_spec` | Specific discharge (mm/h) |
| `discharge_vol` | Volumetric discharge (m³/s) |
| `discharge_flag` | Quality flag (0=good; 100=estimated) |
| `level` | River water level (metres above river bed) |
| `level_flag` | Quality flag (0=good) |

> **Note:** The two precipitation columns are mutually exclusive in coverage —
> neither spans the full 1990–2022 period alone.

---

## Provenance & Quality Notes

- All underlying source data products have passed their own QA procedures.
- Key uncertainties and limitations are documented in the companion ESSD paper.
- **Dataset update (2026-05-06):** Three files were revised in response to reviewer comments:
  - `CAMELS_GB_v2_climatic_attributes.csv` — NA → NaN for consistency.
  - `CAMELS_GB_v2_groundwaterwell_attributes.csv` — added latitude/longitude columns.
  - `CAMELS_GB_v2_hydrometry_attributes.csv` — added four new quality columns:
    `station_quality_pooling`, `station_quality_qmed`,
    `station_quality_hourlyflow_issues`, `station_quality_hourlyflow_comment`.

---

## Programmatic Access

Bulk download requires a **personal access token** from the EIDC catalogue.

```bash
# wget
wget "https://catalogue.ceh.ac.uk/datastore/eidchub/9a46d428-958f-4ac1-86eb-94eee70c0955/_filename" \
     --header="Authorization: Bearer YOUR_PERSONAL_ACCESS_TOKEN"

# curl
curl "https://catalogue.ceh.ac.uk/datastore/eidchub/9a46d428-958f-4ac1-86eb-94eee70c0955/_filename" \
     -L -O -H "Authorization: Bearer YOUR_PERSONAL_ACCESS_TOKEN"
```

Further help: https://eidc.ac.uk/help/getdata/downloadData#programmaticAccess

---

## Authors

| Name | Affiliation | ORCID |
|------|-------------|-------|
| Coxon, G. | University of Bristol | [0000-0002-8837-460X](https://orcid.org/0000-0002-8837-460X) |
| Zheng, Y. | University of Bristol | [0000-0002-2212-9134](https://orcid.org/0000-0002-2212-9134) |
| Barbedo, R. | UK Centre for Ecology & Hydrology | [0000-0002-3910-9244](https://orcid.org/0000-0002-3910-9244) |
| Cooper, H. | UK Centre for Ecology & Hydrology | [0000-0002-1382-3407](https://orcid.org/0000-0002-1382-3407) |
| Fileni, F. | Newcastle University | [0000-0001-7260-1946](https://orcid.org/0000-0001-7260-1946) |
| Fowler, H. | Newcastle University | [0000-0001-8848-3606](https://orcid.org/0000-0001-8848-3606) |
| Fry, M. | UK Centre for Ecology & Hydrology | [0000-0003-1142-4039](https://orcid.org/0000-0003-1142-4039) |
| Green, A. | Newcastle University | [0000-0002-0306-6457](https://orcid.org/0000-0002-0306-6457) |
| Gribbin, T. | British Geological Survey | [0009-0001-6905-5822](https://orcid.org/0009-0001-6905-5822) |
| Harfoot, H. | Environment Agency | [0009-0002-6095-2356](https://orcid.org/0009-0002-6095-2356) |
| Lewis, E. | University of Manchester | [0000-0001-8840-4621](https://orcid.org/0000-0001-8840-4621) |
| Qiu, X. | Newcastle University | [0009-0007-5901-2283](https://orcid.org/0009-0007-5901-2283) |
| Salwey, S. | Utrecht University | [0000-0002-2100-3142](https://orcid.org/0000-0002-2100-3142) |
| Wendt, D.E. | British Geological Survey | [0000-0003-2315-7871](https://orcid.org/0000-0003-2315-7871) |
| Ribeiro Neto, G. | University of Bristol | [0000-0002-0823-0885](https://orcid.org/0000-0002-0823-0885) |

**Correspondence:** Gemma Coxon — gemma.coxon@bristol.ac.uk

---

## Funding

| Funder | Award |
|--------|-------|
| Medical Research Council | MR/V022857/1 |
| Natural Environment Research Council | NE/X018865/1 |
| UKRI | ST/Y003713/1 |
| European Union (Horizon) | 101075354 |
| Natural Environment Research Council | NE/S007512/1 |

---

## Keywords

catchment · climate · Climate and climate change · Floods and Droughts Digital Research
Infrastructure (FDRI) · geology · Geology and soils · groundwater · hydrology · Hydrology ·
land cover · Land cover · Meteorology · National scale · soil · Soil · Timeseries data

**INSPIRE theme:** Environmental Monitoring Facilities
**Topic categories:** climatologyMeteorologyAtmosphere · inlandWaters

---

## Contacts

| Role | Name / Organisation | Email |
|------|---------------------|-------|
| Author / Point of contact | Gemma Coxon, University of Bristol | gemma.coxon@bristol.ac.uk |
| Publisher / Custodian | NERC EDS Environmental Information Data Centre | info@eidc.ac.uk |
| Rights holder | University of Bristol | — |

---

*Hosted by UK Centre for Ecology & Hydrology (UKCEH) © 2026*
