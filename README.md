# Land surface warming after vegetation loss and building damage in the Gaza Strip

Code, extracted satellite layers and result tables for *Land surface warming after vegetation loss and building damage in the Gaza Strip: a dose–response analysis with Landsat and ECOSTRESS* (Suyog Gautam, Abinash Silwal, Roshan Saud and Narayan Thapa), *Environmental Research Letters*.

Everything needed to reproduce the paper is here, except the UNOSAT damage assessment (see [Damage data](#damage-data)).

## Contents

```
gee/01_extract_landsat.py        grid, static layers and monthly Landsat 8/9 composites (Earth Engine)
gee/02_extract_ecostress.py      ECOSTRESS overpasses on the same grid (run after 01)
gee/03_extract_aerosol.py        monthly MAIAC AOD and Sentinel-5P aerosol index on a 1 km grid (run after 01)

src/gaza_lst_did.py              Landsat analysis: strata, doses, matching, imputation DiD, bootstrap, placebo,
                                 event study, robustness and mechanism checks
src/gaza_ecostress_check.py      ECOSTRESS analysis on the same cells, bins and dates
src/make_paper_figures.py        figures of the paper and supplement

src/checks/contrast_landsat.py               within-Gaza contrasts of table 1 (matched by calendar month)
src/checks/contrast_ecostress.py             ECOSTRESS within-Gaza contrasts (matched by overpass)
src/checks/baselines_and_collapse_controls.py  contrasts under each baseline; controls with NDVI collapse kept
src/checks/sensitivity_variants.py           one setting changed at a time (variants.json, 28 versions)
src/checks/combine_variants.py               stacks the variant outputs into one table
src/checks/cumulative_dose_and_counts.py     cumulative building dose; clear-observation counts
src/checks/block_size.py                     bootstrap and permutation test with 4 km or 8 km blocks
src/checks/aerosol_check.py                  aerosol optical depth and aerosol index checks
src/checks/supplement_tables.py              writes the rows of supplementary tables S11-S14

data/                            the Earth Engine extracts used in the paper (about 90 MB)
results/                         result tables of the paper (CSV, temperatures in °C)
results/checks/                  result tables of the supplementary checks
```

## Reproducing the paper

```bash
pip install -r requirements.txt
# put the UNOSAT file in data/ first (see below)
python src/gaza_lst_did.py
python src/gaza_ecostress_check.py
python src/checks/contrast_landsat.py
python src/checks/contrast_ecostress.py
python src/make_paper_figures.py
```

Run every script from the repository root. The analysis scripts are notebooks saved as Python (`# %%` cells), so they also open cell by cell in VS Code or Jupyter. Bootstrap seeds are fixed in the configuration at the top of each script, so the results come out the same on every run. The full Landsat run with 999 bootstrap draws takes a while; set `N_BOOT` lower for a quick look.

The supplementary checks run after `src/gaza_lst_did.py`:

```bash
python src/checks/baselines_and_collapse_controls.py
python src/checks/cumulative_dose_and_counts.py
python src/checks/block_size.py 40          # 4 km blocks; 80 for 8 km
python src/checks/aerosol_check.py
python src/checks/sensitivity_variants.py base      # and each other name in src/checks/variants.json
python src/checks/combine_variants.py
python src/checks/supplement_tables.py
```

Scratch output from the checks goes to `scratch/`, which git ignores.

### Using the data in this repository

`data/` holds the Earth Engine extracts used in the paper, so you do not need an Earth Engine account to reproduce it. With `FREEZE_DATA = True` (the default in `src/gaza_lst_did.py`), the analysis uses these files as they are. Set it to `False`, or delete files, only if you want to re-extract from Earth Engine; scenes added to the archive later will then change the numbers slightly.

| Path | Content |
|---|---|
| `data/grid.json` | 100 m grid, UTM 36N (EPSG:32636), Gaza Strip plus a 25 km buffer |
| `data/static_raw.npz` | ESA WorldCover 2021 class fractions, SRTM elevation and FAO GAUL country code per cell |
| `data/cells.pkl` | candidate cells: all Gaza land cells and eligible Israeli and Egyptian land cells |
| `data/monthly/YYYY_MM.npz` | per cell and month, Oct 2018 – Sep 2026: LST, NDVI, albedo, the emissivity assumed by the Landsat ST product, clear-observation count and coverage |
| `data/ecostress/inventory.csv` | every ECOSTRESS tile over the region with its time and the share of Gaza that is clear |
| `data/ecostress/scenes/pass_NNNNN.npz` | per overpass and cell: LST, wide-band emissivity and the share of valid 70 m pixels |
| `data/aerosol/YYYY_MM.npz` | per 1 km pixel and month: MAIAC AOD (all days and Landsat days), counts, Sentinel-5P aerosol index |
| `data/naturalearth/ne_50m_admin_0_countries.geojson` | Natural Earth 1:50m country outlines (public domain), used only for the locator inset of figure 1 |

Values in the `.npz` files are int16 with fixed scale factors, described at the top of each `gee/` script. Landsat pixels are masked with QA_PIXEL (fill, dilated cloud, cirrus, cloud, cloud shadow, snow, water), QA_RADSAT and ST_QA ≤ 3 K.

### Re-extracting from Earth Engine

```bash
python gee/01_extract_landsat.py
python gee/02_extract_ecostress.py
python gee/03_extract_aerosol.py
```

You need a Google Earth Engine account and a cloud project; put the project name in `PROJECT` at the top of each script (and in `src/gaza_lst_did.py` and `src/gaza_ecostress_check.py`). Pixels come straight into Python through `ee.data.computePixels`, so nothing goes through Google Drive. Files already on disk are reused, so a stopped run can be restarted.

### Damage data

The building-damage dose comes from the UNOSAT *Gaza Strip Comprehensive Damage Assessment*, imagery of 11 October 2025 (product 4213). It is not redistributed here. Download the File Geodatabase from <https://unosat.org/products/4213> and put the zip in `data/`; `src/gaza_lst_did.py` finds it there, reads it (this needs `geopandas`) and caches the points in `data/unosat_points.csv`. Without the file, the script falls back to the UNOSAT web service, which serves an older assessment (April 2025) and will not reproduce the paper. The per-cell doses used in the paper are in `results/analysis_cells.csv`.

## Result tables

Effects are imputation difference-in-differences estimates in °C against matched land in Israel and Egypt, with the recent pre-war baseline (Oct 2020 – Sep 2023). Unless a file has a `season` column, they are for the dry season (May–Oct). `lo` and `hi` are 95% block-bootstrap intervals (999 draws, 2 km blocks). Dose bins `Q1`–`Q4` are quartiles of dose among treated Gaza cells in each stratum, with the dose range in the label; `none` is Gaza cells below the treatment threshold. Built-up, mixed and bare/sand cells use the UNOSAT building dose (destroyed-equivalent structures per ha); tree-cover and cropland cells use NDVI loss. Contrasts with the `none` bin are matched in time: each treated cell-month (Landsat) or cell-overpass (ECOSTRESS) is compared with the mean effect of the `none` bin of the same stratum in the same month or overpass.

| File | Content | In the paper |
|---|---|---|
| `analysis_cells.csv` | one row per cell in the analysis: location, land cover, stratum, dose, dose bin, match status | Table S2 |
| `imputation_dose_season.csv` | effect by stratum and dose bin, dry and wet season | Table 1, Figure 5 |
| `imputation_contrast_season.csv` | effect of each treated dose bin relative to the `none` bin of the same stratum in the same calendar month | Table 1 |
| `dose_slope_permutation.csv` | dose slope and block-permutation p value | Table 1 |
| `imputation_since_q.csv` | effect by quarter relative to each treated cell's inferred treatment date | Figure 6 |
| `imputation_moy.csv` | effect by calendar month | Figure S3 |
| `imputation_dose_wy_dry.csv` | effect by war-year (Oct–Sep) | Table S6 |
| `event_study_wy_dry.csv` | two-way fixed-effects event study by war-year (intervals clustered by 2 km block) | Figure 4, Table S5 |
| `cell_effects_dry.csv` | per-cell post-war effect | Figure 7 |
| `ecostress_{morning,night}_lst.csv` | ECOSTRESS LST effect by stratum and dose bin | Table S10, Figures 8 and S4 |
| `ecostress_{morning,night}_lst_con.csv` | ECOSTRESS effect of each treated bin relative to the `none` bin in the same overpass | Text S2 |
| `ecostress_morning_lst_twoway.csv`, `ecostress_morning_lst_con_twoway.csv` | morning intervals that also resample overpasses | Table S10, Text S2 |
| `ecostress_{morning,night}_emis.csv` | change in ECOSTRESS wide-band emissivity | Table S10 |
| `checks/contrast_by_baseline.csv` | within-Gaza contrasts under the three baselines | Text S4 |
| `checks/collapse_controls_kept.csv` | estimates with NDVI-collapsed external cells kept as controls | Text S3 |
| `checks/sensitivity_all_variants_dry.csv` | effects and contrasts for each of the 28 settings | Text S6, Table S11 |
| `checks/cumdose_bins.csv`, `checks/cumdose_within_cell.csv` | effects by cumulative building dose; within-cell slopes | Text S6, Table S12 |
| `checks/obs_counts_summary.csv`, `checks/cellmonths_per_cell.csv` | clear observations per cell-month; usable months per cell | Text S1 |
| `checks/aerosol_did_dry.csv`, `checks/lst_drop_hazy.csv`, `checks/corr_tau_aodanom.csv`, `checks/aod_monthly_gaza_vs_control.csv` | aerosol checks | Text S7, Table S13 |
| `checks/blocks_40/`, `checks/blocks_80/` | effects, contrasts and permutation tests with 4 km and 8 km blocks | Text S8, Table S14 |

The other robustness, placebo, balance and mechanism results are written to `data/results/` when you run `src/gaza_lst_did.py`.

## Data sources

- Landsat 8–9 OLI/TIRS Collection 2 Level-2: Earth Resources Observation and Science (EROS) Center (2020), U.S. Geological Survey, doi:10.5066/P9OGBGM6
- ECOSTRESS: Hook, S., Hulley, G. (2022). ECOSTRESS Tiled Land Surface Temperature and Emissivity Instantaneous L2 Global 70 m V002. NASA LP DAAC, doi:10.5067/ECOSTRESS/ECO_L2T_LSTE.002
- ESA WorldCover 10 m 2021 v200: Zanaga et al. (2022), doi:10.5281/zenodo.7254221
- SRTM: Farr et al. (2007), doi:10.1029/2005RG000183
- FAO GAUL 2015 (Google Earth Engine `FAO/GAUL/2015/level0`)
- MODIS MAIAC aerosol optical depth (Earth Engine `MODIS/061/MCD19A2_GRANULES`) and Sentinel-5P aerosol index (`COPERNICUS/S5P/OFFL/L3_AER_AI`)
- Natural Earth 1:50m admin-0 countries (public domain), for the locator inset of figure 1
- UNITAR–UNOSAT (2025). Gaza Strip Comprehensive Damage Assessment, imagery of 11 October 2025, product 4213

All Earth Engine data were accessed in October 2026.

## Licence

Code: MIT (see `LICENSE`). Data and result tables follow the terms of the data sources above.
