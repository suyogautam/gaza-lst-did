# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Gaza's land surface temperature after the war: monthly Landsat 8/9 and difference-in-differences
#
# **Project 3, Remote Sensing (Dr. Jun Wang), Fall 2026**
#
# **Question.** How much did daytime land surface temperature (LST) change where buildings, orchards,
# cropland and greenhouses were destroyed, relative to comparable land that wasn't, and does the change
# grow with damage intensity?
#
# **What this notebook does**
#
# | § | step | Earth Engine? |
# |---|---|---|
# | 1 | config, helpers | no |
# | 2 | **cache check**: what's already on disk, and whether Earth Engine is needed at all | no |
# | 3 | GEE login, Gaza / Israel / Egypt boundaries, the 100 m analysis grid | yes |
# | 4 | static layers: elevation, ESA WorldCover 2021 fractions, country, distance to coast and border | yes |
# | 5 | **monthly Landsat 8/9 composites, Oct 2018 – Sep 2026** (LST, NDVI, albedo, emissivity, clear count) | yes |
# | 6 | UNOSAT building/greenhouse damage, by wave → damage dose and timing per cell | no (REST or file) |
# | 7 | NDVI collapse → cropland/orchard destruction dose and timing per cell | no |
# | 8 | land-cover strata, matched control cells in Israel/Egypt, balance table | no |
# | 9 | the panel (cell × month) | no |
# | 10 | first look: coverage, maps, raw time series | no |
# | 11 | DiD by hand (the 2×2 table) | no |
# | 12 | event study by war-year, two-way fixed effects (`pyfixest`, same syntax as R `fixest`) | no |
# | 13 | imputation DiD: effect per pixel-month, dose-response, seasonality, timing, maps | no |
# | 14 | inference: block bootstrap and block permutation | no |
# | 15 | robustness: temporal placebo, other control groups, mechanisms (NDVI, albedo, emissivity) | no |
#
# **Periods.** War-years run October to September so the war start (7 Oct 2023) sits on a boundary.
# Five pre-war years (Oct 2018 – Sep 2023, war-years −5…−1) and three post (Oct 2023 – Sep 2026, war-years 0…2).
# Everything is extracted monthly; aggregate later as you like.
#
# **Run order.** Just run all cells. The first run pulls everything from Earth Engine and caches it under
# `data/` (grid, static layers, 96 monthly files, UNOSAT points). Every later run checks that cache first (§2)
# and only asks Earth Engine for what's missing. If nothing is missing, Earth Engine isn't even initialised.
# Months that ended less than `REFRESH_DAYS` before they were downloaded get re-fetched once, because Landsat
# Level-2 scenes keep arriving for a few weeks after acquisition.

# %%
import os, re, sys, json, math, time, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, ListedColormap, LinearSegmentedColormap
import matplotlib.dates as mdates

warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=FutureWarning)
pd.set_option('display.width', 180)
pd.set_option('display.max_columns', 40)

try:
    import pyfixest as pf
except ImportError:                                   # one-time install into this kernel's environment
    import sys, subprocess
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'pyfixest'])
    import pyfixest as pf
print('pyfixest', pf.__version__)

# %% [markdown]
# ---
# ## 1 · Configuration
#
# Every choice that matters is here. The comments say why each default is what it is.

# %%
CFG = dict(
    PROJECT = 'your-ee-project',        # your Earth Engine cloud project

    # ---- time ------------------------------------------------------------------------------
    T0 = '2018-10-01',                  # first month (start of war-year -5)
    N_MONTHS = 96,                      # Oct 2018 .. Sep 2026 = 5 pre + 3 post war-years
    WAR_MONTH = 60,                     # month index of Oct 2023 (0 = Oct 2018)

    # ---- grid ------------------------------------------------------------------------------
    CRS = 'EPSG:32636',                 # UTM 36N; Gaza and Landsat's own tiles are in this zone
    RES = 100,                          # TIRS is 100 m; the 30 m ST band is resampled, so 100 m is the honest unit
    BUFFER_KM = 25,                     # how far into Israel/Egypt we look for control land

    # ---- Landsat ---------------------------------------------------------------------------
    MAX_SCENE_CLOUD = 80,               # drop near-overcast scenes before compositing (speed only)
    ST_QA_MAX = 3.0,                    # K; drop pixels whose ST uncertainty is above this
    MIN_COVER = 0.5,                    # a 100 m cell-month needs >=50% of its 30 m pixels clear

    # ---- external control land -------------------------------------------------------------
    EXCL_ISRAEL_KM = 7.0,               # Israeli communities within ~7 km were evacuated Oct 2023; military staging
    EXCL_EGYPT_KM = 5.0,                # Egypt's Rafah buffer zone (demolished 2014-2020) and the 2024 enclosure
    ELEV_MARGIN_M = 15,                 # external cells must sit inside Gaza's elevation range +- this
    DCOAST_MARGIN_KM = 2.0,             # ...and inside Gaza's distance-to-coast range + this
    K_MATCH = 3,                        # nearest external neighbours per Gaza cell (with replacement)

    # ---- damage (UNOSAT) -------------------------------------------------------------------
    UNOSAT_FILE = None,                 # path to a downloaded CDA (.gdb / .geojson / .gpkg). None -> REST
    UNOSAT_LAYER = None,                # layer name inside a .gdb, if needed
    UNOSAT_REST = ('https://unosatgis.cern.ch/h/rest/services/CE20231007PSE/'
                   'UNOSAT_Gaza_CDA/FeatureServer/32'),   # 4 Apr 2025 CDA, all earlier waves inside
    # 1 destroyed, 2 severe, 3 moderate; 4 and 11 are both 'possible damage' in the Oct 2025 CDA (their
    # counts at the last wave, 21,669 + 2,167, add up exactly to UNOSAT's 23,836 'possibly damaged');
    # 6 is a legacy 'possible' code (35 points)
    DAMAGE_WEIGHTS = {1: 1.0, 2: 0.75, 3: 0.5, 4: 0.25, 11: 0.25, 6: 0.25},
    EVENT_DOSE_MIN = 1.0,               # weighted structures per cell (1 ha) to count a cell as hit
    EVENT_RULE = 'midpoint',            # damage happened between two UNOSAT waves; date it at the midpoint

    # ---- vegetation destruction (NDVI) -----------------------------------------------------
    NDVI_VEG_MIN = 0.20,                # pre-war mean NDVI for a cell to count as vegetated
    NDVI_DROP_ABS = 0.08,               # anomaly must be below -max(this, K*sd) ...
    NDVI_DROP_SD = 2.0,
    NDVI_PERSIST = 3,                   # ... for this many observed months in a row
    NDVI_LOSS_MIN = 0.15,               # relative NDVI loss below this = 'none'
    NDVI_LOSS_MONTHS = 12,              # loss is measured over the first 12 months after a cell's collapse
    DROP_CHANGED_CONTROLS = True,       # leave out external cells whose own NDVI collapsed after Oct 2023

    # ---- counterfactual baseline (the pre-trend fix) --------------------------------------
    # 'all5'    : cell x calendar-month normal from all 5 pre-war years (original)
    # 'recent3' : only Oct 2020 - Sep 2023 (and later) enter the fit; drops the early years that drift
    # 'trend'   : all 5 years plus a straight-line trend per cell, extrapolated after Oct 2023
    BASELINE = 'recent3',

    # ---- analysis --------------------------------------------------------------------------
    DRY = (5, 6, 7, 8, 9, 10),          # dry season months (irrigation-driven ET contrast peaks here)
    BLOCK_CELLS = 20,                   # 20 x 100 m = 2 km blocks for clustering/bootstrap
    FE2_EXTRA = None,                   # e.g. 'coastband' to let the common shock vary by distance to sea
    N_BOOT = 999,                       # full block bootstrap (re-fits everything each draw; ~2 s per draw)
    N_PERM = 999,
    SEED = 20261006,
    N_WORKERS = 4,                      # parallel Earth Engine requests
    REFRESH_DAYS = 45,                  # re-fetch a month once if it was downloaded < this many days after it ended
    FREEZE_DATA = True,                 # True: use the months in data/monthly as they are (the paper's data);
                                        # False: re-fetch recent months that may have gained scenes

    DATA_DIR = 'data',
    FIG_DIR = 'figures',
)

for d in [CFG['DATA_DIR'], os.path.join(CFG['DATA_DIR'], 'monthly'),
          os.path.join(CFG['DATA_DIR'], 'results'), CFG['FIG_DIR']]:
    os.makedirs(d, exist_ok=True)

# colours: one fixed role per entity (validated categorical slots), diverging blue-gray-red for effects
COL = dict(gaza='#eb6834', control='#2a78d6', third='#1baf7a', ink='#0b0b0b', muted='#52514e', grid='#d9d8d4')
STRATA = ['built', 'greenhouse', 'tree', 'crop', 'bare', 'mixed']
# display names used in every figure (the code keeps the short names)
LABEL = {'built': 'built-up', 'greenhouse': 'greenhouse', 'tree': 'tree cover', 'crop': 'cropland',
         'bare': 'bare/sand', 'mixed': 'mixed'}
DIVERGE = LinearSegmentedColormap.from_list('bgr', ['#104281', '#3987e5', '#f0efec', '#e66767', '#8f1d1d'])
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': COL['muted'], 'axes.labelcolor': COL['ink'],
                     'xtick.color': COL['muted'], 'ytick.color': COL['muted'],
                     'axes.grid': True, 'grid.color': COL['grid'], 'grid.linewidth': 0.6,
                     'lines.linewidth': 2, 'font.size': 10})

# %% [markdown]
# ### Helpers: months, the grid, UTM, packing

# %%
T0 = pd.Timestamp(CFG['T0'])
MONTHS = pd.date_range(T0, periods=CFG['N_MONTHS'], freq='MS')
MOY = MONTHS.month.to_numpy()                                   # calendar month of each index
WY = (np.arange(CFG['N_MONTHS']) // 12) - 5                     # war-year: -5 .. 2
W0 = CFG['WAR_MONTH']
assert MONTHS[W0] == pd.Timestamp('2023-10-01')

def month_index(d):
    d = pd.to_datetime(d)
    return (d.year - T0.year) * 12 + (d.month - T0.month)

def ll_to_utm(lon, lat, zone=36):
    """WGS84 lon/lat -> UTM (northern hemisphere). Snyder's series; mm-level vs pyproj here."""
    a = 6378137.0; f = 1 / 298.257223563; k0 = 0.9996
    e2 = f * (2 - f); ep2 = e2 / (1 - e2); e4 = e2 * e2; e6 = e4 * e2
    lon0 = np.radians((zone - 1) * 6 - 180 + 3)
    phi = np.radians(np.asarray(lat, float)); lam = np.radians(np.asarray(lon, float))
    N = a / np.sqrt(1 - e2 * np.sin(phi) ** 2); T = np.tan(phi) ** 2
    C = ep2 * np.cos(phi) ** 2; A = np.cos(phi) * (lam - lon0)
    M = a * ((1 - e2/4 - 3*e4/64 - 5*e6/256) * phi - (3*e2/8 + 3*e4/32 + 45*e6/1024) * np.sin(2*phi)
             + (15*e4/256 + 45*e6/1024) * np.sin(4*phi) - (35*e6/3072) * np.sin(6*phi))
    x = k0 * N * (A + (1 - T + C) * A**3 / 6 + (5 - 18*T + T**2 + 72*C - 58*ep2) * A**5 / 120) + 500000.0
    y = k0 * (M + N * np.tan(phi) * (A**2 / 2 + (5 - T + 9*C + 4*C**2) * A**4 / 24
                                     + (61 - 58*T + T**2 + 600*C - 330*ep2) * A**6 / 720))
    return x, y

GRID_FILE = os.path.join(CFG['DATA_DIR'], 'grid.json')
STATIC_FILE = os.path.join(CFG['DATA_DIR'], 'static_raw.npz')
CELLS_FILE = os.path.join(CFG['DATA_DIR'], 'cells.pkl')
MONTH_DIR = os.path.join(CFG['DATA_DIR'], 'monthly')
UNOSAT_CACHE = os.path.join(CFG['DATA_DIR'], 'unosat_points.csv')
RES_DIR = os.path.join(CFG['DATA_DIR'], 'results')

# monthly bands and how they are packed to int16 on disk (value = int / scale)
MBANDS = {'LST': 100.0, 'NDVI': 10000.0, 'ALB': 10000.0, 'EMIS': 10000.0, 'N': 100.0, 'COV': 10000.0}
NA16 = -32768

def pack(a, scale):
    q = np.clip(np.round(np.asarray(a, np.float64) * scale), -32767, 32767)
    q[~np.isfinite(q)] = NA16
    return q.astype(np.int16)

def unpack(q, scale):
    a = q.astype(np.float32) / scale
    a[q == NA16] = np.nan
    return a

def month_file(i):
    return os.path.join(MONTH_DIR, f'{MONTHS[i]:%Y_%m}.npz')

def save_month(i, full, n_scenes, cells_flat):
    """full: dict band -> (H, W) float array on the grid. Only candidate cells are kept on disk."""
    out = {b: pack(full[b].ravel()[cells_flat], s) for b, s in MBANDS.items()}
    np.savez_compressed(month_file(i), n_scenes=n_scenes, saved=time.time(), **out)

def figsave(fig, name):
    fig.savefig(os.path.join(CFG['FIG_DIR'], name), dpi=200, bbox_inches='tight')

# %% [markdown]
# ### Candidate cells from the static layers
#
# `build_cells` turns the static rasters into one row per 100 m cell that we might ever use: every Gaza cell,
# plus every land cell in Israel/Egypt that (a) is outside the border exclusion, (b) sits inside Gaza's
# elevation range, and (c) is no farther from the sea than Gaza's farthest cell. That's the
# "nearby land at similar elevation" pool; matching in §8 narrows it further.

# %%
WC_CLASSES = {'f_tree': 10, 'f_shrub': 20, 'f_grass': 30, 'f_crop': 40, 'f_built': 50, 'f_bare': 60, 'f_water': 80}

def build_cells(grid, st, cfg):
    H, W, R = grid['H'], grid['W'], grid['RES']
    country = np.nan_to_num(st['country']).astype(int)          # 1 Gaza, 2 Israel, 3 Egypt, 0 other/sea
    fw = st['f_water']
    wet = (country == 0) & (~np.isfinite(fw) | (fw >= 0.5))
    lab, _ = ndimage.label(wet)
    edge = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])) - {0}
    # the sea = the largest wet component that touches the grid edge
    sizes = {k: (lab == k).sum() for k in edge}
    sea = lab == max(sizes, key=sizes.get) if sizes else np.zeros_like(wet)
    dcoast = ndimage.distance_transform_edt(~sea) * R / 1000.0
    gaza = country == 1
    dgaza = ndimage.distance_transform_edt(~gaza) * R / 1000.0
    land = ~sea & np.isfinite(st['elev']) & np.isfinite(st['f_built'])

    gz_elev = st['elev'][gaza & land]; gz_dc = dcoast[gaza & land]
    e_lo, e_hi = np.nanpercentile(gz_elev, 1) - cfg['ELEV_MARGIN_M'], np.nanpercentile(gz_elev, 99) + cfg['ELEV_MARGIN_M']
    dc_hi = np.nanpercentile(gz_dc, 99) + cfg['DCOAST_MARGIN_KM']
    ext = (land & ((country == 2) & (dgaza >= cfg['EXCL_ISRAEL_KM']) | (country == 3) & (dgaza >= cfg['EXCL_EGYPT_KM']))
           & (st['elev'] >= e_lo) & (st['elev'] <= e_hi) & (dcoast <= dc_hi))
    keep = (gaza & land) | ext
    rr, cc = np.nonzero(keep)
    cells = pd.DataFrame({'flat': rr * W + cc, 'row': rr, 'col': cc,
                          'x': grid['X0'] + (cc + 0.5) * R, 'y': grid['Y0'] - (rr + 0.5) * R,
                          'country': country[rr, cc], 'elev': st['elev'][rr, cc],
                          'dcoast_km': dcoast[rr, cc], 'dgaza_km': dgaza[rr, cc]})
    for k in WC_CLASSES:
        cells[k] = np.nan_to_num(st[k][rr, cc])
    cells['gz'] = (cells.country == 1).astype(int)
    b = cfg['BLOCK_CELLS']
    cells['block'] = (cells.row // b) * 10000 + cells.col // b
    cells['coastband'] = np.digitize(cells.dcoast_km, [1, 2.5, 5, 8])
    print(f'Gaza cells {cells.gz.sum():,} | external candidates {(cells.gz == 0).sum():,} '
          f'(Israel {(cells.country == 2).sum():,}, Egypt {(cells.country == 3).sum():,})')
    print(f'Gaza elevation 1-99%: {np.nanpercentile(gz_elev, 1):.0f}-{np.nanpercentile(gz_elev, 99):.0f} m; '
          f'distance to coast up to {np.nanpercentile(gz_dc, 99):.1f} km')
    return cells, dict(sea=sea, dcoast=dcoast, dgaza=dgaza, country=country)

def baseline_stratum(c):
    """Dominant baseline land cover from ESA WorldCover 2021 fractions (priority: built > tree > crop > bare)."""
    s = np.full(len(c), 'mixed', dtype=object)
    s[c.f_bare.to_numpy() >= 0.5] = 'bare'
    s[c.f_crop.to_numpy() >= 0.4] = 'crop'
    s[c.f_tree.to_numpy() >= 0.4] = 'tree'
    s[c.f_built.to_numpy() >= 0.5] = 'built'
    return s

# %% [markdown]
# ---
# ## 2 · Cache check
#
# Looks at `data/` before anything touches Earth Engine. Each item is either on disk (reuse it) or missing
# (fetch it). `cache_settings.json` remembers the settings the cache was built with; if you change one that
# alters the grid or the candidate cells (buffer, resolution, exclusion distances…), the old cache no longer
# lines up and the cell stops you, rather than silently mixing two different grids.

# %%
CACHE_KEYS = ['T0', 'N_MONTHS', 'CRS', 'RES', 'BUFFER_KM', 'MAX_SCENE_CLOUD', 'ST_QA_MAX',
              'EXCL_ISRAEL_KM', 'EXCL_EGYPT_KM', 'ELEV_MARGIN_M', 'DCOAST_MARGIN_KM']
CACHE_CFG = os.path.join(CFG['DATA_DIR'], 'cache_settings.json')
now_cfg = {k: CFG[k] for k in CACHE_KEYS}
if os.path.isfile(CACHE_CFG):
    old_cfg = json.load(open(CACHE_CFG))
    changed = {k: (old_cfg.get(k), v) for k, v in now_cfg.items() if old_cfg.get(k) != v}
    if changed:
        raise RuntimeError(f'Cached data were built with different settings {changed}. Either set them back, '
                           f'or delete the "{CFG["DATA_DIR"]}" folder (or point DATA_DIR somewhere new) to rebuild.')
else:
    json.dump(now_cfg, open(CACHE_CFG, 'w'), indent=1)

def month_ok(i):
    """True if month i is on disk and was downloaded late enough that no more scenes are expected."""
    f = month_file(i)
    if not os.path.isfile(f):
        return False
    with np.load(f) as z:
        saved = float(z['saved']) if 'saved' in z.files else time.time()
    month_end = (MONTHS[i] + pd.offsets.MonthBegin(1)).timestamp()
    settled = month_end + CFG['REFRESH_DAYS'] * 86400
    return saved >= settled or time.time() < settled    # too recent to know yet -> keep it for now

if CFG['FREEZE_DATA']:
    MONTHS_TODO = [i for i in range(CFG['N_MONTHS']) if not os.path.isfile(month_file(i))]
else:
    MONTHS_TODO = [i for i in range(CFG['N_MONTHS']) if not month_ok(i)]
status = {'grid.json': os.path.isfile(GRID_FILE), 'static_raw.npz': os.path.isfile(STATIC_FILE),
          'cells.pkl': os.path.isfile(CELLS_FILE),
          f'monthly ({CFG["N_MONTHS"] - len(MONTHS_TODO)}/{CFG["N_MONTHS"]})': not MONTHS_TODO,
          'unosat_points.csv': os.path.isfile(UNOSAT_CACHE)}
for k, v in status.items():
    print(f'  {"on disk " if v else "MISSING "} {k}')
NEED_EE = not (os.path.isfile(GRID_FILE) and os.path.isfile(STATIC_FILE) and os.path.isfile(CELLS_FILE)
               and not MONTHS_TODO)
print('Earth Engine needed this run:', NEED_EE)


# %% [markdown]
# ---
# ## 3 · Earth Engine: login, boundaries, the analysis grid
#
# Boundaries come from FAO GAUL 2015 (it has a separate "Gaza Strip" unit). If that ever fails, a hand-made
# polygon is used and the area is printed so you can tell; real Gaza is about 365 km².
#
# The grid is a fixed 100 m UTM 36N lattice over Gaza plus `BUFFER_KM`. Every layer is reprojected onto
# exactly this lattice, so a cell index means the same ground everywhere.
#
# This whole cell is skipped when §2 found everything on disk.

# %%
GAZA_FALLBACK = [(34.2181, 31.3236), (34.2670, 31.2165), (34.3743, 31.3276), (34.3925, 31.3735),
                 (34.4108, 31.4195), (34.4451, 31.4537), (34.4953, 31.4762), (34.5257, 31.5133),
                 (34.5465, 31.5548), (34.4906, 31.5960)]

if NEED_EE:
    import ee
    try:
        ee.Initialize(project=CFG['PROJECT'])
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=CFG['PROJECT'])
    print('Earth Engine initialised with project', CFG['PROJECT'])

    gaul = ee.FeatureCollection('FAO/GAUL/2015/level0')
    GAZA = gaul.filter(ee.Filter.eq('ADM0_NAME', 'Gaza Strip'))
    if GAZA.size().getInfo() == 0:
        print('GAUL has no "Gaza Strip" unit here -> using the fallback polygon')
        GAZA = ee.FeatureCollection([ee.Feature(ee.Geometry.Polygon([GAZA_FALLBACK]))])
    ISRAEL = gaul.filter(ee.Filter.eq('ADM0_NAME', 'Israel'))
    EGYPT = gaul.filter(ee.Filter.eq('ADM0_NAME', 'Egypt'))
    print(f"Gaza area: {GAZA.geometry().area(100).getInfo() / 1e6:.0f} km2 (expect ~365)")

    if not os.path.isfile(GRID_FILE):
        bb = GAZA.geometry().bounds(100).coordinates().getInfo()[0]
        lo = [p[0] for p in bb]; la = [p[1] for p in bb]
        # buffer the lon/lat box generously, then snap to the 100 m lattice in UTM
        dlat = CFG['BUFFER_KM'] / 111.0; dlon = CFG['BUFFER_KM'] / (111.0 * math.cos(math.radians(31.4)))
        cx, cy = ll_to_utm(np.array([min(lo) - dlon, max(lo) + dlon, min(lo) - dlon, max(lo) + dlon]),
                           np.array([min(la) - dlat, min(la) - dlat, max(la) + dlat, max(la) + dlat]))
        R = CFG['RES']
        X0 = math.floor(cx.min() / R) * R; Y0 = math.ceil(cy.max() / R) * R
        grid = dict(X0=float(X0), Y0=float(Y0), W=int(math.ceil((cx.max() - X0) / R)),
                    H=int(math.ceil((Y0 - cy.min()) / R)), RES=R, CRS=CFG['CRS'])
        json.dump(grid, open(GRID_FILE, 'w'))

GRID = json.load(open(GRID_FILE))
print('grid:', GRID)

if NEED_EE:
    GRID_PROJ = ee.Projection(GRID['CRS'], [GRID['RES'], 0, GRID['X0'], 0, -GRID['RES'], GRID['Y0']])
    REGION = ee.Geometry.Rectangle([GRID['X0'], GRID['Y0'] - GRID['H'] * GRID['RES'],
                                    GRID['X0'] + GRID['W'] * GRID['RES'], GRID['Y0']],
                                   ee.Projection(GRID['CRS']), False)

    def ee_retry(fn, tries=6):
        for k in range(tries):
            try:
                return fn()
            except Exception as e:                         # 429 / timeouts: back off and retry
                if k == tries - 1:
                    raise
                wait = 5 * 2 ** k
                print(f'   EE error ({str(e)[:80]}...), retry in {wait}s')
                time.sleep(wait)

    def fetch(img, bands, max_bytes=12e6):   # lower max_bytes if a request times out
        """Pull an ee.Image onto GRID as numpy, splitting into row strips under the request limit."""
        H, W, R = GRID['H'], GRID['W'], GRID['RES']
        img = img.select(bands).toFloat().unmask(-9999, False)
        rows = max(1, int(max_bytes // (4 * len(bands) * W)))
        out = {b: np.full((H, W), np.nan, np.float32) for b in bands}
        for r0 in range(0, H, rows):
            h = min(rows, H - r0)
            req = {'expression': img, 'fileFormat': 'NUMPY_NDARRAY',
                   'grid': {'dimensions': {'width': W, 'height': h},
                            'affineTransform': {'scaleX': R, 'shearX': 0, 'translateX': GRID['X0'],
                                                'shearY': 0, 'scaleY': -R, 'translateY': GRID['Y0'] - r0 * R},
                            'crsCode': GRID['CRS']}}
            arr = ee_retry(lambda: ee.data.computePixels(req))
            for b in bands:
                a = np.asarray(arr[b], np.float32)
                a[a <= -9998] = np.nan
                out[b][r0:r0 + h] = a
        return out

# %% [markdown]
# ---
# ## 4 · Static layers
#
# - **Elevation**: SRTM 30 m, averaged to 100 m.
# - **Land cover**: ESA WorldCover 2021 (10 m). For each 100 m cell, the *fraction* of each class. 2021 is
#   pre-war, so this is the baseline and never moves.
# - **Country**: Gaza = 1, Israel = 2, Egypt = 3 (painted from GAUL).

# %%
if not os.path.isfile(STATIC_FILE):
    wc = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map')
    fr = ee.Image.cat([wc.eq(v).rename(k) for k, v in WC_CLASSES.items()])
    fr = fr.reduceResolution(ee.Reducer.mean(), maxPixels=1024).reproject(GRID_PROJ)
    elev = (ee.Image('USGS/SRTMGL1_003').select('elevation').rename('elev')
            .reduceResolution(ee.Reducer.mean(), maxPixels=64).reproject(GRID_PROJ))
    country = (ee.Image(0).paint(ISRAEL, 2).paint(EGYPT, 3).paint(GAZA, 1)
               .rename('country').reproject(GRID_PROJ))
    t_ = time.time()
    st = fetch(fr, list(WC_CLASSES))
    st.update(fetch(elev.addBands(country), ['elev', 'country']))
    np.savez_compressed(STATIC_FILE, **st)
    print(f'static layers fetched in {time.time() - t_:.0f}s')

if not os.path.isfile(CELLS_FILE):
    st = dict(np.load(STATIC_FILE))
    CELLS, _ = build_cells(GRID, st, CFG)
    CELLS['stratum0'] = baseline_stratum(CELLS)
    CELLS.to_pickle(CELLS_FILE)
CELLS = pd.read_pickle(CELLS_FILE)
print(CELLS.groupby(['country', 'stratum0']).size().unstack(fill_value=0))

# %% [markdown]
# ---
# ## 5 · Monthly Landsat 8/9 composites (Oct 2018 – Sep 2026)
#
# For each month, all Landsat 8 and 9 Collection 2 Level-2 scenes over the grid are masked and averaged:
#
# - **mask**: fill, dilated cloud, cirrus, cloud, cloud shadow, snow, water (QA_PIXEL bits 0–5, 7),
#   any saturated band (QA_RADSAT), and ST uncertainty above `ST_QA_MAX`.
# - **LST** = ST_B10 × 0.00341802 + 149 − 273.15 (°C).
# - **NDVI** from SR_B5/SR_B4; **albedo** from Liang (2001) OLI coefficients; **EMIS** is the emissivity the
#   ST algorithm itself assumed (ASTER GED adjusted by NDVI). We keep it to check the emissivity bias later.
# - Mean of clear observations per 30 m pixel, then averaged to 100 m. `N` = mean clear count, `COV` = share
#   of the cell's 30 m pixels with at least one clear look. Cells with `COV < 0.5` are dropped later.
#
# One computePixels call per strip per month, `N_WORKERS` months in parallel; each finished month is saved
# immediately, so you can stop and restart. Only the months §2 flagged as missing are requested.

# %%
if MONTHS_TODO:
    L89 = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
           .merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2')))

    def prep(img):
        qa = img.select('QA_PIXEL')
        bad = 0
        for bit in (0, 1, 2, 3, 4, 5, 7):
            bad = qa.bitwiseAnd(1 << bit).neq(0) if isinstance(bad, int) else bad.Or(qa.bitwiseAnd(1 << bit).neq(0))
        ok = (bad.Not()
              .And(img.select('QA_RADSAT').eq(0))
              .And(img.select('ST_QA').multiply(0.01).lte(CFG['ST_QA_MAX'])))
        sr = img.select(['SR_B2', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7']).multiply(0.0000275).add(-0.2)
        lst = img.select('ST_B10').multiply(0.00341802).add(149.0).subtract(273.15).rename('LST')
        ndvi = sr.normalizedDifference(['SR_B5', 'SR_B4']).rename('NDVI')
        alb = sr.expression('0.356*b2 + 0.130*b4 + 0.373*b5 + 0.085*b6 + 0.072*b7 - 0.0018',
                            {'b2': sr.select('SR_B2'), 'b4': sr.select('SR_B4'), 'b5': sr.select('SR_B5'),
                             'b6': sr.select('SR_B6'), 'b7': sr.select('SR_B7')}).rename('ALB')
        emis = img.select('ST_EMIS').multiply(0.0001).rename('EMIS')
        return ee.Image.cat([lst, ndvi, alb, emis]).updateMask(ok)

    L30 = ee.Projection(GRID['CRS']).atScale(30)

    def monthly_image(i):
        s = MONTHS[i]; e = s + pd.offsets.MonthBegin(1)
        col = (L89.filterBounds(REGION).filterDate(str(s.date()), str(e.date()))
               .filter(ee.Filter.lt('CLOUD_COVER', CFG['MAX_SCENE_CLOUD'])).map(prep))
        n = col.size().getInfo()
        if n == 0:
            return None, 0
        mean = col.mean().setDefaultProjection(L30)
        cnt = col.select('LST').count().unmask(0).setDefaultProjection(L30)
        stack = mean.addBands(cnt.rename('N')).addBands(cnt.gt(0).rename('COV'))
        img = stack.reduceResolution(ee.Reducer.mean(), maxPixels=64).reproject(GRID_PROJ)
        return img, n

    def do_month(i):
        img, n = ee_retry(lambda: monthly_image(i))
        if img is None:
            full = {b: np.full((GRID['H'], GRID['W']), np.nan) for b in MBANDS}
        else:
            full = fetch(img, list(MBANDS))
        save_month(i, full, n, CELLS.flat.to_numpy())
        return i, f'{n} scenes'

    todo = MONTHS_TODO
    print(f'{CFG["N_MONTHS"] - len(todo)} months cached, {len(todo)} to fetch')
    t_ = time.time()
    with ThreadPoolExecutor(CFG['N_WORKERS']) as pool:
        futs = [pool.submit(do_month, i) for i in todo]
        for k, f in enumerate(as_completed(futs), 1):
            i, msg = f.result()
            print(f'  [{k}/{len(todo)}] {MONTHS[i]:%Y-%m}: {msg}  ({time.time() - t_:.0f}s)')
else:
    print('all 96 months already on disk -> nothing sent to Earth Engine')

# %% [markdown]
# ### Load the monthly cube
#
# `load_cube(vars, rows)` returns `{var: array[n_cells, 96]}` for the cells you ask for. NDVI is loaded for
# every candidate (needed for the vegetation treatment and for matching); the rest only for the cells that
# end up in the analysis, to keep memory down.

# %%
def load_cube(vars_, idx=None):
    out = {v: [] for v in vars_}; scenes = []
    for i in range(CFG['N_MONTHS']):
        z = np.load(month_file(i))
        scenes.append(int(z['n_scenes']))
        if len(z['LST']) != len(CELLS):
            raise RuntimeError(f'{month_file(i)} has {len(z["LST"])} cells but cells.pkl has {len(CELLS)}; '
                               f'the cache is from a different grid. Delete it and re-run.')
        for v in vars_:
            a = unpack(z[v], MBANDS[v])
            out[v].append(a if idx is None else a[idx])
    return {v: np.stack(out[v], axis=1) for v in vars_}, np.array(scenes)

NDVI_ALL, SCENES = load_cube(['NDVI'])
NDVI_ALL = NDVI_ALL['NDVI']
print('NDVI cube', NDVI_ALL.shape, '| scenes per month: min', SCENES.min(), 'median', int(np.median(SCENES)))

# %% [markdown]
# ---
# ## 6 · UNOSAT damage → building and greenhouse dose per cell, with timing
#
# UNOSAT's comprehensive damage assessments (CDA) are point files: one point per damaged structure, with the
# damage class and image date at *every* assessment wave (`main_damage_site_class`, `_2`, `_3`, …;
# `sensordate`, `_2`, …). That gives two things per 100 m cell:
#
# - **dose** = Σ weights of damaged structures at the latest wave (destroyed 1, severe 0.75, moderate 0.5,
#   possible 0.25). A cell is 1 ha, so this is "destroyed-equivalent structures per hectare".
# - **timing** = the first wave where the cell's dose reaches `EVENT_DOSE_MIN`. The damage happened sometime
#   between that wave and the previous one, so with `EVENT_RULE='midpoint'` we date it halfway.
#
# Damage only ratchets up (running max across waves), because a reclassification downward is a better image,
# not a rebuilt house. `grouped_damage_classes` separates buildings (1) from greenhouses (2).
#
# **Source**, in this order: `CFG['UNOSAT_FILE']` if you set it; otherwise any downloaded CDA sitting
# beside this notebook or in `data/` (a zipped File Geodatabase, .gpkg or .geojson with unosat/CDA/damage/Gaza in
# its name); otherwise the UNOSAT REST service (4 Apr 2025 CDA). The REST service sometimes refuses queries;
# when that happens the cell stops and tells you to download the file. The downloaded file is also the better
# choice anyway: the Oct 2025 CDA covers damage the April layer misses (Gaza City, Aug–Oct 2025). A shapefile
# won't work, because it cuts field names to 10 characters. After the first success everything is cached in
# `data/unosat_points.csv`; delete that file if you later swap in a newer CDA.

# %%
UNOSAT_SOURCES = [CFG['UNOSAT_REST'],
                  CFG['UNOSAT_REST'].replace('/FeatureServer/', '/MapServer/')]

def fetch_unosat_rest(url, page=500):
    """Page through an ArcGIS REST layer. Raises RuntimeError if the server sends anything but JSON."""
    import requests
    hdr = {'User-Agent': 'Mozilla/5.0 (research script)'}
    rows, off = [], 0
    while True:
        js = None
        for k in range(3):
            try:
                r = requests.get(url + '/query', timeout=180, headers=hdr,
                                 params=dict(where='1=1', outFields='*', returnGeometry='true', outSR=4326,
                                             f='json', resultOffset=off, resultRecordCount=page))
                body = r.text.lstrip()
                if r.status_code == 200 and body.startswith('{'):
                    js = r.json()
                    if 'error' not in js:
                        break
                    print(f'   server error: {js["error"]}')
                else:
                    print(f'   HTTP {r.status_code}, not JSON: {body[:100]!r}')
            except requests.RequestException as e:
                print(f'   request failed: {e}')
            js = None
            time.sleep(3 * 2 ** k)
        if js is None:
            raise RuntimeError(f'{url} did not return data')
        feats = js.get('features', [])
        for f in feats:
            a = dict(f['attributes']); a['lon'] = f['geometry']['x']; a['lat'] = f['geometry']['y']
            rows.append(a)
        off += len(feats)
        print(f'  {off:,} points', end='\r')
        if not feats or (not js.get('exceededTransferLimit', False) and len(feats) < page):
            break
    print()
    return pd.DataFrame(rows)

def find_unosat_file():
    """Look beside the notebook and in data/ for a downloaded CDA (.gdb folder, .gpkg, .geojson, or a .zip of one)."""
    import glob, zipfile
    hits = []
    for folder in ['.', CFG['DATA_DIR'], 'unosat']:
        for pat in ['*.gdb', '*.gpkg', '*.geojson', '*.json', '*.zip']:
            hits += [p for p in glob.glob(os.path.join(folder, pat))
                     if re.search(r'unosat|cda|damage|gaza', os.path.basename(p), re.I)]
    for p in sorted(set(hits), key=os.path.getmtime, reverse=True):
        if p.lower().endswith('.zip'):
            names = zipfile.ZipFile(p).namelist()
            gdb = sorted({n.split('.gdb/')[0] + '.gdb' for n in names if '.gdb/' in n})
            other = [n for n in names if n.lower().endswith(('.gpkg', '.geojson'))]
            if gdb:
                return f'zip://{os.path.abspath(p)}!{gdb[0]}'
            if other:
                return f'zip://{os.path.abspath(p)}!{other[0]}'
            if any(n.lower().endswith('.shp') for n in names):
                print(f'  {p} holds a shapefile; field names get cut to 10 characters, so it can\'t be used')
            continue
        return p
    return None

def read_unosat_file(path, layer=None):
    import geopandas as gpd
    if layer is None:                                     # pick the layer that has the damage-class fields
        try:
            layers = list(gpd.list_layers(path).name)
        except Exception:
            import pyogrio
            layers = [l[0] for l in pyogrio.list_layers(path)]
        for l in layers:
            cols = [c.lower() for c in gpd.read_file(path, layer=l, rows=1).columns]
            if 'main_damage_site_class' in cols:
                layer = l
                break
        if layer is None:
            raise ValueError(f'No layer in {path} has a main_damage_site_class field. Layers: {layers}')
    print(f'  reading layer "{layer}" from {path}')
    g = gpd.read_file(path, layer=layer).to_crs(4326)
    pt = g.geometry if (g.geom_type == 'Point').all() else g.geometry.representative_point()
    u = pd.DataFrame(g.drop(columns='geometry')); u['lon'] = pt.x.to_numpy(); u['lat'] = pt.y.to_numpy()
    return u

if not os.path.isfile(UNOSAT_CACHE):
    u = None
    path = CFG['UNOSAT_FILE'] or find_unosat_file()
    if path:                                              # a downloaded file wins: it's newer than the REST layer
        u = read_unosat_file(path, CFG['UNOSAT_LAYER'])
    else:
        for url in UNOSAT_SOURCES:
            print('trying', url)
            try:
                u = fetch_unosat_rest(url)
                break
            except RuntimeError as e:
                print('  ', e)
    if u is None or u.empty:
        raise RuntimeError(
            'Could not get the UNOSAT damage points: the REST service is not answering queries right now.\n'
            'Fix: download the latest Gaza Strip Comprehensive Damage Assessment (File Geodatabase, zipped) from\n'
            'unosat.org (search "Gaza Strip Comprehensive Damage Assessment") or HDX, drop the .zip into this\n'
            'notebook\'s folder, and re-run this cell. It is found automatically (or set CFG["UNOSAT_FILE"]).')
    u.columns = [c.lower() for c in u.columns]
    for c in u.columns:                                   # dates -> ISO strings so the CSV round-trips
        if pd.api.types.is_datetime64_any_dtype(u[c]):
            u[c] = u[c].dt.strftime('%Y-%m-%d')
    u.to_csv(UNOSAT_CACHE, index=False)
    print(f'saved {len(u):,} points to {UNOSAT_CACHE}')

U = pd.read_csv(UNOSAT_CACHE, low_memory=False)
U.columns = [c.lower() for c in U.columns]

def wave_cols(df, stem):
    found = [c for c in df.columns if re.fullmatch(stem + r'(_\d+)?', c)]
    return sorted(found, key=lambda c: int(c.rsplit('_', 1)[1]) if re.search(r'_\d+$', c) else 1)

CLS_COLS = wave_cols(U, 'main_damage_site_class')
DATE_COLS = wave_cols(U, 'sensordate')
if not CLS_COLS:
    raise ValueError('No main_damage_site_class columns. A shapefile truncates names to 10 characters; '
                     'use the .gdb or GeoJSON version of the CDA, or the REST default.')
nw = min(len(CLS_COLS), len(DATE_COLS))
CLS_COLS, DATE_COLS = CLS_COLS[:nw], DATE_COLS[:nw]

def to_dt(s):
    return pd.to_datetime(s, unit='ms', errors='coerce') if pd.api.types.is_numeric_dtype(s) else pd.to_datetime(s, errors='coerce')

WAVE_DATES = pd.Series([to_dt(U[c]).median() for c in DATE_COLS], index=range(1, nw + 1))
print(f'{len(U):,} UNOSAT points, {nw} waves:')
print(WAVE_DATES.dt.date.to_string())
codes = pd.concat([U[c] for c in CLS_COLS]).value_counts(dropna=True).sort_index()
print('damage class codes seen (all waves):', codes.to_dict())
unknown = sorted(set(codes.index.astype(int)) - set(CFG['DAMAGE_WEIGHTS']))
if unknown:
    print('  codes with no weight (counted as 0):', unknown, '-> check the CDA legend and set DAMAGE_WEIGHTS')
if 'grouped_damage_classes' in U:
    print('grouped_damage_classes:', U.grouped_damage_classes.value_counts().to_dict(), '(1 buildings, 2 greenhouses)')

# %%
def unosat_to_cells(U, cells, grid, cfg):
    if {'x', 'y'} <= set(U.columns):
        x, y = U.x.to_numpy(float), U.y.to_numpy(float)
    else:
        x, y = ll_to_utm(U.lon.to_numpy(float), U.lat.to_numpy(float))
    R = grid['RES']
    r = np.floor((grid['Y0'] - y) / R).astype(int); c = np.floor((x - grid['X0']) / R).astype(int)
    flat = r * grid['W'] + c
    wmat = np.column_stack([U[col].map(cfg['DAMAGE_WEIGHTS']).fillna(0).to_numpy() for col in CLS_COLS])
    wmat = np.maximum.accumulate(wmat, axis=1)                         # damage never goes back down
    grp = U['grouped_damage_classes'].fillna(1).astype(int).to_numpy() if 'grouped_damage_classes' in U else np.ones(len(U), int)
    pos = pd.Series(np.arange(len(cells)), index=cells.flat.to_numpy())
    ci = pos.reindex(flat).to_numpy()
    ok = np.isfinite(ci)
    out = {}
    for name, gcode in [('bld', 1), ('gh', 2)]:
        m = ok & (grp == gcode)
        D = np.zeros((len(cells), nw))
        np.add.at(D, ci[m].astype(int), wmat[m])
        out[name] = D
    return out, int((~ok).sum())

DOSEW, n_out = unosat_to_cells(U, CELLS, GRID, CFG)
print(f'points outside the grid/candidate cells: {n_out}')

def event_month_from_waves(D, cfg):
    """First wave where dose >= threshold -> event month index (midpoint/detection/previous rule)."""
    hit = D >= cfg['EVENT_DOSE_MIN']
    first = np.where(hit.any(1), hit.argmax(1), -1)
    dates = WAVE_DATES.to_numpy()
    prev = np.r_[np.datetime64('2023-10-07'), dates[:-1]]
    ev = np.full(len(D), np.nan)
    for k in range(nw):
        m = first == k
        if not m.any():
            continue
        if cfg['EVENT_RULE'] == 'detection':
            d = dates[k]
        elif cfg['EVENT_RULE'] == 'previous':
            d = prev[k]
        else:
            d = prev[k] + (dates[k] - prev[k]) / 2
        ev[m] = max(month_index(pd.Timestamp(d)), W0)
    return ev

CELLS['bld_dose'] = DOSEW['bld'][:, -1]
CELLS['gh_dose'] = DOSEW['gh'][:, -1]
CELLS['bld_ev'] = event_month_from_waves(DOSEW['bld'], CFG)
CELLS['gh_ev'] = event_month_from_waves(DOSEW['gh'], CFG)
g = CELLS.gz == 1
print(f"Gaza cells with building damage >= {CFG['EVENT_DOSE_MIN']}: {(g & CELLS.bld_ev.notna()).sum():,}"
      f" | with greenhouse damage: {(g & CELLS.gh_ev.notna()).sum():,}")

# %% [markdown]
# ---
# ## 7 · Vegetation destruction from the monthly NDVI itself
#
# UNOSAT maps structures, not orchards. For vegetated cells we read destruction off the Landsat NDVI series:
#
# 1. pre-war climatology per cell and calendar month (5 years), anomaly = NDVI − climatology
# 2. a cell is **hit** in the first post-war month where `NDVI_PERSIST` observed months in a row sit below
#    −max(0.08, 2 × the cell's pre-war anomaly s.d.)
# 3. **dose** = relative NDVI loss over the 12 months right after the collapse, against the pre-war NDVI of
#    those same calendar months: 1 − post / pre, clipped 0–1. A fixed window after the hit keeps later
#    regrowth (weeds after the ceasefire) from hiding the destruction.
#
# The same detector runs on the Israeli/Egyptian control cells. How often it fires there is a free check on
# whether the controls themselves changed (fields abandoned near the border, say).
#
# One caveat to keep in mind: Landsat's emissivity is NDVI-adjusted, so an NDVI collapse also shifts the
# *assumed* emissivity. §15 puts a number on that.

# %%
def ndvi_destruction(ndvi, cfg):
    n, T = ndvi.shape
    pre = np.arange(T) < W0
    clim = np.full((n, 12), np.nan)
    for m in range(1, 13):
        sel = pre & (MOY == m)
        clim[:, m - 1] = np.nanmean(ndvi[:, sel], axis=1)
    anom = ndvi - clim[:, MOY - 1]
    sd = np.nanstd(anom[:, pre], axis=1)
    pre_mean = np.nanmean(ndvi[:, pre], axis=1)
    thr = -np.maximum(cfg['NDVI_DROP_ABS'], cfg['NDVI_DROP_SD'] * sd)
    low = np.where(np.isfinite(anom), anom < thr[:, None], np.nan)
    P = cfg['NDVI_PERSIST']; ev = np.full(n, np.nan)
    post_idx = np.arange(W0, T)
    # for each start month j: the next P *observed* months (gaps skipped) must all be low
    obs = np.isfinite(low[:, W0:]); lw = np.nan_to_num(low[:, W0:]).astype(bool)
    for j in range(len(post_idx)):
        cand = np.isnan(ev) & obs[:, j] & lw[:, j]
        if not cand.any():
            continue
        o = obs[cand, j:]; l = lw[cand, j:]
        k_obs = np.cumsum(o, axis=1)
        window = o & (k_obs <= P)                      # the first P observed months from j
        ok = (k_obs[:, -1] >= P) & ~np.any(window & ~l, axis=1)
        ci = np.nonzero(cand)[0]
        ev[ci[ok]] = post_idx[j]
    # loss = 1 - (NDVI in the 12 months after the collapse) / (pre-war NDVI for those same calendar months).
    # Cells without a collapse are measured over the first war-year. Using a fixed window right after the hit
    # keeps later regrowth (weeds after the ceasefire) from hiding the destruction.
    start = np.where(np.isfinite(ev), ev, W0).astype(int)
    L = cfg['NDVI_LOSS_MONTHS']
    obs_sum = np.zeros(n); clim_sum = np.zeros(n); cnt = np.zeros(n)
    for k in range(L):
        tt = start + k
        ok = tt < T
        v = np.full(n, np.nan); cl = np.full(n, np.nan)
        v[ok] = ndvi[np.nonzero(ok)[0], tt[ok]]
        cl[ok] = clim[np.nonzero(ok)[0], MOY[tt[ok]] - 1]
        good = np.isfinite(v) & np.isfinite(cl)
        obs_sum[good] += v[good]; clim_sum[good] += cl[good]; cnt[good] += 1
    loss = np.where(cnt >= 3, np.clip(1 - obs_sum / np.where(clim_sum > 0, clim_sum, np.nan), 0, 1), np.nan)
    veg = pre_mean >= cfg['NDVI_VEG_MIN']
    return np.where(veg, ev, np.nan), np.where(veg, loss, np.nan), pre_mean, np.nanmax(clim, 1) - np.nanmin(clim, 1)

ndvi_ev, ndvi_loss, ndvi_pre, ndvi_amp = ndvi_destruction(NDVI_ALL, CFG)
CELLS['ndvi_ev'], CELLS['ndvi_loss'] = ndvi_ev, ndvi_loss
CELLS['ndvi_pre'], CELLS['ndvi_amp'] = ndvi_pre, ndvi_amp
veg = CELLS.ndvi_pre >= CFG['NDVI_VEG_MIN']
for lab, m in [('Gaza', CELLS.gz == 1), ('external', CELLS.gz == 0)]:
    v = m & veg
    print(f'{lab:9s} vegetated cells {v.sum():7,} | NDVI collapse detected after Oct 2023: '
          f'{CELLS.ndvi_ev[v].notna().mean():.1%} | median relative loss {CELLS.ndvi_loss[v].median():.2f}')

# %% [markdown]
# ---
# ## 8 · Strata, treatment, and matched control land
#
# **Strata** (from 2021 WorldCover, i.e. pre-war): built ≥ 50 % → *built*; tree ≥ 40 % → *tree* (orchards);
# crop ≥ 40 % → *crop*; bare ≥ 50 % → *bare* (sand); otherwise *mixed*. Gaza cells holding UNOSAT greenhouse
# points become *greenhouse* for reporting. For the fixed effects, greenhouses borrow the crop controls,
# because WorldCover can't tell us where greenhouses are outside Gaza.
#
# **Dose and timing per stratum**: built / bare / mixed use UNOSAT building damage; greenhouse uses UNOSAT
# greenhouse damage; tree / crop use the NDVI loss. Each stratum's dose is cut into *none*, then quartiles
# Q1–Q4 of the positive doses, so every bin holds a quarter of the hit cells (no near-empty bins).
#
# **Matched controls.** For every Gaza cell, the `K_MATCH` nearest Israeli/Egyptian cells *of the same stratum*
# in standardised (elevation, distance to coast, WorldCover fractions, pre-war NDVI level and seasonal
# amplitude). The union of those is the control group. This replaces the control rings and ±50 m elevation
# filter from the data-centre work: same idea, more dimensions. No outcome (LST) enters the matching.

# %%
C = CELLS.copy()
C['fe_str'] = C.stratum0
C['stratum'] = C.stratum0
C.loc[(C.gz == 1) & (C.gh_dose > 0), 'stratum'] = 'greenhouse'
C.loc[C.stratum == 'greenhouse', 'fe_str'] = 'crop'

src = {'built': 'bld', 'bare': 'bld', 'mixed': 'bld', 'greenhouse': 'gh', 'tree': 'ndvi', 'crop': 'ndvi'}
C['dose_src'] = C.stratum.map(src)
C['dose'] = np.select([C.dose_src == 'bld', C.dose_src == 'gh'], [C.bld_dose, C.gh_dose], C.ndvi_loss.fillna(0))
C['ev'] = np.select([C.dose_src == 'bld', C.dose_src == 'gh'], [C.bld_ev, C.gh_ev], C.ndvi_ev)
treated_flag = np.where(C.dose_src == 'ndvi', (C.dose >= CFG['NDVI_LOSS_MIN']) & C.ev.notna(), C.ev.notna())
C.loc[C.gz == 0, ['dose', 'ev']] = [0.0, np.nan]
C['hit'] = (C.gz == 1) & treated_flag
C.loc[(C.gz == 1) & ~C.hit, 'ev'] = np.nan

def dose_bins(c):
    lab = np.full(len(c), 'control', dtype=object)
    lab[(c.gz == 1).to_numpy()] = 'none'
    edges = {}
    for s in STRATA:
        m = ((c.gz == 1) & (c.stratum == s) & c.hit).to_numpy()
        if m.sum() == 0:
            continue
        d = c.dose.to_numpy()[m]
        e = np.unique(np.quantile(d, [0, .25, .5, .75, 1]))     # quartiles: four bins of equal size
        e[-1] += 1e-9
        k = np.clip(np.digitize(d, e) - 1, 0, len(e) - 2)
        names = [f'Q{j + 1} {e[j]:.2g}-{e[j + 1]:.2g}' for j in range(len(e) - 1)]
        lab[m] = np.array(names, dtype=object)[k]
        edges[s] = names
    return lab, edges

C['dbin'], BIN_NAMES = dose_bins(C)
print(pd.crosstab(C.loc[C.gz == 1, 'stratum'], C.loc[C.gz == 1, 'dbin']))

# %%
MATCH_VARS = ['elev', 'dcoast_km', 'f_tree', 'f_crop', 'f_built', 'f_bare', 'f_grass', 'f_shrub', 'ndvi_pre', 'ndvi_amp']

def match_controls(c, k):
    X = c[MATCH_VARS].fillna(c[MATCH_VARS].median()).to_numpy(float)
    X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    picked = {}
    for s in c.fe_str.unique():
        tr = np.nonzero(((c.gz == 1) & (c.fe_str == s)).to_numpy())[0]
        po = np.nonzero(((c.gz == 0) & (c.fe_str == s) & ~c.changed).to_numpy())[0]
        if len(tr) == 0 or len(po) == 0:
            print(f'  stratum {s}: {len(tr)} Gaza, {len(po)} pool -> nothing to match')
            continue
        kk = min(k, len(po))
        _, nn = cKDTree(X[po]).query(X[tr], k=kk)
        for j in np.atleast_1d(po[np.asarray(nn).ravel()]):
            picked[j] = picked.get(j, 0) + 1
    m = np.zeros(len(c), int)
    m[list(picked)] = list(picked.values())
    return m

# external land whose own vegetation collapsed after Oct 2023 (abandoned fields, fires, military use) is
# 'treated' by something else; keep it out of the control pool
C['changed'] = ((C.gz == 0) & C.ndvi_ev.notna() & (C.ndvi_pre >= CFG['NDVI_VEG_MIN'])
                & (C.ndvi_loss >= CFG['NDVI_LOSS_MIN']))
if not CFG['DROP_CHANGED_CONTROLS']:
    C['changed'] = False
print(f"external cells left out of the pool because their NDVI collapsed: {C.changed.sum():,}")
C['match_n'] = match_controls(C, CFG['K_MATCH'])
C['matched'] = (C.gz == 0) & (C.match_n > 0)
print(f"matched control cells: {C.matched.sum():,} (Israel {(C.matched & (C.country == 2)).sum():,}, "
      f"Egypt {(C.matched & (C.country == 3)).sum():,})")
cnt = pd.DataFrame({'Gaza cells': C[C.gz == 1].groupby('fe_str').size(),
                    'matched controls': C[C.matched].groupby('fe_str').size()}).fillna(0).astype(int)
print(cnt)
for s_, r_ in cnt.iterrows():
    if r_['matched controls'] < 100:
        print(f'  WARNING: only {r_["matched controls"]} control cells for "{s_}". Its month-by-month shift is '
              f'estimated from very few pixels; widen BUFFER_KM / K_MATCH or read this stratum with care.')

def smd(a, b):
    s = np.sqrt((np.nanvar(a) + np.nanvar(b)) / 2)
    return (np.nanmean(a) - np.nanmean(b)) / s if s > 0 else 0.0

bal = []
for v in MATCH_VARS:
    gzv = C.loc[C.gz == 1, v]
    bal.append({'variable': v, 'Gaza': gzv.mean(), 'pool': C.loc[C.gz == 0, v].mean(),
                'matched': C.loc[C.matched, v].mean(),
                'SMD pool': smd(gzv, C.loc[C.gz == 0, v]), 'SMD matched': smd(gzv, C.loc[C.matched, v])})
BAL = pd.DataFrame(bal).set_index('variable')
print('Balance (|SMD| < 0.1 is the usual bar):')
print(BAL.round(3))
# balance within each matching stratum: Gaza vs pool, vs unique matched controls, and vs controls weighted by
# the number of times they were picked
def wsmd(a, b, wb):
    m_b = np.average(b, weights=wb); v_b = np.average((b - m_b) ** 2, weights=wb)
    s_ = np.sqrt((np.nanvar(a) + v_b) / 2)
    return (np.nanmean(a) - m_b) / s_ if s_ > 0 else 0.0
rows = []
for s_ in sorted(C.fe_str.unique()):
    g_ = C[(C.gz == 1) & (C.fe_str == s_)]; pool_ = C[(C.gz == 0) & (C.fe_str == s_) & ~C.changed]
    mt_ = C[C.matched & (C.fe_str == s_)]
    for v in MATCH_VARS:
        a_, b_ = g_[v].fillna(C[v].median()).to_numpy(), mt_[v].fillna(C[v].median()).to_numpy()
        rows.append(dict(stratum=s_, variable=v, smd_pool=smd(g_[v], pool_[v]), smd_matched=smd(g_[v], mt_[v]),
                         smd_matched_weighted=wsmd(a_, b_, mt_.match_n.to_numpy(float)),
                         gaza_cells=len(g_), unique_controls=len(mt_), matched_selections=int(mt_.match_n.sum())))
BAL_S = pd.DataFrame(rows)
print('Within-stratum balance (|SMD|):'); print(BAL_S.pivot(index='variable', columns='stratum', values='smd_matched').round(2))
BAL_S.to_csv(os.path.join(RES_DIR, 'balance_by_stratum.csv'), index=False)
BAL.to_csv(os.path.join(RES_DIR, 'balance_pooled.csv'))
nf = C.matched & C.ndvi_ev.notna() & (C.ndvi_pre >= CFG['NDVI_VEG_MIN'])
print(f'matched vegetated controls with any NDVI-collapse flag (loss below the cut-off): '
      f'{nf.sum():,} of {(C.matched & (C.ndvi_pre >= CFG["NDVI_VEG_MIN"])).sum():,}')

# %% [markdown]
# ---
# ## 9 · The panel: one row per cell-month with a usable LST
#
# Columns you'll use: `LST`, `gz` (1 = Gaza), `post` (month ≥ Oct 2023), `t` (0–95), `moy` (calendar month),
# `wy` (war-year −5…2), `fe_str`, `stratum`, `dbin`, `dose`, `ev` (damage month), `block` (2 km).

# %%
AN = C[(C.gz == 1) | C.matched].reset_index(drop=True)
idx = AN.index.to_numpy()
pos_in_cells = pd.Series(np.arange(len(C)), index=C.flat).reindex(AN.flat).to_numpy()
CUBE, _ = load_cube(['LST', 'NDVI', 'ALB', 'EMIS', 'N', 'COV'], pos_in_cells)

def make_panel(an, cube, cfg):
    n, T = cube['LST'].shape
    ok = np.isfinite(cube['LST']) & (np.nan_to_num(cube['COV']) >= cfg['MIN_COVER'])
    ci, ti = np.nonzero(ok)
    p = pd.DataFrame({'cell': ci.astype(np.int32), 't': ti.astype(np.int16)})
    for v in ['LST', 'NDVI', 'ALB', 'EMIS', 'N']:
        p[v] = cube[v][ci, ti]
    p['moy'] = MOY[ti].astype(np.int8); p['wy'] = WY[ti].astype(np.int8)
    p['post'] = (ti >= W0).astype(np.int8)
    for col in ['gz', 'block', 'coastband', 'country']:
        p[col] = an[col].to_numpy()[ci]
    for col in ['fe_str', 'stratum', 'dbin']:
        p[col] = pd.Categorical(an[col].to_numpy()[ci])
    p['dose'] = an.dose.to_numpy()[ci]; p['ev'] = an.ev.to_numpy()[ci]
    p['dry'] = np.isin(p.moy, cfg['DRY']).astype(np.int8)
    p['fe_code'] = p.fe_str.cat.codes.astype(np.int16)
    return p

P = make_panel(AN, CUBE, CFG)
print(f'panel: {len(P):,} cell-months, {P.cell.nunique():,} cells '
      f'({AN.gz.sum():,} Gaza, {(AN.gz == 0).sum():,} control)')
print(P.groupby(['gz', 'post']).LST.agg(['size', 'mean']).round(2))

# %% [markdown]
# ---
# ## 10 · First look
#
# Before any model: how many clear looks each month, where things are, and what the raw series do.

# %%
fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
ax[0].bar(MONTHS, SCENES, width=20, color=COL['control'])
ax[0].set_ylabel('Landsat scenes')
cov = P[P.gz == 1].groupby('t').size().reindex(range(CFG['N_MONTHS']), fill_value=0) / AN.gz.sum()
ax[1].bar(MONTHS, cov.to_numpy(), width=20, color=COL['gaza'])
ax[1].set_ylabel('share of Gaza\ncells usable')
for a in ax:
    a.axvline(MONTHS[W0], color=COL['ink'], lw=1, ls='--')
    a.set_xlim(pd.Timestamp('2018-09-01'), pd.Timestamp('2026-10-31'))
fig.tight_layout(); figsave(fig, '01_coverage.png'); plt.show()

# %%
def raster(an, values, gaza_only=True):
    m = an.gz.to_numpy() == 1 if gaza_only else np.ones(len(an), bool)
    r, c = an.row.to_numpy()[m], an.col.to_numpy()[m]
    img = np.full((r.max() - r.min() + 1, c.max() - c.min() + 1), np.nan)
    img[r - r.min(), c - c.min()] = np.asarray(values)[m]
    R = GRID['RES'] / 1000
    ext = [(GRID['X0'] / 1000 + c.min() * R), (GRID['X0'] / 1000 + (c.max() + 1) * R),
           (GRID['Y0'] / 1000 - (r.max() + 1) * R), (GRID['Y0'] / 1000 - r.min() * R)]
    return img, ext

fig, ax = plt.subplots(1, 3, figsize=(13, 5.2))
# (a) study area: Gaza strata + matched controls
cmap_s = ListedColormap(['#9d9c97', '#2a78d6', '#008300', '#1baf7a', '#eda100', '#e87ba4'])
codes_s = {s: k for k, s in enumerate(['mixed', 'built', 'tree', 'crop', 'bare', 'greenhouse'])}
present = set(C.loc[(C.gz == 1) | C.matched, 'stratum'])
allc = C[(C.gz == 1) | C.matched]
img, ext = raster(allc, allc.stratum.map(codes_s).to_numpy(), gaza_only=False)
ax[0].imshow(img, extent=ext, cmap=cmap_s, vmin=-0.5, vmax=5.5, interpolation='nearest')
ax[0].set_title('(a) Pre-war strata', loc='left')
for s, k in codes_s.items():
    if s in present:                      # no empty legend entries (there are no greenhouse cells)
        ax[0].plot([], [], 's', color=cmap_s(k), label=LABEL[s])
ax[0].legend(fontsize=8, frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
# (b) building damage dose
img, ext = raster(AN, np.where(AN.dose_src == 'bld', AN.bld_dose, np.nan))
im = ax[1].imshow(np.log1p(img), extent=ext, cmap='Blues', interpolation='nearest')
plt.colorbar(im, ax=ax[1], shrink=0.7, label='ln(1 + destroyed-equivalent structures per ha)')
ax[1].set_title('(b) Building damage', loc='left')
# (c) damage month
img, ext = raster(AN, AN.ev)
im = ax[2].imshow(img, extent=ext, cmap='viridis', interpolation='nearest')
cb = plt.colorbar(im, ax=ax[2], shrink=0.7)
tk = cb.get_ticks(); cb.set_ticks(tk); cb.set_ticklabels([f'{MONTHS[int(k)]:%b %Y}' if 0 <= k < len(MONTHS) else '' for k in tk])
ax[2].set_title('(c) Inferred hit month', loc='left')
for a in ax:
    a.set_xlabel('UTM x (km)'); a.grid(False)
ax[0].set_ylabel('UTM y (km)')
fig.tight_layout(); figsave(fig, '02_maps.png'); plt.show()

# %% [markdown]
# **Raw series.** Monthly mean LST for Gaza cells of each stratum and for their matched controls, then the
# gap between them. The gap is the whole idea of DiD in one line: if Gaza and the controls moved together
# before Oct 2023, any change in the gap afterwards is the war.

# %%
show = [s for s in ['built', 'tree', 'crop', 'bare'] if (AN.stratum == s).any()]
fig, ax = plt.subplots(2, len(show), figsize=(3.4 * len(show), 5.5), sharex=True, squeeze=False)
for j, s in enumerate(show):
    gm = P[(P.gz == 1) & (P.stratum == s)].groupby('t').LST.mean()
    cm = P[(P.gz == 0) & (P.fe_str == s)].groupby('t').LST.mean()
    ax[0, j].plot(MONTHS[gm.index], gm, color=COL['gaza'], lw=1.5, label='Gaza')
    ax[0, j].plot(MONTHS[cm.index], cm, color=COL['control'], lw=1.5, label='matched control')
    gap = (gm - cm).reindex(range(CFG['N_MONTHS']))
    ax[1, j].plot(MONTHS, gap, color=COL['muted'], lw=1, marker='o', ms=2.5)
    ax[1, j].plot(MONTHS, gap.rolling(12, min_periods=6, center=True).mean(), color=COL['ink'], lw=2)
    ax[0, j].set_title(LABEL[s], loc='left')
    for a in ax[:, j]:
        a.axvline(MONTHS[W0], color=COL['ink'], lw=1, ls='--')
        a.set_xlim(pd.Timestamp('2018-09-01'), pd.Timestamp('2026-10-31'))     # no empty 2027 tick
        a.xaxis.set_major_locator(mdates.YearLocator(2)); a.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax[0, 0].set_ylabel('LST (°C)'); ax[1, 0].set_ylabel('Gaza − control (°C)')
ax[0, 0].legend(frameon=False, fontsize=8)
fig.tight_layout(); figsave(fig, '03_raw_series.png'); plt.show()

# %% [markdown]
# ---
# ## 11 · DiD by hand: the 2 × 2 table
#
# Dry season only, one stratum at a time. Four averages:
#
# |  | before (war-years −5…−1) | after (0…2) | change |
# |---|---|---|---|
# | Gaza, this dose bin | A | B | B − A |
# | matched control | C | D | D − C |
#
# **DiD = (B − A) − (D − C).** The control's change, D − C, is our guess for what Gaza would have done anyway
# (2024 and 2025 were hot summers everywhere, for example). Subtracting it leaves the part only Gaza did.
# This treats every post-war month as treated, even before a cell was hit; §13 fixes that.

# %%
rows = []
for s in STRATA:
    sub_c = P[(P.gz == 0) & (P.fe_str == ('crop' if s == 'greenhouse' else s)) & (P.dry == 1)]
    if sub_c.empty:
        continue
    Cc, Dc = sub_c[sub_c.post == 0].LST.mean(), sub_c[sub_c.post == 1].LST.mean()
    for b in ['none'] + BIN_NAMES.get(s, []):
        sub_g = P[(P.gz == 1) & (P.stratum == s) & (P.dbin == b) & (P.dry == 1)]
        if sub_g.cell.nunique() < 20:
            continue
        A, B = sub_g[sub_g.post == 0].LST.mean(), sub_g[sub_g.post == 1].LST.mean()
        rows.append(dict(stratum=s, dose_bin=b, cells=sub_g.cell.nunique(), A_gaza_pre=A, B_gaza_post=B,
                         C_ctrl_pre=Cc, D_ctrl_post=Dc, gaza_change=B - A, ctrl_change=Dc - Cc,
                         DiD=(B - A) - (Dc - Cc)))
DID22 = pd.DataFrame(rows)
print(DID22.round(2).to_string(index=False))
DID22.to_csv(os.path.join(RES_DIR, 'did_2x2_dry.csv'), index=False)

# %% [markdown]
# ---
# ## 12 · Event study by war-year: two-way fixed effects (`pyfixest`)
#
# Same model family as the data-centre `feols`, written the same way:
#
# `LST ~ i(wy, gz, ref=-1) | cell^moy + t^fe_str`
#
# - `cell^moy`: every cell gets its own normal for every calendar month. That removes level differences
#   (Gaza is closer to the sea, say) *and* each cell's own seasonal cycle.
# - `t^fe_str`: every month gets its own shift, separately for each land-cover class. That removes weather
#   common to the region, and lets sand and orchards react to a heat wave differently.
# - `i(wy, gz, ref=-1)`: one coefficient per war-year for Gaza, relative to the last pre-war year (Oct 2022 –
#   Sep 2023). Years −5…−2 are the **pre-trend test**: they should sit near zero. Years 0, 1, 2 are the
#   effect.
# - standard errors clustered by 2 km block, because neighbouring cells share errors.
#
# Run per stratum, and for built/tree/crop per dose bin, on dry-season months.

# %%
def es_fit(df):
    fit = pf.feols('LST ~ i(wy, gz, ref=-1) | cell^moy + t^fe_code', data=df, vcov={'CRV1': 'block'})
    td = fit.tidy()
    out = []
    for name, r in td.iterrows():
        m = re.search(r'wy::?(-?\d+)', str(name))
        if m:
            out.append(dict(wy=int(m.group(1)), est=r['Estimate'], se=r['Std. Error'],
                            lo=r['2.5%'], hi=r['97.5%']))
    o = pd.DataFrame(out)
    o = pd.concat([o, pd.DataFrame([dict(wy=-1, est=0.0, se=0.0, lo=0.0, hi=0.0)])]).sort_values('wy')
    return o

ES = []
D_ = P[P.dry == 1]
for s in STRATA:
    fe = 'crop' if s == 'greenhouse' else s
    ctrl = D_[(D_.gz == 0) & (D_.fe_str == fe)]
    gz_s = D_[(D_.gz == 1) & (D_.stratum == s)]
    if gz_s.cell.nunique() < 30 or ctrl.empty:
        continue
    groups = [('all', gz_s)] + [(b, gz_s[gz_s.dbin == b]) for b in ['none'] + BIN_NAMES.get(s, [])]
    for b, gsub in groups:
        if gsub.cell.nunique() < 30:
            continue
        t_ = time.time()
        o = es_fit(pd.concat([ctrl, gsub]))
        o['stratum'], o['dose_bin'] = s, b
        ES.append(o)
        print(f'{s:10s} {b:16s} n={gsub.cell.nunique():6,} cells  post-war mean {o[o.wy >= 0].est.mean():+.2f} °C'
              f'  ({time.time() - t_:.0f}s)')
ES = pd.concat(ES, ignore_index=True)
ES.to_csv(os.path.join(RES_DIR, 'event_study_wy_dry.csv'), index=False)

# %%
if len(ES):
    ss = [s for s in STRATA if s in set(ES.stratum)]
    fig, ax = plt.subplots(1, len(ss), figsize=(3.3 * len(ss), 3.6), sharey=True, squeeze=False)
    for j, s in enumerate(ss):
        e = ES[ES.stratum == s]
        bins = ['none'] + BIN_NAMES.get(s, [])
        ramp = ['#9d9c97', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b']
        for k, b in enumerate(bins):
            eb = e[e.dose_bin == b]
            if eb.empty:
                continue
            off = (k - (len(bins) - 1) / 2) * 0.08
            ax[0, j].errorbar(eb.wy + off, eb.est, yerr=[eb.est - eb.lo, eb.hi - eb.est], fmt='o-', ms=4,
                              lw=1.5, capsize=0, color=ramp[k % len(ramp)], label=b)
        ax[0, j].axhline(0, color=COL['ink'], lw=0.8); ax[0, j].axvline(-0.5, color=COL['ink'], lw=0.8, ls='--')
        ax[0, j].set_title(LABEL[s], loc='left'); ax[0, j].set_xlabel('war-year (0 = Oct 2023–Sep 2024)')
        ax[0, j].legend(fontsize=7, frameon=False)
    ax[0, 0].set_ylabel('ΔLST vs controls, rel. to war-year −1 (°C)')
    fig.tight_layout(); figsave(fig, '04_event_study_wy.png'); plt.show()

# %% [markdown]
# ---
# ## 13 · Imputation DiD: an effect for every Gaza pixel-month
#
# TWFE with treatment that switches on at different times can mix up early-hit and late-hit cells, which
# is the well-known staggered-DiD problem. The imputation estimator (Borusyak, Jaravel & Spiess 2024;
# Gardner's `did2s` is the same idea) side-steps it and is easier to picture:
#
# 1. Take only **untreated** cell-months: every control cell-month, plus every Gaza cell-month before Oct 2023.
# 2. Fit LST = a[cell, calendar month] + b[month, land-cover class] on those alone.
# 3. For each Gaza cell-month after Oct 2023, predict what LST would have been with no war:
#    ŷ₀ = a[cell, calendar month] (its own pre-war normal) + b[month, class] (how matched land moved that month).
# 4. **Effect τ = observed − predicted.** One number per pixel-month.
#
# Then average τ any way you like: by dose bin (dose-response), by calendar month (seasonality), by months
# since the cell was hit (timing), or per cell (maps). The *none* bin is the strip-wide effect on Gaza land
# with no recorded damage; the difference between a damaged bin and *none* is the contrast with undamaged
# land inside Gaza.
#
# The fit is plain alternating means (the same thing `fixest` does inside), with optional weights so the
# bootstrap can reuse it.
#
# **Which pre-war years go into the counterfactual (`BASELINE`).** The war-year event study (§12) shows Gaza
# drifting cooler than the controls during 2018–2020, so a normal built from all five years sits too warm and
# makes the post-war effect look too small. Three options, all run in §15 so you can compare:
#
# - `'all5'`: all five pre-war years (the original).
# - `'recent3'` (**default**): only Oct 2020 onward enters the fit. In the placebo test this has the smallest
#   pre-war "effect", so it's the main estimate.
# - `'trend'`: all five years plus a straight-line trend for every cell, carried forward. It over-corrects in
#   the placebo and is slow, so treat it as an upper bound.

# %%
def fe_codes(p, cfg):
    g1 = pd.factorize(p.cell.to_numpy().astype(np.int64) * 13 + p.moy.to_numpy())[0]
    key2 = p.t.to_numpy().astype(np.int64) * 100 + p.fe_code.to_numpy()
    if cfg['FE2_EXTRA']:
        key2 = key2 * 10 + p[cfg['FE2_EXTRA']].to_numpy()
    g2 = pd.factorize(key2)[0]
    return g1, g2

def fit_fe(y, g1, g2, w, n1, n2, g3=None, s=None, n3=None, iters=3000, tol=1e-6):
    """Least squares for y = a[g1] + b[g2] (+ c[g3] * s) by alternating means (backfitting)."""
    W1 = np.bincount(g1, w, n1); W2 = np.bincount(g2, w, n2)
    s1 = np.where(W1 > 0, W1, 1); s2 = np.where(W2 > 0, W2, 1)
    a = np.zeros(n1); b = np.zeros(n2)
    trend = g3 is not None
    if trend:
        S3 = np.bincount(g3, w * s * s, n3); s3 = np.where(S3 > 0, S3, 1)
        c = np.zeros(n3)
    for _ in range(iters):
        rc = c[g3] * s if trend else 0.0
        a_new = np.bincount(g1, w * (y - b[g2] - rc), n1) / s1
        b_new = np.bincount(g2, w * (y - a_new[g1] - rc), n2) / s2
        d = max(np.abs(a_new - a).max(), np.abs(b_new - b).max())
        if trend:
            c_new = np.bincount(g3, w * s * (y - a_new[g1] - b_new[g2]), n3) / s3
            d = max(d, np.abs(c_new - c).max())
            c = c_new
        a, b = a_new, b_new
        if d < tol:
            break
    return a, b, (c if trend else None), W1 > 0, W2 > 0

def impute(p, y='LST', untreated=None, target=None, w=None, codes=None, baseline=None, war=None):
    """Effect tau = observed - counterfactual, NaN outside target or where the counterfactual isn't identified.

    baseline: 'all5' (every untreated month), 'recent3' (only the 36 months before `war` and later),
              'trend' (all months + a straight-line trend per cell). war: month index of the (real or fake) start.
    """
    baseline = baseline or CFG['BASELINE']
    war = W0 if war is None else war
    g1, g2 = codes if codes is not None else fe_codes(p, CFG)
    n1, n2 = g1.max() + 1, g2.max() + 1
    yv = p[y].to_numpy(float)
    tt = p.t.to_numpy()
    u = untreated & np.isfinite(yv)
    if baseline == 'recent3':
        u &= tt >= war - 36
    w_all = np.ones(len(p)) if w is None else w
    tau = np.full(len(p), np.nan)
    if baseline == 'trend':
        cell = p.cell.to_numpy()
        n3 = cell.max() + 1
        yrs = (tt - war) / 12.0
        mu = np.bincount(cell[u], yrs[u], n3) / np.maximum(np.bincount(cell[u], None, n3), 1)
        sv = yrs - mu[cell]                                   # centred within cell -> better conditioned
        a, b, c, o1, o2 = fit_fe(yv[u], g1[u], g2[u], w_all[u], n1, n2, cell[u], sv[u], n3)
        m = target & o1[g1] & o2[g2] & np.isfinite(yv)
        tau[m] = yv[m] - a[g1[m]] - b[g2[m]] - c[cell[m]] * sv[m]
    else:
        a, b, _, o1, o2 = fit_fe(yv[u], g1[u], g2[u], w_all[u], n1, n2)
        m = target & o1[g1] & o2[g2] & np.isfinite(yv)
        tau[m] = yv[m] - a[g1[m]] - b[g2[m]]
    return tau

CODES = fe_codes(P, CFG)
UNTR = ((P.gz == 0) | (P.post == 0)).to_numpy()
TARGET = ((P.gz == 1) & (P.post == 1)).to_numpy()
t_ = time.time()
P['tau'] = impute(P, 'LST', UNTR, TARGET, codes=CODES)
print(f'imputation done in {time.time() - t_:.1f}s; {np.isfinite(P.tau).sum():,} Gaza post-war cell-months with an effect')

# %% [markdown]
# ### Aggregates (point estimates; CIs in §14)

# %%
P['since'] = np.where(np.isfinite(P.ev), P.t - P.ev, np.nan)
P['since_q'] = np.clip(np.floor(P.since / 3), -4, 10)               # quarters since hit, binned at the ends
P['season'] = np.where(P.dry == 1, 'dry', 'wet')

def aggregates(p, tau, w=None):
    """Every summary we report, as one dict of Series. Called once for estimates, then per bootstrap draw."""
    w = np.ones(len(p)) if w is None else w
    ok = np.isfinite(tau)
    d = pd.DataFrame({'tau': tau[ok] * w[ok], 'w': w[ok], 'stratum': p.stratum.to_numpy()[ok],
                      'dbin': p.dbin.to_numpy()[ok], 'season': p.season.to_numpy()[ok],
                      'moy': p.moy.to_numpy()[ok], 'wy': p.wy.to_numpy()[ok], 'since_q': p.since_q.to_numpy()[ok],
                      'hit_after': (p.since.to_numpy()[ok] >= 0)})
    def wm(keys, sub=None):
        x = d if sub is None else d[sub]
        g = x.groupby(keys, observed=True)[['tau', 'w']].sum()
        return g.tau / g.w
    # dose-response: damaged bins after the hit; 'none' bin all post-war months
    keep = (d.dbin == 'none') | d.hit_after
    ds = wm(['stratum', 'dbin', 'season'], keep)
    # within-Gaza contrast: each damage bin minus the 'none' bin of the same stratum and season
    dsr = ds.rename('v').reset_index()
    base = dsr[dsr.dbin == 'none'][['stratum', 'season', 'v']].rename(columns={'v': 'v0'})
    con = dsr[dsr.dbin != 'none'].merge(base, on=['stratum', 'season'])
    contrast = (con.v - con.v0).set_axis(pd.MultiIndex.from_frame(con[['stratum', 'dbin', 'season']]))
    return {'dose_season': ds, 'contrast_season': contrast,
            'dose_wy_dry': wm(['stratum', 'dbin', 'wy'], keep & (d.season == 'dry')),
            'moy': wm(['stratum', 'dbin', 'moy'], keep),
            'since_q': wm(['stratum', 'since_q'], d.dbin != 'none')}

AGG = aggregates(P, P.tau.to_numpy())
print('Dose-response, mean effect (°C):')
print(AGG['dose_season'].unstack('season').round(2))

# %% [markdown]
# ---
# ## 14 · Inference
#
# **Block bootstrap (full).** Resample 2 km blocks with replacement, on both sides (Gaza and controls), re-fit
# the counterfactual, recompute every aggregate. Neighbouring 100 m cells are not independent, so the block,
# not the cell, is the unit we resample. `N_BOOT` draws, percentile 95 % intervals.
#
# **Block permutation for the dose-response slope.** Within a stratum in Gaza: average τ and dose per block,
# fit the slope of τ on dose across blocks, then shuffle the doses among blocks `N_PERM` times. The p-value is
# how often a shuffled slope is as large as the real one. No distributional assumptions; spatial clumping is
# kept because whole blocks move together.

# %%
rng = np.random.default_rng(CFG['SEED'])
blocks, binv = np.unique(P.block.to_numpy(), return_inverse=True)
gz_blk = np.zeros(len(blocks), bool); np.logical_or.at(gz_blk, binv, P.gz.to_numpy() == 1)
B_g, B_c = np.nonzero(gz_blk)[0], np.nonzero(~gz_blk)[0]
draws = []
t_ = time.time()
for bdraw in range(CFG['N_BOOT']):
    mult = np.zeros(len(blocks))
    np.add.at(mult, rng.choice(B_g, len(B_g)), 1)                  # resample Gaza and control blocks separately
    np.add.at(mult, rng.choice(B_c, len(B_c)), 1)
    w = mult[binv]
    tau_b = impute(P, 'LST', UNTR & (w > 0), TARGET & (w > 0), w=w, codes=CODES)
    draws.append(aggregates(P, tau_b, w))
    if bdraw == 0:
        print(f'  one draw takes {time.time() - t_:.1f}s; {CFG["N_BOOT"]} draws planned')
print(f'bootstrap done in {time.time() - t_:.0f}s')

def with_ci(key):
    est = AGG[key]
    bs = pd.concat([d[key].reindex(est.index) for d in draws], axis=1)
    return pd.DataFrame({'est': est, 'lo': bs.quantile(0.025, axis=1), 'hi': bs.quantile(0.975, axis=1),
                         'se': bs.std(axis=1)})

RES = {k: with_ci(k) for k in AGG}
for k, v in RES.items():
    v.to_csv(os.path.join(RES_DIR, f'imputation_{k}.csv'))

def fmt(r):
    return f"{r.est:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]"
ds_ = RES['dose_season'].xs('dry', level='season'); cs_ = RES['contrast_season'].xs('dry', level='season')
rows = []
for (s_, b_), r in ds_.iterrows():
    rows.append({'stratum': s_, 'dose bin': b_, 'vs matched controls (°C)': fmt(r),
                 'vs undamaged Gaza (°C)': fmt(cs_.loc[(s_, b_)]) if (s_, b_) in cs_.index else '-'})
HEADLINE = pd.DataFrame(rows)
print(f"Dry-season effects, baseline = {CFG['BASELINE']}, 95% block-bootstrap CI:")
print(HEADLINE.to_string(index=False))
HEADLINE.to_csv(os.path.join(RES_DIR, 'headline_dry.csv'), index=False)

# %%
def perm_slope(p, s, n_perm, rng):
    m = (p.gz == 1) & (p.stratum == s) & np.isfinite(p.tau) & (p.season == 'dry')
    m &= (p.dbin == 'none') | (p.since >= 0)
    if m.sum() == 0:
        return None
    d = p[m].groupby('block').agg(tau=('tau', 'mean'), dose=('dose', 'mean'), n=('tau', 'size'))
    if len(d) < 10 or d.dose.std() == 0:
        return None
    def slope(x, y, w):
        xm, ym = np.average(x, weights=w), np.average(y, weights=w)
        return np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2)
    obs = slope(d.dose.to_numpy(), d.tau.to_numpy(), d.n.to_numpy())
    perm = np.array([slope(rng.permutation(d.dose.to_numpy()), d.tau.to_numpy(), d.n.to_numpy())
                     for _ in range(n_perm)])
    return dict(stratum=s, blocks=len(d), slope=obs, p=(1 + np.sum(np.abs(perm) >= abs(obs))) / (1 + n_perm),
                unit='°C per destroyed-equivalent structure/ha' if src[s] in ('bld', 'gh') else '°C per unit relative NDVI loss')

PERM = pd.DataFrame([r for s in STRATA if (r := perm_slope(P, s, CFG['N_PERM'], rng))],
                    columns=['stratum', 'blocks', 'slope', 'p', 'unit'])
print(PERM.round(4).to_string(index=False))
PERM.to_csv(os.path.join(RES_DIR, 'dose_slope_permutation.csv'), index=False)

# %% [markdown]
# ### Figures: dose-response, seasonality, timing, map

# %%
ds = RES['dose_season'].reset_index()
ss = [s for s in STRATA if s in set(ds.stratum)]
fig, ax = plt.subplots(1, len(ss), figsize=(3.2 * len(ss), 3.6), sharey=True, squeeze=False)
for j, s in enumerate(ss):
    order = ['none'] + BIN_NAMES.get(s, [])
    for k, (sea, col) in enumerate([('dry', COL['gaza']), ('wet', COL['control'])]):
        e = ds[(ds.stratum == s) & (ds.season == sea)].set_index('dbin').reindex(order)
        x = np.arange(len(order)) + (k - 0.5) * 0.18
        ax[0, j].errorbar(x, e.est, yerr=[e.est - e.lo, e.hi - e.est], fmt='o', ms=6, lw=1.5, color=col, label=sea)
    ax[0, j].set_xticks(range(len(order))); ax[0, j].set_xticklabels([o.split(' ')[0] for o in order])
    ax[0, j].set_xlim(-0.6, len(order) - 0.4)
    ax[0, j].axhline(0, color=COL['ink'], lw=0.8); ax[0, j].set_title(LABEL[s], loc='left')
    pr = PERM[PERM.stratum == s]
    if len(pr):
        ax[0, j].text(0.02, 0.97, f"dose-slope permutation p = {pr.p.iat[0]:.3f}", transform=ax[0, j].transAxes, va='top',
                      fontsize=8, color=COL['muted'])
ax[0, 0].set_ylabel('ΔLST vs imputed counterfactual (°C)'); ax[0, 0].legend(frameon=False, fontsize=8)
fig.tight_layout(); figsave(fig, '05_dose_response.png'); plt.show()

# %%
mo = RES['moy'].reset_index()
fig, ax = plt.subplots(1, len(ss), figsize=(3.2 * len(ss), 3.4), sharey=True, squeeze=False)
for j, s in enumerate(ss):
    top = BIN_NAMES.get(s, ['none'])[-1]
    for b, col in [('none', COL['control']), (top, COL['gaza'])]:
        e = mo[(mo.stratum == s) & (mo.dbin == b)].sort_values('moy')
        ax[0, j].fill_between(e.moy, e.lo, e.hi, color=col, alpha=0.18, lw=0)
        ax[0, j].plot(e.moy, e.est, color=col, label='none' if b == 'none' else 'Q4 (most damaged)')
    ax[0, j].axhline(0, color=COL['ink'], lw=0.8); ax[0, j].set_xticks([1, 4, 7, 10])
    ax[0, j].set_xticklabels(['Jan', 'Apr', 'Jul', 'Oct']); ax[0, j].set_title(LABEL[s], loc='left')
ax[0, 0].set_ylabel('ΔLST vs imputed counterfactual (°C)'); ax[0, 0].legend(frameon=False, fontsize=8)
fig.tight_layout(); figsave(fig, '06_seasonality.png'); plt.show()

# %%
sq = RES['since_q'].reset_index()
fig, ax = plt.subplots(1, len(ss), figsize=(3.2 * len(ss), 3.4), sharey=True, squeeze=False)
for j, s in enumerate(ss):
    e = sq[sq.stratum == s].sort_values('since_q')
    ax[0, j].fill_between(e.since_q, e.lo, e.hi, color=COL['gaza'], alpha=0.18, lw=0)
    ax[0, j].plot(e.since_q, e.est, 'o-', color=COL['gaza'], ms=4)
    ax[0, j].axhline(0, color=COL['ink'], lw=0.8); ax[0, j].axvline(-0.5, color=COL['ink'], lw=0.8, ls='--')
    ax[0, j].set_title(LABEL[s], loc='left'); ax[0, j].set_xlabel('quarter relative to inferred hit')
    ax[0, j].set_xticks([-4, -2, 0, 2, 4, 6, 8, 10]); ax[0, j].set_xticklabels(['≤−4', '−2', '0', '2', '4', '6', '8', '≥10'])
ax[0, 0].set_ylabel('ΔLST vs imputed counterfactual (°C)')
fig.tight_layout(); figsave(fig, '07_since_hit.png'); plt.show()

# %%
cell_tau = P[(P.dry == 1) & np.isfinite(P.tau)].groupby('cell').tau.mean().reindex(range(len(AN)))
img, ext = raster(AN, cell_tau.to_numpy())
lim = np.nanpercentile(np.abs(img), 98)
fig, ax = plt.subplots(figsize=(6, 7))
im = ax.imshow(img, extent=ext, cmap=DIVERGE, norm=TwoSlopeNorm(0, -lim, lim), interpolation='nearest')
plt.colorbar(im, ax=ax, shrink=0.7, label='mean dry-season ΔLST after Oct 2023 (°C)')
ax.grid(False)
ax.set_xlabel('UTM x (km)'); ax.set_ylabel('UTM y (km)')
fig.tight_layout(); figsave(fig, '08_effect_map.png'); plt.show()

# %% [markdown]
# ---
# ## 15 · Robustness
#
# **(a) Temporal placebo, for each baseline.** Pretend the war started in Oct 2022, use only pre-war data,
# and run the same imputation with each `BASELINE` option. The "effect" in Oct 2022 – Sep 2023 should be ~0.
# Two things to read off it: which baseline gets closest to zero (that's why `recent3` is the default), and
# whether the placebo differs *between* damage bins. If it doesn't, the damaged-vs-undamaged contrast is
# clean even where the absolute level is a bit off.
#
# **(a′) Main effects under each baseline**, side by side, so you can see how much the choice moves things.
#
# **(b) Other control groups.** Same estimator, different "untreated" sets: all external candidates (no
# matching), Israel only, Egypt only, and within-Gaza only (controls = Gaza cells with no recorded damage, so
# the strip-wide shock cancels and only the damage-specific part is left).
#
# **(c) Mechanisms.** Run the estimator on NDVI, albedo and the ST algorithm's own emissivity. Then convert the
# emissivity change into the LST change it causes by itself.

# %%
pre = (P.t < W0).to_numpy()
fake = W0 - 12                                          # Oct 2022
PL_UNTR = pre & ((P.gz == 0) | (P.t < fake)).to_numpy()
PL_TARGET = pre & (P.gz == 1).to_numpy() & (P.t >= fake).to_numpy()
pl, base_main = {}, {}
for bl in ['all5', 'recent3', 'trend']:
    t_ = time.time()
    tp = impute(P, 'LST', PL_UNTR, PL_TARGET, codes=CODES, baseline=bl, war=fake)
    dp = pd.DataFrame({'tau': tp, 'stratum': P.stratum, 'dbin': P.dbin, 'season': P.season})
    pl[bl] = dp[np.isfinite(dp.tau)].groupby(['stratum', 'dbin', 'season'], observed=True).tau.mean()
    base_main[bl] = (AGG['dose_season'] if bl == CFG['BASELINE'] else
                     aggregates(P, impute(P, 'LST', UNTR, TARGET, codes=CODES, baseline=bl))['dose_season'])
    print(f'  {bl}: {time.time() - t_:.0f}s')
PLACEBO = pd.DataFrame(pl)
BASES = pd.DataFrame(base_main)
print('Temporal placebo (fake war Oct 2022), dry season, mean "effect" in °C; should be ~0:')
print(PLACEBO.xs('dry', level='season').round(2))
print('\nMain dry-season effects under each baseline (°C):')
print(BASES.xs('dry', level='season').round(2))
PLACEBO.to_csv(os.path.join(RES_DIR, 'placebo_oct2022_by_baseline.csv'))
# Baseline-selection rule, stated up front: pick the baseline whose LARGEST absolute dry-season placebo effect
# (over every stratum and dose bin) is smallest (minimax). The mean absolute error is shown too, because the
# two criteria do not agree for every stratum.
pld = PLACEBO.xs('dry', level='season').abs()
RULE = pd.DataFrame({'mean_abs': pld.mean(), 'max_abs': pld.max()})
for s_ in sorted(set(pld.index.get_level_values(0))):
    RULE[f'mean_abs_{s_}'] = pld.xs(s_, level=0).mean()
print('Baseline-selection summary (dry-season placebo, °C):'); print(RULE.round(3).T)
RULE.to_csv(os.path.join(RES_DIR, 'baseline_selection_rule.csv'))
BASES.to_csv(os.path.join(RES_DIR, 'effects_by_baseline.csv'))

# %%
def variant(name, ctrl_cells):
    """Same estimator, but only control cells flagged in ctrl_cells count as untreated after Oct 2023."""
    cm = ctrl_cells[P.cell.to_numpy()]
    untr = ((P.gz == 0).to_numpy() & cm) | ((P.gz == 1) & (P.post == 0)).to_numpy()
    return aggregates(P, impute(P, 'LST', untr, TARGET, codes=CODES))['dose_season'].rename(name)

an_ext = (AN.gz == 0).to_numpy()
V = [AGG['dose_season'].rename('main: matched')]
if (an_ext & (AN.country == 2).to_numpy()).any():
    V.append(variant('Israel only', an_ext & (AN.country == 2).to_numpy()))
if (an_ext & (AN.country == 3).to_numpy()).any():
    V.append(variant('Egypt only', an_ext & (AN.country == 3).to_numpy()))
# within Gaza: no external land at all; the month-by-class shifts come from undamaged Gaza cells
untr_w = ((P.gz == 1) & ((P.dbin == 'none') | (P.post == 0))).to_numpy()
tgt_w = TARGET & (P.dbin != 'none').to_numpy()
V.append(aggregates(P, impute(P, 'LST', untr_w, tgt_w, codes=CODES))['dose_season'].rename('within Gaza'))
# controls weighted by how many times nearest-neighbour matching picked them (the main model counts each once)
w_match = np.where((P.gz == 0).to_numpy(), C.set_index('flat').match_n.reindex(AN.flat).to_numpy()[P.cell.to_numpy()], 1.0)
w_match = np.where(w_match > 0, w_match, 1.0).astype(float)
V.append(aggregates(P, impute(P, 'LST', UNTR, TARGET, w=w_match, codes=CODES))['dose_season']
         .rename('controls weighted by times matched'))
# equal weight per cell instead of per cell-month (early-hit cells otherwise count more)
def equal_cell(p, tau):
    ok = np.isfinite(tau) & ((p.dbin == 'none') | (p.since >= 0)).to_numpy()
    d = pd.DataFrame({'tau': tau[ok], 'cell': p.cell.to_numpy()[ok], 'stratum': p.stratum.to_numpy()[ok],
                      'dbin': p.dbin.to_numpy()[ok], 'season': p.season.to_numpy()[ok]})
    return d.groupby(['stratum', 'dbin', 'season', 'cell']).tau.mean().groupby(['stratum', 'dbin', 'season']).mean()
V.append(equal_cell(P, P.tau.to_numpy()).rename('equal weight per cell'))
ROB = pd.concat(V, axis=1)
print('Effect by control group (°C). "within Gaza" is relative to undamaged Gaza land:')
print(ROB.xs('dry', level='season').round(2))
ROB.to_csv(os.path.join(RES_DIR, 'robustness_control_groups.csv'))

# %% [markdown]
# **(b′) No matching, no clean-up.** Same estimator with the *whole* external pool as controls, including
# the land whose NDVI collapsed that §8 left out, to see how much matching and that clean-up matter. This rebuilds a bigger panel, so it's the most memory-hungry cell; set
# `RUN_UNMATCHED = False` if your machine struggles.

# %%
RUN_UNMATCHED = True
if RUN_UNMATCHED:
    AN2 = C[(C.gz == 1) | (C.gz == 0)].reset_index(drop=True)
    pos2 = pd.Series(np.arange(len(C)), index=C.flat).reindex(AN2.flat).to_numpy()
    P2 = make_panel(AN2, load_cube(['LST', 'NDVI', 'ALB', 'EMIS', 'N', 'COV'], pos2)[0], CFG)
    P2['since'] = np.where(np.isfinite(P2.ev), P2.t - P2.ev, np.nan)
    P2['since_q'] = np.clip(np.floor(P2.since / 3), -4, 10); P2['season'] = np.where(P2.dry == 1, 'dry', 'wet')
    t2 = impute(P2, 'LST', ((P2.gz == 0) | (P2.post == 0)).to_numpy(), ((P2.gz == 1) & (P2.post == 1)).to_numpy())
    ROB['all external incl. changed land, unmatched'] = aggregates(P2, t2)['dose_season']
    print(ROB.xs('dry', level='season').round(2))
    ROB.to_csv(os.path.join(RES_DIR, 'robustness_control_groups.csv'))
    del P2, t2

# %%
MECH = {}
for v in ['NDVI', 'ALB', 'EMIS']:
    MECH[v] = aggregates(P, impute(P, v, UNTR, TARGET, codes=CODES))['dose_season']
MECH = pd.DataFrame(MECH)
MECH['LST'] = AGG['dose_season']

# Planck: at fixed radiance, dT/T = -(1/n) d(eps)/eps with n = x / (1 - exp(-x)), x = c2 / (lambda T)
lam, c2 = 10.9, 14388.0
Tk = P[(P.gz == 1) & (P.post == 0)].groupby(['stratum', 'season'], observed=True).LST.mean() + 273.15
x = c2 / (lam * Tk); n_pl = x / (1 - np.exp(-x))
eps0 = P[(P.gz == 1) & (P.post == 0)].groupby(['stratum', 'season'], observed=True).EMIS.mean()
dT_per_eps = (-Tk / (n_pl * eps0)).rename('dT_per_deps')
MECH = (MECH.reset_index().merge(dT_per_eps.reset_index(), on=['stratum', 'season'], how='left')
        .set_index(['stratum', 'dbin', 'season']))
MECH['LST_from_assumed_emis'] = MECH.EMIS * MECH.dT_per_deps
print('Mechanisms (same estimator, other outcomes). LST_from_assumed_emis = the part of ΔLST the product\'s own')
print('emissivity change produces by itself:')
print(MECH.xs('dry', level='season')[['LST', 'NDVI', 'ALB', 'EMIS', 'LST_from_assumed_emis']].round(3))
print(f"\nA true emissivity change of 0.01 that Landsat does NOT see would bias LST by about "
      f"{-float(dT_per_eps.mean()) * 0.01:.2f} K (the sign is opposite to the emissivity change).")
MECH.to_csv(os.path.join(RES_DIR, 'mechanisms.csv'))

# %% [markdown]
# ---
# ## 16 · What's saved
#
# `data/results/` holds every table above as CSV; `figures/` holds the PNGs. The cache (`data/monthly/`,
# `data/cells.pkl`, `data/unosat_points.csv`) is what you'd hand to anyone re-running the analysis without
# Earth Engine.

# %%
AN.drop(columns=['flat']).to_csv(os.path.join(RES_DIR, 'analysis_cells.csv'), index=False)
cell_tau.rename('tau_dry_post').to_frame().join(AN[['x', 'y', 'stratum', 'dbin', 'dose', 'gz']]).to_csv(
    os.path.join(RES_DIR, 'cell_effects_dry.csv'))
print(sorted(os.listdir(RES_DIR)))
