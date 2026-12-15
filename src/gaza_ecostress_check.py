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
# # ECOSTRESS check for the Gaza LST paper
#
# **Why this notebook exists.** The Landsat analysis (`gaza_lst_did.ipynb`) found that built-up cells warmed
# by 0.4–0.9 K more than undamaged built-up cells. Landsat's surface temperature uses a near-fixed emissivity,
# and an emissivity change of 0.01 that it doesn't see would move LST by about 0.8 K. ECOSTRESS retrieves
# emissivity from its own thermal bands in every scene, so it can tell us:
#
# 1. whether ECOSTRESS, at roughly Landsat's time of day, sees the same warming by stratum and damage bin;
# 2. how much the surface emissivity really changed over damaged land, and what that implies for the Landsat
#    estimates;
# 3. as a bonus, what happened **at night**, which Landsat can't see at all.
#
# **Run the Landsat notebook first.** This one reuses its grid (`data/grid.json`) and its analysis cells,
# strata, damage bins and hit dates (`data/results/analysis_cells.csv`), so both analyses compare exactly the
# same pixels.
#
# **No Drive exports.** Pixels come straight into Python with `ee.data.computePixels` and are cached under
# `data/ecostress/`. Re-running skips anything already cached.
#
# | § | step | Earth Engine? |
# |---|---|---|
# | 1 | config | no |
# | 2 | load the Landsat notebook's grid and cells | no |
# | 3 | Earth Engine login, units check | yes |
# | 4 | scene inventory: when ECOSTRESS looked at Gaza, and how clear it was | yes (cached) |
# | 5 | pick scenes for each time window (mid-morning ≈ Landsat, night) | no |
# | 6 | extract LST and emissivity per overpass onto the 100 m grid | yes (cached) |
# | 7 | same imputation estimator as the Landsat notebook, one overpass at a time | no |
# | 8 | ECOSTRESS vs Landsat, emissivity change and its implied Landsat bias, night effects | no |

# %%
import os, json, time, math, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=FutureWarning)
pd.set_option('display.width', 180)
pd.set_option('display.max_columns', 30)

# %% [markdown]
# ## 1 · Configuration

# %%
CFG = dict(
    PROJECT = 'your-ee-project',
    COLLECTION = 'NASA/ECOSTRESS/L2T_LSTE/V2',
    T_START = '2018-10-01', T_END = '2026-10-01',     # same window as the Landsat analysis
    WAR_DATE = '2023-10-07',

    # time-of-day windows in LOCAL SOLAR hours (UTC + longitude/15). Landsat 8/9 pass at about 10:00 solar time.
    WINDOWS = {'morning': (9.0, 11.5),                 # comparable with Landsat
               'night':   (21.0, 5.0)},                # wraps past midnight
    DRY = (5, 6, 7, 8, 9, 10),                         # dry-season months, as in the Landsat notebook
    SEASON = 'dry',                                    # 'dry' or 'all'

    # scene and pixel screening
    MIN_CLEAR_FRAC = 0.30,     # an overpass is used only if >= 30% of Gaza has clear, valid LST
    LST_ERR_MAX = 2.5,         # K; drop pixels whose LST error is above this
    LST_RANGE_K = (250.0, 345.0),
    USE_QC_BITS = False,       # set True only after checking the QC bit layout on the catalog page (§3)
    QC_BAD_MASK = 0,           # integer bitmask of QC bits that mean "bad" (used only if USE_QC_BITS)
    MIN_COVER = 0.5,           # >= 50% of a 100 m cell's 70 m pixels must be valid
    COLD_MAD = 4.0,            # drop cell values more than 4 MAD colder than the cell's own median (cloud edges)

    # estimator
    BASELINE_FROM = '2020-10-01',   # same 'recent' baseline as the Landsat paper; None = use all pre-war scenes
    MIN_SCENES = 8,                 # warn if a window has fewer pre- or post-war overpasses than this
    N_BOOT = 999,
    SEED = 20261007,
    N_WORKERS = 4,

    DATA_DIR = 'data',
    FIG_DIR = 'figures',
)
ECO_DIR = os.path.join(CFG['DATA_DIR'], 'ecostress')
SCENE_DIR = os.path.join(ECO_DIR, 'scenes')
RES_DIR = os.path.join(CFG['DATA_DIR'], 'results')
for d in [ECO_DIR, SCENE_DIR, RES_DIR, CFG['FIG_DIR']]:
    os.makedirs(d, exist_ok=True)

COL = dict(gaza='#eb6834', control='#2a78d6', ink='#0b0b0b', muted='#52514e', grid='#d9d8d4')
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': COL['grid'], 'grid.linewidth': 0.6, 'font.size': 10})
STRATA = ['tree', 'built', 'crop', 'mixed', 'bare']
LABEL = {'tree': 'tree cover', 'built': 'built-up', 'crop': 'cropland', 'mixed': 'mixed', 'bare': 'bare/sand'}
GAZA_LON = 34.4                                         # for solar time
T0 = pd.Timestamp('2018-10-01')
WAR = pd.Timestamp(CFG['WAR_DATE'])

def month_index(ts):
    ts = pd.DatetimeIndex(pd.to_datetime(ts))
    return np.asarray((ts.year - T0.year) * 12 + (ts.month - T0.month))

# %% [markdown]
# ## 2 · Load the Landsat notebook's grid and analysis cells
#
# `analysis_cells.csv` holds every Gaza cell and every matched control cell, with its stratum, damage bin,
# dose and hit month (`ev`, months since Oct 2018). We use exactly those cells and labels.

# %%
GRID_FILE = os.path.join(CFG['DATA_DIR'], 'grid.json')
CELLS_FILE = os.path.join(RES_DIR, 'analysis_cells.csv')
for f in [GRID_FILE, CELLS_FILE]:
    if not os.path.isfile(f):
        raise FileNotFoundError(f'{f} not found. Run gaza_lst_did.ipynb first (in this same folder).')
GRID = json.load(open(GRID_FILE))
AN = pd.read_csv(CELLS_FILE)
AN['flat'] = AN.row * GRID['W'] + AN.col
for c in ['stratum', 'fe_str', 'dbin']:
    AN[c] = AN[c].astype(str)
print('grid:', GRID)
print(f"analysis cells: {len(AN):,} ({int(AN.gz.sum()):,} Gaza, {int((AN.gz == 0).sum()):,} control)")
print(pd.crosstab(AN.stratum, AN.gz))

# %% [markdown]
# ## 3 · Earth Engine, geometry, and a units check
#
# The catalog lists `LST` in kelvin but gives no scale factor, so we check the numbers on one clear scene
# before trusting them. Kelvin values for land should sit roughly between 260 and 340.

# %%
# Earth Engine is only started when something has to be fetched. With data/ecostress/ already filled
# (inventory.csv + scenes/), the whole notebook runs offline.
R = GRID['RES']
INV_FILE = os.path.join(ECO_DIR, 'inventory.csv')
EE_READY = False

def ee_start():
    global ee, GAZA, GRID_PROJ, REGION, ECO, P70, EE_READY
    if EE_READY:
        return
    import ee
    try:
        ee.Initialize(project=CFG['PROJECT'])
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=CFG['PROJECT'])
    gaul = ee.FeatureCollection('FAO/GAUL/2015/level0')
    GAZA = gaul.filter(ee.Filter.eq('ADM0_NAME', 'Gaza Strip')).geometry()
    GRID_PROJ = ee.Projection(GRID['CRS'], [R, 0, GRID['X0'], 0, -R, GRID['Y0']])
    REGION = ee.Geometry.Rectangle([GRID['X0'], GRID['Y0'] - GRID['H'] * R, GRID['X0'] + GRID['W'] * R,
                                    GRID['Y0']], ee.Projection(GRID['CRS']), False)
    ECO = ee.ImageCollection(CFG['COLLECTION']).filterBounds(REGION).filterDate(CFG['T_START'], CFG['T_END'])
    P70 = ee.Projection(GRID['CRS']).atScale(70)
    EE_READY = True

def ee_retry(fn, tries=6):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:
            if k == tries - 1:
                raise
            wait = 5 * 2 ** k
            print(f'   EE error ({str(e)[:90]}...), retry in {wait}s')
            time.sleep(wait)

def fetch(img, bands, max_bytes=12e6):
    """ee.Image -> {band: (H, W) float32} on the Landsat notebook's grid, in row strips."""
    H, W = GRID['H'], GRID['W']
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

if not os.path.isfile(INV_FILE):                  # units check, first run only
    ee_start()
    first = ee.Image(ECO.filterDate('2023-07-01', '2023-09-01').sort('system:time_start').first())
    print('bands:', first.bandNames().getInfo())
    stats = first.select(['LST', 'EmisWB', 'QC', 'cloud', 'water']).reduceRegion(
        ee.Reducer.percentile([5, 50, 95]), GAZA, 300, maxPixels=1e9).getInfo()
    print('LST / EmisWB / QC / cloud / water percentiles over Gaza on one summer scene:')
    for k in sorted(stats):
        print(f'   {k}: {stats[k]}')
    lst_med = stats.get('LST_p50')
    if lst_med is not None and not (240 < lst_med < 350):
        raise ValueError(f'LST median {lst_med} is not in kelvin. Check the catalog for a scale factor and set '
                         'it in prep() below before going on.')
else:
    print('inventory and scenes cached: Earth Engine not needed unless scenes are missing')

# %% [markdown]
# ## 4 · Scene inventory
#
# For every ECOSTRESS tile image over the region: acquisition time, and the share of Gaza with clear, valid
# LST. ECOSTRESS rides on the International Space Station, so the time of day drifts from pass to pass.
# Tiles from the same pass (a few seconds apart) are grouped into one **overpass** and mosaicked.
# Cached to `data/ecostress/inventory.csv`.

# %%
def prep(img):
    """Mask clouds, water, poor LST, implausible values. Returns LST (deg C) and EmisWB."""
    lst = img.select('LST')
    ok = (img.select('cloud').eq(0)
          .And(img.select('water').eq(0))
          .And(img.select('LST_err').lte(CFG['LST_ERR_MAX']))
          .And(lst.gt(CFG['LST_RANGE_K'][0])).And(lst.lt(CFG['LST_RANGE_K'][1])))
    if CFG['USE_QC_BITS'] and CFG['QC_BAD_MASK']:
        ok = ok.And(img.select('QC').toInt().bitwiseAnd(CFG['QC_BAD_MASK']).eq(0))
    out = lst.subtract(273.15).rename('LST').addBands(img.select('EmisWB').rename('EMIS')).updateMask(ok)
    return ee.Image(out.copyProperties(img, ['system:time_start', 'system:index']))

if not os.path.isfile(INV_FILE):
    ee_start()
    def clear_frac(img):
        p = prep(img)
        frac = p.select('LST').mask().unmask(0).reduceRegion(ee.Reducer.mean(), GAZA, 300, maxPixels=1e9).get('LST')
        return ee.Feature(None, {'id': img.get('system:index'), 't': img.get('system:time_start'),
                                 'clear': frac})
    parts = []
    for y in range(2018, 2027):
        sub = ECO.filterDate(f'{y}-01-01', f'{y + 1}-01-01')
        n = sub.size().getInfo()
        if n == 0:
            continue
        fc = ee_retry(lambda: ee.FeatureCollection(sub.map(clear_frac)).getInfo())
        parts.append(pd.DataFrame([f['properties'] for f in fc['features']]))
        print(f'  {y}: {n} tile images')
    inv = pd.concat(parts, ignore_index=True)
    inv.to_csv(INV_FILE, index=False)

INV = pd.read_csv(INV_FILE)
INV['clear'] = INV['clear'].fillna(0.0)
INV['utc'] = pd.to_datetime(INV.t, unit='ms', utc=True)
INV = INV.sort_values('utc').reset_index(drop=True)
# group tiles of one pass: images less than 3 minutes apart belong to the same overpass
INV['pass_id'] = (INV.utc.diff().dt.total_seconds().fillna(1e9) > 180).cumsum()
P = (INV.groupby('pass_id')
       .agg(utc=('utc', 'min'), clear=('clear', 'sum'), ids=('id', lambda s: '|'.join(s)))
       .reset_index())
P['clear'] = P['clear'].clip(upper=1.0)        # tiles of one pass cover different parts of Gaza
P['solar_hour'] = ((P.utc.dt.hour + P.utc.dt.minute / 60 + GAZA_LON / 15) % 24).round(2)
P['date'] = P.utc.dt.tz_convert(None)
P['month'] = P.date.dt.month
P['post'] = (P.date >= WAR).astype(int)
print(f'{len(INV):,} tile images -> {len(P):,} overpasses; '
      f"{(P.clear >= CFG['MIN_CLEAR_FRAC']).sum():,} with >= {CFG['MIN_CLEAR_FRAC']:.0%} of Gaza clear")

# %%
hb = pd.cut(P.solar_hour, np.arange(0, 25, 3), right=False)
tab = pd.crosstab(P.date.dt.year, hb, values=(P.clear >= CFG['MIN_CLEAR_FRAC']).astype(int), aggfunc='sum').fillna(0)
print('Clear overpasses by year and local solar hour:')
print(tab.astype(int))
fig, ax = plt.subplots(figsize=(9, 3.4))
ok = P.clear >= CFG['MIN_CLEAR_FRAC']
ax.scatter(P.date[~ok], P.solar_hour[~ok], s=6, color=COL['grid'], label='cloudy / partial')
ax.scatter(P.date[ok], P.solar_hour[ok], s=8, color=COL['control'], label='usable')
for name, (h0, h1) in CFG['WINDOWS'].items():
    if h0 < h1:
        ax.axhspan(h0, h1, color=COL['gaza'], alpha=0.12, lw=0)
    else:
        ax.axhspan(h0, 24, color=COL['ink'], alpha=0.06, lw=0); ax.axhspan(0, h1, color=COL['ink'], alpha=0.06, lw=0)
ax.axvline(WAR, color=COL['ink'], ls='--', lw=1)
ax.set_ylabel('local solar hour'); ax.set_ylim(0, 24); ax.set_yticks([0, 6, 12, 18, 24])
ax.set_xlim(pd.Timestamp('2018-10-01'), pd.Timestamp('2026-10-31'))

ax.legend(frameon=False, fontsize=8, loc='upper left')
fig.tight_layout(); fig.savefig(os.path.join(CFG['FIG_DIR'], 'eco_01_inventory.png'), dpi=200); plt.show()

# %% [markdown]
# ## 5 · Pick overpasses for each window
#
# Dry-season (or all-season, see `SEASON`) overpasses with at least `MIN_CLEAR_FRAC` of Gaza clear, inside
# each time-of-day window. A window needs a reasonable number of overpasses **both before and after**
# October 2023; otherwise its results are printed but shouldn't be used.

# %%
def in_window(h, w):
    h0, h1 = w
    return (h >= h0) & (h < h1) if h0 < h1 else (h >= h0) | (h < h1)

SEL = {}
for name, w in CFG['WINDOWS'].items():
    m = in_window(P.solar_hour, w) & (P.clear >= CFG['MIN_CLEAR_FRAC'])
    if CFG['SEASON'] == 'dry':
        m &= P.month.isin(CFG['DRY'])
    SEL[name] = P[m].copy()
    n_pre, n_post = int((SEL[name].post == 0).sum()), int((SEL[name].post == 1).sum())
    flag = '' if min(n_pre, n_post) >= CFG['MIN_SCENES'] else '   <-- too few, treat as exploratory'
    print(f'{name:8s}: {len(SEL[name]):4d} overpasses ({n_pre} pre-war, {n_post} post-war){flag}')
    if len(SEL[name]):
        print('          by year:', SEL[name].date.dt.year.value_counts().sort_index().to_dict())

# %% [markdown]
# ## 6 · Extract each overpass onto the 100 m grid
#
# For one overpass: mosaic its tiles, mask (cloud, water, LST error, plausible range), average the 70 m pixels
# inside each 100 m cell, and keep only the analysis cells. `COV` is the share of a cell's 70 m pixels that
# were valid. Saved per overpass in `data/ecostress/scenes/`; cached overpasses are skipped.

# %%
def overpass_image(ids):
    imgs = [prep(ee.Image(f"{CFG['COLLECTION']}/{i}")) for i in ids.split('|')]
    mos = ee.ImageCollection(imgs).mosaic().setDefaultProjection(P70)
    valid = mos.select('LST').mask().unmask(0).rename('COV').setDefaultProjection(P70)
    return (mos.addBands(valid)
            .reduceResolution(ee.Reducer.mean(), maxPixels=64)
            .reproject(GRID_PROJ))

def scene_file(pid):
    return os.path.join(SCENE_DIR, f'pass_{int(pid):05d}.npz')

FLAT = AN.flat.to_numpy()

def do_pass(row):
    if os.path.isfile(scene_file(row.pass_id)):
        return row.pass_id, 'cached'
    full = fetch(overpass_image(row.ids), ['LST', 'EMIS', 'COV'])
    lst = full['LST'].ravel()[FLAT]; em = full['EMIS'].ravel()[FLAT]; cov = full['COV'].ravel()[FLAT]
    np.savez_compressed(scene_file(row.pass_id),
                        LST=np.where(np.isfinite(lst), np.round(lst * 100), -32768).astype(np.int16),
                        EMIS=np.where(np.isfinite(em), np.round(em * 10000), -32768).astype(np.int16),
                        COV=np.where(np.isfinite(cov), np.round(cov * 1000), -32768).astype(np.int16))
    return row.pass_id, 'ok'

todo = pd.concat(SEL.values()).drop_duplicates('pass_id')
todo = todo[[not os.path.isfile(scene_file(p)) for p in todo.pass_id]]
if len(todo):
    ee_start()
print(f'{len(todo)} overpasses to fetch')
t_ = time.time()
with ThreadPoolExecutor(CFG['N_WORKERS']) as pool:
    futs = [pool.submit(do_pass, r) for r in todo.itertuples()]
    for k, f in enumerate(as_completed(futs), 1):
        pid, msg = f.result()
        if k % 10 == 0 or k == len(futs):
            print(f'  [{k}/{len(futs)}] ({time.time() - t_:.0f}s)')

# %% [markdown]
# ## 7 · The estimator, one overpass at a time
#
# Same idea as the Landsat notebook, adapted to irregular overpasses:
#
# LST(cell, overpass) = a[cell] + b[overpass, land-cover class]
#
# - `a[cell]`: each cell's own level in this window and season.
# - `b[overpass, class]`: everything specific to that overpass (exact time of day, weather, view angle),
#   allowed to differ by land-cover class.
#
# It is fitted on untreated data only (controls, plus Gaza before October 2023, from `BASELINE_FROM`), and the
# effect is observed minus predicted for every Gaza cell in every post-war overpass. Effects are averaged by
# stratum and damage bin. Damaged bins use only overpasses after the cell's own hit date, the 'none' bin
# all post-war overpasses, and CIs come from a 2 km block bootstrap, as in the Landsat notebook.

# %%
def load_window(name):
    sel = SEL[name]
    sel = sel[[os.path.isfile(scene_file(p)) for p in sel.pass_id]].reset_index(drop=True)
    if sel.empty:
        return None
    L, E = [], []
    for p in sel.pass_id:
        z = np.load(scene_file(p))
        lst = z['LST'].astype(np.float32) / 100; lst[z['LST'] == -32768] = np.nan
        em = z['EMIS'].astype(np.float32) / 10000; em[z['EMIS'] == -32768] = np.nan
        cov = z['COV'].astype(np.float32) / 1000; cov[z['COV'] == -32768] = np.nan
        bad = ~(np.nan_to_num(cov) >= CFG['MIN_COVER'])
        lst[bad] = np.nan; em[bad] = np.nan
        L.append(lst); E.append(em)
    L = np.stack(L, 1); E = np.stack(E, 1)                       # (cells, overpasses)
    # cloud-edge screen: values far colder than the cell's own median in this window
    med = np.nanmedian(L, 1, keepdims=True)
    mad = np.nanmedian(np.abs(L - med), 1, keepdims=True) * 1.4826
    cold = L < med - CFG['COLD_MAD'] * np.maximum(mad, 0.5)
    L[cold] = np.nan; E[cold] = np.nan
    ci, si = np.nonzero(np.isfinite(L))
    p = pd.DataFrame({'cell': ci.astype(np.int32), 'scene': si.astype(np.int32),
                      'LST': L[ci, si], 'EMIS': E[ci, si]})
    p['date'] = sel.date.to_numpy()[si]
    p['post'] = sel.post.to_numpy()[si]
    p['m'] = month_index(p.date)
    for c in ['gz', 'block', 'fe_str', 'stratum', 'dbin', 'ev', 'dose', 'country']:
        p[c] = AN[c].to_numpy()[ci]
    p['hit_after'] = np.isfinite(p.ev) & (p.m >= p.ev)
    print(f'{name}: {len(sel)} overpasses, {len(p):,} cell-overpass values, '
          f'{p.cell.nunique():,} cells ({p[p.gz == 1].cell.nunique():,} Gaza)')
    return p

def fit_fe(y, g1, g2, w, n1, n2, iters=2000, tol=1e-6):
    W1 = np.bincount(g1, w, n1); W2 = np.bincount(g2, w, n2)
    s1 = np.where(W1 > 0, W1, 1); s2 = np.where(W2 > 0, W2, 1)
    a = np.zeros(n1); b = np.zeros(n2)
    for _ in range(iters):
        a_new = np.bincount(g1, w * (y - b[g2]), n1) / s1
        b_new = np.bincount(g2, w * (y - a_new[g1]), n2) / s2
        d = max(np.abs(a_new - a).max(), np.abs(b_new - b).max())
        a, b = a_new, b_new
        if d < tol:
            break
    return a, b, W1 > 0, W2 > 0

def impute(p, y, untreated, target, w=None):
    g1 = pd.factorize(p.cell)[0]
    g2 = pd.factorize(p.scene.astype(np.int64) * 10 + pd.factorize(p.fe_str)[0])[0]
    yv = p[y].to_numpy(float)
    u = untreated & np.isfinite(yv)
    ww = np.ones(len(p)) if w is None else w
    a, b, o1, o2 = fit_fe(yv[u], g1[u], g2[u], ww[u], g1.max() + 1, g2.max() + 1)
    tau = np.full(len(p), np.nan)
    m = target & o1[g1] & o2[g2] & np.isfinite(yv)
    tau[m] = yv[m] - a[g1[m]] - b[g2[m]]
    return tau

def masks(p, war=WAR, base_from=CFG['BASELINE_FROM']):
    pre = (p.date < war).to_numpy()
    keep = np.ones(len(p), bool) if base_from is None else (p.date >= pd.Timestamp(base_from)).to_numpy()
    untr = ((p.gz == 0).to_numpy() | pre) & keep
    tgt = (p.gz == 1).to_numpy() & ~pre
    return untr, tgt

def aggregate(p, tau, w=None):
    w = np.ones(len(p)) if w is None else w
    ok = np.isfinite(tau) & ((p.dbin == 'none') | p.hit_after).to_numpy()
    d = pd.DataFrame({'t': tau[ok] * w[ok], 'w': w[ok], 'stratum': p.stratum.to_numpy()[ok],
                      'dbin': p.dbin.to_numpy()[ok]})
    g = d.groupby(['stratum', 'dbin'])[['t', 'w']].sum()
    est = g.t / g.w
    e = est.rename('v').reset_index()
    base = e[e.dbin == 'none'][['stratum', 'v']].rename(columns={'v': 'v0'})
    c = e[e.dbin != 'none'].merge(base, on='stratum')
    con = (c.v - c.v0).set_axis(pd.MultiIndex.from_frame(c[['stratum', 'dbin']]))
    return est, con

def run(p, y='LST', n_boot=CFG['N_BOOT'], seed=CFG['SEED']):
    untr, tgt = masks(p)
    tau = impute(p, y, untr, tgt)
    est, con = aggregate(p, tau)
    rng = np.random.default_rng(seed)
    blocks, binv = np.unique(p.block.to_numpy(), return_inverse=True)
    gzb = np.zeros(len(blocks), bool); np.logical_or.at(gzb, binv, p.gz.to_numpy() == 1)
    Bg, Bc = np.nonzero(gzb)[0], np.nonzero(~gzb)[0]
    E, C = [], []
    for _ in range(n_boot):
        mult = np.zeros(len(blocks))
        np.add.at(mult, rng.choice(Bg, len(Bg)), 1); np.add.at(mult, rng.choice(Bc, len(Bc)), 1)
        w = mult[binv]
        tb = impute(p, y, untr & (w > 0), tgt & (w > 0), w)
        e, c = aggregate(p, tb, w)
        E.append(e.reindex(est.index)); C.append(c.reindex(con.index))
    E = pd.concat(E, axis=1); C = pd.concat(C, axis=1)
    out = pd.DataFrame({'est': est, 'lo': E.quantile(.025, axis=1), 'hi': E.quantile(.975, axis=1)})
    outc = pd.DataFrame({'est': con, 'lo': C.quantile(.025, axis=1), 'hi': C.quantile(.975, axis=1)})
    return out, outc, tau

def placebo(p, y='LST', fake='2022-10-01'):
    """Pretend the war began at `fake`, use pre-war data only; the 'effect' should be ~0."""
    q = p[p.date < WAR].reset_index(drop=True)
    untr, tgt = masks(q, war=pd.Timestamp(fake),
                      base_from=None if CFG['BASELINE_FROM'] is None else
                      str(pd.Timestamp(fake) - pd.DateOffset(years=3)))
    tau = impute(q, y, untr, tgt)
    d = pd.DataFrame({'tau': tau, 'stratum': q.stratum, 'dbin': q.dbin})
    return d[np.isfinite(d.tau)].groupby(['stratum', 'dbin']).tau.agg(['mean', 'size'])

def run_twoway(p, y='LST', n_boot=CFG['N_BOOT'], seed=CFG['SEED'] + 1):
    """Like run(), but every draw resamples overpasses (pre- and post-war separately) as well as 2 km blocks,
    so the intervals also carry the uncertainty from having only a handful of overpasses."""
    untr, tgt = masks(p)
    tau = impute(p, y, untr, tgt)
    est, con = aggregate(p, tau)
    rng = np.random.default_rng(seed)
    blocks, binv = np.unique(p.block.to_numpy(), return_inverse=True)
    gzb = np.zeros(len(blocks), bool); np.logical_or.at(gzb, binv, p.gz.to_numpy() == 1)
    Bg, Bc = np.nonzero(gzb)[0], np.nonzero(~gzb)[0]
    sc = p.scene.to_numpy(); ns = sc.max() + 1
    post_s = np.zeros(ns, bool); post_s[sc[p.post.to_numpy() == 1]] = True
    Spre, Spost = np.nonzero(~post_s)[0], np.nonzero(post_s)[0]
    E, C_ = [], []
    for _ in range(n_boot):
        mb = np.zeros(len(blocks)); np.add.at(mb, rng.choice(Bg, len(Bg)), 1); np.add.at(mb, rng.choice(Bc, len(Bc)), 1)
        ms = np.zeros(ns); np.add.at(ms, rng.choice(Spre, len(Spre)), 1); np.add.at(ms, rng.choice(Spost, len(Spost)), 1)
        w = mb[binv] * ms[sc]
        tb = impute(p, y, untr & (w > 0), tgt & (w > 0), w)
        e, c = aggregate(p, tb, w)
        E.append(e.reindex(est.index)); C_.append(c.reindex(con.index))
    E = pd.concat(E, axis=1); C_ = pd.concat(C_, axis=1)
    out = pd.DataFrame({'est': est, 'lo': E.quantile(.025, axis=1), 'hi': E.quantile(.975, axis=1)})
    outc = pd.DataFrame({'est': con, 'lo': C_.quantile(.025, axis=1), 'hi': C_.quantile(.975, axis=1)})
    return out, outc

def availability(p):
    """Valid Gaza cells per overpass, before and after the war, by stratum (a check on selective missingness)."""
    g = p[p.gz == 1]
    n = g.groupby(['scene', 'post', 'stratum']).cell.nunique().unstack('stratum').fillna(0)
    tot = p[p.gz == 1].drop_duplicates('cell').stratum.value_counts()
    share = (n / tot).groupby(level='post').mean()
    share.index = share.index.map({0: 'pre-war', 1: 'post-war'})
    return share

RESULTS = {}
for name in CFG['WINDOWS']:
    PW = load_window(name)
    if PW is None or PW.post.nunique() < 2:
        print(f'{name}: not enough data, skipped')
        continue
    t_ = time.time()
    lst_est, lst_con, tau = run(PW, 'LST')
    em_est, em_con, _ = run(PW, 'EMIS')
    tw_est, tw_con = run_twoway(PW, 'LST')
    pl = placebo(PW, 'LST')
    pl_e = placebo(PW, 'EMIS')
    av = availability(PW)
    RESULTS[name] = dict(p=PW, lst=lst_est, lst_con=lst_con, emis=em_est, emis_con=em_con, placebo=pl,
                         placebo_emis=pl_e, lst_twoway=tw_est, lst_con_twoway=tw_con, avail=av, tau=tau)
    print(f'{name}: done in {time.time() - t_:.0f}s')
    print('share of Gaza cells valid per overpass, by stratum:'); print(av.round(3))
    for k in ['lst', 'lst_con', 'emis', 'emis_con', 'placebo', 'placebo_emis', 'lst_twoway', 'lst_con_twoway', 'avail']:
        RESULTS[name][k].to_csv(os.path.join(RES_DIR, f'ecostress_{name}_{k}.csv'))

# %% [markdown]
# ## 8 · What ECOSTRESS says
#
# ### (a) Mid-morning ECOSTRESS vs Landsat, same cells, same bins
#
# If the urban warming in Landsat were an emissivity artefact, ECOSTRESS (which retrieves emissivity itself)
# would show a clearly smaller effect for built-up land, while agreeing for orchards.

# %%
def fmt(r):
    return f"{r.est:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]"

if 'morning' in RESULTS:
    eco = RESULTS['morning']['lst']; eco_c = RESULTS['morning']['lst_con']
    ls = pd.read_csv(os.path.join(RES_DIR, 'imputation_dose_season.csv'))
    ls = ls[ls.season == 'dry'].set_index(['stratum', 'dbin'])     # Landsat dry-season effects
    lsc = pd.read_csv(os.path.join(RES_DIR, 'imputation_contrast_season.csv'))
    lsc = lsc[lsc.season == 'dry'].set_index(['stratum', 'dbin'])
    rows = []
    for (s, b), r in eco.iterrows():
        rows.append({'stratum': s, 'bin': b,
                     'ECOSTRESS vs controls': fmt(r),
                     'Landsat vs controls': fmt(ls.loc[(s, b)]) if (s, b) in ls.index else '-',
                     'ECOSTRESS vs undamaged Gaza': fmt(eco_c.loc[(s, b)]) if (s, b) in eco_c.index else '-',
                     'Landsat vs undamaged Gaza': fmt(lsc.loc[(s, b)]) if (s, b) in lsc.index else '-'})
    CMP = pd.DataFrame(rows)
    print(CMP.to_string(index=False))
    CMP.to_csv(os.path.join(RES_DIR, 'ecostress_vs_landsat_morning.csv'), index=False)

    fig, ax = plt.subplots(figsize=(5.2, 5))
    j = eco.join(ls[['est', 'lo', 'hi']], rsuffix='_ls', how='inner')
    for s, c in zip(STRATA, ['#008300', '#2a78d6', '#1baf7a', '#e87ba4', '#eda100']):
        q = j.loc[j.index.get_level_values(0) == s]
        if q.empty:
            continue
        ax.errorbar(q.est_ls, q.est, xerr=[q.est_ls - q.lo_ls, q.hi_ls - q.est_ls],
                    yerr=[q.est - q.lo, q.hi - q.est], fmt='o', ms=5, lw=1, color=c, label=LABEL[s])
    lim = [min(j.lo.min(), j.lo_ls.min()) - 0.3, max(j.hi.max(), j.hi_ls.max()) + 0.3]
    ax.plot(lim, lim, color=COL['muted'], lw=1, ls='--'); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel('Landsat effect (°C)'); ax.set_ylabel('ECOSTRESS mid-morning effect (°C)')
    r_ = np.corrcoef(j.est, j.est_ls)[0, 1]
    ax.text(0.97, 0.03, f'r = {r_:.2f}, n = {len(j)} stratum–dose bins', transform=ax.transAxes, ha='right',
            va='bottom', fontsize=8, color=COL['muted'])
    print(f'ECOSTRESS vs Landsat across bins: r = {r_:.3f}, n = {len(j)}, mean difference {(j.est - j.est_ls).mean():+.2f}')
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(CFG['FIG_DIR'], 'eco_02_vs_landsat.png'), dpi=200); plt.show()

# %% [markdown]
# ### (b) How much did emissivity really change, and what does it do to the Landsat estimates?
#
# ECOSTRESS gives a wide-band emissivity (`EmisWB`) retrieved scene by scene. It isn't the same quantity as
# Landsat's band-10 emissivity, but its *change* over damaged land is the best available estimate of the
# change Landsat could not see. Landsat held emissivity nearly fixed, so a true change Δε makes the Landsat
# effect too large by about −(∂T/∂ε)·Δε ≈ 77 K × Δε (the same Planck relation as in the paper). The last
# column applies that correction to the Landsat dry-season effect.

# %%
if 'morning' in RESULTS:
    em = RESULTS['morning']['emis']
    dT_deps = -77.0                                   # K per unit emissivity, dry season (paper, Eq. 4)
    corr = em.join(ls[['est']].rename(columns={'est': 'landsat'}), how='inner')
    corr['landsat_bias_C'] = -dT_deps * corr.est        # approximate, from the wide-band proxy
    corr['landsat_corrected'] = corr.landsat - corr.landsat_bias_C
    out = corr.rename(columns={'est': 'dEmisWB', 'lo': 'dEmis_lo', 'hi': 'dEmis_hi'})
    print(out.round(4).to_string())
    out.to_csv(os.path.join(RES_DIR, 'ecostress_emissivity_correction.csv'))

# %% [markdown]
# ### (c) Night
#
# Landsat has no night data. If rubble and bare ground lose heat faster after dark than intact
# neighbourhoods, and the old street canyons no longer trap it, the night effect over built-up land could be
# small or even negative. Orchards: once the trees are gone, night cooling of dry soil may also change sign.

# %%
if 'night' in RESULTS:
    nt = RESULTS['night']['lst']; ntc = RESULTS['night']['lst_con']
    rows = [{'stratum': s, 'bin': b, 'night vs controls': fmt(r),
             'night vs undamaged Gaza': fmt(ntc.loc[(s, b)]) if (s, b) in ntc.index else '-'}
            for (s, b), r in nt.iterrows()]
    print(pd.DataFrame(rows).to_string(index=False))

# %%
win = [w for w in ['morning', 'night'] if w in RESULTS]
if win:
    fig, ax = plt.subplots(1, len(STRATA), figsize=(3.1 * len(STRATA), 3.4), sharey=True)
    for j, s in enumerate(STRATA):
        for k, (w, c) in enumerate(zip(win, [COL['gaza'], COL['control']])):
            e = RESULTS[w]['lst']
            e = e[e.index.get_level_values(0) == s].reset_index()
            if e.empty:
                continue
            e['o'] = e.dbin.map(lambda b: -1 if b == 'none' else int(b[1])); e = e.sort_values('o')
            x = np.arange(len(e)) + (k - 0.5) * 0.2
            ax[j].errorbar(x, e.est, yerr=[e.est - e.lo, e.hi - e.est], fmt='o', ms=5, lw=1.3, color=c,
                           label={'morning': 'mid-morning', 'night': 'late evening'}.get(w, w))
            ax[j].set_xticks(range(len(e))); ax[j].set_xticklabels([b.split(' ')[0] for b in e.dbin])
        ax[j].axhline(0, color=COL['ink'], lw=0.8); ax[j].set_title(LABEL[s], loc='left')
    ax[0].set_ylabel('ΔLST vs imputed counterfactual (°C)')
    ax[0].legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(CFG['FIG_DIR'], 'eco_03_morning_night.png'), dpi=200); plt.show()

# %% [markdown]
# ### (d) Placebo
#
# Fake start in October 2022, pre-war overpasses only. Values near zero (and similar across bins within a
# stratum) mean the ECOSTRESS comparison is not driven by a pre-existing drift.

# %%
for w in RESULTS:
    print(f'--- {w}: LST placebo (°C), then emissivity placebo')
    print(RESULTS[w]['placebo'].round(2))
    print(RESULTS[w]['placebo_emis'].round(4))

# %% [markdown]
# ## What to look for
#
# - **Orchards:** ECOSTRESS morning effects close to Landsat's (points near the 1:1 line). That confirms the
#   headline result with an independent sensor and an independent emissivity.
# - **Built-up land:** if ECOSTRESS gives a similar within-Gaza contrast *and* ΔEmisWB over damaged built-up
#   cells is well below 0.005, the urban result stands and the paper can say so. If ΔEmisWB is around 0.01
#   or more, use the corrected Landsat column and say the urban effect is partly an emissivity artefact.
# - **Night:** a new result either way. Report it with the overpass counts, since night coverage is
#   uneven between years.
# - **Too few overpasses** in a window (flagged in §5): report as exploratory only.
#
# Outputs: `data/results/ecostress_*.csv` and `figures/eco_*.png`.
