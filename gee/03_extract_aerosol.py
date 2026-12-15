# 03_extract_aerosol.py
# Monthly aerosol layers on the Gaza LST grid, used for the aerosol check (supplementary text S7).
#
# Run it from the repository root, after 01_extract_landsat.py (it needs data/grid.json):
#     python gee/03_extract_aerosol.py
# It writes one small file per month to data/aerosol/YYYY_MM.npz. If it stops, run it again:
# months already on disk are skipped.
#
# What it saves for each month (all on a 1 km grid lined up with the 100 m analysis grid,
# so 10 x 10 analysis cells sit inside each 1 km pixel):
#   AOD_all  mean MAIAC aerosol optical depth at 550 nm, all days in the month (best-quality retrievals only)
#   N_all    number of daily values behind AOD_all
#   AOD_ls   the same, but only on days when Landsat 8 or 9 imaged the area (the LST days)
#   N_ls     number of daily values behind AOD_ls
#   UVAI     mean Sentinel-5P UV absorbing aerosol index (dust and smoke give positive values)

import os, json, time
import numpy as np
import pandas as pd
import ee

PROJECT = 'your-ee-project'     # your Earth Engine cloud project, as in the other scripts
T0 = '2018-10-01'
N_MONTHS = 96                    # Oct 2018 - Sep 2026
OUT_DIR = os.path.join('data', 'aerosol')
os.makedirs(OUT_DIR, exist_ok=True)

try:
    ee.Initialize(project=PROJECT)
except Exception:
    ee.Authenticate()
    ee.Initialize(project=PROJECT)

# ---- the grid: same corner as the 100 m grid, but 1 km pixels ----
grid = json.load(open(os.path.join('data', 'grid.json')))
R = 1000
W = int(np.ceil(grid['W'] * grid['RES'] / R))      # 85
H = int(np.ceil(grid['H'] * grid['RES'] / R))      # 93
X0, Y0, CRS = grid['X0'], grid['Y0'], grid['CRS']
region = ee.Geometry.Rectangle([X0, Y0 - H * R, X0 + W * R, Y0], ee.Projection(CRS), False)
print('1 km grid:', W, 'x', H)

# ---- collections ----
maiac = ee.ImageCollection('MODIS/061/MCD19A2_GRANULES').filterBounds(region)
s5p = ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_AER_AI').filterBounds(region)
landsat = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
           .merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2'))
           .filterBounds(region))


def maiac_good(img):
    # AOD_QA bits 8-11 = 0 means best-quality AOD; Optical_Depth_055 has a scale factor of 0.001
    qa = img.select('AOD_QA')
    good = qa.rightShift(8).bitwiseAnd(15).eq(0)
    aod = img.select('Optical_Depth_055').multiply(0.001).updateMask(good)
    day = ee.Date(img.get('system:time_start')).format('YYYY-MM-dd')
    return aod.rename('AOD').set('day', day)


def daily_mean(col, days):
    # several MAIAC granules can cover one day (Terra and Aqua); average them into one value per day
    def one_day(d):
        return col.filter(ee.Filter.eq('day', d)).mean().set('day', d)
    return ee.ImageCollection(days.map(one_day))


def get_pixels(img, bands):
    img = img.select(bands).toFloat().unmask(-9999, False)
    req = {'expression': img, 'fileFormat': 'NUMPY_NDARRAY',
           'grid': {'dimensions': {'width': W, 'height': H},
                    'affineTransform': {'scaleX': R, 'shearX': 0, 'translateX': X0,
                                        'shearY': 0, 'scaleY': -R, 'translateY': Y0},
                    'crsCode': CRS}}
    for k in range(6):
        try:
            arr = ee.data.computePixels(req)
            break
        except Exception as e:
            if k == 5:
                raise
            print('   EE error, retrying:', str(e)[:80])
            time.sleep(5 * 2 ** k)
    out = {}
    for b in bands:
        a = np.asarray(arr[b], np.float32)
        a[a <= -9998] = np.nan
        out[b] = a
    return out


months = pd.date_range(T0, periods=N_MONTHS, freq='MS')
for m in months:
    f = os.path.join(OUT_DIR, m.strftime('%Y_%m') + '.npz')
    if os.path.isfile(f):
        continue
    t_ = time.time()
    start = ee.Date(m.strftime('%Y-%m-%d'))
    end = start.advance(1, 'month')

    # MAIAC, every day of the month
    aod_col = maiac.filterDate(start, end).map(maiac_good)
    all_days = ee.List(aod_col.aggregate_array('day')).distinct()
    daily = daily_mean(aod_col, all_days)
    img_all = daily.mean().rename('AOD_all').addBands(daily.count().rename('N_all'))

    # MAIAC, only on Landsat days
    ls_days = ee.List(landsat.filterDate(start, end).aggregate_array('DATE_ACQUIRED')).distinct()
    daily_ls = daily.filter(ee.Filter.inList('day', ls_days))
    img_ls = daily_ls.mean().rename('AOD_ls').addBands(daily_ls.count().rename('N_ls'))

    # Sentinel-5P absorbing aerosol index (starts July 2018)
    img_ai = s5p.filterDate(start, end).select('absorbing_aerosol_index').mean().rename('UVAI')

    img = img_all.addBands(img_ls).addBands(img_ai)
    bands = ['AOD_all', 'N_all', 'AOD_ls', 'N_ls', 'UVAI']
    # an empty collection gives an image with no bands; fill those with NaN instead of failing
    try:
        px = get_pixels(img, bands)
    except Exception as e:
        print(m.strftime('%Y-%m'), 'full request failed, trying band by band:', str(e)[:80])
        px = {}
        for b, part in [('AOD_all', img_all), ('N_all', img_all), ('AOD_ls', img_ls),
                        ('N_ls', img_ls), ('UVAI', img_ai)]:
            try:
                px[b] = get_pixels(part, [b])[b]
            except Exception:
                px[b] = np.full((H, W), np.nan, np.float32)
    n_ls_days = ls_days.size().getInfo()
    np.savez_compressed(f, n_landsat_days=n_ls_days, **px)
    print(m.strftime('%Y-%m'), f'Landsat days {n_ls_days:2d}',
          f'AOD_all mean {np.nanmean(px["AOD_all"]):.3f}', f'AOD_ls mean {np.nanmean(px["AOD_ls"]):.3f}',
          f'UVAI mean {np.nanmean(px["UVAI"]):.2f}', f'({time.time() - t_:.0f}s)')

print('done:', len(os.listdir(OUT_DIR)), 'months in', OUT_DIR)
