# Aerosol check (supplementary text S7, table S13). Needs data/aerosol from gee/03_extract_aerosol.py.
# (a) did AOD change after Oct 2023 in Gaza relative to the matched controls, by damage bin?
# (b) do the LST effects change when hazy cell-months are dropped?
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))   # run everything from the repository root
src = open('src/gaza_lst_did.py').read()
src = src[:src.index('# ## 14 · Inference')]
a, b = src.index('# ## 10 · First look'), src.index('# ## 13 · Imputation DiD')
src = src[:a] + src[b:]
src = src.replace("RES_DIR = os.path.join(CFG['DATA_DIR'], 'results')", "RES_DIR = 'scratch/results'")
src = src.replace("FIG_DIR = 'figures',", "FIG_DIR = 'scratch/figures',")
g = {'__name__': '__main__'}
exec(compile(src, 'gaza', 'exec'), g)
P, AN, MONTHS, impute, aggregates = g['P'], g['AN'], g['MONTHS'], g['impute'], g['aggregates']
UNTR, TARGET, CODES = g['UNTR'], g['TARGET'], g['CODES']
OUT = 'results/checks/'
os.makedirs(OUT, exist_ok=True)

# 1 km aerosol cube -> analysis cells
A = {k: [] for k in ['AOD_all', 'AOD_ls', 'N_ls', 'UVAI']}
for m in MONTHS:
    z = np.load(os.path.join('data', 'aerosol', m.strftime('%Y_%m') + '.npz'))
    for k in A:
        A[k].append(z[k])
A = {k: np.stack(v) for k, v in A.items()}            # (T, 93, 85)
r1 = (AN.row.to_numpy() // 10); c1 = (AN.col.to_numpy() // 10)
ci, ti = P.cell.to_numpy(), P.t.to_numpy()
for k in A:
    P[k] = A[k][ti, r1[ci], c1[ci]]
P['AOD'] = np.where(np.isfinite(P.AOD_ls), P.AOD_ls, P.AOD_all)    # Landsat days, else monthly mean
print('AOD coverage of cell-months:', round(np.isfinite(P.AOD).mean(), 3), ' Landsat-day AOD:', round(np.isfinite(P.AOD_ls).mean(), 3))
print('AOD by gz/post/dry (median):'); print(P.groupby(['gz', 'post', 'dry']).AOD.median().round(3))

# (a) DiD on AOD and UVAI with the same imputation estimator and baseline
res = {}
for y in ['AOD', 'UVAI']:
    tau_y = impute(P, y, UNTR, TARGET, codes=CODES)
    res[y] = aggregates(P, tau_y)['dose_season'].xs('dry', level='season')
R = pd.DataFrame(res); print('Dry-season change relative to counterfactual:'); print(R.round(3))
R.to_csv(OUT + 'aerosol_did_dry.csv')

# (b) LST effects with hazy cell-months removed (AOD above the 90th percentile of all cell-months)
q90 = np.nanpercentile(P.AOD, 90)
clear = np.isfinite(P.AOD.to_numpy()) & (P.AOD.to_numpy() <= q90)
tau_c = impute(P, 'LST', UNTR & clear, TARGET & clear, codes=CODES)
base = aggregates(P, P.tau.to_numpy())['dose_season'].xs('dry', level='season')
lo = aggregates(P, np.where(clear, tau_c, np.nan))['dose_season'].xs('dry', level='season')
# and the reverse: does the effect differ between hazier and cleaner months within the post-war period?
d = P[(P.gz == 1) & (P.post == 1) & (P.dry == 1) & np.isfinite(P.tau) & np.isfinite(P.AOD)].copy()
d['aod_anom'] = d.AOD - d.groupby('t').AOD.transform('mean')
# correlation between a cell-month's effect and its AOD relative to the strip-wide mean that month
cor = d.groupby('stratum', observed=True).apply(lambda x: np.corrcoef(x.tau, x.aod_anom)[0, 1])
T = pd.DataFrame({'main': base, 'drop_hazy_top10pct': lo, 'diff': lo - base})
print('AOD 90th percentile =', round(q90, 3)); print(T.round(3)); T.to_csv(OUT + 'lst_drop_hazy.csv')
print('corr(tau, AOD anomaly within month), Gaza post-war dry:'); print(cor.round(3))
cor.to_csv(OUT + 'corr_tau_aodanom.csv')
# monthly Gaza-minus-control AOD series (Landsat days), for a figure if needed
s = P[P.dry == 1].groupby(['t', 'gz']).AOD.mean().unstack()
s.columns = ['control', 'gaza']; s['diff'] = s.gaza - s.control; s.index = MONTHS[s.index]
s.to_csv(OUT + 'aod_monthly_gaza_vs_control.csv')
print(s.groupby(s.index >= '2023-10-01')['diff'].describe().round(3))
