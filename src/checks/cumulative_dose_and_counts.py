# Supplementary texts S1 and S6: (1) cumulative building dose by month (table S12);
# (2) clear-observation counts per cell-month.
import os, json, numpy as np, pandas as pd, matplotlib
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
P, C, CELLS, DOSEW, WAVE_DATES, MONTHS = g['P'], g['C'], g['CELLS'], g['DOSEW'], g['WAVE_DATES'], g['MONTHS']
OUT = 'results/checks/'
os.makedirs(OUT, exist_ok=True)


AN, pos_in_cells, W0 = g['AN'], g['pos_in_cells'], g['W0']
# ---- (2) observation counts -------------------------------------------------------------------
obs = pd.DataFrame({'gz': P.gz.to_numpy(), 'season': np.where(P.dry.to_numpy() == 1, 'dry', 'wet'),
                    'post': P.post.to_numpy(), 'N': P.N.to_numpy()})
summ = obs.groupby(['gz', 'season', 'post']).N.describe(percentiles=[.1, .25, .5, .75, .9])
print(summ.round(2)); summ.to_csv(OUT + 'obs_counts_summary.csv')
gzp = P[P.gz == 1]
per_cell = gzp.groupby(['cell', 'post', 'dry']).size().unstack(['post', 'dry']).fillna(0)
print('Gaza usable cell-months per cell, by (post, dry):'); print(per_cell.describe(percentiles=[.1, .5, .9]).round(1))
per_cell.describe(percentiles=[.1, .5, .9]).to_csv(OUT + 'cellmonths_per_cell.csv')
nposs = int((AN.gz == 1).sum()) * g['CFG']['N_MONTHS']
print('share of possible Gaza cell-months with usable LST:', round(len(gzp) / nposs, 3))
mon = gzp.groupby('t').size() / int((AN.gz == 1).sum())
print('monthly share of Gaza cells usable: dry months median', round(mon[np.isin(g['MOY'], g['CFG']['DRY'])].median(), 3),
      ' wet months median', round(mon[~np.isin(g['MOY'], g['CFG']['DRY'])].median(), 3))

# ---- (1) cumulative building dose by month ----------------------------------------------------
Dw = DOSEW['bld']
mid = MONTHS + pd.Timedelta(days=14)
wd = WAVE_DATES.to_numpy()
last_wave = np.searchsorted(wd, mid.to_numpy(), side='right') - 1          # -1: before the first survey
ci = pos_in_cells[P.cell.to_numpy()]
lw = last_wave[P.t.to_numpy()]
cum = np.where(lw >= 0, Dw[ci, np.clip(lw, 0, None)], 0.0)
P['cumdose'] = cum
keep = (P.gz == 1) & (P.post == 1) & (P.dry == 1) & P.stratum.astype(str).isin(['built', 'mixed', 'bare']) & np.isfinite(P.tau)
x = P[keep].copy()
edges = [-0.01, 0.0001, 1, 5, 10, 20, 40, 1e9]
labs = ['0', '0-1', '1-5', '5-10', '10-20', '20-40', '40+']
x['cbin'] = pd.cut(x.cumdose, edges, labels=labs)
# month-matched: subtract the mean effect of the same stratum's zero-dose cell-months in the same month
z = x[x.cumdose <= 0.0001].groupby([x.stratum.astype(str), 't']).tau.mean().rename('z0')
x = x.join(z, on=[x.stratum.astype(str).rename('s_'), 't']) if False else x
x['s_'] = x.stratum.astype(str)
z.index.names = ['s_', 't']
x = x.join(z, on=['s_', 't'])
tab = x.groupby(['s_', 'cbin'], observed=True).agg(cell_months=('tau', 'size'), cells=('cell', 'nunique'),
                                                  effect=('tau', 'mean'),
                                                  vs_zero_same_month=('tau', lambda v: np.nan))
tab['vs_zero_same_month'] = x.assign(dd=x.tau - x.z0).groupby(['s_', 'cbin'], observed=True).dd.mean()
print(tab.round(2)); tab.to_csv(OUT + 'cumdose_bins.csv')
# within-cell slope: tau on cumulative dose with cell and month fixed effects, SE clustered by 2 km block
import pyfixest as pf
res = {}
for s in ['built', 'mixed', 'bare']:
    xs = x[x.s_ == s][['tau', 'cumdose', 'cell', 't', 'block']].copy()
    xs['logdose'] = np.log1p(xs.cumdose)
    for v in ['cumdose', 'logdose']:
        f = pf.feols(f'tau ~ {v} | cell + t', data=xs, vcov={'CRV1': 'block'})
        tb = f.tidy().loc[v]
        res[(s, v)] = dict(coef=tb['Estimate'], se=tb['Std. Error'], p=tb['Pr(>|t|)'], n=len(xs))
R = pd.DataFrame(res).T; print(R.round(4)); R.to_csv(OUT + 'cumdose_within_cell.csv')
