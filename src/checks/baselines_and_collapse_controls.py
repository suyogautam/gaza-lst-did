# Two checks (supplementary texts S3 and S4): within-Gaza contrasts under each of the three baselines, and the
# main estimates when external cells whose own NDVI collapsed are kept in the control pool.
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))   # run everything from the repository root
SRC = open('src/gaza_lst_did.py').read()
SRC = SRC[:SRC.index('# ## 14 · Inference')]
os.makedirs('scratch/results', exist_ok=True); os.makedirs('scratch/figures', exist_ok=True)
os.makedirs('results/checks', exist_ok=True)
SRC = SRC.replace("RES_DIR = os.path.join(CFG['DATA_DIR'], 'results')", "RES_DIR = 'scratch/results'")
SRC = SRC.replace("FIG_DIR = 'figures',", "FIG_DIR = 'scratch/figures',")
assert "scratch/results" in SRC and "scratch/figures" in SRC and 'DROP_CHANGED_CONTROLS = True' in SRC
def cm_contrast(p, tau):
    ok = np.isfinite(tau)
    d = pd.DataFrame({'tau': tau[ok], 'stratum': p.stratum.to_numpy()[ok], 'dbin': p.dbin.to_numpy()[ok],
                      'season': p.season.to_numpy()[ok], 't': p.t.to_numpy()[ok], 'after': p.since.to_numpy()[ok] >= 0})
    n0 = d[d.dbin == 'none'].groupby(['stratum', 't']).tau.mean().rename('n0')
    tr = d[(d.dbin != 'none') & d.after].join(n0, on=['stratum', 't'])
    tr = tr[np.isfinite(tr.n0)]
    return (tr.tau - tr.n0).groupby([tr.stratum, tr.dbin, tr.season], observed=True).mean()
g = {'__name__': '__main__'}
exec(compile(SRC, 'gaza', 'exec'), g)
P = g['P']; imp = g['impute']
out = {bl: cm_contrast(P, imp(P, 'LST', g['UNTR'], g['TARGET'], codes=g['CODES'], baseline=bl)) for bl in ['all5', 'recent3', 'trend']}
pd.DataFrame(out).to_csv('results/checks/contrast_by_baseline.csv')
main_ds = g['AGG']['dose_season']
del g, P
g = {'__name__': '__main__'}
exec(compile(SRC.replace('DROP_CHANGED_CONTROLS = True', 'DROP_CHANGED_CONTROLS = False'), 'gaza2', 'exec'), g)
r = pd.DataFrame({'main': main_ds, 'collapse_kept': g['AGG']['dose_season']}); r['diff'] = r.collapse_kept - r.main
r.to_csv('results/checks/collapse_controls_kept.csv')
print('matched controls:', int(g['C'].matched.sum()), 'Israel', int((g['C'].matched & (g['C'].country == 2)).sum()),
      'Egypt', int((g['C'].matched & (g['C'].country == 3)).sum()))
