# Within-Gaza contrasts reported in the paper (table 1): each treated cell-month minus the mean effect of the
# 'none' bin of the same stratum in the same month, with the same block bootstrap (seed) as the main run.
# Run src/gaza_lst_did.py first. Output: results/imputation_contrast_season.csv
import os, time, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))   # run everything from the repository root
src = open('src/gaza_lst_did.py').read()
src = src[:src.index('# ## 14 · Inference')]
src = src.replace("RES_DIR = os.path.join(CFG['DATA_DIR'], 'results')", "RES_DIR = 'scratch/results'")
src = src.replace("FIG_DIR = 'figures',", "FIG_DIR = 'scratch/figures',")
os.makedirs('scratch/results', exist_ok=True); os.makedirs('scratch/figures', exist_ok=True)
g = {'__name__': '__main__'}
exec(compile(src, 'gaza', 'exec'), g)
P, CFG, impute, aggregates = g['P'], g['CFG'], g['impute'], g['aggregates']
UNTR, TARGET, CODES = g['UNTR'], g['TARGET'], g['CODES']

def cm_contrast(p, tau, w=None):
    w = np.ones(len(p)) if w is None else w
    ok = np.isfinite(tau) & (w > 0)
    d = pd.DataFrame({'tw': tau[ok] * w[ok], 'w': w[ok], 'stratum': p.stratum.to_numpy()[ok],
                      'dbin': p.dbin.to_numpy()[ok], 'season': p.season.to_numpy()[ok],
                      't': p.t.to_numpy()[ok], 'after': (p.since.to_numpy()[ok] >= 0)})
    nn = d[d.dbin == 'none'].groupby(['stratum', 't'])[['tw', 'w']].sum()
    nmean = (nn.tw / nn.w).rename('n0')
    tr = d[(d.dbin != 'none') & d.after].join(nmean, on=['stratum', 't'])
    tr = tr[np.isfinite(tr.n0)]
    tr['dw'] = tr.tw - tr.w * tr.n0
    s = tr.groupby(['stratum', 'dbin', 'season'], observed=True)[['dw', 'w']].sum()
    return s.dw / s.w

est = cm_contrast(P, P.tau.to_numpy())
AGG0 = g['AGG']
rng = np.random.default_rng(CFG['SEED'])
blocks, binv = np.unique(P.block.to_numpy(), return_inverse=True)
gz_blk = np.zeros(len(blocks), bool); np.logical_or.at(gz_blk, binv, P.gz.to_numpy() == 1)
B_g, B_c = np.nonzero(gz_blk)[0], np.nonzero(~gz_blk)[0]
D_cm = []
t_ = time.time()
for b in range(CFG['N_BOOT']):
    mult = np.zeros(len(blocks))
    np.add.at(mult, rng.choice(B_g, len(B_g)), 1)
    np.add.at(mult, rng.choice(B_c, len(B_c)), 1)
    w = mult[binv]
    tb = impute(P, 'LST', UNTR & (w > 0), TARGET & (w > 0), w=w, codes=CODES)
    D_cm.append(cm_contrast(P, tb, w).reindex(est.index))
    if b % 100 == 0:
        print(b, round(time.time() - t_), flush=True)
def ci(e, D):
    bs = pd.concat(D, axis=1)
    return pd.DataFrame({'est': e, 'lo': bs.quantile(.025, axis=1), 'hi': bs.quantile(.975, axis=1), 'se': bs.std(axis=1)})
out = ci(est, D_cm); out.index.names = ['stratum', 'dbin', 'season']
out.to_csv('results/imputation_contrast_season.csv')
print('done', round(time.time() - t_))
