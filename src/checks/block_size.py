# Block-size check (supplementary text S8, table S14): rerun the inference with larger bootstrap blocks.
# Usage: python src/checks/block_size.py 40    (block size in 100 m cells: 40 = 4 km, 80 = 8 km)
import os, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
BC = int(sys.argv[1])
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))   # run everything from the repository root
src = open('src/gaza_lst_did.py').read()
src = src[:src.index('# ### Figures: dose-response')]
a, b = src.index('# ## 10 · First look'), src.index('# ## 13 · Imputation DiD')
src = src[:a] + src[b:]
out = f'results/checks/blocks_{BC}'
os.makedirs(out, exist_ok=True)
src = src.replace("RES_DIR = os.path.join(CFG['DATA_DIR'], 'results')", f"RES_DIR = '{out}'")
src = src.replace("FIG_DIR = 'figures',", "FIG_DIR = 'scratch/figures',")
src = src.replace("    BLOCK_CELLS = 20,", f"    BLOCK_CELLS = {BC},")
assert f"BLOCK_CELLS = {BC}," in src
anchor_b = "CELLS = pd.read_pickle(CELLS_FILE)\n"
assert src.count(anchor_b) == 1
src = src.replace(anchor_b, anchor_b + f"CELLS['block'] = (CELLS.row // {BC}) * 10000 + CELLS.col // {BC}\n")
cm_def = '''
def cm_contrast(p, tau, w=None):
    w = np.ones(len(p)) if w is None else w
    ok = np.isfinite(tau) & (w > 0)
    d = pd.DataFrame({'tw': tau[ok] * w[ok], 'w': w[ok], 'stratum': p.stratum.to_numpy()[ok], 'dbin': p.dbin.to_numpy()[ok],
                      'season': p.season.to_numpy()[ok], 't': p.t.to_numpy()[ok], 'after': (p.since.to_numpy()[ok] >= 0)})
    nn = d[d.dbin == 'none'].groupby(['stratum', 't'])[['tw', 'w']].sum(); nmean = (nn.tw / nn.w).rename('n0')
    tr = d[(d.dbin != 'none') & d.after].join(nmean, on=['stratum', 't']); tr = tr[np.isfinite(tr.n0)]
    tr['dw'] = tr.tw - tr.w * tr.n0
    s = tr.groupby(['stratum', 'dbin', 'season'], observed=True)[['dw', 'w']].sum(); return s.dw / s.w
CM_DRAWS = []
'''
anchor = "rng = np.random.default_rng(CFG['SEED'])\nblocks, binv"
assert src.count(anchor) == 1
src = src.replace(anchor, cm_def + anchor)
anchor = "    draws.append(aggregates(P, tau_b, w))\n"
assert src.count(anchor) == 1
src = src.replace(anchor, anchor + "    CM_DRAWS.append(cm_contrast(P, tau_b, w))\n")
g = {'__name__': '__main__'}
exec(compile(src, 'gaza', 'exec'), g)
P = g['P']
est = g['cm_contrast'](P, P.tau.to_numpy())
bs = pd.concat([d.reindex(est.index) for d in g['CM_DRAWS']], axis=1)
pd.DataFrame({'est': est, 'lo': bs.quantile(.025, axis=1), 'hi': bs.quantile(.975, axis=1), 'se': bs.std(axis=1)}).to_csv(out + '/contrast_calmatched.csv')
print('blocks: Gaza', int(g['gz_blk'].sum()), 'control', int((~g['gz_blk']).sum()))
print('DONE')
