# ECOSTRESS within-Gaza contrasts reported in the paper: each treated cell-overpass minus the mean effect of the
# 'none' bin of the same stratum in the same overpass, with the same bootstrap seeds as src/gaza_ecostress_check.py.
# Run src/gaza_ecostress_check.py first. Output: results/ecostress_*_lst_con*.csv
import os, time, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))   # run everything from the repository root
src = open('src/gaza_ecostress_check.py').read()
src = src[:src.index('RESULTS = {}')]
g = {'__name__': '__main__'}
exec(compile(src, 'eco', 'exec'), g)
CFG, impute, masks, aggregate, load_window = g['CFG'], g['impute'], g['masks'], g['aggregate'], g['load_window']
def cm_con(p, tau, w=None):
    w = np.ones(len(p)) if w is None else w
    ok = np.isfinite(tau) & (w > 0)
    d = pd.DataFrame({'tw': tau[ok] * w[ok], 'w': w[ok], 'stratum': p.stratum.to_numpy()[ok],
                      'dbin': p.dbin.to_numpy()[ok], 'scene': p.scene.to_numpy()[ok], 'after': p.hit_after.to_numpy()[ok]})
    nn = d[d.dbin == 'none'].groupby(['stratum', 'scene'])[['tw', 'w']].sum()
    n0 = (nn.tw / nn.w).rename('n0')
    tr = d[(d.dbin != 'none') & d.after].join(n0, on=['stratum', 'scene'])
    tr = tr[np.isfinite(tr.n0)]
    tr['dw'] = tr.tw - tr.w * tr.n0
    s = tr.groupby(['stratum', 'dbin'])[['dw', 'w']].sum()
    return s.dw / s.w
def run_both(p, seed, n_boot, twoway):
    untr, tgt = masks(p)
    tau = impute(p, 'LST', untr, tgt)
    est, con = aggregate(p, tau)
    cm = cm_con(p, tau)
    rng = np.random.default_rng(seed)
    blocks, binv = np.unique(p.block.to_numpy(), return_inverse=True)
    gzb = np.zeros(len(blocks), bool); np.logical_or.at(gzb, binv, p.gz.to_numpy() == 1)
    Bg, Bc = np.nonzero(gzb)[0], np.nonzero(~gzb)[0]
    sc = p.scene.to_numpy(); ns = sc.max() + 1
    post_s = np.zeros(ns, bool); post_s[sc[p.post.to_numpy() == 1]] = True
    Spre, Spost = np.nonzero(~post_s)[0], np.nonzero(post_s)[0]
    C0, CM = [], []
    for _ in range(n_boot):
        mb = np.zeros(len(blocks)); np.add.at(mb, rng.choice(Bg, len(Bg)), 1); np.add.at(mb, rng.choice(Bc, len(Bc)), 1)
        if twoway:
            ms = np.zeros(ns); np.add.at(ms, rng.choice(Spre, len(Spre)), 1); np.add.at(ms, rng.choice(Spost, len(Spost)), 1)
            w = mb[binv] * ms[sc]
        else:
            w = mb[binv]
        tb = impute(p, 'LST', untr & (w > 0), tgt & (w > 0), w)
        e, c = aggregate(p, tb, w)
        C0.append(c.reindex(con.index)); CM.append(cm_con(p, tb, w).reindex(cm.index))
    def ci(e, D):
        bs = pd.concat(D, axis=1)
        return pd.DataFrame({'est': e, 'lo': bs.quantile(.025, axis=1), 'hi': bs.quantile(.975, axis=1)})
    return ci(con, C0), ci(cm, CM)
for name in ['morning', 'night']:
    PW = load_window(name); t_ = time.time()
    old, new = run_both(PW, CFG['SEED'], CFG['N_BOOT'], False)
    new.to_csv(f'results/ecostress_{name}_lst_con.csv')
    print(name, 'blocks done', round(time.time() - t_), flush=True)
    if name == 'morning':
        old, new = run_both(PW, CFG['SEED'] + 1, CFG['N_BOOT'], True)
        new.to_csv(f'results/ecostress_{name}_lst_con_twoway.csv')
        print(name, 'twoway done', round(time.time() - t_), flush=True)
print('all done')
