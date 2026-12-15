# Sensitivity runs (supplementary text S6, table S11): re-run the Landsat pipeline (sections 1-13) with one
# setting changed, and save point estimates by stratum and dose bin (dry season), plus within-Gaza contrasts.
# Usage: python src/checks/sensitivity_variants.py <variant>   (names in variants.json; 'base' = main analysis)
# Then: python src/checks/combine_variants.py
import os, sys, json, time, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))   # run everything from the repository root
VARIANTS = json.load(open('src/checks/variants.json'))
name = sys.argv[1]
V = VARIANTS[name]

src = open('src/gaza_lst_did.py').read()
src = src[:src.index('# ## 14 · Inference')]
# skip the descriptive sections 10-12 (figures, 2x2 table, event study): nothing after them uses their output
a, b = src.index('# ## 10 · First look'), src.index('# ## 13 · Imputation DiD')
src = src[:a] + src[b:]
src = src.replace("RES_DIR = os.path.join(CFG['DATA_DIR'], 'results')", "RES_DIR = 'scratch/results'")
src = src.replace("FIG_DIR = 'figures',", "FIG_DIR = 'scratch/figures',")
os.makedirs('scratch/results', exist_ok=True); os.makedirs('scratch/figures', exist_ok=True)

# 1) CFG overrides (NDVI detector, damage weights, treatment rule, dose threshold)
ovr = V.get('cfg', {})
if 'DAMAGE_WEIGHTS' in ovr:
    ovr['DAMAGE_WEIGHTS'] = {int(k): v for k, v in ovr['DAMAGE_WEIGHTS'].items()}
anchor = "for d in [CFG['DATA_DIR'], os.path.join(CFG['DATA_DIR'], 'monthly'),"
assert src.count(anchor) == 1
src = src.replace(anchor, 'CFG.update(OVR)\n' + anchor)

# 2) stratum thresholds
thr = V.get('strata', None)
anchor = "C = CELLS.copy()\n"
assert src.count(anchor) == 1
if thr:
    src = src.replace(anchor, anchor + (
        "s_ = np.full(len(C), 'mixed', dtype=object)\n"
        f"s_[C.f_bare.to_numpy() >= {thr['bare']}] = 'bare'\n"
        f"s_[C.f_crop.to_numpy() >= {thr['crop']}] = 'crop'\n"
        f"s_[C.f_tree.to_numpy() >= {thr['tree']}] = 'tree'\n"
        f"s_[C.f_built.to_numpy() >= {thr['built']}] = 'built'\n"
        "C['stratum0'] = s_\n"))

# 3) alternative trigger for building damage: date treatment by the first destroyed or severely damaged
#    structure in the cell; the dose (and so the dose bins) stays the weighted count
if V.get('trigger') == 'severe':
    anchor = "CELLS['bld_ev'] = event_month_from_waves(DOSEW['bld'], CFG)"
    assert src.count(anchor) == 1
    src = src.replace(anchor,
        "_cfg2 = dict(CFG); _cfg2['DAMAGE_WEIGHTS'] = {1: 1.0, 2: 1.0}; _cfg2['EVENT_DOSE_MIN'] = 1.0\n"
        "_D2, _ = unosat_to_cells(U, CELLS, GRID, _cfg2)\n"
        "CELLS['bld_ev'] = event_month_from_waves(_D2['bld'], CFG)\n"
        "CELLS.loc[np.isnan(CELLS['bld_ev']) & (DOSEW['bld'][:, -1] >= CFG['EVENT_DOSE_MIN']), 'bld_ev'] = "
        "event_month_from_waves(DOSEW['bld'], CFG)[np.isnan(CELLS['bld_ev']) & (DOSEW['bld'][:, -1] >= CFG['EVENT_DOSE_MIN'])]")

t_ = time.time()
g = {'__name__': '__main__', 'OVR': ovr}
exec(compile(src, 'gaza', 'exec'), g)
P, AGG, C = g['P'], g['AGG'], g['C']
tau = P.tau.to_numpy()

d = pd.DataFrame({'tau': tau, 'stratum': P.stratum.astype(str).to_numpy(), 'dbin': P.dbin.astype(str).to_numpy(),
                  'season': P.season.astype(str).to_numpy(), 't': P.t.to_numpy(), 'after': P.since.to_numpy() >= 0,
                  'gz': P.gz.to_numpy()})
d = d[np.isfinite(d.tau) & (d.season == 'dry') & (d.gz == 1)]
none = d[d.dbin == 'none']
tr = d[(d.dbin != 'none') & d.after].copy()
n0 = none.groupby(['stratum', 't']).tau.mean().rename('n0')
tr = tr.join(n0, on=['stratum', 't'])
rows = []
for s in sorted(d.stratum.unique()):
    rows.append(dict(stratum=s, bin='none', effect=none[none.stratum == s].tau.mean(), contrast=np.nan,
                     cells=int(C[(C.gz == 1) & (C.stratum == s) & ~C.hit].shape[0])))
    ts = tr[tr.stratum == s]
    bins = sorted(ts.dbin.unique())
    for bname in bins + ['all treated']:
        x = ts if bname == 'all treated' else ts[ts.dbin == bname]
        ok = np.isfinite(x.n0)
        ncell = int(C[(C.gz == 1) & (C.stratum == s) & C.hit].shape[0]) if bname == 'all treated' else \
                int(C[(C.gz == 1) & (C.stratum == s) & (C.dbin == bname)].shape[0])
        rows.append(dict(stratum=s, bin=bname, effect=x.tau.mean(), contrast=(x.tau[ok] - x.n0[ok]).mean(), cells=ncell))
out = pd.DataFrame(rows); out.insert(0, 'variant', name)
out['matched_controls'] = int(C.matched.sum())
out.to_csv(f'results/checks/variants/out_{name}.csv', index=False)
# sanity: the per-bin effects must equal the pipeline's own aggregates
ds = AGG['dose_season'].xs('dry', level='season')
chk = out[~out.bin.isin(['all treated'])].set_index(['stratum', 'bin']).effect
common = chk.index.intersection(ds.index)
print(name, 'max |diff| vs pipeline aggregates:', float(np.abs(chk[common] - ds[common]).max()), 'n', len(common))
print(name, 'done in', round(time.time() - t_), 's')
