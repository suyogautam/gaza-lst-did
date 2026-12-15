# Supplementary tables S11-S14: writes the LaTeX table rows from the result CSVs.
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))   # run everything from the repository root
import pandas as pd, numpy as np, json
OUT = 'results/checks/supplement_tables/'
os.makedirs(OUT, exist_ok=True)
def f2(v, sign=True):
    if pd.isna(v): return '--'
    if round(v, 2) == 0: v = 0.0
    s = f'{v:+.2f}' if sign else f'{v:.2f}'
    return s.replace('-', '$-$')
def ci(r):
    return f"{f2(r.est)} [{f2(r.lo)}, {f2(r.hi)}]"

# ---------- Table S11: assignment and timing settings
D = pd.read_csv('results/checks/sensitivity_all_variants_dry.csv')
D['q'] = D.bin.str.split(' ').str[0]
labels = [
 ('base', 'Main analysis'),
 ('strata_all_minus', 'All stratum thresholds $-$0.1'), ('strata_all_plus', 'All stratum thresholds +0.1'),
 ('built_0.4', 'Built-up threshold 0.4 (0.5)'), ('built_0.6', 'Built-up threshold 0.6 (0.5)'),
 ('tree_0.3', 'Tree-cover threshold 0.3 (0.4)'), ('tree_0.5', 'Tree-cover threshold 0.5 (0.4)'),
 ('crop_0.3', 'Cropland threshold 0.3 (0.4)'), ('crop_0.5', 'Cropland threshold 0.5 (0.4)'),
 ('bare_0.4', 'Bare/sand threshold 0.4 (0.5)'), ('bare_0.6', 'Bare/sand threshold 0.6 (0.5)'),
 ('ndvi_lossmin_0.10', 'Minimum NDVI loss 0.10 (0.15)'), ('ndvi_lossmin_0.20', 'Minimum NDVI loss 0.20 (0.15)'),
 ('ndvi_sd_1.5', 'Collapse at 1.5 $\\sigma$ (2)'), ('ndvi_sd_2.5', 'Collapse at 2.5 $\\sigma$ (2)'),
 ('ndvi_abs_0.06', 'Minimum NDVI drop 0.06 (0.08)'), ('ndvi_abs_0.10', 'Minimum NDVI drop 0.10 (0.08)'),
 ('ndvi_persist_2', 'Two low months in a row (3)'), ('ndvi_persist_4', 'Four low months in a row (3)'),
 ('ndvi_vegmin_0.15', 'Vegetated if NDVI $\\geq$ 0.15 (0.20)'), ('ndvi_vegmin_0.25', 'Vegetated if NDVI $\\geq$ 0.25 (0.20)'),
 ('date_detection', 'Damage dated to the survey that found it'), ('date_previous', 'Damage dated to the survey before'),
 ('trigger_severe', 'Treated from first destroyed or severe damage'),
 ('dosemin_0.5', 'Building dose threshold 0.5 (1)'), ('dosemin_2', 'Building dose threshold 2 (1)'),
 ('weights_no_possible', "``Possible'' damage weighted 0 (0.25)"), ('weights_equal', 'All damage classes weighted 1'),
]
def get(v, s, q, col):
    x = D[(D.variant == v) & (D.stratum == s)]
    x = x[x.bin == 'all treated'] if q == 'all' else x[x.q == q]
    return x[col].iloc[0] if len(x) else np.nan
rows = []
for v, lab in labels:
    vals = [get(v, 'tree', 'Q1', 'effect'), get(v, 'tree', 'Q4', 'effect'), get(v, 'tree', 'all', 'contrast'),
            get(v, 'built', 'Q1', 'effect'), get(v, 'built', 'Q4', 'effect'), get(v, 'built', 'all', 'contrast'),
            get(v, 'crop', 'Q4', 'effect'), get(v, 'mixed', 'Q4', 'effect')]
    rows.append(lab + ' & ' + ' & '.join(f2(x) for x in vals) + ' \\\\' + ('\n\\midrule' if v == 'base' else ''))
open(OUT + 's11_rows.tex', 'w').write('\n'.join(rows))

# ---------- Table S12: cumulative dose
C = pd.read_csv('results/checks/cumdose_bins.csv')
W = pd.read_csv('results/checks/cumdose_within_cell.csv')
name = {'built': 'Built-up', 'mixed': 'Mixed', 'bare': 'Bare/sand'}
rows = []
for s in ['built', 'mixed', 'bare']:
    x = C[C.s_ == s]
    for k, (_, r) in enumerate(x.iterrows()):
        lab = name[s] if k == 0 else ''
        rows.append(f"{lab} & {r.cbin} & {int(r.cell_months):,} & {int(r.cells):,} & {f2(r.effect)} & {f2(r.vs_zero_same_month) if r.cbin != '0' else '--'} \\\\")
    rows.append('\\addlinespace')
open(OUT + 's12_rows.tex', 'w').write('\n'.join(rows[:-1]))
W.columns = ['stratum', 'var'] + list(W.columns[2:])
print(W)

# ---------- Table S13: aerosol
A = pd.read_csv('results/checks/aerosol_did_dry.csv')
L = pd.read_csv('results/checks/lst_drop_hazy.csv')
A['q'] = A.dbin.str.split(' ').str[0]; L['q'] = L.dbin.str.split(' ').str[0]
name = {'tree': 'Tree cover', 'built': 'Built-up', 'crop': 'Cropland', 'mixed': 'Mixed', 'bare': 'Bare/sand'}
rows = []
for s in ['tree', 'built', 'crop', 'mixed', 'bare']:
    for k, q in enumerate(['none', 'Q1', 'Q2', 'Q3', 'Q4']):
        a = A[(A.stratum == s) & (A.q == q)].iloc[0]; l = L[(L.stratum == s) & (L.q == q)].iloc[0]
        lab = name[s] if k == 0 else ''
        aod = f'{(0.0 if round(a.AOD,3)==0 else a.AOD):+.3f}'.replace('-', '$-$'); ai = f'{(0.0 if round(a.UVAI,3)==0 else a.UVAI):+.3f}'.replace('-', '$-$')
        rows.append(f"{lab} & {q} & {aod} & {ai} & {f2(l.main)} & {f2(l.drop_hazy_top10pct)} \\\\")
    rows.append('\\addlinespace')
open(OUT + 's13_rows.tex', 'w').write('\n'.join(rows[:-1]))

# ---------- Table S14: block size
def load(p):
    x = pd.read_csv(p); return x[x.season == 'dry'].set_index(['stratum', 'dbin'])
e2 = load('results/imputation_dose_season.csv'); c2 = load('results/imputation_contrast_season.csv')
e4 = load('results/checks/blocks_40/imputation_dose_season.csv'); c4 = load('results/checks/blocks_40/contrast_calmatched.csv')
e8 = load('results/checks/blocks_80/imputation_dose_season.csv'); c8 = load('results/checks/blocks_80/contrast_calmatched.csv')
def iv(r):
    return '[' + f2(r.lo, False) + ', ' + f2(r.hi, False) + ']'
rows = []
for s in ['tree', 'built', 'crop', 'mixed', 'bare']:
    bins = ['none'] + sorted([b for b in e2.loc[s].index if b != 'none'], key=lambda b: int(b[1]))
    for k, b in enumerate(bins):
        lab = name[s] if k == 0 else ''
        cells = [f2(e2.loc[(s, b)].est, False), iv(e2.loc[(s, b)]), iv(e4.loc[(s, b)]), iv(e8.loc[(s, b)])]
        if b == 'none':
            cells += ['--', '--', '--', '--']
        else:
            cells += [f2(c2.loc[(s, b)].est, False), iv(c2.loc[(s, b)]), iv(c4.loc[(s, b)]), iv(c8.loc[(s, b)])]
        rows.append(f"{lab} & {b.split(' ')[0]} & " + ' & '.join(cells) + ' \\\\')
    rows.append('\\addlinespace')
open(OUT + 's14_rows.tex', 'w').write('\n'.join(rows[:-1]))
P2 = pd.read_csv('results/dose_slope_permutation.csv').set_index('stratum')
P4 = pd.read_csv('results/checks/blocks_40/dose_slope_permutation.csv').set_index('stratum')
P8 = pd.read_csv('results/checks/blocks_80/dose_slope_permutation.csv').set_index('stratum')
perm = {s: (P2.loc[s].p, int(P2.loc[s].blocks), P4.loc[s].p, int(P4.loc[s].blocks), P8.loc[s].p, int(P8.loc[s].blocks)) for s in P2.index}
json.dump(perm, open(OUT + 'perm.json', 'w'))
print(perm)
