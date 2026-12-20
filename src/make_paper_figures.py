"""Publication figures for the Gaza LST paper, drawn at final print size (text width 5.4 in, 9 pt text).

Reads only files already in data/ (written by the two notebooks) and writes PNGs to figures/paper/.
Run from the repository root:   python src/make_paper_figures.py
Rules used here: at most two graph panels per row, one map per figure, every map with a north arrow and a
scale bar, all text at 8-9.5 pt at the size the figure is printed.
"""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, TwoSlopeNorm, BoundaryNorm
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')) if '__file__' in globals() else os.getcwd()
DATA = os.path.join(ROOT, 'data'); RES = os.path.join(DATA, 'results')
OUT = os.path.join(ROOT, 'figures', 'paper'); os.makedirs(OUT, exist_ok=True)

W_IN = 5.4                                    # LaTeX text width of the manuscript, inches
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'figure.dpi': 100, 'savefig.dpi': 400,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#000000', 'axes.linewidth': 0.7,
    'xtick.color': '#000000', 'ytick.color': '#000000', 'text.color': '#000000', 'axes.labelcolor': '#000000',
    'axes.titlecolor': '#000000', 'legend.labelcolor': '#000000', 'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
    'axes.grid': True, 'grid.color': '#e4e3df', 'grid.linewidth': 0.5, 'lines.linewidth': 1.4,
    'axes.titlelocation': 'left', 'axes.titleweight': 'bold', 'legend.frameon': False})
INK, MUTED = '#000000', '#52514e'          # INK for all text; MUTED only for thin reference lines
GAZA_C, CTRL_C = '#eb6834', '#2a78d6'          # Gaza = orange, controls = blue (fixed roles everywhere)
DRY_C, WET_C = '#eb6834', '#2a78d6'
STRATA = ['tree', 'built', 'crop', 'mixed', 'bare']
LABEL = {'tree': 'Tree cover', 'built': 'Built-up', 'crop': 'Cropland', 'mixed': 'Mixed', 'bare': 'Bare/sand'}
STRAT_C = {'mixed': '#a7a6a1', 'built': '#5e3c99', 'tree': '#1a9641', 'crop': '#eda100', 'bare': '#e87ba4'}
BIN_C = {'none': '#9d9c97', 'Q1': '#86b6ef', 'Q2': '#3987e5', 'Q3': '#1c5cab', 'Q4': '#0d366b'}
SEA, LAND = '#dcebf7', '#efeeea'
PANEL = 'abcdefghij'

GRID = json.load(open(os.path.join(DATA, 'grid.json')))
R_KM = GRID['RES'] / 1000
T0 = pd.Timestamp('2018-10-01'); MONTHS = pd.date_range(T0, periods=96, freq='MS'); W0 = 60
st = np.load(os.path.join(DATA, 'static_raw.npz'))
COUNTRY = np.nan_to_num(st['country']).astype(int)
WATER = np.nan_to_num(st['f_water'])
AN = pd.read_csv(os.path.join(RES, 'analysis_cells.csv'))
AN['flat'] = AN.row * GRID['W'] + AN.col


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)
    print('wrote', name)


def bins_of(s, df, col='dbin'):
    b = [x for x in df[df.stratum == s][col].unique() if x != 'none']
    return ['none'] + sorted(b, key=lambda x: int(x[1]))


def qlab(b):
    return b.split(' ')[0]


# ---------------------------------------------------------------- map helpers
def full_extent():
    return [GRID['X0'] / 1000, GRID['X0'] / 1000 + GRID['W'] * R_KM,
            GRID['Y0'] / 1000 - GRID['H'] * R_KM, GRID['Y0'] / 1000]


def background(ax):
    """Sea, neighbouring land and the Gaza outline, so every map has geographic context."""
    sea = COUNTRY == 0                      # inside this grid, everything outside the three countries is sea
    rgb = np.ones(COUNTRY.shape + (3,))
    rgb[:] = matplotlib.colors.to_rgb('#ffffff')
    rgb[COUNTRY > 0] = matplotlib.colors.to_rgb(LAND)
    rgb[sea] = matplotlib.colors.to_rgb(SEA)
    ax.imshow(rgb, extent=full_extent(), interpolation='nearest', zorder=0)
    ax.contour((COUNTRY == 1).astype(float), levels=[0.5], colors=INK, linewidths=0.6, zorder=5,
               extent=full_extent(), origin='upper')


def cell_raster(cells, values):
    img = np.full((GRID['H'], GRID['W']), np.nan)
    img[cells.row.to_numpy(), cells.col.to_numpy()] = np.asarray(values, float)
    return img


def north_arrow(ax, x=0.93, y=0.90, size=0.07):
    ax.annotate('', xy=(x, y + size), xytext=(x, y), xycoords='axes fraction',
                arrowprops=dict(arrowstyle='-|>,head_width=0.35,head_length=0.6', color=INK, lw=1.2), zorder=10)
    ax.text(x, y + size + 0.015, 'N', transform=ax.transAxes, ha='center', va='bottom', fontsize=9,
            fontweight='bold', color=INK, zorder=10)


def scale_bar(ax, length_km, x0_frac=0.05, y0_frac=0.05, segments=2):
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    bx = x0 + x0_frac * (x1 - x0); by = y0 + y0_frac * (y1 - y0); h = 0.012 * (y1 - y0)
    seg = length_km / segments
    for k in range(segments):
        ax.add_patch(Rectangle((bx + k * seg, by), seg, h, facecolor=INK if k % 2 == 0 else 'white',
                               edgecolor=INK, lw=0.6, zorder=10))
    for k in range(segments + 1):
        ax.text(bx + k * seg, by + 1.8 * h, f'{k * seg:g}', ha='center', va='bottom', fontsize=7.5, zorder=10)
    ax.text(bx + length_km + 0.02 * (x1 - x0), by + h / 2, 'km', ha='left', va='center', fontsize=7.5, zorder=10)


def map_axes(ax, xlim, ylim):
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect('equal')
    ax.grid(False)
    ax.set_xlabel('UTM easting (km)'); ax.set_ylabel('UTM northing (km)')
    for s in ['top', 'right']:
        ax.spines[s].set_visible(True)


GAZA_XLIM, GAZA_YLIM = (612, 651), (3453, 3499)

# ---------------------------------------------------------------- Fig 1: strata and controls
order = ['tree', 'built', 'crop', 'mixed', 'bare']
code = {s: i for i, s in enumerate(order)}
cells = AN[(AN.gz == 1) | (AN.matched)]
img = cell_raster(cells, cells.stratum.map(code))
fig, ax = plt.subplots(figsize=(W_IN, 5.2))
background(ax)
ax.imshow(np.ma.masked_invalid(img), extent=full_extent(), cmap=ListedColormap([STRAT_C[s] for s in order]),
          vmin=-0.5, vmax=4.5, interpolation='nearest', zorder=2)
map_axes(ax, (590, 670), (3439, 3523))
north_arrow(ax, x=0.93, y=0.53); scale_bar(ax, 20, segments=2)
ax.text(604, 3468, 'Mediterranean\nSea', fontsize=8.5, color=INK, style='italic', ha='center')
ax.text(657, 3470, 'Israel', fontsize=8.5, color=INK, style='italic')
ax.text(596, 3462, 'Egypt', fontsize=8.5, color=INK, style='italic')
ax.text(627, 3484, 'Gaza Strip', fontsize=8.5, color=INK, style='italic', ha='right')
from scipy.ndimage import distance_transform_edt
plt.rcParams['hatch.linewidth'] = 0.35
plt.rcParams['hatch.color'] = MUTED
dist_gz = distance_transform_edt(COUNTRY != 1) * R_KM          # km from the nearest Gaza cell
excl = ((COUNTRY == 2) & (dist_gz <= 7.0)) | ((COUNTRY == 3) & (dist_gz <= 5.0))
ax.contourf(excl.astype(float), levels=[0.5, 1.5], colors='none', hatches=['////'], extent=full_extent(),
            origin='upper', zorder=3)
ax.contour(excl.astype(float), levels=[0.5], colors=MUTED, linewidths=0.5, extent=full_extent(),
           origin='upper', zorder=3)
land = np.ma.masked_where(COUNTRY == 0, COUNTRY.astype(float))
ax.contour(np.ma.masked_where(COUNTRY == 0, (COUNTRY == 3).astype(float)), levels=[0.5], colors=INK,
           linewidths=0.9, linestyles='-', extent=full_extent(), origin='upper', zorder=6)
ax.contour(np.ma.masked_where(COUNTRY == 0, (COUNTRY == 2).astype(float)), levels=[0.5], colors=INK,
           linewidths=0.9, linestyles='-', extent=full_extent(), origin='upper', zorder=6)
h = [Patch(facecolor=STRAT_C[s], label=LABEL[s]) for s in order] + \
    [Line2D([], [], color=INK, lw=0.9, label='International boundary'),
     Patch(facecolor='white', edgecolor=MUTED, hatch='////', lw=0.5,
           label='No controls drawn\n(Israel \u2264 7 km, Egypt \u2264 5 km)')]
ax.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, -0.11), ncol=4, fontsize=7.5, frameon=False,
          title='Pre-war stratum', title_fontsize=7.5, columnspacing=1.2, handlelength=1.4)

# locator inset: eastern Mediterranean (Natural Earth 1:50m countries, lon/lat)
NE = json.load(open(os.path.join(DATA, 'naturalearth', 'ne_50m_admin_0_countries.geojson')))
axi = ax.inset_axes([0.015, 0.595, 0.36, 0.395])
axi.set_facecolor(SEA)
for f in NE['features']:
    geom = f['geometry']
    polys = geom['coordinates'] if geom['type'] == 'MultiPolygon' else [geom['coordinates']]
    for poly in polys:
        ring = np.array(poly[0])
        axi.fill(ring[:, 0], ring[:, 1], facecolor=LAND, edgecolor=INK, lw=0.35)
axi.set_xlim(29.5, 38.5); axi.set_ylim(28.0, 35.6)
axi.set_aspect(1 / np.cos(np.radians(31.8)))
axi.set_xticks([]); axi.set_yticks([]); axi.grid(False)
for sp in axi.spines.values():
    sp.set_visible(True); sp.set_color(INK); sp.set_linewidth(0.7)
axi.add_patch(Rectangle((34.15, 31.18), 0.50, 0.46, facecolor='none', edgecolor='#d7191c', lw=1.1, zorder=5))
for x_, y_, t_ in [(31.0, 29.3, 'Egypt'), (32.6, 33.7, 'Mediterranean\nSea')]:
    axi.text(x_, y_, t_, fontsize=6.5, color=INK, ha='center', va='center', style='italic')
save(fig, 'Fig1.png')

# ---------------------------------------------------------------- Fig 2: building damage
g = AN[AN.gz == 1]
bd = np.where(g.dose_src == 'bld', g.bld_dose, np.nan)
img = cell_raster(g, np.where(bd > 0, bd, np.nan))
fig, ax = plt.subplots(figsize=(W_IN, 5.4))
background(ax)
edges = [0.25, 1, 2, 5, 10, 20, 70]
cm = ListedColormap(['#cde2fb', '#9ec5f4', '#5598e7', '#256abf', '#184f95', '#0d366b'])
im = ax.imshow(np.ma.masked_invalid(img), extent=full_extent(), cmap=cm, norm=BoundaryNorm(edges, cm.N),
               interpolation='nearest', zorder=2)
map_axes(ax, GAZA_XLIM, GAZA_YLIM)
north_arrow(ax, x=0.08, y=0.86); scale_bar(ax, 10, x0_frac=0.55, y0_frac=0.05)
cb = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.03, ticks=edges)
cb.set_label('Destroyed-equivalent structures per ha (Oct 2025)'); cb.ax.tick_params(labelsize=8)
cb.ax.set_yticklabels(['0.25', '1', '2', '5', '10', '20', '70'])
save(fig, 'Fig2.png')

# ---------------------------------------------------------------- Fig 3: inferred treatment month
ev = g.ev.to_numpy()
img = cell_raster(g, ev)
fig, ax = plt.subplots(figsize=(W_IN, 5.4))
background(ax)
qedges = np.arange(60, 97, 3)                  # quarters from Oct 2023
cmap = plt.get_cmap('viridis', len(qedges) - 1)
im = ax.imshow(np.ma.masked_invalid(img), extent=full_extent(), cmap=cmap, norm=BoundaryNorm(qedges, cmap.N),
               interpolation='nearest', zorder=2)
map_axes(ax, GAZA_XLIM, GAZA_YLIM)
north_arrow(ax, x=0.08, y=0.86); scale_bar(ax, 10, x0_frac=0.55, y0_frac=0.05)
cb = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.03, ticks=qedges[::2])
cb.ax.set_yticklabels([f'{MONTHS[int(k)]:%b %Y}' if k < 96 else 'Oct 2026' for k in qedges[::2]], fontsize=8)
cb.set_label('Inferred treatment month')
save(fig, 'FigS2.png')

# ---------------------------------------------------------------- Fig 4: unadjusted series
cells_pkl = pd.read_pickle(os.path.join(DATA, 'cells.pkl'))
cells_pkl['flat'] = cells_pkl.row * GRID['W'] + cells_pkl.col if 'flat' not in cells_pkl else cells_pkl['flat']
pos = pd.Series(np.arange(len(cells_pkl)), index=cells_pkl.flat.to_numpy()).reindex(AN.flat).to_numpy()
sums = {}
scenes = []
for i, m in enumerate(MONTHS):
    z = np.load(os.path.join(DATA, 'monthly', f'{m:%Y_%m}.npz'))
    scenes.append(int(z['n_scenes']))
    lst = z['LST'].astype(float) / 100; lst[z['LST'] == -32768] = np.nan
    cov = z['COV'].astype(float) / 10000; cov[z['COV'] == -32768] = np.nan
    lst = lst[pos]; cov = cov[pos]
    ok = np.isfinite(lst) & (np.nan_to_num(cov) >= 0.5)
    d = pd.DataFrame({'v': lst[ok], 'gz': AN.gz.to_numpy()[ok], 's': np.where(AN.gz.to_numpy()[ok] == 1,
                      AN.stratum.to_numpy()[ok], AN.fe_str.to_numpy()[ok])})
    for (gz, s), v in d.groupby(['gz', 's']).v:
        sums[(gz, s, i)] = v.mean()
    sums[('usable', i)] = (ok & (AN.gz.to_numpy() == 1)).sum() / (AN.gz == 1).sum()
ser = lambda gz, s: pd.Series([sums.get((gz, s, i), np.nan) for i in range(96)], index=MONTHS)


def date_axis(ax):
    ax.set_xlim(pd.Timestamp('2018-09-01'), pd.Timestamp('2026-10-31'))
    ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.axvline(MONTHS[W0], color=INK, lw=0.8, ls='--')


fig, axs = plt.subplots(3, 2, figsize=(W_IN, 6.2), sharex=True)
a = axs[0, 0]
a.plot(MONTHS, ser(1, 'tree'), color=GAZA_C, lw=1.2, label='Gaza')
a.plot(MONTHS, ser(0, 'tree'), color=CTRL_C, lw=1.2, label='Matched controls')
date_axis(a); a.set_ylabel('LST (°C)'); a.set_title('(a) Tree cover: monthly mean LST')
a.set_ylim(14, 60); a.legend(loc='upper left', fontsize=7.5, ncol=2, handlelength=1.5, columnspacing=1.0)
for k, s in enumerate(STRATA):
    a = axs.flat[k + 1]
    gap = ser(1, s) - ser(0, s)
    a.plot(MONTHS, gap, color='#9d9c97', lw=0.7, marker='o', ms=1.6)
    a.plot(MONTHS, gap.rolling(12, min_periods=6, center=True).mean(), color=INK, lw=1.6)
    a.axhline(0, color=MUTED, lw=0.6)
    date_axis(a); a.set_title(f'({PANEL[k + 1]}) {LABEL[s]}: Gaza − controls')
    if (k + 1) % 2 == 0:
        a.set_ylabel('Difference (°C)')
fig.tight_layout(h_pad=0.8, w_pad=1.0)
save(fig, 'FigS1.png')

# ---------------------------------------------------------------- small-multiple helper
def grid6(height=6.2):
    fig, axs = plt.subplots(3, 2, figsize=(W_IN, height))
    return fig, axs


def legend_cell(ax, handles, title=None):
    ax.axis('off')
    ax.legend(handles=handles, loc='center', fontsize=8.5, title=title, title_fontsize=8.5, frameon=False)


# ---------------------------------------------------------------- Fig 5: event study
es = pd.read_csv(os.path.join(RES, 'event_study_wy_dry.csv'))
fig, axs = grid6(6.4)
ymin, ymax = es.lo.min() - 0.2, es.hi.max() + 0.2
for k, s in enumerate(STRATA):
    a = axs.flat[k]; e = es[es.stratum == s]
    bins = ['none'] + sorted([b for b in e.dose_bin.unique() if b not in ('all', 'none')], key=lambda x: int(x[1]))
    for j, b in enumerate(bins):
        eb = e[e.dose_bin == b].sort_values('wy'); off = (j - 2) * 0.09
        a.errorbar(eb.wy + off, eb.est, yerr=[eb.est - eb.lo, eb.hi - eb.est], fmt='o-', ms=2.8, lw=1.0,
                   elinewidth=0.8, color=BIN_C[qlab(b)])
    a.axhline(0, color=MUTED, lw=0.6); a.axvline(-0.5, color=INK, lw=0.8, ls='--')
    a.set_ylim(ymin, ymax); a.set_xticks(range(-5, 3))
    a.set_title(f'({PANEL[k]}) {LABEL[s]}')
    if k % 2 == 0:
        a.set_ylabel('\u0394LST vs war-year \u22121 (°C)')
    if k >= 3:
        a.set_xlabel('War-year (0 = Oct 2023–Sep 2024)')
legend_cell(axs.flat[5], [Line2D([], [], color=BIN_C[q], marker='o', lw=1.0, ms=4,
                                 label='Below threshold (none)' if q == 'none' else f'{q} dose quartile')
                          for q in ['none', 'Q1', 'Q2', 'Q3', 'Q4']], 'Gaza cells, by damage')
fig.tight_layout(h_pad=0.9, w_pad=1.0)
save(fig, 'Fig4.png')

# ---------------------------------------------------------------- Fig 6: dose-response
ds = pd.read_csv(os.path.join(RES, 'imputation_dose_season.csv'))
pm = pd.read_csv(os.path.join(RES, 'dose_slope_permutation.csv')).set_index('stratum')
fig, axs = grid6(6.2)
for k, s in enumerate(STRATA):
    a = axs.flat[k]; order_b = bins_of(s, ds)
    for j, (sea, c) in enumerate([('dry', DRY_C), ('wet', WET_C)]):
        e = ds[(ds.stratum == s) & (ds.season == sea)].set_index('dbin').reindex(order_b)
        x = np.arange(len(order_b)) + (j - 0.5) * 0.22
        a.errorbar(x, e.est, yerr=[e.est - e.lo, e.hi - e.est], fmt='o', ms=4, lw=1.0, color=c)
    a.set_xticks(range(len(order_b))); a.set_xticklabels([qlab(b) for b in order_b])
    a.axhline(0, color=MUTED, lw=0.6); a.set_ylim(np.floor(ds.lo.min()) - 0.2, np.ceil(ds.hi.max()) + 0.2)
    a.set_title(f'({PANEL[k]}) {LABEL[s]}')
    a.text(0.03, 0.95, f'slope p = {pm.loc[s].p:.3f}', transform=a.transAxes, va='top', fontsize=7.5, color=INK)
    if k % 2 == 0:
        a.set_ylabel('Effect on LST (°C)')
    if k >= 3:
        a.set_xlabel('Dose bin')
legend_cell(axs.flat[5], [Line2D([], [], color=DRY_C, marker='o', lw=0, ms=5, label='Dry season (May–Oct)'),
                          Line2D([], [], color=WET_C, marker='o', lw=0, ms=5, label='Wet season (Nov–Apr)')],
            'Season')
fig.tight_layout(h_pad=0.9, w_pad=1.0)
save(fig, 'Fig5.png')

# ---------------------------------------------------------------- Fig 7: relative to inferred treatment
sq = pd.read_csv(os.path.join(RES, 'imputation_since_q.csv'))
fig, axs = grid6(6.2)
for k, s in enumerate(STRATA):
    a = axs.flat[k]; e = sq[sq.stratum == s].sort_values('since_q')
    a.fill_between(e.since_q, e.lo, e.hi, color=GAZA_C, alpha=0.2, lw=0)
    a.plot(e.since_q, e.est, 'o-', color=GAZA_C, ms=3, lw=1.2)
    a.axhline(0, color=MUTED, lw=0.6); a.axvline(-0.5, color=INK, lw=0.8, ls='--')
    a.set_xticks([-4, -2, 0, 2, 4, 6, 8, 10]); a.set_xticklabels(['≤−4', '−2', '0', '2', '4', '6', '8', '≥10'])
    a.set_ylim(np.floor(sq.lo.min()) - 0.2, np.ceil(sq.hi.max()) + 0.2)
    a.set_title(f'({PANEL[k]}) {LABEL[s]}')
    if k % 2 == 0:
        a.set_ylabel('Effect on LST (°C)')
    if k >= 3:
        a.set_xlabel('Quarter relative to inferred treatment')
legend_cell(axs.flat[5], [Line2D([], [], color=GAZA_C, marker='o', lw=1.2, ms=4, label='Damaged cells, mean effect'),
                          Patch(facecolor=GAZA_C, alpha=0.2, label='95% block-bootstrap band'),
                          Line2D([], [], color=INK, lw=0.8, ls='--', label='Start of treatment quarter')])
fig.tight_layout(h_pad=0.9, w_pad=1.0)
save(fig, 'Fig6.png')

# ---------------------------------------------------------------- Fig 8: seasonality
mo = pd.read_csv(os.path.join(RES, 'imputation_moy.csv'))
fig, axs = grid6(6.2)
for k, s in enumerate(STRATA):
    a = axs.flat[k]; q4 = bins_of(s, mo)[-1]
    for b, c in [('none', CTRL_C), (q4, GAZA_C)]:
        e = mo[(mo.stratum == s) & (mo.dbin == b)].sort_values('moy')
        a.fill_between(e.moy, e.lo, e.hi, color=c, alpha=0.18, lw=0)
        a.plot(e.moy, e.est, color=c, lw=1.4)
    a.axhline(0, color=MUTED, lw=0.6); a.set_xticks([1, 3, 5, 7, 9, 11])
    a.set_xticklabels(['Jan', 'Mar', 'May', 'Jul', 'Sep', 'Nov'])
    sub = mo[mo.dbin.isin(['none']) | mo.dbin.str.startswith('Q4')]
    a.set_ylim(np.floor(sub.lo.min()) - 0.2, np.ceil(sub.hi.max()) + 0.2)
    a.set_title(f'({PANEL[k]}) {LABEL[s]}')
    if k % 2 == 0:
        a.set_ylabel('Effect on LST (°C)')
legend_cell(axs.flat[5], [Line2D([], [], color=GAZA_C, lw=1.6, label='Most damaged quartile (Q4)'),
                          Line2D([], [], color=CTRL_C, lw=1.6, label='Below threshold (none)')], 'Gaza cells')
fig.tight_layout(h_pad=0.9, w_pad=1.0)
save(fig, 'FigS3.png')

# ---------------------------------------------------------------- Fig 7: (a) effect map, (b) ECOSTRESS vs Landsat
ce = pd.read_csv(os.path.join(RES, 'cell_effects_dry.csv'))
ce = ce[ce.gz == 1].copy()
ce['col'] = np.round((ce.x - GRID['X0']) / GRID['RES'] - 0.5).astype(int)
ce['row'] = np.round((GRID['Y0'] - ce.y) / GRID['RES'] - 0.5).astype(int)
img = cell_raster(ce, ce.tau_dry_post)
lim = 4.0
cmap = LinearSegmentedColormap.from_list('div', ['#104281', '#3987e5', '#f0efec', '#e34948', '#8f1d1d'])
eco = pd.read_csv(os.path.join(RES, 'ecostress_morning_lst.csv'))
eco.columns = ['stratum', 'dbin'] + list(eco.columns[2:])
ls = ds[ds.season == 'dry']
j = eco.merge(ls[['stratum', 'dbin', 'est', 'lo', 'hi']], on=['stratum', 'dbin'], suffixes=('', '_ls'))

fig = plt.figure(figsize=(W_IN, 3.05))
ax = fig.add_axes([0.075, 0.13, 0.36, 0.80])                 # map
cax = fig.add_axes([0.445, 0.20, 0.014, 0.62])               # its colour bar
bx = fig.add_axes([0.62, 0.13, 0.37, 0.80])                  # scatter
background(ax)
im = ax.imshow(np.ma.masked_invalid(img), extent=full_extent(), cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim),
               interpolation='nearest', zorder=2)
map_axes(ax, GAZA_XLIM, GAZA_YLIM)
ax.set_xticks([615, 625, 635, 645])
north_arrow(ax, x=0.10, y=0.82, size=0.08); scale_bar(ax, 10, x0_frac=0.50, y0_frac=0.05)
cb = fig.colorbar(im, cax=cax, extend='both')
cb.set_label('Mean dry-season effect on LST (\u00b0C)', fontsize=7.5); cb.ax.tick_params(labelsize=7.5)

for s_ in STRATA:
    q = j[j.stratum == s_]
    bx.errorbar(q.est_ls, q.est, xerr=[q.est_ls - q.lo_ls, q.hi_ls - q.est_ls], yerr=[q.est - q.lo, q.hi - q.est],
                fmt='o', ms=3.8, lw=0.7, color=STRAT_C[s_], label=LABEL[s_], mec='white', mew=0.4)
lo_, hi_ = -0.8, 5.2
bx.plot([lo_, hi_], [lo_, hi_], color=MUTED, lw=0.8, ls='--')
bx.set_xlim(lo_, hi_); bx.set_ylim(lo_, hi_); bx.set_aspect('equal')
bx.set_xlabel('Landsat effect (\u00b0C)'); bx.set_ylabel('ECOSTRESS mid-morning effect (\u00b0C)')
r_ = np.corrcoef(j.est, j.est_ls)[0, 1]
bx.text(0.97, 0.03, f'r = {r_:.2f}\nn = {len(j)} stratum\u2013dose bins', transform=bx.transAxes, ha='right',
        va='bottom', fontsize=7.5, color=INK)
bx.legend(loc='upper left', fontsize=7, handletextpad=0.3, borderaxespad=0.3)
fig.canvas.draw()
pa, pb = ax.get_position(), bx.get_position()
top = max(pa.y1, pb.y1) + 0.025
fig.text(pa.x0 - 0.07, top, '(a)', fontsize=9, fontweight='bold', va='bottom')
fig.text(pb.x0 - 0.07, top, '(b)', fontsize=9, fontweight='bold', va='bottom')
save(fig, 'Fig7.png')

# ---------------------------------------------------------------- Fig 11: ECOSTRESS mid-morning vs late evening
em = pd.read_csv(os.path.join(RES, 'ecostress_morning_lst.csv')); en = pd.read_csv(os.path.join(RES, 'ecostress_night_lst.csv'))
for d in (em, en):
    d.columns = ['stratum', 'dbin'] + list(d.columns[2:])
fig, axs = grid6(6.2)
for k, s in enumerate(STRATA):
    a = axs.flat[k]; order_b = bins_of(s, em)
    for jj, (d, c) in enumerate([(em, DRY_C), (en, CTRL_C)]):
        e = d[d.stratum == s].set_index('dbin').reindex(order_b)
        x = np.arange(len(order_b)) + (jj - 0.5) * 0.22
        a.errorbar(x, e.est, yerr=[e.est - e.lo, e.hi - e.est], fmt='o', ms=4, lw=1.0, color=c)
    a.set_xticks(range(len(order_b))); a.set_xticklabels([qlab(b) for b in order_b])
    a.axhline(0, color=MUTED, lw=0.6)
    a.set_ylim(np.floor(min(em.lo.min(), en.lo.min())) - 0.2, np.ceil(max(em.hi.max(), en.hi.max())) + 0.2)
    a.set_title(f'({PANEL[k]}) {LABEL[s]}')
    if k % 2 == 0:
        a.set_ylabel('Effect on LST (°C)')
    if k >= 3:
        a.set_xlabel('Dose bin')
legend_cell(axs.flat[5], [Line2D([], [], color=DRY_C, marker='o', lw=0, ms=5, label='Mid-morning (09:00–11:30)'),
                          Line2D([], [], color=CTRL_C, marker='o', lw=0, ms=5, label='Late evening (21:00–05:00)')],
            'ECOSTRESS window')
fig.tight_layout(h_pad=0.9, w_pad=1.0)
save(fig, 'FigS4.png')

# ---------------------------------------------------------------- Fig A1: Landsat coverage
fig, axs = plt.subplots(2, 1, figsize=(W_IN, 4.0), sharex=True)
axs[0].bar(MONTHS, scenes, width=20, color=CTRL_C); axs[0].set_ylabel('Landsat scenes')
axs[0].set_title('(a) Scenes intersecting the study region per month')
axs[1].bar(MONTHS, [sums[('usable', i)] for i in range(96)], width=20, color=GAZA_C)
axs[1].set_ylabel('Share of Gaza cells'); axs[1].set_title('(b) Gaza cells with a usable LST value')
for a in axs:
    date_axis(a)
fig.tight_layout(h_pad=0.8)
save(fig, 'FigS5.png')

# ---------------------------------------------------------------- Fig A2: ECOSTRESS overpasses
inv = pd.read_csv(os.path.join(DATA, 'ecostress', 'inventory.csv'))
inv['clear'] = inv['clear'].fillna(0.0); inv['utc'] = pd.to_datetime(inv.t, unit='ms', utc=True)
inv = inv.sort_values('utc').reset_index(drop=True)
inv['pass_id'] = (inv.utc.diff().dt.total_seconds().fillna(1e9) > 180).cumsum()
P = inv.groupby('pass_id').agg(utc=('utc', 'min'), clear=('clear', 'sum')).reset_index()
P['clear'] = P.clear.clip(upper=1.0)
P['solar'] = (P.utc.dt.hour + P.utc.dt.minute / 60 + 34.4 / 15) % 24
P['date'] = P.utc.dt.tz_convert(None)
ok = P.clear >= 0.3
fig, ax = plt.subplots(figsize=(W_IN, 3.0))
ax.axhspan(9, 11.5, color=DRY_C, alpha=0.12, lw=0)
ax.axhspan(21, 24, color=CTRL_C, alpha=0.10, lw=0); ax.axhspan(0, 5, color=CTRL_C, alpha=0.10, lw=0)
ax.scatter(P.date[~ok], P.solar[~ok], s=5, color='#c9c8c3', label='< 30% of Gaza valid', zorder=2)
ax.scatter(P.date[ok], P.solar[ok], s=7, color=INK, label='≥ 30% of Gaza valid', zorder=3)
ax.axvline(pd.Timestamp('2023-10-07'), color=INK, lw=0.8, ls='--')
ax.set_ylim(0, 24); ax.set_yticks([0, 6, 12, 18, 24]); ax.set_ylabel('Local solar hour')
ax.set_xlim(pd.Timestamp('2018-10-01'), pd.Timestamp('2026-10-31'))
bb = dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='none', alpha=0.9)
ax.text(1.01, 10.25, 'mid-\nmorning', transform=ax.get_yaxis_transform(), fontsize=7.5, color=INK, va='center', ha='left')
ax.text(1.01, 22.5, 'late\nevening', transform=ax.get_yaxis_transform(), fontsize=7.5, color=INK, va='center', ha='left')
ax.text(1.01, 2.5, 'late\nevening', transform=ax.get_yaxis_transform(), fontsize=7.5, color=INK, va='center', ha='left')
ax.legend(loc='upper right', fontsize=7.5, bbox_to_anchor=(1.0, 1.18), ncol=2)
save(fig, 'FigS6.png')
