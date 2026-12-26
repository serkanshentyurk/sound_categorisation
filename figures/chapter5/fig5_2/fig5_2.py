# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Fig 5.2 · Absolute fit
#
# **Shows.** A–B: each mouse's held-out update-matrix error over its noise floor (log scale; 1 is the floor; the mice
# in split 1's order, by its floor, in both panels), for the fixed psychometric curve (no history), BE and SC (pooled
# SBI filled, grid search open) and the all-mice disRNN and GRU; the grey band is where a correct model lands on the
# synthetic cohort (its true model, 10–90 %). C as Miller et al.'s Fig 5: the held-back likelihood per trial against
# the bottleneck strength (the all-mice disRNN's copies as points, each GRU size dashed, the chosen strength marked);
# the strongest strength closes every latent, the no-history end. D: each mouse's held-out likelihood per trial on its
# test sessions. The checks print both splits' median likelihoods, the numbers of the text; D draws split 1's.
#
# **Reads.** The disRNN runs' `summary.csv` (both splits), `curves.csv` and `chosen.csv` (split 1), with the GRU-only
# runs' GRU; the synthetic reference cohort's noise floors (`runs.yaml`).
#
# **Caption notes.** On split 2 the floor compares four sessions with one, so a correct model does not land at 1:
# read the mice against the band, not against 1. The GRU trained at Adam 5e-4, the disRNN at 5e-3 (favours the GRU);
# the larger GRUs peak at their first checkpoint.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *
from model_runs import *

from sound_categorisation.disrnn import score, sweep
from sound_categorisation.plotting import disrnn as plots
from sound_categorisation.plotting.noise_floor import plot_noise_floor

style()
banner()
REBUILD = False                       # True: build data/ again from the runs
DATA = data_dir()
FLOOR_MODELS = ['no_history', 'BE', 'SC', 'BE (grid search)', 'SC (grid search)', 'disrnn all', 'gru all']
LIKELIHOOD_MODELS = ('no history', 'disrnn all', 'gru all')

# %% [markdown]
# ## Build: each split's errors over the floor and likelihoods, split 1's sweep, the bands

# %%
if needs_build(DATA, REBUILD):
    runs, out, bands = {}, {}, []
    for s in SPLITS:
        tables, used = disrnn_tables(s, names=('summary', 'curves', 'chosen'))
        runs[f'disrnn, {SPLITS[s]}'], runs[f'gru, {SPLITS[s]}'] = used['disrnn'], used['gru']
        out[f'floor_{s}'] = score.floor_view(tables['summary'])
        b = band(s)
        bands.append({'split': s, 'lo': None if b is None else b[0], 'hi': None if b is None else b[1]})
        summary = tables['summary']
        likelihoods = summary[summary['model'].isin(LIKELIHOOD_MODELS) & (summary['stat'] == 'likelihood')]
        out['likelihoods' if s == 'session' else f'likelihoods_{s}'] = likelihoods
        if s == 'session':
            out['curves'] = tables['curves'][tables['curves']['network'] == sweep.ALL]
            out['chosen'] = tables['chosen'][tables['chosen']['network'] == sweep.ALL]
    write_tables(DATA, bands=pd.DataFrame(bands), **out)
    write_meta(DATA, runs, reference=RUNS['reference'])

# %% [markdown]
# ## Checks: medians over the mice, the bands

# %%
FLOOR = {s: read_table(DATA, f'floor_{s}') for s in SPLITS}
BANDS = read_table(DATA, 'bands').set_index('split')
CURVES, CHOSEN, LIKELIHOODS = (read_table(DATA, n) for n in ('curves', 'chosen', 'likelihoods'))
print('medians over the mice, error over the floor:')
display(pd.DataFrame({SPLITS[s]: v.drop(columns=['animal', 'floor']).median() for s, v in FLOOR.items()}).round(2))
print('where a correct model lands (10-90 %):', BANDS.round(2).to_dict('index'))
LIKELIHOODS_LAST = read_table(DATA, 'likelihoods_last', required=False)    # data/ built before 26 December has none
print('median held-out likelihood per trial:')
display(pd.DataFrame({SPLITS[s]: t.groupby('model')['value'].median()
                      for s, t in (('session', LIKELIHOODS), ('last', LIKELIHOODS_LAST)) if t is not None}).round(3))

# %% [markdown]
# ## Figure

# %%
fig = plt.figure(figsize=(WIDTH, 6.3))
grid = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.05], hspace=0.65, wspace=0.35)
ORDER = FLOOR['session'].sort_values('floor')['animal'].tolist()      # split 1's order, for both panels
for i, s in enumerate(SPLITS):
    ax = fig.add_subplot(grid[i, :])
    letter(ax, 'AB'[i], x=-0.06)
    view = FLOOR[s]
    b = BANDS.loc[s]
    plot_noise_floor(view, models=[m for m in FLOOR_MODELS if m in view],
                     band=None if pd.isna(b['lo']) else (b['lo'], b['hi']), order=ORDER, legend=(i == 0), ax=ax)
    ax.set_ylabel('held-out error /\nnoise floor')   # in two lines, or it is taller than the panel and meets the letter
    ax.set_title(f'{SPLITS[s]}: held-out error over the noise floor')
    if i == 0:
        ax.legend(*legend_handles(ax), frameon=False, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.12),
                  handletextpad=0.3, columnspacing=1.2)
ax = fig.add_subplot(grid[2, 0])
plots.plot_sweep(CURVES, CHOSEN, sweep.ALL, fold=0, ax=ax)
ax.set_ylabel('held-back likelihood\nper trial')
ax.legend(*legend_handles(ax), frameon=False, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.34),
          handlelength=1.5, columnspacing=1.0)                      # below the axes: inside, it covers the points
ax.set_title('all mice, split 1, fold 0')
letter(ax, 'C', x=-0.18)
ax = fig.add_subplot(grid[2, 1])
plots.plot_likelihoods(LIKELIHOODS, models=LIKELIHOOD_MODELS, ax=ax)
ax.set_ylabel('held-out likelihood\nper trial')
ax.legend(*legend_handles(ax), frameon=False, loc='upper left')
ax.set_title('split 1')
letter(ax, 'D', x=-0.18)
shrink(fig)

# %%
save(fig, 'fig5_2')
plt.show()
