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
# # Fig 4.1 C–E · BE and SC on one trial, and their update matrices
#
# **Shows.** Both models at the median of the mice's fits (each mouse's pooled-SBI posterior median, split 1). C and
# D as the manuscript's Fig 4A–B: one easy and one hard A sound, answered correctly, each applied to the state after
# the usual burn-in; the percept is the sound itself, so only the update rule acts. Solid: after the trial; dashed:
# before. BE moves its belief over the boundary (and forgets a little towards flat on every trial); SC adds a bump to
# the chosen category's distribution. E as the manuscript's Fig 4C–D model rows: each model's update matrix,
# simulated on 40 uniform sessions of 500 trials at those parameters. If SC's largest shift is below `FLAT`, SC is
# also drawn at the fit of the mouse whose belief inertia (gamma) is lowest.
#
# **Reads.** The split-1 model-identification run (`runs.yaml`): its calls (which mice) and its pooled-SBI fits.
# **Builds** (`sound_cat_disrnn` or `sound_cat`, under a minute): the models' one-trial update and their matrices,
# seeded (`settings.BASE_SEED`).
#
# **Not here.** A–B, the two models' schematics, are drawings adapted from the manuscript's Fig 3A–B (18 August
# 2025, unpublished): credit it, and ask its authors before reusing them.
#
# **Caption notes.** C–E are at the median of the mice's fits (the checks print them). The BE belief also relaxes
# towards flat on every trial, so even the easy trial changes it a little.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *
from model_runs import *

from sound_categorisation.inference.cv_utils import median_fit
from sound_categorisation.inference.selection import model_matrix
from sound_categorisation.models.illustrate import trial_updates
from sound_categorisation.plotting.cv import plot_update_matrix
from sound_categorisation.plotting.models import plot_trial_update
from sound_categorisation.settings import BASE_SEED, GS_N_BINS, SBI_BURN_IN

style()
banner()
REBUILD = False                       # True: build data/ again from the runs
DATA = data_dir()
TRIAL_FIT = None                      # C-D at the median fits; {'BE': {...}, 'SC': {...}} draws them elsewhere
FLAT = 0.02                           # below this largest shift, SC is also drawn at its most plastic mouse's fit
MODELS = ('BE', 'SC')

# %% [markdown]
# ## Build: the median fits, one trial, the models' matrices

# %%
if needs_build(DATA, REBUILD):
    run = model_run('session')
    medians = read_medians(run, read_calls(run)['id'])
    fit = {m: median_fit(medians, m) for m in MODELS}
    drawn = TRIAL_FIT or fit
    updates = pd.concat([trial_updates(m.lower(), drawn[m]).assign(model=m) for m in MODELS], ignore_index=True)
    matrices = {m: model_matrix(m, fit[m], GS_N_BINS, burn_in=SBI_BURN_IN, seed=BASE_SEED) for m in MODELS}
    plastic = None
    if np.nanmax(np.abs(matrices['SC'])) < FLAT:
        sc = medians[medians['model'] == 'SC']
        plastic = sc[sc['param'] == 'gamma'].set_index('animal')['value'].idxmin()
        own = sc[sc['animal'] == plastic].set_index('param')['value'].to_dict()
        matrices[f'SC ({plastic})'] = model_matrix('SC', own, GS_N_BINS, burn_in=SBI_BURN_IN, seed=BASE_SEED)
    fits = pd.DataFrame([{'model': m, 'param': p, 'median': v, 'drawn': drawn[m][p]}
                         for m in MODELS for p, v in fit[m].items()])
    write_tables(DATA, fits=fits, trial_updates=updates,
                 matrices=pd.concat([matrix_rows(v, panel=k) for k, v in matrices.items()], ignore_index=True))
    write_meta(DATA, {'model identification, split 1': run}, n_mice=int(medians['animal'].nunique()),
               seed=BASE_SEED, n_sessions=40, n_trials=500, burn_in=SBI_BURN_IN, n_bins=GS_N_BINS,
               trial_fit='the median fits' if TRIAL_FIT is None else TRIAL_FIT, sc_also_at=plastic)

# %% [markdown]
# ## Checks: the parameters drawn, each matrix's largest shift

# %%
fits = read_table(DATA, 'fits')
updates = read_table(DATA, 'trial_updates')
matrices = read_table(DATA, 'matrices')
print(f"the median of the fits over {read_meta(DATA)['n_mice']} mice (drawn: the values C-D use)")
display(fits.set_index(['model', 'param']).round(3))
PANELS = list(dict.fromkeys(matrices['panel']))
print('largest shift in P(B):', {p: round(float(np.nanmax(np.abs(read_matrix(matrices, panel=p)))), 3)
                                 for p in PANELS})

# %% [markdown]
# ## Figure

# %%
columns = 3 if len(PANELS) == 2 else 4
fig = plt.figure(figsize=(WIDTH, 3.5))
main = fig.add_gridspec(1, 2, width_ratios=[2, 0.95 * (columns - 2) + 0.1], wspace=0.3, bottom=0.17)
trials = main[0].subgridspec(2, 2, wspace=0.3, hspace=0.8)
grid = main[1].subgridspec(2, columns - 1, width_ratios=[1] * (columns - 2) + [0.07], wspace=0.15, hspace=0.8)
axes = np.array([[fig.add_subplot(trials[i, k]) for k in range(2)]
                 + [fig.add_subplot(grid[i, k]) for k in range(columns - 2)] for i in range(2)])
for i, m in enumerate(MODELS):
    for k, trial in enumerate(('easy', 'hard')):
        rows = updates[(updates['model'] == m) & (updates['trial'] == trial)].drop(columns='model')
        plot_trial_update(rows, legend=False, ax=axes[i, k])
    axes[i, 0].set_ylabel(f'{m}\ndensity')
    axes[i, 1].set_ylabel('')
    plot_update_matrix(read_matrix(matrices, panel=m), title=f'{m} at the median fit', ax=axes[i, 2],
                       vmin=-SCALE, vmax=SCALE, cmap=MATRIX_CMAP, show_colourbar=False)
extra = [p for p in PANELS if p not in MODELS]
if extra:
    plot_update_matrix(read_matrix(matrices, panel=extra[0]), title=extra[0], ax=axes[1, 3], vmin=-SCALE,
                       vmax=SCALE, cmap=MATRIX_CMAP, show_colourbar=False)
    axes[0, 3].set_axis_off()
for ax in axes[:, 2:].ravel():
    if ax.has_data():
        matrix_ticks(ax)
        ax.set_xlabel('previous stimulus')
        ax.set_ylabel('current stimulus')
        ax.set_anchor('E')                                        # beside the colour bar
handles = {}
for ax in axes[:, 1]:
    for handle, label in zip(*ax.get_legend_handles_labels()):
        handles.setdefault(label, handle)
order = [k for k in handles if k not in ('percept', 'before the trial')] + ['percept', 'before the trial']
order = [k for k in order if k in handles]
fig.legend([handles[k] for k in order], order, frameon=False, ncol=len(order), loc='lower center',
           bbox_to_anchor=(0.45, 0.0))
for ax, text in ((axes[0, 0], 'C'), (axes[1, 0], 'D'), (axes[0, 2], 'E')):
    letter(ax, text, x=-0.2)
matrix_colourbar(fig, cax=fig.add_subplot(grid[:, -1]))
shrink(fig)

# %%
save(fig, 'fig4_1_CDE')
plt.show()
