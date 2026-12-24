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
# # Appendix · Conditional psychometric curves by call
#
# **Shows.** As the manuscript's Fig S4C–D: P(choice B) against the current stimulus after each previous stimulus
# (pink −1, black 0, green +1; dashed: over all the pairs), the mice grouped by their split-1 call, the data above BE
# and SC at each mouse's fit (its pooled-SBI posterior median), simulated 16 times on the mouse's own trials (all its
# sessions, after correct trials).
#
# **Reads.** The split-1 model-identification run (calls, fits) and each mouse's sessions (the snapshot).
# **Builds** (either environment, up to 10 min with `JOBS` 4): each mouse's update matrices, seeded.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *
from model_runs import *

from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from sound_categorisation.plotting._style import CALL_NAMES
from sound_categorisation.plotting.cv import PREVIOUS_CMAP, plot_conditional_curves

style()
banner()
REBUILD = False                       # True: build data/ again from the runs
DATA = data_dir()
N_SIMS, JOBS = 16, 4
SOURCES = ('data', 'BE', 'SC')

# %% [markdown]
# ## Build: each mouse's matrices, its data and its fits simulated on its trials

# %%
if needs_build(DATA, REBUILD):
    from sound_categorisation.data.cohort import select_animals
    from sound_categorisation.inference.cv_utils import fits_by_animal
    from sound_categorisation.inference.selection import animal_update_matrices
    from sound_categorisation.settings import BASE_SEED, GS_N_BINS, SBI_BURN_IN

    run = model_run('session')
    calls = read_calls(run)[['id', 'Consensus']]
    fits = fits_by_animal(read_medians(run, calls['id']))
    records, _ = select_animals(COHORT)
    per_mouse = animal_update_matrices(records, fits, GS_N_BINS, n_sims=N_SIMS, burn_in=SBI_BURN_IN, seed=BASE_SEED,
                                       jobs=JOBS)
    matrices = pd.concat([um_rows(um, animal=a, source=src) for a, ums in per_mouse.items()
                          for src, um in ums.items()], ignore_index=True)
    write_tables(DATA, matrices=matrices, calls=calls)
    write_meta(DATA, {'model identification, split 1': run}, n_sims=N_SIMS, seed=BASE_SEED, burn_in=SBI_BURN_IN,
               n_bins=GS_N_BINS)

# %% [markdown]
# ## Checks: the mice per call; one mouse's curves

# %%
MATRICES = read_table(DATA, 'matrices')
GROUPS = read_table(DATA, 'calls').set_index('id')['Consensus']
GROUPS = GROUPS[GROUPS.index.isin(MATRICES['animal'])]
CALLS_HERE = [c for c in CALL_ORDER if (GROUPS == c).any()]
display(GROUPS.value_counts())
mouse = GROUPS.index[0]
fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.8), sharey=True)
for ax, source in zip(axes, SOURCES):
    plot_conditional_curves(read_um(MATRICES, animal=mouse, source=source), ax=ax, colourbar=False,
                            title=f'{mouse}: {source}')
plt.show()

# %% [markdown]
# ## Figure

# %%
fig = plt.figure(figsize=(min(WIDTH, 1.9 * len(CALLS_HERE) + 0.9), 5.4))
grid = fig.add_gridspec(3, len(CALLS_HERE) + 1, width_ratios=[1] * len(CALLS_HERE) + [0.05], wspace=0.3,
                        hspace=0.45)
axes = np.array([[fig.add_subplot(grid[i, k]) for k in range(len(CALLS_HERE))] for i in range(3)])
for k, call in enumerate(CALLS_HERE):
    group = list(GROUPS.index[GROUPS == call])
    for i, source in enumerate(SOURCES):
        um = UpdateMatrix.average([read_um(MATRICES, animal=a, source=source) for a in group])
        plot_conditional_curves(um, ax=axes[i, k], colourbar=False,
                                title=f"{CALL_NAMES.get(call, call)}{'-called' if call in ('BE', 'SC') else ''} "
                                      f"(n = {len(group)})" if i == 0 else '')
        name = 'data' if source == 'data' else source + ' prediction'
        axes[i, k].set_ylabel(f'{name}\nP(choice B)' if k == 0 else '')
        if i < 2:
            axes[i, k].set_xlabel('')
for ax in axes.ravel():
    if ax.get_legend() is not None:                              # dashed: over all the pairs, in the caption
        ax.get_legend().remove()
fig.colorbar(ScalarMappable(norm=Normalize(-1, 1), cmap=PREVIOUS_CMAP), cax=fig.add_subplot(grid[1, -1]),
             label='previous stimulus')
shrink(fig)

# %%
save(fig, 'figA_conditional')
plt.show()
