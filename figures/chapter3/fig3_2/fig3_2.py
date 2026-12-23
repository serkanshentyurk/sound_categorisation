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
# # Fig 3.2 · Trial history in the expert mice
#
# **Shows.** The same mice and sessions as Fig 3.1. A: three history measures, one dot per mouse, with the mean over
# mice and its 95 % t interval. Recency: P(choose B | previous category B) − P(choose B | previous category A).
# Win-stay: P(repeat | previous correct) − P(repeat | previous error). Lose-shift: P(switch | previous error), whose
# no-history level is 0.5 (short dashed line). B: the mean over mice of their update matrices after correct trials
# (the shift in P(choose B) by previous and current stimulus, 8 bins, the manuscript's ±0.15 scale; grey: no mouse
# has enough pairs).
#
# **Reads.** The snapshot and the register's cohort, as Fig 3.1.
#
# **Caption notes.** The after-error number stays in the text (its panel is Fig 5.3 G). The matrix is the mean of
# per-mouse matrices; the checks print how many mice fill each cell.

# %%
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *

from sound_categorisation.behaviour.switches import t_interval
from sound_categorisation.plotting.behaviour import plot_dots
from sound_categorisation.plotting.cv import plot_update_matrix

style()
banner()
REBUILD = False                       # True: build data/ again from the snapshot
DATA = data_dir()
HISTORY = {'recency': 'recency', 'win_stay': 'win-stay', 'lose_shift': 'lose-shift'}

# %% [markdown]
# ## Build: each mouse's history measures and update matrix after correct trials

# %%
if needs_build(DATA, REBUILD):
    from behav_utils import TrialArrays, compute_stats, compute_update_matrix, filter_trials

    from behaviour_runs import EXPERT_PRESET, expert_animals, load_experiment

    experiment = load_experiment()
    used = expert_animals(experiment)
    rows, matrices = [], []
    for aid, sessions in used.items():
        arrays = TrialArrays.from_sessions(filter_trials(sessions))
        rows.append({'animal': aid, 'sessions': len(sessions), 'trials': arrays.n_trials,
                     **compute_stats(arrays, list(HISTORY)).to_dict()})
        matrices.append(um_rows(compute_update_matrix(arrays, trial_filter='post_correct'), animal=aid))
    write_tables(DATA, mice=pd.DataFrame(rows), matrices=pd.concat(matrices, ignore_index=True))
    write_meta(DATA, {}, snapshot='synthetic_experiment()' if SYNTHETIC else 'load_experiment_any()',
               cohort=RUNS['cohort'], preset=EXPERT_PRESET, trial_filter='post_correct')

# %% [markdown]
# ## Checks

# %%
MICE, MATRICES = read_table(DATA, 'mice'), read_table(DATA, 'matrices')
display(MICE.round(3))
rows = []
for col, name in HISTORY.items():
    m, lo, hi, k = t_interval(MICE[col])
    rows.append({'measure': name, 'mice': k, 'mean': m, 'low': lo, 'high': hi, 'median': MICE[col].median()})
display(pd.DataFrame(rows).round(3))
stack = np.stack([read_um(MATRICES, animal=a).matrix for a in MICE['animal']])
with warnings.catch_warnings():
    warnings.simplefilter('ignore', RuntimeWarning)                     # a cell no mouse fills stays NaN (grey)
    MEAN = np.nanmean(stack, axis=0)
print('mice filling each cell (rows: current stimulus, columns: previous):')
print(np.isfinite(stack).sum(0))

# %% [markdown]
# ## Figure

# %%
fig = plt.figure(figsize=(WIDTH, 2.2))
grid = fig.add_gridspec(1, 3, width_ratios=[1.4, 0.95, 0.04], wspace=0.35, left=0.08, right=0.86, bottom=0.2,
                        top=0.9)
ax = fig.add_subplot(grid[0, 0])
plot_dots({name: MICE[col] for col, name in HISTORY.items()}, ax=ax)
ax.axhline(0, color='0.6', lw=0.6, zorder=0)
ax.plot([1.6, 2.4], [0.5, 0.5], ls='--', color='0.4', lw=0.7)     # lose-shift with no history
ax.set_ylabel('measure (difference or probability)')
letter(ax, 'A', x=-0.2)
ax = fig.add_subplot(grid[0, 1])
plot_update_matrix(MEAN, title=f'mean of {len(MICE)} mice, after correct trials', ax=ax, vmin=-SCALE, vmax=SCALE,
                   cmap=MATRIX_CMAP, show_colourbar=False)
matrix_ticks(ax)
ax.set_xlabel('previous stimulus')
ax.set_ylabel('current stimulus')
letter(ax, 'B', x=-0.25)
matrix_colourbar(fig, cax=fig.add_subplot(grid[0, 2]))
shrink(fig)

# %%
save(fig, 'fig3_2')
plt.show()
