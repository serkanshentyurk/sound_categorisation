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
# # Fig 4.5 · The calls
#
# **Shows.** As the manuscript's Fig S4A–B (and Fig 4C–D): the mice grouped by their split-1 call, a column per call
# that occurs (lettered in turn); top the mean of their held-out update matrices (each mouse's test sessions, its
# folds averaged), below the mean of BE's and of SC's prediction on the same trials (each mouse's pooled-SBI posterior
# median, 16 simulations). A cell is grey where fewer than half the group's mice have enough pairs for it. The last
# panel as the manuscript's Fig 4E: the share of mice given each call, with exact 95 % binomial intervals and counts,
# split 1 beside split 2. `fig4_5_split2.pdf`: the same matrices grouped by the split-2 calls (from the split-2 run,
# its fits held out). Each mouse's numbers are Table 4.1 (`tab4_1`).
#
# **Reads.** Both splits' model-identification runs (calls) and the disRNN runs' `matrices.csv` (`runs.yaml`).
#
# **Caption notes.** On split 1 the fits used all the sessions, so the two model rows are not held out; the errors
# behind the calls are. The calls' p-values cover simulation noise, not the choice of sessions; split 2 scores one
# session per mouse: present the calls as tentative where the splits disagree. The call the code names 'Split' (as
# many significant votes each way) is 'Tied' here, so that it does not read as split 1 or 2.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *
from model_runs import *

from behav_utils.plotting import plot_update_matrix as draw_matrix
from sound_categorisation.disrnn import score
from sound_categorisation.inference.validation import call_shares
from sound_categorisation.plotting._style import CALL_NAMES
from sound_categorisation.plotting.assignment import plot_call_shares

style()
banner()
REBUILD = False                       # True: build data/ again from the runs
DATA = data_dir()
UM_ROWS = {'data': score.MOUSE, 'BE prediction': 'BE (SBI pooled)', 'SC prediction': 'SC (SBI pooled)'}

# %% [markdown]
# ## Build: each call's mean matrices on each split, the shares of the calls

# %%
if needs_build(DATA, REBUILD):
    runs, calls, parts = {}, {}, []
    for s in SPLITS:
        runs[f'model identification, {SPLITS[s]}'] = run = model_run(s)
        calls[s] = read_calls(run)
        tables, used = disrnn_tables(s, names=('matrices',))
        runs[f'disrnn, {SPLITS[s]}'] = used['disrnn']
        groups = calls[s].set_index('id')['Consensus']
        for call in CALL_ORDER:
            mice = list(groups.index[groups == call])
            if not mice:
                continue
            for row, model in UM_ROWS.items():
                parts.append(um_rows(score.group_matrix(tables['matrices'], model, mice), split=s, call=call,
                                     row=row))
    shares = call_shares({SPLITS[s]: calls[s] for s in SPLITS}, calls=CALL_ORDER)
    write_tables(DATA, group_matrices=pd.concat(parts, ignore_index=True), shares=shares,
                 calls=pd.concat([c[['id', 'Consensus']].assign(split=s) for s, c in calls.items()]))
    write_meta(DATA, runs, rows=UM_ROWS)

# %% [markdown]
# ## Checks: the calls, the shares

# %%
MATRICES = read_table(DATA, 'group_matrices')
SHARES = read_table(DATA, 'shares')
CALLS = read_table(DATA, 'calls')
display(CALLS.pivot(index='id', columns='split', values='Consensus'))
display(SHARES.assign(**{c: SHARES[c].round(2) for c in ('share', 'lo', 'hi')})
        .pivot_table(index='call', columns='label', values=['k', 'share', 'lo', 'hi'], aggfunc='first',
                     sort=False))


def draw_call_matrices(fig, grid, split, letters=True):
    """A column per call of the split that occurs, a row per UM_ROWS; tick labels on the left column and the bottom
    row only."""
    rows = MATRICES[MATRICES['split'] == split]
    calls = [c for c in CALL_ORDER if c in set(rows['call'])]
    axes = np.array([[fig.add_subplot(grid[i, k]) for k in range(len(calls))] for i in range(len(UM_ROWS))])
    last = len(UM_ROWS) - 1
    for k, call in enumerate(calls):
        for i, row in enumerate(UM_ROWS):
            um = read_um(rows, call=call, row=row)
            draw_matrix(um, ax=axes[i, k], vmin=-SCALE, vmax=SCALE, cmap=MATRIX_CMAP, colorbar=False,
                        title=(f"{CALL_NAMES.get(call, call)}{'-called' if call in ('BE', 'SC') else ''} "
                               f"(n = {um.n_sources})") if i == 0 else '',
                        xlabel='previous stimulus' if i == last else '',
                        ylabel=f'{row}\ncurrent stimulus' if k == 0 else '')
            matrix_ticks(axes[i, k], left=(k == 0), bottom=(i == last))
        if letters:
            letter(axes[0, k], 'ABCDEFG'[k], x=-0.06)
    return axes


# %% [markdown]
# ## Figure: split-1 calls and the shares on both splits

# %%
n_calls = MATRICES.loc[MATRICES['split'] == 'session', 'call'].nunique()
fig = plt.figure(figsize=(WIDTH, 4.2))
grid = fig.add_gridspec(len(UM_ROWS), n_calls + 2, width_ratios=[1] * n_calls + [0.35, 1.4], wspace=0.15,
                        hspace=0.3, left=0.12, right=0.97, top=0.9, bottom=0.1)
draw_call_matrices(fig, grid, 'session')
ax = fig.add_subplot(grid[0:2, -1])
plot_call_shares(SHARES, ax=ax)
ax.set_ylabel('fraction of mice')
ax.legend(*legend_handles(ax), frameon=False, loc='lower left', bbox_to_anchor=(0.0, 1.0))
letter(ax, 'ABCDEFG'[n_calls], x=-0.25)
holder = fig.add_subplot(grid[2, -1])
holder.set_axis_off()
matrix_colourbar(fig, cax=holder.inset_axes([0.1, 0.62, 0.8, 0.07]), orientation='horizontal')
shrink(fig)
save(fig, 'fig4_5')
plt.show()

# %% [markdown]
# ## Figure: the same matrices grouped by the split-2 calls

# %%
n_calls = MATRICES.loc[MATRICES['split'] == 'last', 'call'].nunique()
fig = plt.figure(figsize=(min(WIDTH, 1.3 * n_calls + 1.2), 4.2))
grid = fig.add_gridspec(len(UM_ROWS), n_calls + 1, width_ratios=[1] * n_calls + [0.07], wspace=0.15, hspace=0.3,
                        left=0.16, right=0.88, top=0.9, bottom=0.1)
draw_call_matrices(fig, grid, 'last')
matrix_colourbar(fig, cax=fig.add_subplot(grid[1, -1]))
shrink(fig)
save(fig, 'fig4_5_split2')
plt.show()
