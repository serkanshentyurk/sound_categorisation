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
# # Fig 6.2 · Laser sessions against masking sessions: no hidden session-level effect?
#
# **Shows.** Expert Uniform. Top: laser sessions − masking sessions, all trials (`between`). Bottom: the laser-off
# trials of laser sessions − the unflagged trials of masking sessions (`compensation`: does behaviour change on the
# trials around the laser ones?). For the midpoint μ, side bias and accuracy; one dot per mouse with its 95 %
# session-bootstrap interval, WT beside HET; bar: the genotype's median.
#
# **Reads.** The `opto_contrasts` run (`runs.yaml`): each mouse's `contrasts.csv` (kinds `between`, `compensation`,
# unit `sessions`); the group folder's `group_tests.csv` (printed in the checks only). Notebook 20 §6, summary pages.
#
# **Caption notes.** Sessions were not randomised, so these contrasts carry everything that differs between the
# session types (order, days), and the interval resamples whole sessions; with three to six sessions per set it is
# rough (an interval meant to cover 95 % covers roughly 80-90 %). Expected from the 19 November run (repository
# notes): compensation μ WT −0.24 against HET +0.06, p 0.11, not separated.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *

from sound_categorisation.plotting.opto import STAT_LABELS, plot_genotype_dots

style()
banner()
REBUILD = False                       # True: build data/ again from the run
DATA = data_dir()
KINDS = {'between': 'laser sessions − masking sessions, all trials',
         'compensation': 'laser-off trials of laser sessions − masking sessions'}
STATS = ('mu', 'side_bias', 'accuracy')

# %% [markdown]
# ## Build: the session contrasts and their genotype tests

# %%
if needs_build(DATA, REBUILD):
    from opto_runs import condition, opto_run, read_opto

    cohort, run = opto_run('opto_contrasts')
    T = read_opto(run)
    write_tables(DATA, sessions=condition(T['contrasts'], kind=list(KINDS), unit='sessions', stat=list(STATS)),
                 tests=condition(T['group_tests'], kind=list(KINDS), stat=list(STATS)))
    write_meta(DATA, {'opto contrasts': run}, cohort=cohort, condition='Uniform, PPC: between and compensation, sessions')

# %% [markdown]
# ## Checks: per mouse, the medians and the genotype tests

# %%
SESSIONS = read_table(DATA, 'sessions')
TESTS = read_table(DATA, 'tests', required=False)
display(SESSIONS.pivot_table(index=['genotype', 'animal'], columns=['kind', 'stat'], values='diff').round(3))
display(SESSIONS[['animal', 'kind', 'n_sessions_a', 'n_sessions_b']].drop_duplicates()
        .pivot_table(index='animal', columns='kind', values=['n_sessions_a', 'n_sessions_b']))
display(SESSIONS.groupby(['kind', 'stat', 'genotype'])['diff'].agg(['median', 'count']).unstack().round(3))
if TESTS is not None and len(TESTS):
    display(TESTS[['kind', 'stat', 'n_a', 'n_b', 'median_a', 'median_b', 'p', 'min_p']].round(3))

# %% [markdown]
# ## Figure

# %%
fig, axes = plt.subplots(len(KINDS), len(STATS), figsize=(WIDTH, 3.6), squeeze=False)
fig.subplots_adjust(left=0.12, right=0.97, top=0.9, bottom=0.1, wspace=0.45, hspace=0.75)
for row, kind in enumerate(KINDS):
    for col, stat in enumerate(STATS):
        ax = axes[row, col]
        plot_genotype_dots(SESSIONS[(SESSIONS.kind == kind) & (SESSIONS.stat == stat)], ax=ax)
        ax.set_ylabel(f'Δ {STAT_LABELS[stat]}')
        if col == 0:
            ax.set_title(f'{kind}: {KINDS[kind]}', loc='left')
    letter(axes[row, 0], 'AB'[row], x=-0.38)
shrink(fig)

# %%
save(fig, 'fig6_2')
plt.show()
