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
# # Fig 6.4 · Is a silenced trial remembered on the next one?
#
# **Shows.** Expert Uniform laser sessions, the trial after a laser trial. For recency, win-stay and lose-shift, per
# mouse (HET first): black, the observed difference after a laser trial − on the other laser-off trials, laser
# sessions − masking sessions (so what the light does on its own is taken out), with its 95 % interval; coloured,
# the difference each mouse's fitted BE and SC models give if learning is blocked on every laser trial (complete
# blocking, the same random numbers with and without it): median over 50 posterior samples, bar 10-90 %. Grey band:
# the margin (±0.05); a predicted effect inside it is too weak to test.
#
# **Reads.** The `blocked_update` run (`runs.yaml`): `summary.csv` and `sessions.csv`. Notebook 20 §7.
#
# **Caption notes.** The light was on from stimulus onset to the response and off during feedback, so complete
# blocking is an upper bound on what silencing could do. Expected from the repository notes for the 1 December run:
# no reading consistent with blocking; of 30 HET readings (5 mice, 3 measures, 2 models) 21 too weak to test and 9
# unclear; WT 8 too weak, 6 unclear, 4 not fully blocked (SS20); complete blocking would move recency and win-stay
# by about −0.04 to −0.05 under BE and −0.03 under SC, lose-shift by −0.02 and −0.03 (HET medians), against
# observed intervals of ±0.14 to ±0.22. The plan's "about −0.08 under BE" is checked against the medians printed
# below.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *

from sound_categorisation.inference.blocked_update import VERDICTS
from sound_categorisation.plotting.blocked_update import plot_blocked_update
from sound_categorisation.plotting.opto import STAT_LABELS

style()
banner()
REBUILD = False                       # True: build data/ again from the run
DATA = data_dir()
HISTORY = ('recency', 'win_stay', 'lose_shift')

# %% [markdown]
# ## Build: the blocked-update summary and the sessions it simulated

# %%
if needs_build(DATA, REBUILD):
    from opto_runs import opto_run, read_blocked

    cohort, run = opto_run('blocked_update')
    T = read_blocked(run)
    write_tables(DATA, summary=T['summary'], sessions=T.get('sessions'))
    write_meta(DATA, {'blocked update': run}, cohort=cohort)

# %% [markdown]
# ## Checks: the verdicts, the predicted effects, the observed intervals

# %%
SUMMARY = read_table(DATA, 'summary')
SESSIONS = read_table(DATA, 'sessions', required=False)
mice = SUMMARY.drop_duplicates('animal').groupby('genotype')['animal'].agg(['count', list])
display(mice)
counts = (SUMMARY.groupby(['genotype', 'model'])['verdict'].value_counts().unstack(fill_value=0)
          .reindex(columns=[v for v in VERDICTS if v in set(SUMMARY['verdict'])]))
display(counts)
display(SUMMARY.groupby('genotype')['verdict'].value_counts().unstack(fill_value=0))
display(SUMMARY.groupby(['genotype', 'model', 'stat'])['effect'].median().unstack('stat')
        .reindex(columns=list(HISTORY)).round(3))
half = SUMMARY.drop_duplicates(['animal', 'stat']).eval('(ci_hi - ci_lo) / 2')
print(f'observed 95 % interval half-widths: {half.min():.3f} to {half.max():.3f}')
if SESSIONS is not None and len(SESSIONS):
    display(SESSIONS.groupby('animal')[['n_trials', 'n_laser', 'n_post_laser']].sum())

# %% [markdown]
# ## Figure

# %%
height = 1.15 + 0.17 * SUMMARY['animal'].nunique()           # inches: the legend and labels, then a row per mouse
fig, axes = plt.subplots(1, len(HISTORY), figsize=(WIDTH, height), sharey=True)
fig.subplots_adjust(left=0.15, right=0.98, top=1 - 0.5 / height, bottom=0.62 / height, wspace=0.12)
for k, (ax, stat) in enumerate(zip(axes, HISTORY)):
    plot_blocked_update(SUMMARY, stat, ax=ax)
    handles, labels = ax.get_legend_handles_labels()
    ax.get_legend().remove()
    ax.set_title(STAT_LABELS[stat])
    ax.set_xlabel(f'Δ {STAT_LABELS[stat]} after a laser trial')
    letter(ax, 'ABC'[k], x=-0.42 if k == 0 else -0.05)
fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.0))
shrink(fig)

# %%
save(fig, 'fig6_4')
plt.show()
