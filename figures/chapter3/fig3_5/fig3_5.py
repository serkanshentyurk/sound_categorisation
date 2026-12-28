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
# # Fig 3.5 · Inside the blocks: session by session, convergence after a switch, overnight
#
# **Shows.** The clean blocked mice (behaviour1). A: the criterion session by session within each block (fitted with
# the block's shape), less the block's first session; thin: one mouse and block; thick: the mean per direction of
# switch, in the colour of the distribution it goes into (as Fig 1.1: Hard-A red, Hard-B blue; dashed: from Uniform).
# B: convergence after a Hard ↔ Hard switch (0 = the criterion before it, 1 = normative), mean over mice and 95 % t
# interval, measured as in the lab manuscript's Fig 5C: a fit per 50-trial bin, each value limited to 0 to 1, a
# mouse's switches averaged, trial 1 fixed at 0. C: the overnight change (last 100 trials of a session to the first
# 100 of the next), signed so that > 0 is back towards the previous distribution; one dot per mouse (its median over
# nights), with the mean over mice and its 95 % t interval.
#
# **Reads.** The `switch_adaptation` runs (`runs.yaml`): `sessions.csv`, `convergence.csv`, `overnight.csv`,
# `animals.csv`, `bias.csv`.
#
# **Caption notes.** The checks print the drift within a block (last session minus first: a mouse's mean over its
# blocks, then the mean over mice with its 95 % t interval). B's height is not a share of the distance covered: a fit
# to 50 trials is noisy and its value is limited to 0 to 1, so mice that do not adapt lie above 0 and mice that have
# adapted fully below 1. The rise from trial 1 to the first bin comes from fixing trial 1 at 0. Later bins hold fewer
# mice, and their interval can leave the view.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *

from sound_categorisation.behaviour.switches import t_interval
from sound_categorisation.plotting.behaviour import plot_dots
from sound_categorisation.plotting.switches import plot_block_convergence, plot_within_block

style()
banner()
REBUILD = False                       # True: build data/ again from the runs
DATA = data_dir()
HARD_HARD = ('novel', 'return')       # the manuscript's Fig 5C pools these; the first switch leaves Uniform
METHOD = 'manuscript'                 # convergence.csv holds more than one measure; this is the manuscript's

# %% [markdown]
# ## Build: the clean blocked mice's tables

# %%
if needs_build(DATA, REBUILD):
    from behaviour_runs import biased_mice, design_of, read_switches, switch_runs

    runs = switch_runs()
    T = read_switches(runs, ('sessions', 'convergence', 'overnight', 'animals', 'bias'))
    blocked = {a for a, d in design_of(T['animals']).items() if d == 'blocked'}
    clean = sorted(blocked - set(biased_mice(T['bias'])))
    conv = T['convergence']
    write_tables(DATA, sessions=T['sessions'][T['sessions']['animal'].isin(clean)],
                 convergence=conv[conv['animal'].isin(clean) & (conv['method'] == METHOD)],
                 overnight=T['overnight'][T['overnight']['animal'].isin(clean)])
    write_meta(DATA, {f'switch adaptation, {c}': r for c, r in runs.items()}, mice=clean)

# %% [markdown]
# ## Checks

# %%
SESSIONS, CONV, OVERNIGHT = read_table(DATA, 'sessions'), read_table(DATA, 'convergence'), read_table(DATA, 'overnight')
print('mice:', read_meta(DATA).get('mice'))
drift = (SESSIONS.sort_values('order_in_block').groupby(['animal', 'switch_idx'])['pse_pinned']
         .agg(lambda s: s.iloc[-1] - s.iloc[0]))
DRIFT = drift.groupby('animal').mean()                       # a mouse's blocks are not independent: one value each
m, lo, hi, k = t_interval(DRIFT)
print(f'last minus first session of a block, mean per mouse: mean {m:+.3f} [{lo:+.3f}, {hi:+.3f}], {k} mice '
      f'({drift.count()} of {len(drift)} blocks have a fit in both sessions)')
display(DRIFT.round(3))
CURVES = CONV[CONV['transition'].isin(HARD_HARD) & (CONV['method'] == METHOD)]
BINS = CURVES.groupby(['animal', 'trial'])['convergence_clipped'].mean().unstack('trial')
for name, cols in {'trials 1-100': BINS.columns[:2], 'trials 101-600': BINS.columns[2:12],
                   'after trial 600': BINS.columns[12:]}.items():
    m, lo, hi, k = t_interval(BINS[cols].mean(axis=1))
    print(f'convergence, {name}: mean {m:.2f} [{lo:.2f}, {hi:.2f}], {k} mice')
display(BINS.iloc[:, :12].round(2))
NIGHTS = OVERNIGHT.dropna(subset=['toward_pre']).groupby('animal')['toward_pre'].median()
m, lo, hi, k = t_interval(NIGHTS)
print(f'overnight towards the previous distribution, median per mouse: mean {m:+.3f} [{lo:+.3f}, {hi:+.3f}], {k} mice')
display(NIGHTS.round(3))

# %% [markdown]
# ## Figure

# %%
fig = plt.figure(figsize=(WIDTH, 2.7))
grid = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.3, 0.4], wspace=0.6, left=0.1, right=0.96, bottom=0.36,
                        top=0.93)
axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
plot_within_block(SESSIONS, ax=axes[0])
axes[0].legend(frameon=False, fontsize=5, loc='upper left', bbox_to_anchor=(-0.05, -0.24))
plot_block_convergence(CURVES, ax=axes[1])
axes[1].set_ylim(-0.5, 1.5)
axes[1].legend(frameon=False, fontsize=5, loc='upper left', bbox_to_anchor=(-0.05, -0.24))
plot_dots({'overnight': NIGHTS}, ax=axes[2])
axes[2].axhline(0, color='0.6', lw=0.6, zorder=0)
axes[2].set_ylabel('overnight change\n(> 0: back towards the previous)')
axes[2].set_xticks([])
for ax, text in zip(axes, 'ABC'):
    letter(ax, text, x=-0.22 if text != 'C' else -0.75)
shrink(fig)

# %%
save(fig, 'fig3_5')
plt.show()
