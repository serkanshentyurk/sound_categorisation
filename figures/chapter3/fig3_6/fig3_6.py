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
# # Fig 3.6 · How fast the criterion follows: days and blocks
#
# **Shows.** Notebook 13's figure. After a switch the criterion moves from where it was (0) towards the new
# distribution's normative criterion (1). A: daily alternation (opto1), the criterion after a day's switch per kind
# of day, mean over mice and 95 % t interval (running 50-trial windows at the phase's shape, not clipped; laser days
# on their laser-off trials); grey band: trials 100–300. B: the days as one number per mouse, the mean over trials
# 100–300, with the mean over mice and its 95 % t interval. C: the blocks (behaviour1) as one number per mouse and
# direction, the whole block's PSE change as a share of the normative shift.
#
# **Reads.** The `switch_adaptation` runs of both cohorts (`runs.yaml`): `convergence.csv`, `animals.csv`,
# `pre_post.csv`, `bias.csv`. Mice the bias check flags are left out.
#
# **Caption notes.** Real runs: daily 6 clean mice (SS16 flagged); masking days about 0.4, interval about 0 to 0.85
# (the checks print it). The blocked curve is not shown: with one switch of each kind per mouse it swings between −1
# and 2. The slow upward drift across days works against Hard-A → Hard-B.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *

from sound_categorisation.behaviour.switches import DAY_KINDS, DIRECTIONS, block_table, t_interval
from sound_categorisation.plotting.behaviour import plot_dots
from sound_categorisation.plotting.switches import DAY_COLOURS, DIRECTION_COLOURS, plot_day_curves

style()
banner()
REBUILD = False                       # True: build data/ again from the runs
DATA = data_dir()

# %% [markdown]
# ## Build: the clean mice's convergence, per-mouse numbers and blocks

# %%
if needs_build(DATA, REBUILD):
    from behaviour_runs import biased_mice, read_switches, switch_runs

    runs = switch_runs()
    T = read_switches(runs, ('convergence', 'animals', 'pre_post', 'bias'))
    biased = set(biased_mice(T['bias']))
    conv = T['convergence']
    conv = conv[(conv['method'] == 'pinned_running') & (conv['design'] == 'daily') & ~conv['animal'].isin(biased)]
    animals = T['animals'][~T['animals']['animal'].isin(biased)]
    blocks = block_table(T['pre_post'][~T['pre_post']['animal'].isin(biased)]) if len(T['pre_post']) else None
    write_tables(DATA, convergence=conv, animals=animals, blocks=blocks)
    write_meta(DATA, {f'switch adaptation, {c}': r for c, r in runs.items()}, biased=sorted(biased))

# %% [markdown]
# ## Checks: the numbers

# %%
CONV, ANIMALS = read_table(DATA, 'convergence'), read_table(DATA, 'animals')
BLOCKS = read_table(DATA, 'blocks', required=False)
BLOCKS = BLOCKS if BLOCKS is not None else pd.DataFrame(columns=['animal', 'direction', 'block_convergence'])
print('left out by the bias check:', read_meta(DATA).get('biased') or 'none')
DAYS = ANIMALS[ANIMALS['design'] == 'daily']
DIRS = [d for d in DIRECTIONS if d in set(BLOCKS['direction'])]
rows = []
for kind in DAY_KINDS:
    m, lo, hi, k = t_interval(DAYS.loc[DAYS['switch_kind'] == kind, 'convergence_100_300'])
    rows.append({'design': 'daily', 'switch': kind, 'measure': 'convergence_100_300', 'mice': k, 'mean': m,
                 'low': lo, 'high': hi})
for d in DIRS:
    m, lo, hi, k = t_interval(BLOCKS.loc[BLOCKS['direction'] == d, 'block_convergence'])
    rows.append({'design': 'blocked', 'switch': d, 'measure': 'block_convergence', 'mice': k, 'mean': m,
                 'low': lo, 'high': hi})
display(pd.DataFrame(rows).round(2))
print('daily switches of the clean mice, every kind of day:', int(DAYS['n_switches'].sum()), 'over',
      DAYS['animal'].nunique(), 'mice')

# %% [markdown]
# ## Figure

# %%
fig = plt.figure(figsize=(WIDTH, 2.7))
grid = fig.add_gridspec(1, 3, width_ratios=[1.4, 0.7, 1.1], wspace=0.55, left=0.1, right=0.96, bottom=0.36,
                        top=0.93)
axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
plot_day_curves(CONV, ax=axes[0])
axes[0].set_ylim(-1, 2)
axes[0].legend(frameon=False, loc='upper left', bbox_to_anchor=(-0.05, -0.24), ncol=2)
kinds = {k: DAYS.loc[DAYS['switch_kind'] == k, 'convergence_100_300'] for k in DAY_KINDS}
plot_dots(kinds, ax=axes[1], colours=DAY_COLOURS)
axes[1].set_ylim(-1, 2)
axes[1].set_ylabel('convergence over\ntrials 100\u2013300')
axes[1].set_xticks(range(len(kinds)), [k.replace(' ', '\n') for k in kinds])
blocks = {d: BLOCKS.loc[BLOCKS['direction'] == d, 'block_convergence'] for d in DIRS}
plot_dots(blocks, ax=axes[2], colours=DIRECTION_COLOURS)
axes[2].set_xticks(range(len(DIRS)), [d.replace(' → ', '\n→ ') + ('\n(drift works\nagainst)' if d == 'Hard-A → Hard-B'
                                                                   else '') for d in DIRS])
axes[2].set_ylabel('share of the normative\nshift (whole block)')
for ax in axes[1:]:
    ax.axhline(1, ls='--', color='black', lw=0.7)
    ax.axhline(0, color='0.6', lw=0.6)
for ax, text in zip(axes, 'ABC'):
    letter(ax, text, x=-0.2 if text == 'A' else -0.4)
shrink(fig)

# %%
save(fig, 'fig3_6')
plt.show()
