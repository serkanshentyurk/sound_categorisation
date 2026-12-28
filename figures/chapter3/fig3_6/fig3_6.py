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
# # Fig 3.6 · The daily alternation: does the criterion follow the distribution?
#
# **Shows.** A: the daily alternation (opto1), each clean mouse's midpoint (the criterion at its expert-Uniform shape)
# on each of its Hard days, Hard-A days red circles and Hard-B days blue squares; laser days on their laser-off trials;
# dashed: the ideal observer's midpoint. B: per mouse, the midpoint in Hard-A less that in Hard-B, for the blocks
# (behaviour1, as Fig 3.4 B), the laser days and the masking days, with the mean over mice and its 95 % t interval;
# dashed: the ideal difference.
#
# **Reads.** The `switch_adaptation` runs of both cohorts (`runs.yaml`): `bias.csv`, `switches.csv`, `animals.csv`,
# `psychometrics.csv`. Mice the bias check flags are left out.
#
# **Caption notes.** The checks print the clean mice, each group's mean ± half its interval with the t tests against 0
# and against the ideal, every mouse, the daily mice's group tests over all their days (one pooled fit per distribution,
# as Fig 3.4 B), and the order of the days (not every mouse alternates to the end: say which).
# Blocks and days are different mice. A block mouse's midpoints are one pooled fit per distribution, a daily mouse's
# the mean over its days. The mouse named in B is the block mouse furthest from its ideal. The convergence after each
# day's switch is not shown (notebook 13 has it): mice that ignore the distribution do not get 0 on it.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *

from sound_categorisation.behaviour.switches import (day_differences, difference_tests, distribution_fits,
                                                     distribution_tests, hard_days, normative_by_distribution,
                                                     wide_switches)
from sound_categorisation.plotting.behaviour import plot_dots
from sound_categorisation.plotting.switches import DAY_COLOURS, plot_hard_days

style()
banner()
REBUILD = False                       # True: build data/ again from the runs
DATA = data_dir()
GROUPS = {'blocks': 'blocks', 'laser day': 'laser\ndays', 'masking day': 'masking\ndays'}

# %% [markdown]
# ## Build: the clean mice's days, and Hard-A less Hard-B per mouse

# %%
if needs_build(DATA, REBUILD):
    from behaviour_runs import biased_mice, design_of, read_switches, switch_runs

    runs = switch_runs()
    T = read_switches(runs, ('switches', 'psychometrics', 'animals', 'bias'))
    biased = biased_mice(T['bias'])
    clean = {a: d for a, d in design_of(T['animals']).items() if a not in biased}
    days = hard_days(T['bias'], animals=[a for a, d in clean.items() if d == 'daily'])
    fits = distribution_fits(T['psychometrics'], animals=list(clean))
    blocks = fits[fits['animal'].map(clean) == 'blocked']
    differences = pd.concat([day_differences(blocks.assign(kind='blocks')), day_differences(days)], ignore_index=True)
    normative = normative_by_distribution(wide_switches(T['switches']))
    write_tables(DATA, days=days, differences=differences, normative=normative[normative['animal'].isin(clean)],
                 daily_fits=fits[fits['animal'].map(clean) == 'daily'])
    write_meta(DATA, {f'switch adaptation, {c}': r for c, r in runs.items()}, biased=biased)

# %% [markdown]
# ## Checks: the numbers

# %%
DAYS, DIFFERENCES, NORMATIVE, DAILY_FITS = (read_table(DATA, n) for n in ('days', 'differences', 'normative',
                                                                          'daily_fits'))
print('left out by the bias check:', read_meta(DATA).get('biased') or 'none')
print(f"daily mice: {sorted(DAYS['animal'].unique())}; block mice: "
      f"{sorted(DIFFERENCES.loc[DIFFERENCES['kind'] == 'blocks', 'animal'])}")
TESTS = difference_tests(DIFFERENCES, NORMATIVE)
display(TESTS.round(4))
display(DIFFERENCES.pivot(index='animal', columns='kind', values='difference').round(3))
print('the daily mice over all their days, one pooled fit per distribution, as Fig 3.4 tests the blocks:')
pooled = distribution_tests(DAILY_FITS, NORMATIVE)
display(pooled[pooled['stat'] == 'pse'].drop(columns='animals').round(4))
print('the order of the days (A or B; capital: laser day):')
letters = DAYS['distribution'].str[-1].where(DAYS['kind'] == 'laser day', DAYS['distribution'].str[-1].str.lower())
print(DAYS.assign(letter=letters).groupby('animal')['letter'].agg(''.join).to_string())

# %% [markdown]
# ## Figure

# %%
fig = plt.figure(figsize=(WIDTH, 2.7))
grid = fig.add_gridspec(1, 2, width_ratios=[1.6, 1.0], wspace=0.35, left=0.1, right=0.97, bottom=0.28, top=0.9)
axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
plot_hard_days(DAYS, NORMATIVE, ax=axes[0])
axes[0].legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3)
kinds = {k: DIFFERENCES[DIFFERENCES['kind'] == k].sort_values('difference') for k in GROUPS}
plot_dots({k: d['difference'] for k, d in kinds.items()}, ax=axes[1], colours=DAY_COLOURS)
axes[1].axhline(0, color='0.6', lw=0.6, zorder=0)
ideal = TESTS['normative'].mean()
axes[1].axhline(ideal, ls='--', color='black', lw=0.9, zorder=0)
axes[1].text(2.55, ideal, 'ideal', ha='right', va='bottom')
blocks = kinds['blocks'].reset_index(drop=True)
far = (blocks['difference'] - ideal).abs().idxmax()              # the block mouse furthest from the ideal, by name
axes[1].annotate(blocks.loc[far, 'animal'], (np.linspace(-0.15, 0.15, len(blocks))[far], blocks.loc[far, 'difference']),
                 xytext=(4, 0), textcoords='offset points', va='center', fontsize=6)
axes[1].set_xticks(range(len(GROUPS)), [f'{g}\n({len(kinds[k])} mice)' for k, g in GROUPS.items()])
axes[1].set_ylabel('Hard-A \u2212 Hard-B midpoint')
letter(axes[0], 'A', x=-0.12)
letter(axes[1], 'B', x=-0.24)
shrink(fig)

# %%
save(fig, 'fig3_6')
plt.show()
