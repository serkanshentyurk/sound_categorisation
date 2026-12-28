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
# # Fig 3.4 · Blocks of days: does the criterion follow the distribution?
#
# **Shows.** The blocked mice (behaviour1). A: each mouse's PSE across its phases (the last Uniform sessions before
# the first switch, then each whole block; 4-parameter fits), its normative PSE dashed in the same colour; biased
# mice thin and grey. B: per clean mouse, Hard-A − Hard-B PSE (one pooled fit per distribution, all its blocks)
# beside its normative difference, with the mean over mice and its 95 % t interval. C: each clean mouse's switches:
# the PSE moved towards the new distribution's normative PSE, did not move (|change| < 0.05), moved away, or no fit.
#
# **Reads.** The `switch_adaptation` runs (`runs.yaml`): `pre_post.csv`, `psychometrics.csv`, `animals.csv`,
# `bias.csv`. Notebook 12 §2b and §6 hold the same numbers.
#
# **Caption notes.** The checks print the clean mice, B's mean difference with its interval and p, the same test with
# each mouse left out in turn (does the result hang on one mouse?), and C's counts. A block whose PSE lies beyond the
# stimulus range is left out of A: say which. The blocks are not counterbalanced (Hard-B first).

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *

from sound_categorisation.behaviour.switches import (distribution_fits, distribution_tests, move_counts,
                                                     normative_by_distribution, switch_moves)
from sound_categorisation.plotting.switches import plot_move_counts, plot_paired_difference, plot_phase_pse

style()
banner()
REBUILD = False                       # True: build data/ again from the runs
DATA = data_dir()

# %% [markdown]
# ## Build: the blocked mice's tables

# %%
if needs_build(DATA, REBUILD):
    from behaviour_runs import biased_mice, design_of, read_switches, switch_runs

    runs = switch_runs()
    T = read_switches(runs, ('pre_post', 'psychometrics', 'animals', 'bias'))
    blocked = sorted(a for a, d in design_of(T['animals']).items() if d == 'blocked')
    biased = biased_mice(T['bias'])
    mice = pd.DataFrame({'animal': blocked, 'biased': [a in biased for a in blocked]})
    write_tables(DATA, mice=mice, pre_post=T['pre_post'][T['pre_post']['animal'].isin(blocked)],
                 psychometrics=T['psychometrics'][T['psychometrics']['animal'].isin(blocked)])
    write_meta(DATA, {f'switch adaptation, {c}': r for c, r in runs.items()})

# %% [markdown]
# ## Checks: the group tests and the switch-by-switch count

# %%
MICE, PRE_POST, PSYCHOMETRICS = read_table(DATA, 'mice'), read_table(DATA, 'pre_post'), read_table(DATA, 'psychometrics')
BIASED = sorted(MICE.loc[MICE['biased'], 'animal'])
CLEAN = sorted(MICE.loc[~MICE['biased'], 'animal'])
print(f'{len(MICE)} blocked mice, {len(PRE_POST)} switches; clean ({len(CLEAN)}): {CLEAN}; biased: {BIASED or "none"}')
NORMATIVE = normative_by_distribution(PRE_POST)
FITS = distribution_fits(PSYCHOMETRICS, animals=CLEAN)
tests = distribution_tests(FITS, NORMATIVE)
display(tests[tests['stat'] == 'pse'].drop(columns='animals').round(4))
print('Hard-A − Hard-B with one mouse left out:')
LEFT_OUT = pd.concat([distribution_tests(FITS[FITS['animal'] != a], NORMATIVE).assign(left_out=a) for a in CLEAN])
LEFT_OUT = LEFT_OUT[(LEFT_OUT['stat'] == 'pse') & (LEFT_OUT['contrast'] == 'Hard-A − Hard-B')]
display(LEFT_OUT[['left_out', 'test', 'n', 'mean', 'low', 'high', 'statistic', 'p', 'normative']].round(4))
MOVES = switch_moves(PRE_POST)
COUNTS = move_counts(MOVES, animals=CLEAN)
display(COUNTS.round(2))
fitted = MOVES[MOVES['animal'].isin(CLEAN) & (MOVES['moved'] != 'no fit')]
print(f"clean mice's switches with a fit: {len(fitted)}; towards {(fitted.moved == 'towards').sum()}, none "
      f"{(fitted.moved == 'none').sum()}, away {(fitted.moved == 'away').sum()} "
      f"(away: {sorted(set(fitted.loc[fitted.moved == 'away', 'animal'])) or 'none'})")

# %% [markdown]
# ## Figure

# %%
fig = plt.figure(figsize=(WIDTH, 2.6))
grid = fig.add_gridspec(1, 3, width_ratios=[1.5, 0.75, 1.0], wspace=0.6, left=0.1, right=0.95, bottom=0.2,
                        top=0.78)
axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
plot_phase_pse(PRE_POST, ax=axes[0], biased=BIASED)
axes[0].legend(frameon=False, fontsize=5, ncol=4, loc='lower left', bbox_to_anchor=(0, 1.08), handlelength=1.2,
               columnspacing=0.8)
plot_paired_difference(FITS, NORMATIVE, ax=axes[1])
plot_move_counts(COUNTS, ax=axes[2])
axes[2].tick_params(axis='y', labelsize=6)
for ax, text in zip(axes, 'ABC'):
    letter(ax, text, x=-0.2 if text == 'A' else -0.45)
shrink(fig)

# %%
save(fig, 'fig3_4')
plt.show()
