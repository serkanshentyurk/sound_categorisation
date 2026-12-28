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
# **Shows.** The blocked mice (behaviour1). A: one example mouse, its choices (eight stimulus bins, exact 95 % binomial
# intervals) and psychometric curve under each distribution (one pooled fit per distribution, all its blocks); thin
# vertical lines mark the Hard-A and Hard-B PSE. B: each mouse's PSE across its phases (the last Uniform sessions before
# the first switch, then each whole block; 4-parameter fits), its normative PSE dashed in the same colour; biased
# mice thin and grey. C: per clean mouse, Hard-A − Hard-B PSE (the fits of A) beside its normative difference, with the
# mean over mice and its 95 % t interval. D: each clean mouse's switches: the PSE moved towards the new distribution's
# normative PSE, did not move (|change| < 0.05), moved away, or no fit.
#
# **Reads.** The `switch_adaptation` runs (`runs.yaml`): `pre_post.csv`, `psychometrics.csv`,
# `psychometric_curves.csv`, `animals.csv`, `bias.csv`; A's binned choices from the snapshot, which the runs do not
# keep. Notebook 12 §2b and §6 hold the same numbers as B-D.
#
# **Caption notes.** The example is the clean mouse with the largest Hard-A − Hard-B difference (`EXAMPLE = None`), not
# a typical one: the caption must say how it was chosen, and C shows where it lies among the mice. The checks print it,
# whether A's trials are the ones its fits used, the clean mice, C's mean difference with its interval and p, the same
# test with each mouse left out in turn (does the result hang on one mouse?), and D's counts. A block whose PSE lies
# beyond the stimulus range is left out of B: say which. The blocks are not counterbalanced (Hard-B first).

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *

from sound_categorisation.behaviour.switches import (distribution_curves, distribution_fits, distribution_tests,
                                                     move_counts, normative_by_distribution, switch_moves)
from sound_categorisation.plotting.switches import (plot_distribution_curves, plot_move_counts,
                                                    plot_paired_difference, plot_phase_pse)

style()
banner()
REBUILD = False                       # True: build data/ again from the runs and the snapshot
DATA = data_dir()
EXAMPLE = None                        # A's mouse; None: the clean mouse with the largest Hard-A − Hard-B difference

# %% [markdown]
# ## Build: the blocked mice's tables, and the clean mice's binned choices

# %%
if needs_build(DATA, REBUILD):
    from sound_categorisation.behaviour.adaptation import SWITCH_MIN_BLOCK
    from sound_categorisation.behaviour.switches import distribution_points

    from behaviour_runs import biased_mice, design_of, load_experiment, read_switches, switch_runs

    runs = switch_runs()
    T = read_switches(runs, ('pre_post', 'psychometrics', 'psychometric_curves', 'animals', 'bias'))
    blocked = sorted(a for a, d in design_of(T['animals']).items() if d == 'blocked')
    biased = biased_mice(T['bias'])
    mice = pd.DataFrame({'animal': blocked, 'biased': [a in biased for a in blocked]})
    clean = [a for a in blocked if a not in biased]
    experiment = load_experiment()
    block = 300 if SYNTHETIC else SWITCH_MIN_BLOCK          # the run's: synthetic blocks are shorter than real ones
    points = pd.concat([distribution_points(experiment.animals[a], min_block_trials=block) for a in clean],
                       ignore_index=True)
    write_tables(DATA, mice=mice, pre_post=T['pre_post'][T['pre_post']['animal'].isin(blocked)],
                 psychometrics=T['psychometrics'][T['psychometrics']['animal'].isin(blocked)],
                 curves=distribution_curves(T['psychometric_curves'], animals=clean), points=points)
    write_meta(DATA, {f'switch adaptation, {c}': r for c, r in runs.items()},
               snapshot='synthetic_experiment()' if SYNTHETIC else 'load_experiment_any()')

# %% [markdown]
# ## Checks: the example mouse, the group tests and the switch-by-switch count

# %%
MICE, PRE_POST, PSYCHOMETRICS = read_table(DATA, 'mice'), read_table(DATA, 'pre_post'), read_table(DATA, 'psychometrics')
POINTS, CURVES = read_table(DATA, 'points'), read_table(DATA, 'curves')
BIASED = sorted(MICE.loc[MICE['biased'], 'animal'])
CLEAN = sorted(MICE.loc[~MICE['biased'], 'animal'])
print(f'{len(MICE)} blocked mice, {len(PRE_POST)} switches; clean ({len(CLEAN)}): {CLEAN}; biased: {BIASED or "none"}')
NORMATIVE = normative_by_distribution(PRE_POST)
FITS = distribution_fits(PSYCHOMETRICS, animals=CLEAN)
PSE = FITS.pivot(index='animal', columns='distribution', values='pse')
SHIFT = (PSE['Hard-A'] - PSE['Hard-B']).sort_values(ascending=False)
EXAMPLE = EXAMPLE or SHIFT.index[0]
print('Hard-A − Hard-B per mouse:', SHIFT.round(3).to_dict(), f'; the example in A: {EXAMPLE}')
display(FITS[FITS['animal'] == EXAMPLE].round(3))
counts = POINTS.groupby(['animal', 'distribution'])['n'].sum()
differ = (counts - FITS.set_index(['animal', 'distribution'])['n_trials']).loc[lambda d: d != 0]
print("A's trials against the trials of the run's fits:",
      'the same' if differ.empty else f'DIFFERENT by {differ.to_dict()}')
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
fig = plt.figure(figsize=(WIDTH, 4.7))
rows = fig.add_gridspec(2, 1, hspace=0.62, left=0.1, right=0.95, bottom=0.09, top=0.9)
top = rows[0].subgridspec(1, 2, width_ratios=[1, 1.1], wspace=0.38)
low = rows[1].subgridspec(1, 2, width_ratios=[1, 1.35], wspace=0.55)
axes = [fig.add_subplot(cell) for cell in (top[0], top[1], low[0], low[1])]
plot_distribution_curves(*(t[t['animal'] == EXAMPLE] for t in (POINTS, CURVES, FITS)), ax=axes[0])
axes[0].set_title(f'example mouse, {EXAMPLE}')
axes[0].legend(frameon=False, loc='upper left', handlelength=2.4)
plot_phase_pse(PRE_POST, ax=axes[1], biased=BIASED)
axes[1].legend(frameon=False, fontsize=5, ncol=4, loc='lower left', bbox_to_anchor=(-0.12, 1.02), handlelength=1.2,
               columnspacing=0.8)
plot_paired_difference(FITS, NORMATIVE, ax=axes[2])
plot_move_counts(COUNTS, ax=axes[3])
for ax, text in zip(axes, 'ABCD'):
    letter(ax, text, x=-0.2 if text != 'D' else -0.24)
shrink(fig)

# %%
save(fig, 'fig3_4')
plt.show()
