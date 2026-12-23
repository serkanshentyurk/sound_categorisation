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
# # Fig 6.5 · Hard sessions: laser-on against laser-off trials
#
# **Shows.** The daily Hard-A / Hard-B alternation of the opto cohort, the laser at PPC on about 30 % of trials. As
# Fig 6.1 A, one row per distribution (A: Hard-A days, B: Hard-B days): per mouse, laser-on − laser-off trials for the
# midpoint μ, the slope σ, accuracy and side bias with the 95 % trial-bootstrap interval, the equivalence margin
# shaded; HET mice first, then WT (the light on its own).
#
# **Reads.** The `opto_contrasts` run (`runs.yaml`): each mouse's `contrasts.csv` (kind `within`, unit `trials`) and
# `equivalence.csv` at Hard-A and Hard-B; the group folder's `group_tests.csv` (printed in the checks only).
# Notebook 21 §4.
#
# **Caption notes.** Expected from the repository notes: 4 HET, 3 WT (the smallest p these allow is 0.057); the WT
# light effect has the direction it has on Uniform (μ +0.36 Hard-A, +0.15 Hard-B, against about +0.06 for HET;
# p 0.114). Why these sessions cannot test whether PPC is needed for updating: the criterion followed the
# alternation partly at most (Fig 3.6), so there was little updating to disrupt.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *
from opto_runs import HEADLINE, OPTO_STATS, margins_of

from sound_categorisation.behaviour.contrasts import verdict_counts
from sound_categorisation.plotting.opto import STAT_LABELS, animal_order, genotype_handles, plot_forest

style()
banner()
REBUILD = False                       # True: build data/ again from the run
DATA = data_dir()
HARD = ('Hard-A', 'Hard-B')

# %% [markdown]
# ## Build: the Hard laser-trial contrasts, their verdicts and the genotype tests

# %%
if needs_build(DATA, REBUILD):
    from opto_runs import condition, opto_run, read_opto

    def hard(table, **match):
        return pd.concat([condition(table, distribution=d, **match) for d in HARD], ignore_index=True)

    cohort, run = opto_run('opto_contrasts')
    T = read_opto(run)
    write_tables(DATA, within=hard(T['contrasts'], kind='within', unit='trials', stat=list(OPTO_STATS)),
                 equivalence=hard(T['equivalence'], stat=list(OPTO_STATS)),
                 tests=hard(T['group_tests'], kind='within', stat=list(OPTO_STATS)))
    write_meta(DATA, {'opto contrasts': run}, cohort=cohort, condition='Hard-A and Hard-B, PPC, laser trials: within, trials')

# %% [markdown]
# ## Checks: the mice per distribution, the verdict counts, the genotype medians and tests

# %%
WITHIN, EQUIVALENCE = read_table(DATA, 'within'), read_table(DATA, 'equivalence')
TESTS = read_table(DATA, 'tests', required=False)
MARGINS = margins_of(EQUIVALENCE)
GENOTYPES = WITHIN.groupby('animal')['genotype'].first().to_dict()
ORDER = {d: animal_order(WITHIN[WITHIN.distribution == d]) for d in HARD if (WITHIN.distribution == d).any()}
for d, order in ORDER.items():
    print(f'{d}: {len(order)} mice, {order}')
display(WITHIN[WITHIN.stat.isin(HEADLINE)].pivot_table(index=['distribution', 'genotype', 'animal'],
                                                       columns='stat', values='diff').round(3))
display(verdict_counts(EQUIVALENCE, by=('distribution', 'genotype', 'stat')).set_index(['distribution', 'genotype', 'stat']))
display(WITHIN.groupby(['distribution', 'stat', 'genotype'])['diff'].median().unstack().round(3))
if TESTS is not None and len(TESTS):
    display(TESTS[['distribution', 'stat', 'n_a', 'n_b', 'median_a', 'median_b', 'p', 'min_p']]
            .sort_values(['distribution', 'stat']).round(3))

# %% [markdown]
# ## Figure

# %%
rows = {d: len(o) for d, o in ORDER.items()}
height = 1.2 + 0.17 * sum(rows.values()) + 0.45 * len(rows)       # inches: legend, titles and labels, a row per mouse
fig = plt.figure(figsize=(WIDTH, height))
grid = fig.add_gridspec(len(rows), len(HEADLINE), height_ratios=list(rows.values()), hspace=0.75, wspace=0.15,
                        left=0.16, right=0.97, top=1 - 0.45 / height, bottom=0.45 / height)
for r, (dist, order) in enumerate(ORDER.items()):
    d = WITHIN[WITHIN.distribution == dist]
    for k, stat in enumerate(HEADLINE):
        ax = fig.add_subplot(grid[r, k])
        plot_forest(d[d.stat == stat], order, margin=MARGINS.get(stat), labels=k == 0, genotypes=GENOTYPES, ax=ax)
        ax.set_title(f'{dist}: {STAT_LABELS[stat]}' if k == 0 else STAT_LABELS[stat], loc='left' if k == 0 else 'center')
        ax.set_xlabel('laser-on − laser-off')
        if k == 0:
            letter(ax, 'AB'[r], x=-0.75)
fig.legend(handles=genotype_handles(), loc='upper right', ncol=2, frameon=False, bbox_to_anchor=(0.97, 1.0))
shrink(fig)

# %%
save(fig, 'fig6_5')
plt.show()
