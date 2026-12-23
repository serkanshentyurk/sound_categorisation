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
# # Fig 6.1 · Silencing PPC in expert mice: laser-on against laser-off trials
#
# **Shows.** Expert Uniform sessions with the laser at PPC on about 30 % of trials, randomised trial by trial. A: per
# mouse, laser-on − laser-off trials for the midpoint μ, the slope σ, accuracy and side bias, with the 95 %
# trial-bootstrap interval; shaded, the equivalence margin set in advance (μ and σ ±0.10, the rest ±0.05). HET mice
# (PPC silenced) first; the WT mice have no opsin and get the same light, so their rows are what the light does on
# its own. B: the HET mice's verdicts for every statistic with a margin: within margin (the whole interval inside
# it), unclear (neither inside it nor clear of 0), effect (clear of 0 and not inside).
#
# **Reads.** The `opto_contrasts` run (`runs.yaml`): each mouse's `contrasts.csv` (kind `within`, unit `trials`) and
# `equivalence.csv`; the group folder's `group_tests.csv` (WT against HET, printed in the checks only). Notebook 20
# §2 and §4b.
#
# **Caption notes.** Expected from the 19 November run (repository notes): 5 HET, 4 WT; HET medians near 0 (μ
# +0.006, accuracy +0.003); within margin in 2 of 5 HET for μ, accuracy, easy accuracy and the lapses, unclear in
# all 5 for hard accuracy and the history measures; side bias moves on laser trials in 4 of 5 HET (median −0.05),
# the same direction as the WT light effect (−0.12, 4 of 4). WT μ +0.19 against HET +0.01 (p 0.016, the smallest
# p 4 against 5 mice allow): Fig 6.3. The μ margin (0.10) is larger than the normative Uniform-to-Hard shift
# (about 0.08), so an effect as large as the whole learnt shift would still pass as within margin.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *
from opto_runs import HEADLINE, OPTO_STATS, margins_of

from sound_categorisation.behaviour.contrasts import verdict_counts
from sound_categorisation.plotting.opto import STAT_LABELS, animal_order, genotype_handles, plot_forest, plot_verdict_counts

style()
banner()
REBUILD = False                       # True: build data/ again from the run
DATA = data_dir()

# %% [markdown]
# ## Build: the Uniform laser-trial contrasts, their verdicts and the genotype tests

# %%
if needs_build(DATA, REBUILD):
    from opto_runs import condition, opto_run, read_opto

    cohort, run = opto_run('opto_contrasts')
    T = read_opto(run)
    write_tables(DATA, within=condition(T['contrasts'], kind='within', unit='trials', stat=list(OPTO_STATS)),
                 equivalence=condition(T['equivalence'], stat=list(OPTO_STATS)),
                 tests=condition(T['group_tests'], kind='within', stat=list(OPTO_STATS)))
    write_meta(DATA, {'opto contrasts': run}, cohort=cohort, condition='Uniform, PPC, laser trials: within, trials unit')

# %% [markdown]
# ## Checks: the mice, each one's differences, the verdict counts, the genotype medians and tests

# %%
WITHIN, EQUIVALENCE = read_table(DATA, 'within'), read_table(DATA, 'equivalence')
TESTS = read_table(DATA, 'tests', required=False)
ORDER = animal_order(WITHIN)
GENOTYPES = WITHIN.groupby('animal')['genotype'].first().to_dict()
MARGINS = margins_of(EQUIVALENCE)
HET = [a for a in ORDER if (WITHIN.loc[WITHIN.animal == a, 'genotype'] == 'het').any()]
WT = [a for a in ORDER if a not in HET]
print(f'{len(HET)} HET: {HET}; {len(WT)} WT: {WT}')
print('margins:', MARGINS)
display(WITHIN.pivot_table(index=['genotype', 'animal'], columns='stat', values='diff')
        .reindex(columns=list(OPTO_STATS)).round(3))
COUNTS = {g: verdict_counts(EQUIVALENCE[EQUIVALENCE.genotype == g]).set_index('stat')
          .reindex(list(OPTO_STATS), fill_value=0).reset_index() for g in ('het', 'wt')}
for g, c in COUNTS.items():
    print(f'{g.upper()} verdicts:')
    display(c)
display(WITHIN.groupby(['stat', 'genotype'])['diff'].median().unstack().reindex(list(OPTO_STATS)).round(3))
if TESTS is not None and len(TESTS):
    display(TESTS[['stat', 'group_a', 'group_b', 'n_a', 'n_b', 'median_a', 'median_b', 'p', 'min_p']].round(3))

# %% [markdown]
# ## Figure

# %%
fig = plt.figure(figsize=(WIDTH, 4.1))
outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.1], hspace=0.5, left=0.16, right=0.97, top=0.9, bottom=0.07)
top = outer[0].subgridspec(1, len(HEADLINE), wspace=0.15)
axes = [fig.add_subplot(top[0, k]) for k in range(len(HEADLINE))]
for k, (ax, stat) in enumerate(zip(axes, HEADLINE)):
    plot_forest(WITHIN[WITHIN.stat == stat], ORDER, margin=MARGINS.get(stat), labels=k == 0, genotypes=GENOTYPES,
                ax=ax)
    ax.set_title(STAT_LABELS[stat])
    ax.set_xlabel('laser-on − laser-off')
letter(axes[0], 'A', x=-0.75)
fig.legend(handles=genotype_handles(), loc='upper right', ncol=2, frameon=False, bbox_to_anchor=(0.97, 1.0))
ax = fig.add_subplot(outer[1].subgridspec(1, 2, width_ratios=[1.0, 0.75])[0, 0])
plot_verdict_counts(COUNTS['het'], ax=ax)
ax.set_xlabel('HET mice')
ax.set_title(f'HET mice (n = {len(HET)}): every statistic with a margin', loc='left')
letter(ax, 'B', x=-0.31)
shrink(fig)

# %%
save(fig, 'fig6_1')
plt.show()
