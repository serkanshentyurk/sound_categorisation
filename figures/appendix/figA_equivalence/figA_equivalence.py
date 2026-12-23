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
# # Appendix · Equivalence per mouse: Uniform and Hard
#
# **Shows.** The laser at PPC, laser-on − laser-off trials, for every mouse (rows; HET first) and every statistic
# with a margin set in advance (columns; μ and σ ±0.10, the rest ±0.05), on expert Uniform sessions and on the Hard-A
# and Hard-B days. Each cell: the difference, coloured by its verdict: within margin (the 95 % trial-bootstrap
# interval inside the margin), unclear (neither inside it nor clear of 0), effect (clear of 0 and not inside).
#
# **Reads.** The `opto_contrasts` run (`runs.yaml`): each mouse's `equivalence.csv`. Notebook 20 §4b.
#
# **Caption notes.** WT mice have no opsin: their cells are what the light does on its own. The intervals are 95 %,
# a little stricter than the usual 90 % equivalence test.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *
from matplotlib.patches import Patch
from opto_runs import OPTO_STATS

from sound_categorisation.behaviour.contrasts import verdict_counts
from sound_categorisation.plotting.opto import VERDICT_COLOURS, animal_order, plot_verdict_grid

style()
banner()
REBUILD = False                       # True: build data/ again from the run
DATA = data_dir()
DISTRIBUTIONS = ('Uniform', 'Hard-A', 'Hard-B')

# %% [markdown]
# ## Build: every mouse's verdicts at the three distributions

# %%
if needs_build(DATA, REBUILD):
    from opto_runs import condition, opto_run, read_opto

    cohort, run = opto_run('opto_contrasts')
    E = read_opto(run)['equivalence']
    write_tables(DATA, equivalence=pd.concat([condition(E, distribution=d, stat=list(OPTO_STATS))
                                              for d in DISTRIBUTIONS], ignore_index=True))
    write_meta(DATA, {'opto contrasts': run}, cohort=cohort, condition='PPC, laser trials: equivalence.csv')

# %% [markdown]
# ## Checks: the counts per distribution and genotype

# %%
EQUIVALENCE = read_table(DATA, 'equivalence')
ORDER = {d: animal_order(EQUIVALENCE[EQUIVALENCE.distribution == d]) for d in DISTRIBUTIONS
         if (EQUIVALENCE.distribution == d).any()}
for d, order in ORDER.items():
    print(f'{d}: {len(order)} mice')
display(verdict_counts(EQUIVALENCE, by=('distribution', 'genotype')).set_index(['distribution', 'genotype']))
print('margins:', EQUIVALENCE.groupby('stat')['margin'].first().to_dict())

# %% [markdown]
# ## Figure

# %%
rows = {d: len(o) for d, o in ORDER.items()}
height = 1.4 + 0.19 * sum(rows.values()) + 0.3 * len(rows)
fig = plt.figure(figsize=(WIDTH, height))
grid = fig.add_gridspec(len(rows), 1, height_ratios=list(rows.values()), hspace=0.35, left=0.17, right=0.98,
                        top=1 - 0.45 / height, bottom=0.85 / height)
for r, (dist, order) in enumerate(ORDER.items()):
    ax = fig.add_subplot(grid[r, 0])
    plot_verdict_grid(EQUIVALENCE[EQUIVALENCE.distribution == dist], order, OPTO_STATS, xlabels=r == len(rows) - 1,
                      ax=ax)
    ax.set_title(dist, loc='left')
shown = [v for v in ('within margin', 'unclear', 'effect', 'no interval') if v in set(EQUIVALENCE['verdict'])]
fig.legend(handles=[Patch(facecolor=VERDICT_COLOURS[v], edgecolor='0.5', lw=0.4, label=v) for v in shown],
           loc='upper right', ncol=len(shown), frameon=False, bbox_to_anchor=(0.98, 1.0))
shrink(fig)

# %%
save(fig, 'figA_equivalence')
plt.show()
