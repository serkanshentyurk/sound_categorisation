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
# # Fig 6.3 · The light itself: WT mice, and the ALM sessions
#
# **Shows.** Expert Uniform, light-on − light-off trials on every session set that carries light: PPC laser sessions,
# PPC masking sessions (blue light, no laser; their flagged trials against the rest), and laser at ALM, unilateral and
# bilateral. A: the change in the signal-detection criterion c (positive: towards A); B: the change in sensitivity d′.
# One dot per mouse with its 95 % trial-bootstrap interval, WT left and HET right in each set; bar: the genotype's
# median. A WT mouse has no opsin, so every WT dot is what the light (and anything that comes with it) does; a HET dot
# at PPC adds the silencing, and at ALM the silencing of ALM. C: the WT mice on PPC laser sessions, P(choice B)
# light-on − light-off per stimulus bin (8 bins of equal trial counts), one line per mouse and their mean: a criterion
# shift moves every bin by about the same amount.
#
# **Reads.** The `light_artefact` run (`runs.yaml`), Uniform: each mouse's `light_contrasts.csv` and
# `choice_by_bin.csv`, and the group folder's `group_tests.csv` (WT against HET per set, printed in the checks).
# Notebook 20 §3.
#
# **Caption notes.** The comparison of the WT shift at PPC with the WT shift at ALM is descriptive (4 WT mice):
# the run's `site_dod` is masking sessions − ALM, not PPC laser − ALM, so it does not test whether the shift needs
# laser light at PPC; the checks print it for reference only. Expected from the repository notes: the WT shift at
# PPC (μ +0.19 in the opto-contrasts run, all four WT above all five HET), a criterion of about 0.04 at ALM; masking
# sessions do not reproduce it; the HET criterion moves a lot at ALM (medians 0.94 unilateral, 1.16 bilateral), so
# silencing itself works in these mice, at ALM at least. The run predates the bin-centre fix of 11 December (`centre` was the
# equal-width centre); on Uniform the two nearly coincide.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *
from opto_runs import LIGHT_SETS

from sound_categorisation.plotting.opto import GENOTYPE_COLOURS, genotype_handles, plot_bin_shift, plot_set_dots

style()
banner()
REBUILD = False                       # True: build data/ again from the run
DATA = data_dir()
STATS = ('criterion', 'dprime', 'mu', 'side_bias')

# %% [markdown]
# ## Build: the light contrasts per set, P(B) per stimulus bin, the genotype tests

# %%
if needs_build(DATA, REBUILD):
    from opto_runs import opto_run, read_light

    cohort, run = opto_run('light_artefact')
    T = read_light(run, 'Uniform')
    contrasts = T['light_contrasts']
    write_tables(DATA, light=contrasts[contrasts['stat'].isin(STATS)], bins=T['choice_by_bin'],
                 tests=T['group_tests'])
    write_meta(DATA, {'light artefact': run}, cohort=cohort, distribution='Uniform')

# %% [markdown]
# ## Checks: the mice per set, the medians, the genotype tests, the site interaction, the bins

# %%
LIGHT, BINS = read_table(DATA, 'light'), read_table(DATA, 'bins')
TESTS = read_table(DATA, 'tests', required=False)
SETS = [s for s in LIGHT_SETS if s in set(LIGHT['kind'])]
TRIALS = LIGHT[LIGHT['unit'] == 'trials']
print('mice per set:')
display(TRIALS.drop_duplicates(['animal', 'kind']).groupby(['kind', 'genotype'])['animal'].agg(['count', list]))
display(TRIALS[TRIALS.kind.isin(SETS)].pivot_table(index=['genotype', 'animal'], columns=['stat', 'kind'],
                                                   values='diff').round(3))
display(TRIALS[TRIALS.kind.isin(SETS)].groupby(['stat', 'kind', 'genotype'])['diff'].median().unstack().round(3))
if TESTS is not None and len(TESTS):
    display(TESTS[TESTS.stat.isin(STATS)][['kind', 'stat', 'n_a', 'n_b', 'median_a', 'median_b', 'p', 'min_p']]
            .sort_values(['stat', 'kind']).round(3))
print("site_dod is masking sessions − ALM (behaviour/light_artefact.py), not PPC laser − ALM: for reference only")
display(TRIALS[TRIALS.kind == 'site_dod'][['animal', 'genotype', 'contrast', 'stat', 'diff', 'ci_lo', 'ci_hi']].round(3))
WT_BINS = BINS[(BINS['set'] == 'ppc_opto') & (BINS['genotype'] == 'wt')]
display(WT_BINS.groupby('bin')[['centre', 'diff']].mean().round(3).T)

# %% [markdown]
# ## Figure

# %%
fig = plt.figure(figsize=(WIDTH, 4.0))
grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.9], hspace=0.6, wspace=0.3, left=0.105, right=0.97, top=0.9,
                        bottom=0.1)
for col, (stat, label) in enumerate((('criterion', 'Δ criterion c'), ('dprime', 'Δ d′'))):
    ax = fig.add_subplot(grid[0, col])
    plot_set_dots(TRIALS[TRIALS['stat'] == stat], SETS, ax=ax)
    ax.set_ylabel(f'{label}, light-on − off')
    letter(ax, 'AB'[col], x=-0.17)
ax = fig.add_subplot(grid[1, 0])
plot_bin_shift(WT_BINS, colour=GENOTYPE_COLOURS['wt'], ax=ax)
ax.set_title('WT mice, PPC laser sessions', loc='left')
ax.legend(frameon=False, fontsize=6, loc='best')
letter(ax, 'C', x=-0.17)
fig.legend(handles=genotype_handles(), loc='upper right', ncol=2, frameon=False, bbox_to_anchor=(0.97, 1.0))
shrink(fig)

# %%
save(fig, 'fig6_3')
plt.show()
