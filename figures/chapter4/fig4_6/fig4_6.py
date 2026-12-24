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
# # Fig 4.6 · Predicting the Hard phases from the Uniform fits
#
# **Shows.** Each mouse's fitted BE and SC (200 draws of its pooled-SBI posterior) run from its fitted Uniform
# sessions straight through its Hard sessions on its own stimuli, measured as the switch report measures the mouse.
# Black: the mouse; colour: each model's median over the draws, bar 10–90 %. Blocks (behaviour1): A each block's PSE;
# B each block's share of the normative shift; C each mouse's mean block PSE of Hard-A minus Hard-B. Daily
# alternation (opto1): convergence over trials 100–300 on D masking days and E laser days (the model learning on laser
# trials).
#
# **Reads.** The `hard_predictions` runs of both cohorts (`runs.yaml`): `scores.csv`, `totals.csv`.
#
# **Caption notes.** Every panel shows the mice the bias check keeps (`KEEP_FLAGGED = False`): five blocked and six
# daily mice on the real runs; the flagged mice are in the run's tables. The models have no overnight change. CRPS sums
# (lower is better) are in the checks below.

# %%
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *

from sound_categorisation.plotting.hard_predictions import plot_readout

style()
banner()
REBUILD = False                       # True: build data/ again from the runs
DATA = data_dir()
KEEP_FLAGGED = False                  # True: the mice the bias check flags, too (labelled 'flagged')
PANELS = {('pse_block', None): 'blocks: PSE', ('block_convergence', None): 'blocks: share of the normative shift',
          ('hard_a_minus_hard_b', None): 'blocks: Hard-A \u2212 Hard-B',
          ('convergence_100_300', 'masking day'): 'daily: masking days',
          ('convergence_100_300', 'laser day'): 'daily: laser days'}

# %% [markdown]
# ## Build: both cohorts' scores and totals

# %%
if needs_build(DATA, REBUILD):
    runs = {f'hard predictions, {c}': find_run('hard_predictions', c, r) for c, r in RUNS['hard_predictions'].items()}
    scores = pd.concat([drop_excluded(pd.read_csv(r / 'scores.csv'), 'animal', f'{r.name} scores', pooled=True)
                        for r in runs.values()], ignore_index=True)
    totals = pd.concat([drop_excluded(pd.read_csv(r / 'totals.csv'), 'animal', f'{r.name} totals', pooled=True)
                        for r in runs.values()], ignore_index=True)
    wanted = scores['readout'].isin({r for r, _ in PANELS})
    write_tables(DATA, scores=scores[wanted], totals=totals)
    write_meta(DATA, runs)

# %% [markdown]
# ## Checks: CRPS per model, the mice kept

# %%
SCORES, TOTALS = read_table(DATA, 'scores'), read_table(DATA, 'totals')
SCORES['kind'], TOTALS['kind'] = SCORES['kind'].fillna(''), TOTALS['kind'].fillna('')
display(TOTALS.pivot_table(index=['design', 'readout', 'kind', 'group'], columns=['model', 'laser_learning'],
                           values='crps_sum').round(3))
for design, mice in SCORES.groupby('design'):
    print(f'{design} mice:', {g: sorted(m['animal'].unique()) for g, m in mice.groupby('group')})
if not KEEP_FLAGGED:
    SCORES = SCORES[SCORES['group'] == 'kept']

# %% [markdown]
# ## Figure

# %%
def panel_rows(readout, kind):
    """The scores one panel draws (a kind of day only for the daily readout)."""
    d = SCORES[SCORES['readout'] == readout]
    return d if kind is None else d[d['kind'] == kind]


present = [p for p in PANELS if len(panel_rows(*p))]
rows = {p: len(panel_rows(*p).drop_duplicates(['animal', 'switch_idx'])) for p in present}
tall = [p for p in present if p[0] in ('pse_block', 'block_convergence')]
short = [p for p in present if p not in tall]
heights = [max([rows[p] for p in tall], default=1), max([rows[p] for p in short], default=1)]
fig = plt.figure(figsize=(WIDTH, 0.12 * sum(heights) + 2.4))
outer = fig.add_gridspec(2, 1, height_ratios=heights, hspace=0.6, left=0.22, right=0.95, top=0.86)
axes = ([fig.add_subplot(outer[0].subgridspec(1, 2, wspace=1.1)[0, i]) for i in range(len(tall))]
        + [fig.add_subplot(outer[1].subgridspec(1, 3, wspace=1.1)[0, i]) for i in range(len(short))])
for n, (ax, p) in enumerate(zip(axes, tall + short)):
    plot_readout(SCORES, p[0], kind=p[1], ax=ax)
    ax.set_xlabel(textwrap.fill(ax.get_xlabel(), 24))              # the daily labels overhang the right edge
    ax.tick_params(axis='y', labelsize=6)
    ax.set_title(PANELS[p])
    if n == 0:
        fig.legend(*legend_handles(ax), frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.0))
    ax.get_legend().remove()
    letter(ax, 'ABCDE'[n], x=-0.65 if p in tall else -0.4)
shrink(fig)

# %%
save(fig, 'fig4_6')
plt.show()
