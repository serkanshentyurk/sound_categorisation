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
# # Fig 3.3 · The bias check on the Hard sessions
#
# **Shows.** One row per mouse, one cell per Hard session in order, coloured by the criterion fitted with the mouse's
# expert shape (`pse_fixed`, clipped to ±1, the stimulus range); a dot marks a session the check flags; a mouse the
# check calls biased is named so, and every report and figure leaves it out. A: blocks of days (behaviour1); a black
# tick marks each change of distribution. B: daily alternation (opto1), laser and masking days alike.
#
# **Reads.** The `switch_adaptation` runs of both cohorts (`runs.yaml`): `switches/bias.csv`, `switches/animals.csv`.
#
# **Caption notes.** The rule is `adaptation.BiasRule`. Real runs: blocks 9 mice, biased SS01, SS08, SS11, SS13;
# daily 7 mice, biased SS16 (the checks print the lists).

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *
from matplotlib.cm import ScalarMappable

from sound_categorisation.plotting.switches import BIAS_CMAP, BIAS_NORM, plot_bias_grid

style()
banner()
REBUILD = False                       # True: build data/ again from the runs
DATA = data_dir()
DESIGNS = {'blocked': 'blocks of days', 'daily': 'daily alternation'}

# %% [markdown]
# ## Build: both cohorts' bias tables, each mouse's design

# %%
if needs_build(DATA, REBUILD):
    from behaviour_runs import design_of, read_switches, switch_runs

    runs = switch_runs()
    T = read_switches(runs, ('bias', 'animals'))
    bias = T['bias'].assign(design=T['bias']['animal'].map(design_of(T['animals'])))
    write_tables(DATA, bias=bias)
    write_meta(DATA, {f'switch adaptation, {c}': r for c, r in runs.items()})

# %% [markdown]
# ## Checks: mice, sessions, flags

# %%
BIAS = read_table(DATA, 'bias')
flag = BIAS['flagged'].astype(str).str.lower().isin(['true', '1', '1.0'])
biased = BIAS['biased_animal'].astype(str).str.lower().isin(['true', '1', '1.0'])
display(BIAS.assign(flagged=flag).groupby(['design', 'animal']).agg(
    sessions=('order', 'size'), flagged=('flagged', 'sum'), biased=('biased_animal', 'first'),
    median_pse=('pse_fixed', 'median')).round(3))
for design, d in BIAS.groupby('design'):
    print(f"{design}: {d['animal'].nunique()} mice, {len(d)} Hard sessions; biased: "
          f"{sorted(set(d.loc[biased[d.index], 'animal'])) or 'none'}")

# %% [markdown]
# ## Figure

# %%
present = [d for d in DESIGNS if d in set(BIAS['design'])]
rows = [BIAS.loc[BIAS['design'] == d, 'animal'].nunique() for d in present]
fig = plt.figure(figsize=(WIDTH, 0.13 * sum(rows) + 1.1))
grid = fig.add_gridspec(len(present), 2, height_ratios=rows, width_ratios=[1, 0.02], hspace=0.7, wspace=0.03,
                        left=0.14, right=0.91, bottom=0.12, top=0.94)
for i, design in enumerate(present):
    ax = fig.add_subplot(grid[i, 0])
    plot_bias_grid(BIAS[BIAS['design'] == design], ax=ax)
    ax.set_title(DESIGNS[design], loc='left')
    if i < len(present) - 1:
        ax.set_xlabel('')
    letter(ax, 'AB'[i], x=-0.13)
bar = fig.colorbar(ScalarMappable(norm=BIAS_NORM, cmap=BIAS_CMAP), cax=fig.add_subplot(grid[:, 1]),
                   label='criterion (expert shape)')
bar.set_ticks([-1, -0.5, 0, 0.5, 1], labels=['\u22121', '\u22120.5', '0', '0.5', '1'])
shrink(fig)

# %%
save(fig, 'fig3_3')
plt.show()
