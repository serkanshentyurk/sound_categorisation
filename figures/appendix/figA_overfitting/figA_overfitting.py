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
# # Appendix · Overfitting
#
# **Shows.** As Miller et al.'s Figs A4–A5: round 1's held-back likelihood against the bottleneck strength for the
# one-mouse disRNNs of the mice in `MICE` that `config.yaml` does not leave out (five: SS12 is left out; split 1,
# fold 0), the copies as points, the chosen strengths marked (the mouse's own and the common one). No GRU is drawn: the run's one-mouse GRUs are of the GRU's first design (before
# 15 December), which the GRU-only runs replace, and those train the all-mice network alone. Each mouse's common
# strength was chosen across all the one-mouse networks of the run, SS12's among them (a caption note).
#
# **Reads.** `curves.csv` and `chosen.csv` of the run that trained the one-mouse networks (`one_mouse` in `runs.yaml`:
# split 1, 6 December; the runs after it train the all-mice network alone).

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *
from model_runs import *

from sound_categorisation.disrnn import sweep
from sound_categorisation.plotting import disrnn as plots

style()
banner()
REBUILD = False                       # True: build data/ again from the runs
DATA = data_dir()
MICE = ('SS02', 'SS06', 'SS11', 'SS12', 'SS13', 'SS21')       # drawn, less those config.yaml leaves out (else the
                                                                # first six there are)

# %% [markdown]
# ## Build: the mice's curves, fold 0

# %%
if needs_build(DATA, REBUILD):
    tables, used = disrnn_tables('session', names=('curves', 'chosen'), entry='one_mouse')
    curves, chosen = tables['curves'], tables['chosen']
    present = sorted(set(chosen['network']) - {sweep.ALL})
    if not present:
        raise SystemExit('no one-mouse networks in this run')
    shown = ([m for m in MICE if m in present] or present)[:6]
    write_tables(DATA, curves=curves[curves['network'].isin(shown) & (curves['fold'] == 0)],
                 chosen=chosen[chosen['network'].isin(shown)])
    write_meta(DATA, {'one-mouse networks, split 1': used['disrnn'], 'gru, split 1': used['gru']}, mice=shown)

# %% [markdown]
# ## Checks: each mouse's chosen settings

# %%
CURVES, CHOSEN = read_table(DATA, 'curves'), read_table(DATA, 'chosen')
SHOWN = read_meta(DATA)['mice']
display(CHOSEN[CHOSEN['fold'] == 0].drop(columns='fold', errors='ignore'))

# %% [markdown]
# ## Figure

# %%
fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.7), squeeze=False)
for ax, mouse in zip(axes.ravel(), SHOWN):
    plots.plot_sweep(CURVES, CHOSEN, mouse, fold=0, ax=ax)
for ax in axes.ravel()[len(SHOWN):]:
    ax.set_axis_off()
for ax in axes.ravel()[1:]:
    if ax.get_legend() is not None:
        ax.get_legend().remove()
shrink(fig)
plt.tight_layout()

# %%
save(fig, 'figA_overfitting')
plt.show()
