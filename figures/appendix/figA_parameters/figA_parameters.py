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
# # Appendix · Fitted parameters
#
# **Shows.** As the manuscript's Fig S4E: each mouse's fitted BE and SC parameters (its pooled-SBI posterior median,
# split 1), a box per split-1 call with each mouse a point.
#
# **Reads.** The split-1 model-identification run (calls, fits; `runs.yaml`).

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *
from model_runs import *

from sound_categorisation.plotting.cv import plot_parameter

style()
banner()
REBUILD = False                       # True: build data/ again from the runs
DATA = data_dir()
MODELS = ('BE', 'SC')

# %% [markdown]
# ## Build: each mouse's fits and call

# %%
if needs_build(DATA, REBUILD):
    run = model_run('session')
    calls = read_calls(run)[['id', 'Consensus']]
    write_tables(DATA, medians=read_medians(run, calls['id']), calls=calls)
    write_meta(DATA, {'model identification, split 1': run})

# %% [markdown]
# ## Checks: median and range of each parameter

# %%
MEDIANS = read_table(DATA, 'medians')
GROUPS = read_table(DATA, 'calls').set_index('id')['Consensus']
display(MEDIANS.pivot_table(index='param', columns='model', values='value', aggfunc=['median', 'min', 'max'])
        .round(3))

# %% [markdown]
# ## Figure

# %%
params = {m: list(MEDIANS.loc[MEDIANS['model'] == m, 'param'].drop_duplicates()) for m in MODELS}
n = max(len(v) for v in params.values())
fig, axes = plt.subplots(2, n, figsize=(WIDTH, 3.6), squeeze=False)
for i, m in enumerate(MODELS):
    for k, p in enumerate(params[m]):
        plot_parameter(MEDIANS[MEDIANS['model'] == m], p, groups=GROUPS, ax=axes[i, k])
    for ax in axes[i, len(params[m]):]:
        ax.set_axis_off()
    axes[i, 0].set_ylabel('posterior median')
shrink(fig)
plt.tight_layout()

# %%
save(fig, 'figA_parameters')
plt.show()
