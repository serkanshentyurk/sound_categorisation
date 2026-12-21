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
# # Table 4.1 · Each mouse's errors, p-values and call on both splits
#
# **Shows.** For each mouse and split, each method's mean held-out update-matrix error of BE and of SC
# (×10⁻³), the p-value of their paired test, and the consensus call (LaTeX, booktabs; `\usepackage{booktabs}` in the
# preamble). Fig 4.5 draws the same calls.
#
# **Reads.** Both splits' model-identification runs' consensus (`runs.yaml`). **Writes** `tab4_1.tex`: in Overleaf,
# `\input{tab4_1}` where the table goes.
#
# **Caption notes** are in the caption below; 'Split' is 'Tied' in the table, so that it does not read as split 1 or 2.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *
from model_runs import *

from sound_categorisation.inference.validation import calls_latex
from sound_categorisation.plotting._style import CALL_NAMES

banner()
REBUILD = False                       # True: build data/ again from the runs
DATA = data_dir()

# %% [markdown]
# ## Build: both splits' assignments

# %%
if needs_build(DATA, REBUILD):
    runs, tables = {}, {}
    for s in SPLITS:
        runs[f'model identification, {SPLITS[s]}'] = run = model_run(s)
        tables[f'calls_{s}'] = read_calls(run)
    write_tables(DATA, **tables)
    write_meta(DATA, runs)

# %% [markdown]
# ## Checks: the calls side by side

# %%
CALLS = {s: read_table(DATA, f'calls_{s}') for s in SPLITS}
display(pd.concat({SPLITS[s]: c.set_index('id')['Consensus'] for s, c in CALLS.items()}, axis=1))

# %% [markdown]
# ## Table

# %%
contested = any(t['contested'].fillna(False).astype(bool).any() for t in CALLS.values() if 'contested' in t)
caption = (r"Model identification per mouse on split 1 (each mouse's sessions in two contiguous folds) and "
           r"split 2 (its last session held out). For each method, BE's and SC's mean held-out update-matrix "
           r'error ($\times 10^{-3}$) and the $p$-value of '
           r'their paired Wilcoxon test over seeds (grid search) or posterior-resampling repeats (pooled SBI); '
           r'the lower error is bold where $p < 0.05$. Call: the consensus (at least one significant vote, and '
           r'a majority of the significant votes); Tied, as many significant votes each way; Unclear, no '
           r'significant vote' + (r'; $^\dagger$, a significant vote against the call' if contested else '')
           + r'. The $p$-values cover simulation noise, not the choice of sessions.')
tex = calls_latex({'1': CALLS['session'], '2': CALLS['last']}, caption=caption, label='tab:calls',
                  call_names=CALL_NAMES)
save_tex(tex, 'tab4_1')
print('\n'.join(tex.splitlines()[:14]))
