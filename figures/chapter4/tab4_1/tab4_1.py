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
# # Table 4.1 · Each mouse's errors, p-values and call, a table per split
#
# **Shows.** For each mouse, each method's mean held-out update-matrix error of BE and of SC (×10⁻³), the p-value of
# their paired test, and the consensus call (LaTeX, booktabs; `\usepackage{booktabs}` in the preamble). Fig 4.5 draws
# the same calls. A table per split: both splits in one table (38 rows) are taller than the page.
#
# **Reads.** Both splits' model-identification runs' consensus (`runs.yaml`). **Writes** `tab4_1.tex` (split 1) and
# `tab4_1_split2.tex` (split 2, its caption refers to split 1's): in Overleaf, `\input{tab4_1}` where a table goes.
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
CAPTIONS = {
    'session': (r'\textbf{The call of each mouse, split 1.} The models were fitted to one half of the sessions and '
                r"tested on the other half, and the reverse. For grid search and SBI (``Pooled SBI''), the columns BE "
                r'and SC give the mean error of the update matrix in the sessions held out ($\times 10^{-3}$), and $p$ '
                r'is from a paired Wilcoxon test over the 16 or 64 repeats. The lower error is bold where $p < 0.05$, '
                r'which counts as a vote. Call: BE or SC if at least one method voted and the other did not disagree. '
                r'Unclear: no vote.'
                + (r' $^\dagger$: a vote against the call.' if contested else '')
                + r' The $p$-values cover the noise of the simulations, not the choice of the sessions.'),
    'last': (r'\textbf{The call of each mouse, split 2.} As Table~\ref{tab:calls}, but the models were fitted to all '
             r'sessions except the last and tested on the last one. Tied: the two methods voted for different models.')}
for s, name, label in (('session', 'tab4_1', 'tab:calls'), ('last', 'tab4_1_split2', 'tab:calls_split2')):
    tex = calls_latex({SPLITS[s]: CALLS[s]}, label_header=None, caption=CAPTIONS[s], label=label,
                      call_names=CALL_NAMES)
    save_tex(tex, name)
print('\n'.join(tex.splitlines()[:12]))
