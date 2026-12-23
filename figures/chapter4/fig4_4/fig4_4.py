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
# # Fig 4.4 · What the fits recover: parameters and models
#
# **Shows.** A–B (BE, SC): parameter recovery by the pooled network, from the calibration draws (Fig 4.3): each
# draw's posterior median against its true value, with the 5–95 % interval (300 of the 1,000 draws drawn; R² over all
# of them). Parameters drawn uniformly in the logarithm are shown in it (ln). The axes span the draws, not the whole
# prior: a draw is kept only when every simulated session is at least 70 % correct, the network's accuracy rule, so
# BE's noisier draws are missing and its perceptual noise covers part of the prior only. C–E: model recovery on the
# synthetic cohort (100 BE and 100 SC mice, each copying a real mouse's sessions, run through exactly the real
# procedure): each voter's significant call (p < 0.05; else no call) and the consensus (one significant vote at least,
# a majority of them), against the true model.
#
# **Reads.** The validation run's `tables/` (`runs.yaml`: `validation`): `recovery_draws.csv`, `recovery.csv`,
# `assignments_rule1.csv`, `call_summary.csv`, which `sc-validation-tables` writes.
#
# **Caption notes.** BE draws with high perceptual noise fail the accuracy rule, so none appear (A, first panel). The
# p-values behind the calls cover simulation noise on a fixed split, so these matrices are the operating characteristic
# to quote beside every real call. The single-session network, which does not vote, and the two-vote rule are in the
# checks only.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *
from model_runs import *

from sound_categorisation.inference.validation import ALPHA, METHOD_NAMES, VOTERS
from sound_categorisation.plotting._style import PARAM_LABELS
from sound_categorisation.plotting.cv import plot_confusion
from sound_categorisation.plotting.sbi_validation import plot_recovery_scatter

style()
banner()
REBUILD = False                       # True: build data/ again from the runs
DATA = data_dir()
REP = 'pooled'                        # the network that votes
SESSIONS = 5                          # an animal's full data, as Fig 4.3
MODELS = ('BE', 'SC')

# %% [markdown]
# ## Build: the recovery and model-recovery tables of the validation run

# %%
if needs_build(DATA, REBUILD):
    run = validation_run()
    t = read_validation(run, 'recovery_draws', 'recovery', 'assignments_rule1', 'call_summary')
    draws = t['recovery_draws']
    write_tables(DATA, draws=draws[draws['rep'] == REP], recovery=t['recovery'], calls=t['assignments_rule1'],
                 call_summary=t['call_summary'])
    write_meta(DATA, {'SBI validation': run})

# %% [markdown]
# ## Checks: recovery per parameter, each voter's and the consensus' rates

# %%
DRAWS, RECOVERY = read_table(DATA, 'draws'), read_table(DATA, 'recovery')
CALLS, SUMMARY = read_table(DATA, 'calls'), read_table(DATA, 'call_summary')
display(RECOVERY.set_index(['rep', 'model', 'n_sessions', 'param'])[
    ['scale', 'rmse_rel', 'bias_rel', 'r2', 'contraction_median', 'abs_z_median']].round(3))
display(SUMMARY.set_index(['rule', 'voter', 'true_model'])[
    ['n', 'correct_frac', 'correct_lo', 'correct_hi', 'wrong_frac', 'wrong_lo', 'wrong_hi', 'no_call_frac']].round(3))
called = CALLS[CALLS['Consensus'].isin(MODELS)]
print(f"consensus: right for {int((called['Consensus'] == called['true_model']).sum())} of {len(called)} calls "
      f"({len(CALLS)} synthetic mice)")


def rows(table, **kw):
    for k, v in kw.items():
        table = table[table[k] == v]
    return table


def draw_limits(d, pad=0.05):
    """A recovery panel's range: the draws' true values and posterior medians, padded, within the prior."""
    lo = min(d['truth'].min(), d['median'].min())
    hi = max(d['truth'].max(), d['median'].max())
    margin = pad * (hi - lo)
    return max(lo - margin, d['prior_lo'].iloc[0]), min(hi + margin, d['prior_hi'].iloc[0])


def significant(table, voter):
    """A voter's call where its test is significant, else 'no call'."""
    return table.assign(call=np.where(table[f'{voter}_p'] < ALPHA, table[voter], 'no call'))


# %% [markdown]
# ## Figure

# %%
params = {m: list(dict.fromkeys(rows(DRAWS, model=m)['param'])) for m in MODELS}
n = max(len(v) for v in params.values())
fig = plt.figure(figsize=(WIDTH, 5.6))
outer = fig.add_gridspec(2, 1, height_ratios=[2, 0.9], hspace=0.3)
top = outer[0].subgridspec(len(MODELS), n, hspace=0.6, wspace=0.55)
for i, m in enumerate(MODELS):
    for k, p in enumerate(params[m]):
        ax = fig.add_subplot(top[i, k])
        d = rows(DRAWS, model=m, n_sessions=SESSIONS, param=p)
        plot_recovery_scatter(d, ax=ax)
        lo, hi = draw_limits(d)                 # all the draws, not only the 300 drawn
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        log = d['scale'].iloc[0] == 'log' if 'scale' in d and len(d) else False
        name = PARAM_LABELS.get(p, p) + (' (ln)' if log else '')
        ax.set_title(f'{m}: {name}')
        ax.set_xlabel('true value')
        ax.set_ylabel('posterior median' if k == 0 else '')
        r2 = rows(RECOVERY, rep=REP, model=m, n_sessions=SESSIONS, param=p)['r2']
        if len(r2):
            ax.text(0.04, 0.96, f'R² = {r2.iloc[0]:.2f}', transform=ax.transAxes, ha='left', va='top', fontsize=5.5)
        ax.set_box_aspect(1)
        if k == 0:
            letter(ax, 'AB'[i], x=-0.5)
bottom = outer[1].subgridspec(1, 3, wspace=0.75)
panels = [(METHOD_NAMES.get(v, v), significant(CALLS, v), 'call') for v in VOTERS if f'{v}_p' in CALLS]
panels.append(('consensus', CALLS, 'Consensus'))
for k, (name, table, column) in enumerate(panels):
    ax = fig.add_subplot(bottom[0, k])
    plot_confusion(table, ax=ax, call_col=column)
    ax.set_title(f"{name}\n{ax.get_title().replace('Model ID: ', '')}")
    ax.set_xlabel('call')
    ax.set_ylabel('')
    letter(ax, 'CDE'[k], x=-0.35)
shrink(fig)

# %%
save(fig, 'fig4_4')
plt.show()
