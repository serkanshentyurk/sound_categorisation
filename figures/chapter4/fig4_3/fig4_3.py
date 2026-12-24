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
# # Fig 4.3 · Is the pooled network calibrated?
#
# **Shows.** Simulation-based calibration (Talts et al. 2018) of the pooled network, the one that votes: for 1,000
# prior draws per model, simulated as an animal's full data (5 sessions), the rank of the true value among 1,000
# posterior samples. A–B (BE, SC), per parameter: the ECDF of the fractional ranks minus the uniform CDF, with the
# 95 % simultaneous band (Säilynoja et al. 2022), and the KS test's p; inside the band is calibrated, above zero in the
# middle too wide, below too narrow, a tilt biased. C–D (BE, SC): the empirical coverage of the central 50, 80, 90 and
# 95 % posterior intervals against nominal, with the range a calibrated network gives at this many draws (grey).
#
# **Reads.** The validation run's `tables/` (`runs.yaml`: `validation`): `sbc_ecdf.csv`, `coverage.csv`,
# `sbc_summary.csv`, which `sc-sbi-sbc` and then `sc-validation-tables` write (the tables need no torch).
#
# **Caption notes.** `SESSIONS = 5` draws an animal's full data, as the reported parameter estimates use; 2 and 3 are
# the halves the model comparison conditions on (their KS p-values and 90 % coverage are in the checks below). The
# single-session network, which does not vote, is in the checks only.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *
from model_runs import *

from sound_categorisation.plotting._style import PARAM_COLOURS, PARAM_LABELS
from sound_categorisation.plotting.sbi_validation import plot_coverage, plot_sbc_ecdf_diff

style()
banner()
REBUILD = False                       # True: build data/ again from the runs
DATA = data_dir()
REP = 'pooled'                        # the network that votes
SESSIONS = 5                          # an animal's full data; 2 or 3: the halves the comparison conditions on
MODELS = ('BE', 'SC')

# %% [markdown]
# ## Build: the calibration tables of the validation run

# %%
if needs_build(DATA, REBUILD):
    run = validation_run()
    t = read_validation(run, 'sbc_ecdf', 'coverage', 'sbc_summary')
    write_tables(DATA, ecdf=t['sbc_ecdf'], coverage=t['coverage'], summary=t['sbc_summary'])
    write_meta(DATA, {'SBI validation': run})

# %% [markdown]
# ## Checks: KS p-values and 90 % coverage of every network and session count

# %%
ECDF, COVERAGE, SUMMARY = read_table(DATA, 'ecdf'), read_table(DATA, 'coverage'), read_table(DATA, 'summary')
ks = SUMMARY.pivot_table(index=['rep', 'model', 'n_sessions'], columns='param', values='ks_p', sort=False)
display(ks.round(3))
print(f'KS p below 0.05: {int((ks < 0.05).sum().sum())} of {int(ks.notna().sum().sum())} tests')
ninety = COVERAGE[COVERAGE['nominal'] == 0.9]
display(ninety.pivot_table(index=['rep', 'model', 'param'], columns='n_sessions', values='empirical', sort=False)
        .round(3))
print('median 90 % coverage, pooled at', SESSIONS, 'sessions:',
      round(float(ninety.loc[(ninety['rep'] == REP) & (ninety['n_sessions'] == SESSIONS), 'empirical'].median()), 3))
display(SUMMARY.groupby(['rep', 'model', 'n_sessions'])[['n_used', 'n_skipped', 'acceptance_median']].first())


def rows(table, **kw):
    for k, v in kw.items():
        table = table[table[k] == v]
    return table


# %% [markdown]
# ## Figure

# %%
params = {m: list(dict.fromkeys(rows(ECDF, rep=REP, model=m)['param'])) for m in MODELS}
n = max(len(v) for v in params.values())
fig = plt.figure(figsize=(WIDTH, 4.6))
outer = fig.add_gridspec(2, 1, height_ratios=[2, 1.15], hspace=0.45)
top = outer[0].subgridspec(len(MODELS), n, hspace=0.75, wspace=0.45)
for i, m in enumerate(MODELS):
    for k, p in enumerate(params[m]):
        ax = fig.add_subplot(top[i, k])
        plot_sbc_ecdf_diff(rows(ECDF, rep=REP, model=m, n_sessions=SESSIONS, param=p), ax=ax)
        ax.lines[0].set_color(PARAM_COLOURS.get(p, 'black'))
        ax.set_title(f'{m}: {PARAM_LABELS.get(p, p)}')
        ks_p = rows(SUMMARY, rep=REP, model=m, n_sessions=SESSIONS, param=p)['ks_p']
        if len(ks_p):
            ax.text(0.97, 0.95, f'KS p = {ks_p.iloc[0]:.2f}', transform=ax.transAxes, ha='right', va='top',
                    fontsize=5.5)
        if k:
            ax.set_ylabel('')
        if i == 0:
            ax.set_xlabel('')
        if k == 0:
            letter(ax, 'AB'[i], x=-0.62)        # left of the y label, which is taller than the panel
bottom = outer[1].subgridspec(1, 4, width_ratios=[1, 0.8, 1, 0.8], wspace=0.35)   # C's legend clear of D's ticks
for i, m in enumerate(MODELS):
    ax = fig.add_subplot(bottom[0, 2 * i])
    plot_coverage(rows(COVERAGE, rep=REP, model=m, n_sessions=SESSIONS), ax=ax)
    for line in ax.lines:
        if line.get_label() in PARAM_COLOURS:
            line.set_color(PARAM_COLOURS[line.get_label()])
            line.set_label(PARAM_LABELS.get(line.get_label(), line.get_label()))
    ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(1.02, 1.0))
    ax.set_title(f'{m}: coverage')
    if i:
        ax.set_ylabel('')
    letter(ax, 'CD'[i], x=-0.3)
shrink(fig)

# %%
save(fig, 'fig4_3')
plt.show()
