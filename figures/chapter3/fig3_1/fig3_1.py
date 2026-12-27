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
# # Fig 3.1 · Expert behaviour on the Uniform distribution
#
# **Shows.** The expert mice on Uniform, the sessions model identification fits (preset `model_id_uniform`, at least
# four sessions; aborted trials dropped). A: each mouse's fitted psychometric curve (thin) and the mean of the curves
# (thick), in the manuscript's Uniform green. B: each mouse's midpoint with its 95 % interval from 1,000 trial
# resamples, sorted; filled = the interval is clear of 0. C: the width (σ) and the two lapse rates, one dot per mouse,
# with the mean over mice and its 95 % t interval.
#
# **Reads.** The snapshot (`load_experiment_any`), the register's cohort (`runs.yaml`: `cohort`). Notebook 10 is the
# same analysis.
#
# **Caption notes.** 18 mice on the real snapshot: SS10, SS17 and SS19 have too few sessions that qualify, and
# `config.yaml` leaves SS12 out (the build prints both). The checks print how many midpoints are positive, with the
# sign test. Each curve is a 4-parameter fit on every trial of the mouse's expert sessions pooled.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *

from sound_categorisation.plotting._style import MANUSCRIPT_COLOURS
from sound_categorisation.plotting.behaviour import plot_curves, plot_dots, plot_midpoints

style()
banner()
REBUILD = False                       # True: build data/ again from the snapshot
DATA = data_dir()
N_BOOT = 200 if SYNTHETIC else 1000   # trial resamples per mouse for the midpoint's interval (seed 42, the default)
FIT = ['mu', 'sigma', 'lapse_low', 'lapse_high']

# %% [markdown]
# ## Build: each mouse's fit, its curve and its midpoint's interval

# %%
if needs_build(DATA, REBUILD):
    from behav_utils import TrialArrays, compute_psychometric_curve, compute_stats, filter_trials

    from behaviour_runs import EXPERT_PRESET, expert_animals, load_experiment

    experiment = load_experiment()
    used = expert_animals(experiment)
    print(f'{len(used)} of {len(experiment.animals)} mice have at least four expert sessions; left out:',
          sorted(set(experiment.animals) - set(used)) or 'none')
    rows, curves = [], []
    for aid, sessions in used.items():
        arrays = TrialArrays.from_sessions(filter_trials(sessions))
        curve = compute_psychometric_curve(arrays, n_bootstrap=N_BOOT)
        mu_lo, mu_hi = curve.ci[0] if curve.ci is not None else (np.nan, np.nan)
        rows.append({'animal': aid, 'sessions': len(sessions), 'trials': arrays.n_trials,
                     **compute_stats(arrays, FIT).to_dict(), 'curve_mu': curve.mu, 'mu_lo': mu_lo, 'mu_hi': mu_hi})
        curves.append(pd.DataFrame({'animal': aid, 'x': curve.x, 'y': curve.y}))
    write_tables(DATA, mice=pd.DataFrame(rows), curves=pd.concat(curves, ignore_index=True))
    write_meta(DATA, {}, snapshot='synthetic_experiment()' if SYNTHETIC else 'load_experiment_any()',
               cohort=RUNS['cohort'], preset=EXPERT_PRESET, n_bootstrap=N_BOOT, seed=42)

# %% [markdown]
# ## Checks: the numbers the text quotes

# %%
from scipy.stats import binomtest

MICE, CURVES = read_table(DATA, 'mice'), read_table(DATA, 'curves')
display(MICE.round(3))
n = len(MICE)
above = int((MICE['mu'] > 0).sum())
print(f'{n} mice; mu > 0 in {above} of {n} (two-sided sign test p = {binomtest(above, n).pvalue:.4f}); interval '
      f'above 0 in {(MICE.mu_lo > 0).sum()}, below 0 in {(MICE.mu_hi < 0).sum()}, across 0 in '
      f'{((MICE.mu_lo <= 0) & (MICE.mu_hi >= 0)).sum()}, none in {MICE.mu_lo.isna().sum()}')
print('largest gap between the stats fit and the curve fit of mu:',
      f"{(MICE['mu'] - MICE['curve_mu']).abs().max():.2g}")
MICE[FIT].agg(['mean', 'median', 'min', 'max']).round(3)

# %% [markdown]
# ## Figure

# %%
fig = plt.figure(figsize=(WIDTH, 2.3))
grid = fig.add_gridspec(1, 3, width_ratios=[1.2, 1, 1], wspace=0.55, left=0.08, right=0.97, bottom=0.2, top=0.9)
axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
plot_curves(CURVES, ax=axes[0], colour=MANUSCRIPT_COLOURS['Uniform'])
axes[0].legend(frameon=False, loc='upper left')
plot_midpoints(MICE, ax=axes[1])
axes[1].tick_params(axis='y', labelsize=5)
plot_dots({'σ': MICE['sigma'], 'lapse\nlow': MICE['lapse_low'], 'lapse\nhigh': MICE['lapse_high']}, ax=axes[2])
axes[2].set_ylabel('fitted value')
axes[2].set_ylim(bottom=0)
for ax, text in zip(axes, 'ABC'):
    letter(ax, text, x=-0.22 if text != 'B' else -0.3)
shrink(fig)

# %%
save(fig, 'fig3_1')
plt.show()
