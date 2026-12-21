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
# # Appendix · The disRNN sweep
#
# **Shows.** As Miller et al.'s Fig A3. Top: the split-1 all-mice network's held-back likelihood per fold against the
# bottleneck strength (its copies as points, each GRU size dashed, the chosen strength marked), and its open latents
# and update bottlenecks against the strength. Bottom: the synthetic check's one-mouse networks by true model: fit
# against the best GRU, open latents, open update bottlenecks.
#
# **Reads.** The split-1 disRNN run's `curves.csv`, `chosen.csv` and `latents/bottlenecks.csv` (with the GRU-only
# run's GRU); the synthetic check's run and its GRU-only run, and the check cohort's truths (`runs.yaml`).

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *
from model_runs import *

from sound_categorisation.disrnn import latents, score, sweep, synthetic
from sound_categorisation.plotting import disrnn as plots

style()
banner()
REBUILD = False                       # True: build data/ again from the runs
DATA = data_dir()

# %% [markdown]
# ## Build: the all-mice network's sweep and open counts; the synthetic check's

# %%
if needs_build(DATA, REBUILD):
    from sound_categorisation.data.cohort import select_animals

    tables, used = disrnn_tables('session', names=('curves', 'chosen'))
    runs = {'disrnn, split 1': used['disrnn'], 'gru, split 1': used['gru']}
    d = disrnn_dir('session')
    out = {'curves': tables['curves'][tables['curves']['network'] == sweep.ALL], 'chosen': tables['chosen'],
           'counts': latents.open_counts(pd.read_csv(d / 'latents' / 'bottlenecks.csv'))}
    check = RUNS['check']
    crun = find_run('disrnn', check['cohort'], check['disrnn'], 'session', required=False)
    if crun is not None and (crun / 'session' / 'curves.csv').exists():
        runs['disrnn, synthetic check'] = crun
        curves_c = pd.read_csv(crun / 'session' / 'curves.csv')
        grun = find_run('disrnn', check['cohort'], check['gru'], 'session', required=False) if check['gru'] else None
        if grun is not None and (grun / 'session' / 'curves.csv').exists():
            curves_c = score.replace_kind(curves_c, pd.read_csv(grun / 'session' / 'curves.csv'))
            runs['gru, synthetic check'] = grun
        records, _ = select_animals(check['cohort'])
        out['check_truth'] = pd.DataFrame({'animal': [r.animal_id for r in records],
                                           'true_model': [r.true_model for r in records]})
        out['check_gaps'] = synthetic.fit_gaps(curves_c)
        out['check_counts'] = latents.open_counts(pd.read_csv(crun / 'session' / 'latents' / 'bottlenecks.csv'))
    else:
        print('no synthetic check here: the bottom row is left out')
    write_tables(DATA, **out)
    write_meta(DATA, runs)

# %% [markdown]
# ## Checks: the check's all-mice networks against the best GRU

# %%
CURVES, CHOSEN, COUNTS = (read_table(DATA, n) for n in ('curves', 'chosen', 'counts'))
GAPS, COUNTS_C = read_table(DATA, 'check_gaps', required=False), read_table(DATA, 'check_counts', required=False)
TRUTH = read_table(DATA, 'check_truth', required=False)
TRUTH = None if TRUTH is None else TRUTH.set_index('animal')['true_model']
if GAPS is not None:
    print('all-mice networks, fit minus the best GRU, by strength:',
          GAPS[GAPS['network'] == sweep.ALL].groupby('value')['gap'].mean().round(4).to_dict())

# %% [markdown]
# ## Figure

# %%
folds = sorted(CURVES['fold'].unique())
fig, axes = plt.subplots(2, max(len(folds) + 2, 3), figsize=(WIDTH, 3.6), squeeze=False)
for k, fold in enumerate(folds):
    plots.plot_sweep(CURVES, CHOSEN, sweep.ALL, fold=fold, ax=axes[0, k])
for k, what in enumerate(('latents', 'updates')):
    plots.plot_open_counts(COUNTS, sweep.ALL, what=what, chosen=CHOSEN, ax=axes[0, len(folds) + k])
if GAPS is not None:
    if GAPS['network'].isin(TRUTH.index).any():
        plots.plot_by_strength(GAPS, TRUTH, 'gap', ax=axes[1, 0])
    else:
        print('the synthetic check has no one-mouse GRUs (an all-mice GRU run): the fit panel is left empty')
    for k, what in enumerate(('latents', 'updates')):
        plots.plot_by_strength(COUNTS_C, TRUTH, what, ax=axes[1, k + 1])
    for ax in axes[1, :3]:
        ax.set_title('synthetic mice, one-mouse\nnetworks, fold 0', fontsize=6)
for ax in axes.ravel():
    if not ax.has_data():
        ax.set_axis_off()
    elif ax.get_legend() is not None and ax is not axes[0, 0] and ax is not axes[1, 0]:
        ax.get_legend().remove()
fig.legend(*legend_handles(axes[0, 0]), frameon=False, ncol=7, loc='lower center', bbox_to_anchor=(0.5, 1.0),
           handlelength=1.5, columnspacing=1.0)                     # above the panels: inside, it covers the points
axes[0, 0].get_legend().remove()
if axes[1, 0].get_legend() is not None:
    axes[1, 0].legend(*legend_handles(axes[1, 0]), frameon=False, loc='upper left')
shrink(fig, 6.5)
plt.tight_layout(w_pad=0.6, h_pad=0.8)

# %%
save(fig, 'figA_sweep')
plt.show()
