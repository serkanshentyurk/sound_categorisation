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
# # Fig 4.2 · The mice against what BE and SC simulate, with the first and the final ranges
#
# **Shows.** The range check (`sc-sbi-range`): each mouse's pooled statistics (its model-identification sessions,
# Uniform) placed among each model's simulations at the networks' training configuration, 2,000 prior draws per model
# and prior. A each mouse against each prior and model: how many of the 12 statistics fall outside the central 99 % of
# the simulations (`*`: no simulation lies near the mouse, all statistics together; blank: the model covers the
# mouse); B each statistic: how many mice have it outside; C what the wider prior costs: the share of each
# model's simulations that a classifier trained on other simulations of both models calls that model (filled: every
# draw; hatched: the draws that pass the session accuracy rule, as the mice do, their number above; 0.5 is chance).
#
# **Reads.** The split-1 model-identification run's `range/uniform/` (`runs.yaml`), which
# `sc-sbi-range --cohort all-mice --distribution uniform --prior all --run-id <that run>` writes (no torch).
#
# **Caption notes.** A model covers a mouse when no statistic is outside and a simulation lies nearby. A mouse that
# truly comes from a model still has each statistic outside one time in a hundred, so about one such mouse in ten
# (12 statistics) is not counted as covered. The classifier (gradient boosting on the same statistics) stands in for
# what a network could tell apart; it is not the network. The figure calls the priors as the thesis does (`LABELS`):
# `manuscript` is the first ranges, which are not the lab manuscript's, and `learning` the final ones, which the
# networks are trained on.

# %%
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *
from model_runs import *

from sound_categorisation.inference.prior_range import cover_table, outside_counts
from sound_categorisation.models.priors import PRIOR_VARIANTS
from sound_categorisation.plotting import prior_range
from sound_categorisation.plotting.prior_range import plot_outside_counts, plot_range_cover, plot_recognised

style()
banner()
REBUILD = False                       # True: build data/ again from the runs
DATA = data_dir()
REP = 'pooled'                        # the network that votes
NAMES = {'n_sessions': 'sessions', 'n_valid_trials': 'valid trials'}      # the rest: '_' as a space
LABELS = {'manuscript': 'first', 'learning': 'final'}                     # the priors' names in the thesis

# %% [markdown]
# ## Build: the range tables of both priors, the called mice only

# %%
if needs_build(DATA, REBUILD):
    run = model_run('session')
    root = run / 'range' / 'uniform'
    priors = [p for p in PRIOR_VARIANTS if (root / p / 'summary.csv').exists()]
    if not priors:
        raise SystemExit(f'{run.name} has no range check (range/uniform/<prior>/summary.csv): run sc-sbi-range '
                         f'--cohort {COHORT} --distribution uniform --prior all --run-id {run.name}')
    mice = set(read_calls(run)['id'])
    summaries = {p: drop_excluded(pd.read_csv(root / p / 'summary.csv'), 'animal_id', f'{run.name} range, {p}')
                 for p in priors}
    animals = {p: drop_excluded(pd.read_csv(root / p / 'animals.csv'), 'animal_id', f'{run.name} range, {p}')
               for p in priors}
    extra = sorted(set().union(*(s['animal_id'] for s in summaries.values())) - mice)
    if extra:
        print('in the range check, not among the called mice (left out):', ', '.join(extra))
    summaries = {p: s[s['animal_id'].isin(mice)] for p, s in summaries.items()}
    animals = {p: a[a['animal_id'].isin(mice)] for p, a in animals.items()}
    told = pd.read_csv(root / 'comparison.csv')
    draws = {p: json.loads((root / p / 'meta.json').read_text()).get('n_draws') for p in priors}
    write_tables(DATA, cover=cover_table(summaries, REP), counts=outside_counts(animals, REP),
                 recognised=told[told['rep'] == REP])
    write_meta(DATA, {'model identification, split 1 (range check)': run}, draws_per_model=draws)

# %% [markdown]
# ## Checks: the mice each prior covers, what it costs

# %%
COVER, COUNTS, TOLD = read_table(DATA, 'cover'), read_table(DATA, 'counts'), read_table(DATA, 'recognised')
print('prior draws per model:', read_meta(DATA).get('draws_per_model'))
for prior, g in COVER.groupby('prior', sort=False):
    by_mouse = g[g['covered']].groupby('animal_id')['model'].agg('+'.join).reindex(sorted(g['animal_id'].unique()))
    rows = g.groupby('model')['covered'].agg(['sum', 'size'])
    print(f"{prior}: covered by BE {rows.loc['BE', 'sum']} and SC {rows.loc['SC', 'sum']} of "
          f"{rows.loc['BE', 'size']} mice; mouse x model rows not covered {int((~g['covered']).sum())} of {len(g)}; "
          f"{by_mouse.fillna('none').value_counts().to_dict()}")
display(TOLD[['prior', 'model', 'n_prior', 'n_passing', 'n_covered', 'recognised', 'recognised_passing']].round(3))
display(COUNTS.pivot_table(index='feature', columns=['prior', 'model'], values='n_outside', sort=False))

# %% [markdown]
# ## Figure

# %%
prior_range.PRIOR_COLOURS.update({name: prior_range.PRIOR_COLOURS[p] for p, name in LABELS.items()})
cover, counts, told = (t.assign(prior=t['prior'].map(LABELS)) for t in (COVER, COUNTS, TOLD))
counts = counts.assign(feature=counts['feature'].map(lambda f: NAMES.get(f, f.replace('_', ' '))))
fig = plt.figure(figsize=(WIDTH, 0.13 * COVER['animal_id'].nunique() + 1.1))
grid = fig.add_gridspec(1, 3, wspace=0.8, left=0.07, right=0.96, top=0.88)
ax = fig.add_subplot(grid[0, 0])
plot_range_cover(cover, ax=ax)
ax.set_title('per mouse', pad=10)
letter(ax, 'A', x=-0.3)
ax = fig.add_subplot(grid[0, 1])
plot_outside_counts(counts, ax=ax)
ax.set_title('per statistic', pad=10)
letter(ax, 'B', x=-0.75)
ax = fig.add_subplot(grid[0, 2])
plot_recognised(told, ax=ax)
handles, names = legend_handles(ax)
ax.legend(handles, [t.replace('prior', 'ranges') for t in names], frameon=False,
          loc='upper center', bbox_to_anchor=(0.5, -0.12))
ax.set_title('the models told apart', pad=10)
letter(ax, 'C', x=-0.3)
shrink(fig)

# %%
save(fig, 'fig4_2')
plt.show()
