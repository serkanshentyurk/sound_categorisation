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
# # Fig 5.3 · What the all-mice network carries from trial to trial
#
# **Shows.** Split 1, the all-mice disRNN at the chosen strength, fold 0, read as Miller et al. (2023) read their
# rats. Four PDFs, to place as one figure or beside each other as the page allows:
#
# - `fig5_3_ABCD`: A (their Fig 3f) each copy's bottlenecks, a row per open latent (dark = open; open below sigma 0.3,
#   every value below 0.9 written); B (Fig 3g) copy 0's graph (solid: open, below 0.3; dotted: partly open, 0.3 to
#   0.9); C (Fig 3d) copy 0's open latents over one of the example mouse's test sessions, each signed so that up
#   means more B choices, the mouse's choices as ticks (B top, A bottom; red: errors); D (Fig 3e) the most open
#   latent's update rule, its value after a trial against before, after each previous choice and outcome, a line per
#   previous sound (pink A, green B), the three copies overlaid.
# - `fig5_3_E` (their Fig 6): round 1's network at the chosen strength and the two weaker ones (fold 0, copy 0;
#   trained without each mouse's latest training session), its bottlenecks (the open latents' rows) and graph.
# - `fig5_3_F` (their Figs 3–4, true against learned): the synthetic check, a BE and an SC mouse, the latents against
#   the true model's log-odds of B at the boundary over one session, and their update rules.
# - `fig5_3_G` (our own): after errors, the shift towards the previous choice, the mice against BE, SC and the
#   networks (after a correct trial as the reference).
#
# **Reads.** The split-1 disRNN run's `latents/` tables, its round-2 networks and `after_errors.csv` (with the
# GRU-only run's GRU); the synthetic check's run and cohort (`runs.yaml`). The checks also test split 2's
# `after_errors.csv`, for the text (not drawn). **Builds** in `sound_cat_disrnn` (C and F run the networks through one
# session: JAX), a few minutes.
#
# **Caption notes.** The latents are read by eye, as Miller et al. read theirs; each is signed so that up means more B
# choices. A and E draw only the open latents' rows (a closed latent carries nothing); every latent keeps its column.
# E reads round 1's networks, so its chosen-strength graph is not B's network (round 2). In D, sound lines that
# overlap mean that the latent does not read the previous sound there.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *
from model_runs import *

import matplotlib.text
from sound_categorisation.disrnn import latents, score, sweep
from sound_categorisation.plotting import disrnn as plots
from sound_categorisation.plotting.cv import PREVIOUS_CMAP

style()
banner()
REBUILD = False                       # True: build data/ again from the runs
DATA = data_dir()
PANELS = ((-1, 1), (-1, -1), (1, 1), (1, -1))                   # update rules: after A correct, A error, B ...
AFTER_MODELS = (score.MOUSE, 'BE (SBI pooled)', 'SC (SBI pooled)', 'disrnn all', 'gru all')


def one(table, round_name, task):
    """The rows of one network (its round and task)."""
    keep = table['task'] == task
    if 'round' in table:
        keep &= table['round'] == round_name
    return table[keep]


def top_latents(table, round_name):
    """Each fold-0 all-mice network's most open latent (lowest sigma) in the round: round, task, copy, latent."""
    open_ = table[table['open'] & (table['network'] == sweep.ALL) & (table['round'] == round_name)
                  & (table['fold'] == 0)]
    first = open_.sort_values('sigma', kind='stable').groupby(['round', 'task'], as_index=False).first()
    return first[['round', 'task', 'copy', 'latent']].sort_values('copy')


# %% [markdown]
# ## Build
#
# A–D: the chosen network's copies, copy 0's session, the update rules. E: round 1 at the chosen strength and the
# two weaker ones. F: the synthetic check. G: after errors.

# %%
if needs_build(DATA, REBUILD):
    from sound_categorisation.data.cohort import select_animals
    from sound_categorisation.disrnn import synthetic
    from sound_categorisation.disrnn.data import load_folds

    d = disrnn_dir('session')
    tables, used = disrnn_tables('session', names=('after_errors',))
    runs = {'disrnn, split 1': d.parent, 'gru, split 1': used['gru']}
    L = {n: pd.read_csv(d / 'latents' / f'{n}.csv') for n in ('bottlenecks', 'latents', 'readouts', 'rules')}
    lat, B = L['latents'], L['bottlenecks']
    example = RUNS['example_mouse'] or sorted(read_calls(model_run('session'))['id'])[0]

    # A-D: the round-2 copies of the chosen strength, fold 0
    scored = (lat[(lat['round'] == 'score') & (lat['network'] == sweep.ALL) & (lat['fold'] == 0)]
              [['task', 'copy', 'value']].drop_duplicates().sort_values('copy'))
    first = int(scored['task'].iloc[0])
    params, _ = sweep.load_scored(d, first)
    trace = latents.latent_trace(params, sweep.ALL, load_folds(COHORT, 'session')[0].test, example)
    keep = top_latents(lat, 'score')[['round', 'task', 'latent']]
    rules = latents.orient(L['rules'], L['readouts']).merge(keep)
    readouts = latents.orient(L['readouts'], L['readouts']).merge(keep)

    # E: round 1, fold 0, copy 0, the chosen strength and the two weaker ones
    read = (lat[(lat['round'] == 'choose') & (lat['network'] == sweep.ALL) & (lat['fold'] == 0) & (lat['copy'] == 0)]
            [['task', 'value']].drop_duplicates().sort_values('value', ascending=False))
    chosen_value = float(scored['value'].iloc[0])
    if np.isclose(read['value'], chosen_value).any():
        shown = latents.strengths_below(pd.read_csv(d / 'chosen.csv'), read['value'], sweep.ALL)[0]
    else:
        shown = list(read['value'])
        print(f'the chosen strength {chosen_value:g} was not read in round 1: every strength read is drawn')
    strengths = pd.DataFrame([{'value': v, 'task': int(read.loc[np.isclose(read['value'], v), 'task'].iloc[0]),
                               'chosen': bool(np.isclose(v, chosen_value))} for v in shown])
    needed = ([('score', t) for t in scored['task'][:3]] + [('choose', t) for t in strengths['task']])
    bottlenecks = pd.concat([one(B, r, t) for r, t in needed], ignore_index=True)

    # F: the synthetic check, a BE and an SC mouse
    check = RUNS['check']
    crun = find_run('disrnn', check['cohort'], check['disrnn'], 'session', required=False)
    tracking = rules_check = truth = None
    if crun is not None and (crun / 'session' / 'latents').is_dir():
        runs['disrnn, synthetic check'] = crun
        dc = crun / 'session'
        records, _ = select_animals(check['cohort'])
        truth = pd.DataFrame({'animal': [r.animal_id for r in records], 'true_model': [r.true_model for r in records]})
        Lc = {n: pd.read_csv(dc / 'latents' / f'{n}.csv') for n in ('latents', 'readouts', 'rules')}
        top_c = top_latents(Lc['latents'], 'score')
        if len(top_c):
            task_c = int(top_c['task'].iloc[0])
            params_c, labels_c = sweep.load_scored(dc, task_c)
            examples = [sorted(truth.loc[truth['true_model'] == m, 'animal'])[0] for m in ('BE', 'SC')
                        if (truth['true_model'] == m).any()]
            test_c = load_folds(check['cohort'], 'session')[0].test
            parts = []
            for animal in examples:
                odds = synthetic.true_log_odds(records, test_c.select([animal]), jobs=4)
                parts.append(synthetic.session_trace(params_c, sweep.ALL, test_c.select([animal]), odds, animal)
                             .assign(animal=animal, value=labels_c['value'], copy=labels_c['copy']))
            tracking = pd.concat(parts, ignore_index=True)
            rules_check = latents.orient(Lc['rules'], Lc['readouts']).merge(top_c[['round', 'task', 'latent']])
            rules_check = rules_check[rules_check['animal'].isin(examples)]
        else:
            print("the synthetic check's all-mice network has no open latent: F is left out")
    else:
        print('the synthetic check has no latents tables here: F is left out')

    # G: after errors; split 2's are tested for the text, not drawn
    after = tables['after_errors']
    shown_models = [m for m in AFTER_MODELS if m in set(after['model'])]
    last, used_last = disrnn_tables('last', names=('after_errors',))
    runs['disrnn, split 2'], runs['gru, split 2'] = used_last['disrnn'], used_last['gru']
    after_last = last['after_errors']
    tests_last = (None if after_last is None else
                  score.towards_tests(after_last, [m for m in AFTER_MODELS if m in set(after_last['model'])]))
    towards = pd.concat([score.towards_by_mouse(after, when).reset_index().assign(after=when) for when in score.AFTER],
                        ignore_index=True)
    write_tables(DATA, scored=scored, trace=latents.orient_trace(trace, L['readouts'], 'score', first),
                 rules=rules, readouts=readouts, strengths=strengths, bottlenecks=bottlenecks, tracking=tracking,
                 rules_check=rules_check, truth=truth, towards=towards,
                 after_tests=score.towards_tests(after, shown_models), after_tests_last=tests_last)
    write_meta(DATA, runs, example_mouse=example, chosen_value=chosen_value, after_models=shown_models)

# %% [markdown]
# ## Checks: the network read, the latents' readouts, after errors

# %%
META = read_meta(DATA)
SCORED, TRACE, RULES, READOUTS, STRENGTHS, B = (read_table(DATA, n) for n in
                                                ('scored', 'trace', 'rules', 'readouts', 'strengths', 'bottlenecks'))
TRACKING, RULES_CHECK = read_table(DATA, 'tracking', required=False), read_table(DATA, 'rules_check', required=False)
TOWARDS, EXAMPLE = read_table(DATA, 'towards'), META['example_mouse']
print(f"the chosen all-mice disRNN, fold 0: strength {META['chosen_value']:g}, copies {list(SCORED['copy'])} "
      f"(tasks {list(SCORED['task'])}); round 1 drawn at {list(STRENGTHS['value'])}")
print("the most open latent's retention, timescale and choice weight (median over the mice), per copy:")
display(READOUTS.groupby('copy')[['retention', 'timescale', 'choice_weight']].median().round(3)
        if 'copy' in READOUTS else READOUTS[['retention', 'timescale', 'choice_weight']].median().round(3))
print('after errors, the mice against each model (paired over the mice):')
display(read_table(DATA, 'after_tests').round(4))
AFTER_LAST = read_table(DATA, 'after_tests_last', required=False)       # data/ built before 26 December has none
if AFTER_LAST is not None:
    print("split 2 (each mouse's last session), for the text, not drawn:")
    display(AFTER_LAST.round(4))

# %% [markdown]
# ## Figure A–D

# %%
first = int(SCORED['task'].iloc[0])
fig = plt.figure(figsize=(WIDTH, 7.0))
outer = fig.add_gridspec(3, 1, height_ratios=[1.35, 0.8, 0.9], hspace=0.8)
top = outer[0].subgridspec(1, 4, width_ratios=[1.75, 0.05, 0.3, 1.25], wspace=0.05)
shown = [(t, c, latents.n_open(one(B, 'score', t))) for t, c in zip(SCORED['task'][:3], SCORED['copy'][:3])]
shown = [(t, c, n) for t, c, n in shown if n]                    # a copy with no open latent has no row to draw
strips = top[0, 0].subgridspec(len(shown), 1, height_ratios=[n for *_, n in shown], hspace=0.15)
for k, (task, copy, _) in enumerate(shown):
    ax = fig.add_subplot(strips[k, 0])
    plots.plot_bottlenecks(one(B, 'score', task), open_only=True, colourbar=False, ax=ax)
    ax.tick_params(labelsize=6)
    plt.setp(ax.get_xticklabels(), rotation=90, ha='center')       # at 60 degrees the column names overlap
    ax.set_xlabel('')
    ax.set_ylabel(f'copy {copy}')
    if k < len(shown) - 1:
        ax.tick_params(labelbottom=False)
    if k == 0:
        letter(ax, 'A', x=-0.16)
fig.colorbar(ax.images[0], cax=fig.add_subplot(top[0, 1]), label='sigma (clipped at 1)')
ax = fig.add_subplot(top[0, 3])
plots.plot_graph(latents.graph_edges(one(B, 'score', first), partly=plots.SHOWN_SIGMA), ax=ax)
for text in ax.texts:
    if text.get_bbox_patch() is not None:
        text.set_fontsize(6)
ax.set_title(f"copy {SCORED['copy'].iloc[0]}")
letter(ax, 'B', x=0.05)
ax = fig.add_subplot(outer[1])
plots.plot_latent_session(TRACE, ax=ax)
ax.set_title(f"{EXAMPLE}, first test session (fold 0), copy {SCORED['copy'].iloc[0]}", loc='left', pad=14)
handles, labels = legend_handles(ax)
ax.legend(handles, labels, frameon=False, ncol=len(labels), loc='lower left', bbox_to_anchor=(0.0, 0.99),
          handlelength=1.2, columnspacing=1.2, borderaxespad=0.2)
letter(ax, 'C', x=-0.06)
bottom = outer[2].subgridspec(1, 4, wspace=0.4)
for k, (c, o) in enumerate(PANELS):
    ax = fig.add_subplot(bottom[0, k])
    plots.plot_update_rule(RULES, EXAMPLE, choice=c, outcome=o, cmap=PREVIOUS_CMAP, legend=False, ax=ax)
    if k:
        ax.set_ylabel('')
    else:
        letter(ax, 'D', x=-0.25)
fig.legend(handles=plots.sound_handles(PREVIOUS_CMAP), title='previous sound', frameon=False, ncol=4,
           loc='lower center', bbox_to_anchor=(0.5, 0.0))
shrink(fig)
save(fig, 'fig5_3_ABCD')
plt.show()

# %% [markdown]
# ## Figure E

# %%
fig = plt.figure(figsize=(WIDTH, 4.0))
grid = fig.add_gridspec(2, len(STRENGTHS) + 1, width_ratios=[1] * len(STRENGTHS) + [0.04], wspace=0.35,
                        hspace=0.55)
image = None
for k, row in enumerate(STRENGTHS.itertuples()):
    ax = fig.add_subplot(grid[0, k])
    ax.set_title(f'strength {row.value:g}' + (' (chosen)' if row.chosen else ''))
    if k == 0:
        letter(ax, 'E', x=-0.2)
    rows = one(B, 'choose', row.task)
    if not latents.n_open(rows):
        ax.set_axis_off()
        ax.text(0.5, 0.5, 'no open latent', ha='center', va='center', transform=ax.transAxes)
        continue
    plots.plot_bottlenecks(rows, open_only=True, colourbar=False, ax=ax)
    ax.tick_params(labelsize=6)
    plt.setp(ax.get_xticklabels(), rotation=90, ha='center')
    for text in list(ax.texts):                                  # three across: too narrow for the values (A has them)
        if text.get_gid() != 'letter':
            text.remove()
    ax.set_xlabel('')
    image = ax.images[0]
    plots.plot_graph(latents.graph_edges(rows, partly=plots.SHOWN_SIGMA), ax=fig.add_subplot(grid[1, k]))
if image is not None:
    fig.colorbar(image, cax=fig.add_subplot(grid[0, -1]), label='sigma (clipped at 1)')
shrink(fig)
for text in fig.findobj(matplotlib.text.Text):                   # the graphs' boxes: smaller, to fit three across
    if text.get_bbox_patch() is not None:
        text.set_fontsize(5.5)
save(fig, 'fig5_3_E')
plt.show()

# %% [markdown]
# ## Figure F (the synthetic check)

# %%
if TRACKING is None:
    print('no synthetic check in data/: F is not drawn')
else:
    TRUTH = read_table(DATA, 'truth').set_index('animal')['true_model']
    examples = list(dict.fromkeys(TRACKING['animal']))
    fig = plt.figure(figsize=(WIDTH, 3.0 * len(examples)))
    grid = fig.add_gridspec(2 * len(examples), 4, hspace=0.95, wspace=0.45)
    for i, animal in enumerate(examples):
        trace = TRACKING[TRACKING['animal'] == animal]
        ax = fig.add_subplot(grid[2 * i, :3])
        plots.plot_tracking(trace.drop(columns=['animal', 'value', 'copy']).dropna(axis=1, how='all'), ax=ax)
        ax.set_title(f"{animal} (true model {TRUTH[animal]}), all-mice network at strength "
                     f"{trace['value'].iloc[0]:g}, copy {trace['copy'].iloc[0]}", loc='left')
        ax.legend(*legend_handles(ax), frameon=False, loc='upper left', bbox_to_anchor=(1.03, 1.0))
        if i == 0:
            letter(ax, 'F', x=-0.08)
        for k, (c, o) in enumerate(PANELS):
            ax = fig.add_subplot(grid[2 * i + 1, k])
            plots.plot_update_rule(RULES_CHECK, animal, choice=c, outcome=o, cmap=PREVIOUS_CMAP, legend=False, ax=ax)
            if k:
                ax.set_ylabel('')
    fig.legend(handles=plots.sound_handles(PREVIOUS_CMAP), title='previous sound', frameon=False, ncol=4,
               loc='lower center', bbox_to_anchor=(0.5, -0.03))
    shrink(fig)
    save(fig, 'fig5_3_F')
    plt.show()

# %% [markdown]
# ## Figure G (after errors)

# %%
fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.3), sharey=True)
for ax, when in zip(axes, score.AFTER):
    wide = TOWARDS[TOWARDS['after'] == when].drop(columns='after').set_index('animal')
    plots.plot_towards_choice(wide, models=META['after_models'], ax=ax)
    ax.set_title('after an error' if when == 'error' else 'after a correct trial (reference)')
    ax.set_xticks(ax.get_xticks())
    ax.set_xticklabels([t.get_text().replace(', all mice', '\nall mice') for t in ax.get_xticklabels()], fontsize=6)
axes[1].set_ylabel('')
letter(axes[0], 'G', x=-0.12)
shrink(fig)
plt.tight_layout()
save(fig, 'fig5_3_G')
plt.show()
