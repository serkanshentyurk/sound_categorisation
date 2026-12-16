"""The disRNN and GRU sweep end to end on a tiny synthetic cohort, through the commands: round 1 in parallel, the
array range and the missing tasks, each step's parameters, ``chosen.csv`` and the curves, round 2, a trained network
that loads and scores its test sessions, the scoring command with its matrices, the latents, and the synthetic
check's latents against the true model. Minutes: the fast settings, two mice, the last session held out.

Needs the ``[disrnn]`` extra; skips itself where JAX, Haiku or disentangled-rnns is missing.
"""

import json

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.disrnn

pytest.importorskip('jax')
pytest.importorskip('haiku')
pytest.importorskip('disentangled_rnns')

from sound_categorisation.cli import disrnn_choose, disrnn_latents, disrnn_score, disrnn_train  # noqa: E402
from sound_categorisation.cli.make_synthetic_cohort import make_cohort  # noqa: E402
from sound_categorisation.data.cohort import select_animals  # noqa: E402
from sound_categorisation.disrnn import choose, latents, score, sweep, synthetic, training  # noqa: E402
from sound_categorisation.disrnn.data import load_folds  # noqa: E402
from sound_categorisation.settings import DISRNN_RULE_POINTS  # noqa: E402

COHORT, RUN = 'synthetic_sweep', 'r1'
ARGS = ['--cohort', COHORT, '--split', 'last', '--run-id', RUN]


@pytest.fixture
def cohort(tmp_path, monkeypatch):
    monkeypatch.setenv('SC_DATA_ROOT', str(tmp_path / 'data'))
    monkeypatch.setenv('SC_RESULTS_ROOT', str(tmp_path / 'results'))
    make_cohort(COHORT, distribution='uniform', n_per_model=1, n_sessions=5, trials=60, burn_in=20, seed=1)
    return tmp_path / 'results' / 'disrnn' / COHORT / RUN / 'last'



def test_all_mice_only(cohort, capsys):
    """Split 2's sweep: the all-mice network alone, through both rounds, the scoring and the latents."""
    plan = sweep.make_plan(fast=True, all_mice_only=True)
    disrnn_train.main(ARGS + ['--round', 'choose', '--fast', '--all-mice-only', '--print-array'])
    n_tasks = 1 * 1 * len(plan.settings) * plan.copies                  # one fold x all x settings x copies
    assert capsys.readouterr().out.strip().splitlines()[-1] == f'0-{n_tasks - 1}'
    disrnn_train.main(ARGS + ['--round', 'choose', '--fast', '--all-mice-only', '--jobs', '3'])
    assert sweep.read_plan(cohort) == plan
    with pytest.raises(ValueError, match='another plan'):                # the one-mouse networks too: another plan
        disrnn_train.main(ARGS + ['--round', 'choose', '--fast', '--print-array'])
    disrnn_choose.main(ARGS)
    chosen = pd.read_csv(cohort / 'chosen.csv')
    assert set(chosen['network']) == {sweep.ALL} and set(chosen['rule']) == {'own'}
    disrnn_train.main(ARGS + ['--round', 'score', '--jobs', '2'])
    disrnn_score.main(ARGS + ['--plays', '2'])
    assert set(pd.read_csv(cohort / 'summary.csv')['model']) == {'disrnn all', 'gru all', 'no history'}
    disrnn_latents.main(ARGS)
    assert set(pd.read_csv(cohort / 'latents' / 'latents.csv')['network']) == {sweep.ALL}

def test_gru_only(cohort, capsys):
    """A GRU-only run (15 December 2026): the GRU alone through both rounds and the scoring, trained with its
    readout of the sound and the run's own learning rate (16 December 2026); its tables take the place of another
    run's GRU (``score.replace_kind``)."""
    args = ARGS + ['--round', 'choose', '--fast', '--gru-only', '--all-mice-only', '--learning-rate', '1e-3']
    plan = sweep.make_plan(fast=True, all_mice_only=True, gru_only=True, learning_rate=1e-3)
    assert plan.schedule().learning_rate == plan.schedule(last_step=plan.steps[0]).learning_rate == 1e-3
    disrnn_train.main(args + ['--print-array'])
    n_tasks = len(plan.gru_sizes) * plan.copies
    assert capsys.readouterr().out.strip().splitlines()[-1] == f'0-{n_tasks - 1}'
    disrnn_train.main(args + ['--jobs', '2'])
    assert sweep.read_plan(cohort) == plan and plan.strengths == () and plan.gru_readout == 'network'
    with pytest.raises(ValueError, match='another plan'):                # --gru-only belongs to the run
        disrnn_train.main(ARGS + ['--round', 'choose', '--fast', '--all-mice-only', '--print-array'])
    with pytest.raises(ValueError, match='another plan'):                # and so does the learning rate
        disrnn_train.main(ARGS + ['--round', 'choose', '--fast', '--gru-only', '--all-mice-only', '--print-array'])
    disrnn_choose.main(ARGS)
    assert set(pd.read_csv(cohort / 'chosen.csv')['kind']) == {'gru'}
    disrnn_train.main(ARGS + ['--round', 'score', '--jobs', '2'])
    params, labels = sweep.load_scored(cohort, 0)
    assert labels['gru_readout'] == 'network' and set(params) == {'gru/~/gru', 'gru/readout'}
    disrnn_score.main(ARGS + ['--plays', '2'])
    summary = pd.read_csv(cohort / 'summary.csv')
    assert set(summary['model']) == {'gru all', 'no history'}
    base = summary.assign(model=summary['model'].replace({'gru all': 'disrnn all'}))    # as if another run's
    merged = score.replace_kind(base, summary)
    assert set(merged['model']) == {'gru all', 'disrnn all', 'no history'}


def test_sweep_end_to_end(cohort, capsys):
    plan = sweep.make_plan(fast=True)
    disrnn_train.main(ARGS + ['--round', 'choose', '--fast', '--print-array'])
    n_tasks = 1 * 3 * len(plan.settings) * plan.copies             # one fold x (2 mice + all) x settings x copies
    assert capsys.readouterr().out.strip().splitlines()[-1] == f'0-{n_tasks - 1}'
    assert sweep.read_plan(cohort) == plan

    disrnn_train.main(ARGS + ['--round', 'choose', '--fast', '--jobs', '3'])
    assert len(list((cohort / 'choose').glob('*.npz'))) == n_tasks and not list((cohort / 'state').glob('*'))
    with np.load(sweep.task_path(cohort, 'choose', 0)) as f:
        assert f['held_back'].shape[0] == len(plan.steps) and (f['held_back'] <= 0).all()
        held_back = f['held_back']
    for i, step in enumerate(plan.steps):                    # each step's parameters give that step's scores
        params, labels = sweep.load_choose(cohort, 0, step)
        _, quiet, _, _ = sweep.constructors(labels['kind'], labels['value'], None)
        held = load_folds(COHORT, 'last')[labels['fold']].held_back
        inputs, ys, _ = sweep.network_data(held, labels['network'])
        scores = training.trial_log_likelihoods(training.forward(quiet), params, inputs, ys)
        np.testing.assert_allclose(scores[ys[..., 0] != training.NO_TARGET], held_back[i], rtol=1e-5)
    with pytest.raises(KeyError, match='not one of'):
        sweep.load_choose(cohort, 0, plan.steps[-1] + 1)

    sweep.task_path(cohort, 'choose', 4).unlink()
    capsys.readouterr()
    disrnn_train.main(ARGS + ['--round', 'choose', '--fast', '--print-missing'])
    assert capsys.readouterr().out.strip().splitlines()[-1] == '4'
    runs = cohort.parent.parent
    with pytest.raises(SystemExit, match='no plan'):                     # a check: no run made, latest kept
        disrnn_train.main(['--cohort', COHORT, '--split', 'last', '--run-id', 'not-a-run', '--round', 'choose',
                           '--fast', '--print-missing'])
    assert not (runs / 'not-a-run').exists() and (runs / 'latest.txt').read_text().strip() == RUN
    with pytest.raises(FileNotFoundError, match='1 of'):
        disrnn_choose.main(ARGS)
    with pytest.raises(ValueError, match='every copy'):                    # the fast plan has one copy per setting
        disrnn_choose.main(ARGS + ['--skip', '4'])
    with pytest.raises(ValueError, match='have their output'):
        disrnn_choose.main(ARGS + ['--skip', '5'])
    assert not (cohort / choose.SKIPPED).exists()                         # saved only once round 1 reads
    disrnn_train.main(ARGS + ['--round', 'choose', '--fast', '--task-id', '4'])
    with pytest.raises(ValueError, match='another plan'):
        disrnn_train.main(ARGS + ['--round', 'choose', '--fast', '--strengths', '0.5', '--print-array'])

    capsys.readouterr()
    disrnn_choose.main(ARGS)
    printed = capsys.readouterr().out
    assert f'networks trained again after diverging: 0 of {n_tasks}' in printed
    assert f'left out (could not be trained to the end): 0 of {n_tasks}' in printed
    assert choose.read_skipped(cohort) == ()
    assert sweep.retried(cohort, 'choose') == {}
    chosen = pd.read_csv(cohort / 'chosen.csv')
    assert list(chosen.columns) == list(choose.CHOSEN_COLUMNS)
    assert set(chosen.network) == {'BE00', 'SC00', sweep.ALL} and set(chosen.step) <= set(plan.steps)

    rows = sweep.score_rows(chosen)
    disrnn_train.main(ARGS + ['--round', 'score', '--jobs', '2'])
    assert len(list((cohort / 'score').glob('*.npz'))) == len(rows) * plan.copies

    params, labels = sweep.load_scored(cohort, 0)
    row = rows.iloc[0]
    assert (labels['network'], labels['kind'], labels['step']) == (row['network'], row['kind'], row['step'])
    n_subjects = None if labels['network'] != sweep.ALL else 2
    _, quiet, _, _ = sweep.constructors(labels['kind'], labels['value'], n_subjects)
    test = load_folds(COHORT, 'last')[labels['fold']].test
    inputs, ys, _ = sweep.network_data(test, labels['network'])
    scores = training.trial_log_likelihoods(training.forward(quiet), params, inputs, ys)
    assert np.isfinite(scores[ys[..., 0] != training.NO_TARGET]).all()

    sweep.task_path(cohort, 'score', 1).unlink()
    with pytest.raises(SystemExit, match='1 of'):
        disrnn_score.main(ARGS + ['--plays', '2'])
    disrnn_train.main(ARGS + ['--round', 'score', '--task-id', '1'])
    disrnn_score.main(ARGS + ['--plays', '2', '--jobs', '2'])
    scores = pd.read_csv(cohort / 'scores.csv')
    assert list(scores.columns) == list(score.SCORE_COLUMNS)
    assert len(scores) == plan.copies * sum(2 if n == sweep.ALL else 1 for n in rows['network'])
    assert (scores['log_lik'] < 0).all() and (scores['n_trials'] > 0).all() and (scores['n_plays'] == 2).all()
    summary = pd.read_csv(cohort / 'summary.csv')
    assert list(summary.columns) == list(score.SUMMARY_COLUMNS)
    assert set(summary['model']) == {f'{k} {m}' for k in ('disrnn', 'gru') for m in ('own', 'common', 'all')} | {
        'no history'}
    assert set(summary['stat']) == {'um_error', 'likelihood'}                     # no floor run given
    likelihood = summary[summary['stat'] == 'likelihood']['value']
    assert ((likelihood > 0) & (likelihood < 1)).all()
    assert json.loads((cohort / 'meta_score.json').read_text())['script'] == 'disrnn_train'
    assert json.loads((cohort / 'meta_summary.json').read_text())['script'] == 'disrnn_score'

    curves = pd.read_csv(cohort / 'curves.csv')                     # sc-disrnn-choose, for the sweep figure
    assert list(curves.columns) == list(choose.CURVE_COLUMNS) and len(curves) == n_tasks * len(plan.steps)
    matrices = pd.read_csv(cohort / 'matrices.csv')
    assert list(matrices.columns) == list(score.MATRIX_COLUMNS)
    assert set(matrices['model']) == set(summary['model']) - {'no history'} | {score.MOUSE}
    assert score.matrix(matrices, 'BE00', 'disrnn all').shape == score.matrix(matrices, 'BE00', score.MOUSE).shape
    towards = pd.read_csv(cohort / 'after_errors.csv')                  # the after-errors check, from the same plays
    assert list(towards.columns) == list(score.AFTER_ERRORS_COLUMNS)
    assert set(towards['model']) == set(matrices['model']) and set(towards['after']) == set(score.AFTER)
    assert len(towards) == len(score.AFTER) * len(matrices.drop_duplicates(['animal', 'fold', 'model']))
    after_matrices = pd.read_csv(cohort / 'matrices_post_error.csv')
    assert list(after_matrices.columns) == list(score.POST_ERROR_COLUMNS)
    assert set(after_matrices['model']) == set(matrices['model'])
    assert score.matrix(after_matrices, 'BE00', score.MOUSE).shape == (score.AFTER_ERRORS_N_BINS,) * 2

    out = cohort / 'latents'
    out.mkdir()
    (out / 'held.csv').write_text('fold\n')                               # a count from before 9 December 2026
    disrnn_latents.main(ARGS)
    assert not (out / 'held.csv').exists() and 'the all-mice network' in capsys.readouterr().out
    table = pd.read_csv(out / 'latents.csv')
    n_choose = 1 * 3 * len(plan.strengths) * plan.copies                 # disRNN round-1 tasks
    assert (table['round'] == 'choose').sum() == 5 * n_choose and 'counted' not in table
    scored = table[table['round'] == 'score']
    assert set(scored['network']) == {'BE00', 'SC00', sweep.ALL}
    reads = latents.strengths_below(pd.read_csv(cohort / 'chosen.csv'), plan.strengths, sweep.ALL)
    first = table[(table['round'] == 'choose') & (table['network'] == sweep.ALL)]
    first = first[[np.isclose(reads[f], v).any() for f, v in zip(first['fold'], first['value'])]]
    readouts = pd.read_csv(out / 'readouts.csv')
    assert set(readouts.loc[readouts['network'] == sweep.ALL, 'animal']) == {'BE00', 'SC00'}
    per_mouse = lambda t: t['open'].sum() + t.loc[t['network'] == sweep.ALL, 'open'].sum()     # noqa: E731
    assert (readouts['round'] == 'score').sum() == per_mouse(scored)          # all-mice: a row for each mouse
    assert (readouts['round'] == 'choose').sum() == 2 * first['open'].sum()   # the chosen strength and below
    assert set(readouts.loc[readouts['round'] == 'choose', 'network']) <= {sweep.ALL}
    rules = pd.read_csv(out / 'rules.csv')
    assert len(rules) == len(readouts) * len(latents.previous_trials()) * DISRNN_RULE_POINTS
    edges = pd.read_csv(out / 'edges.csv')
    assert set(edges['task']) == set(scored['task']) and ('stimulus', 'choice') in set(zip(edges.source, edges.target))
    if len(readouts):
        split = latents.rule_split(latents.orient(rules, readouts), latents.orient(readouts, readouts))
        assert len(split) == len(readouts) and split['category_share'].dropna().between(0, 1).all()

    sweep.task_path(cohort, 'choose', 4).rename(cohort / 'task4.npz')    # left out by sc-disrnn-choose --skip 4:
    choose.write_skipped(cohort, (4,))                                     # sc-disrnn-latents reads the same list
    with pytest.raises(ValueError, match='every copy'):
        disrnn_latents.main(ARGS)
    (cohort / 'task4.npz').rename(sweep.task_path(cohort, 'choose', 4))
    choose.write_skipped(cohort, ())

    records, _ = select_animals(COHORT)                                # the synthetic check: latents against truth
    folds = load_folds(COHORT, 'last')
    tracking = synthetic.tracking_table(cohort, folds, records, plays=2, burn_in=20, jobs=2)
    assert list(tracking.columns) == list(synthetic.TRACKING_COLUMNS)
    open_scored = scored[scored['open']]
    expected = sum(2 if n == sweep.ALL else 1 for n in open_scored['network'])    # all-mice: a row per mouse
    assert len(tracking) == expected and tracking['r'].between(-1, 1).all()
    assert tracking['r_last'].between(-1, 1).all()
    assert (tracking.groupby(['fold', 'animal'])['r_last'].nunique() == 1).all()       # one per mouse and fold
    assert set(zip(tracking['animal'], tracking['true_model'])) <= {('BE00', 'BE'), ('SC00', 'SC')}
    task = int(open_scored['task'].iloc[0])
    params, labels = sweep.load_scored(cohort, task)
    odds = synthetic.true_log_odds(records, folds[labels['fold']].test, plays=2, burn_in=20)
    animal = 'BE00' if labels['network'] == sweep.ALL else labels['network']
    trace = synthetic.session_trace(params, labels['network'], folds[labels['fold']].test, odds, animal)
    assert list(trace.columns[:2]) == ['trial', 'true'] and len(trace) == 60
    assert len(trace.columns) - 2 == open_scored[open_scored['task'] == task].shape[0]
    row = tracking[(tracking['task'] == task) & (tracking['animal'] == animal)].iloc[0]
    column = f"latent {row['latent']}"
    assert row['r'] == pytest.approx(np.corrcoef(trace[column], trace['true'])[0, 1])   # one test session here

    with np.load(sweep.task_path(cohort, 'choose', 0)) as f:          # a round 1 from before 3 December 2026
        kept = {k: f[k] for k in f.files if not k.startswith('step_params/')}
    training.save_npz(sweep.task_path(cohort, 'choose', 0), kept)
    with pytest.raises(SystemExit, match='kept no parameters'):
        disrnn_latents.main(ARGS)
