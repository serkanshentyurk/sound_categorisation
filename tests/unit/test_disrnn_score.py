"""Scoring the disRNNs and GRUs beside BE and SC (``sound_categorisation.disrnn.score``): the update-matrix error
is the noise floor's (BE's choices through it give exactly the floor's true-model score), the no-history
likelihood, and the summary table. No JAX: the networks themselves are scored in ``tests/disrnn/test_sweep.py``."""

import numpy as np
import pandas as pd
import pytest
from behav_utils.data import pool_arrays
from sound_categorisation.cli.make_synthetic_cohort import make_cohort
from sound_categorisation.data.cohort import select_animals
from sound_categorisation.disrnn import score
from sound_categorisation.disrnn.data import cohort_folds
from sound_categorisation.inference.noise_floor import animal_noise_floor
from sound_categorisation.inference.selection import empirical_target, fold_sessions
from sound_categorisation.models.simulate import simulate_choices
from sound_categorisation.settings import GS_N_BINS, SBI_BURN_IN


@pytest.fixture(scope='module')
def records(tmp_path_factory):
    root = tmp_path_factory.mktemp('data')
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv('SC_DATA_ROOT', str(root))
        make_cohort('synthetic_score', distribution='uniform', n_per_model=1, n_sessions=5, trials=400, burn_in=200,
                    seed=2)
        return select_animals('synthetic_score')[0]


def test_be_through_the_scoring_is_the_noise_floor_true_model(records):
    record = next(r for r in records if r.true_model == 'BE')
    sessions, seed, repeats = record.sessions, 0, 3
    floor = animal_noise_floor(sessions, truth=(record.true_model, record.true_params), splits=['session'],
                               repeats=repeats, seed=seed)[0][0]['true_model']
    halves = [pool_arrays(test) for _, test in fold_sessions(sessions, 2)]
    by_direction = []
    for k, test in enumerate(halves[::-1]):        # fit on one half, scored on the other, as the floor does
        held_out = empirical_target(test, score.FIT_TARGET, GS_N_BINS)
        draws = [simulate_choices(record.true_model, record.true_params, test['stimuli'], test['categories'],
                                  SBI_BURN_IN, seed + 1000 * k + r) for r in range(repeats)]
        by_direction.append(np.mean(score.um_errors(draws, test, held_out)))
    assert np.isfinite(floor) and np.mean(by_direction) == pytest.approx(floor, rel=1e-12)


def test_no_history_likelihood(records):
    folds = cohort_folds(records, 'session')
    table = score.no_history(score.test_parts(records, folds, 'session'))
    assert len(table) == 2 * len(records)
    assert (table['log_lik'] < 0).all() and (np.exp(table['log_lik']) > 0.5).all()
    assert (table['n_trials'] > 0).all()


def test_summary():
    chosen = pd.DataFrame([
        {'fold': f, 'network': n, 'kind': 'disrnn', 'rule': r, 'value': 1e-3, 'step': 10}
        for f in (0, 1) for n, r in (('M1', 'own'), ('M1', 'common'), ('all', 'own'))])
    scores = pd.DataFrame([
        {'fold': f, 'network': n, 'kind': 'disrnn', 'value': 1e-3, 'step': 10, 'copy': c, 'animal': 'M1',
         'um_error': 0.02 + 0.01 * f + 0.002 * c, 'log_lik': -0.5 - 0.1 * f, 'n_trials': 100 * (f + 1)}
        for f in (0, 1) for n in ('M1', 'all') for c in (0, 1)])
    references = pd.DataFrame({'fold': [0, 1], 'animal': ['M1', 'M1'], 'log_lik': [-0.6, -0.6],
                               'n_trials': [100, 200]})
    floor = pd.DataFrame({'animal': ['M1', 'M1'], 'split': ['session', 'within'], 'floor': [0.02, 0.5],
                          'no_history': [0.03, 0.6]})
    errors = {'grid search': pd.DataFrame({'animal': ['M1', 'M1'], 'model': ['BE', 'SC'], 'error': [0.025, 0.04]})}
    out = score.summary(scores, chosen, references, floor, errors).set_index(['model', 'stat'])['value']
    assert out[('disrnn own', 'um_error')] == pytest.approx(np.mean([0.021, 0.031]))      # copies, then folds
    assert out[('disrnn own', 'likelihood')] == pytest.approx(np.exp((-0.5 * 100 - 0.6 * 200) / 300))
    assert out[('disrnn common', 'um_error')] == out[('disrnn own', 'um_error')]
    assert ('disrnn all', 'um_error') in out.index
    assert out[('no history', 'likelihood')] == pytest.approx(np.exp(-0.6))
    assert out[('no history', 'over_floor')] == pytest.approx(1.5)                      # the session split
    assert out[('BE (grid search)', 'over_floor')] == pytest.approx(1.25)
    assert out[('disrnn own', 'over_floor')] == pytest.approx(0.026 / 0.02)
    assert ('floor', 'over_floor') not in out.index
    assert ('true model', 'um_error') not in out.index                     # a real cohort's floor has none
    synthetic = floor.assign(true_model=[0.021, 0.55])
    out = score.summary(scores, chosen, references, synthetic).set_index(['model', 'stat'])['value']
    assert out[('true model', 'over_floor')] == pytest.approx(1.05)        # the session split's
    last = pd.concat([synthetic, pd.DataFrame({'animal': ['M1'], 'split': ['last'], 'floor': [0.04],
                                               'no_history': [0.05], 'true_model': [0.05]})])
    out = score.summary(scores, chosen, references, last, split='last').set_index(['model', 'stat'])['value']
    assert out[('floor', 'um_error')] == pytest.approx(0.04) and out[('true model', 'over_floor')] == pytest.approx(1.25)
    scores.loc[scores['fold'] == 1, 'um_error'] = np.nan             # a fold too short for a matrix: NaN, as a fit's
    out = score.summary(scores, chosen, references).set_index(['model', 'stat'])['value']
    assert np.isnan(out[('disrnn own', 'um_error')]) and np.isfinite(out[('disrnn own', 'likelihood')])


def test_matrices_kept_for_the_figures(records):
    record = records[0]
    train, test = fold_sessions(record.sessions, 2)[0]
    pooled = pool_arrays(test)
    held_out = empirical_target(pooled, score.FIT_TARGET, GS_N_BINS)
    draws = [simulate_choices('be', {'sigma_percep': 0.15, 'A_repulsion': 0.1, 'eta_learning': 0.3, 'eta_relax': 0.1},
                              pooled['stimuli'], pooled['categories'], burn_in=SBI_BURN_IN, seed=s) for s in (0, 1)]
    played = score.play_matrices(draws, pooled)
    assert score.um_errors(draws, pooled, held_out) == [pytest.approx(e) for e in
                                                        [score.matrix_error(held_out, m) for m in played]]
    mean = score.mean_matrix(played)
    np.testing.assert_allclose(mean, np.nanmean(played, axis=0), equal_nan=True)
    assert np.isnan(score.mean_matrix([np.full((2, 2), np.nan), np.full((2, 2), np.nan)])).all()

    chosen = pd.DataFrame([{'fold': 0, 'network': n, 'kind': 'disrnn', 'rule': r, 'value': 1e-3, 'step': 10}
                           for n, r in ((record.animal_id, 'own'), (record.animal_id, 'common'), ('all', 'own'))])
    scores = pd.DataFrame([{'task': t, 'fold': 0, 'network': n, 'kind': 'disrnn', 'value': 1e-3, 'step': 10,
                            'copy': c, 'animal': record.animal_id}
                           for t, (n, c) in enumerate(((record.animal_id, 0), (record.animal_id, 1), ('all', 0)))])
    matrices = {0: {record.animal_id: played[0]}, 1: {record.animal_id: played[1]}, 2: {record.animal_id: mean}}
    parts = {0: {'sequences': None, 'animals': {record.animal_id: (pooled, held_out, pool_arrays(train))}}}
    fits = {(0, record.animal_id, 'BE'): played[0]}
    table = score.matrix_table(matrices, scores, chosen, parts, fits)
    assert list(table.columns) == list(score.MATRIX_COLUMNS)
    assert set(table['model']) == {score.MOUSE, 'disrnn own', 'disrnn common', 'disrnn all', 'BE (SBI pooled)'}
    np.testing.assert_allclose(score.matrix(table, record.animal_id, score.MOUSE), held_out, equal_nan=True)
    np.testing.assert_allclose(score.matrix(table, record.animal_id, 'disrnn own'), mean, equal_nan=True)
    with pytest.raises(KeyError, match='no'):
        score.matrix(table, record.animal_id, 'gru own')


def test_floor_view():
    rows = [('M1', 'floor', 'um_error', 0.02), ('M1', 'no history', 'over_floor', 1.5),
            ('M1', 'BE (SBI pooled)', 'over_floor', 1.1), ('M1', 'disrnn own', 'over_floor', 1.05),
            ('M1', 'true model', 'over_floor', 0.98),
            ('M2', 'floor', 'um_error', 0.01), ('M2', 'no history', 'over_floor', 1.2)]
    view = score.floor_view(pd.DataFrame(rows, columns=list(score.SUMMARY_COLUMNS))).set_index('animal')
    assert view.loc['M1', 'floor'] == 0.02 and view.loc['M1', 'no_history'] == 1.5
    assert view.loc['M1', 'BE'] == 1.1 and view.loc['M1', 'disrnn own'] == 1.05 and np.isnan(view.loc['M2', 'BE'])
    assert view.loc['M1', 'true_model'] == 0.98
