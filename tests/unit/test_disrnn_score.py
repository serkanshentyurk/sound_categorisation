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
from sound_categorisation.plotting.disrnn import plot_after_error_matrix, plot_towards_choice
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


# ── the after-errors check ───────────────────────────────────────────────────

def _agent(stimuli, rng, *, lean: str, shift: float = 0.3, sigma: float = 0.3):
    """Choices of a fixed-boundary agent that, after an error only, leans by ``shift`` towards its previous choice
    (``lean='choice'``) or the previous category (``'category'``)."""
    from scipy.stats import norm
    choices = np.zeros(len(stimuli))
    for t, s in enumerate(stimuli):
        p_b = norm.cdf(s / sigma)
        if t and choices[t - 1] != float(stimuli[t - 1] > 0):
            towards_b = choices[t - 1] == 1 if lean == 'choice' else stimuli[t - 1] > 0
            p_b += shift if towards_b else -shift
        choices[t] = float(rng.random() < np.clip(p_b, 0, 1))
    return choices


@pytest.fixture(scope='module')
def long_session():
    """One long session as the library pools it (20,000 trials, some without a response)."""
    from behav_utils.data import session_from_arrays
    rng = np.random.default_rng(3)
    stimuli = rng.uniform(-1, 1, 20_000)
    choices = _agent(stimuli, rng, lean='choice')
    choices[rng.random(stimuli.size) < 0.03] = np.nan
    return pool_arrays([session_from_arrays(stimuli, choices)])


def test_towards_choice_separates_a_choice_trace_from_category_learning(long_session):
    pooled, rng = long_session, np.random.default_rng(4)
    trace = _agent(pooled['stimuli'], rng, lean='choice')
    learner = _agent(pooled['stimuli'], rng, lean='category')
    flat = _agent(pooled['stimuli'], rng, lean='choice', shift=0.0)
    assert score.towards_choice(trace, pooled, 'error')[0] > 0.15
    assert score.towards_choice(learner, pooled, 'error')[0] < -0.15
    assert abs(score.towards_choice(flat, pooled, 'error')[0]) < 0.05
    for choices in (trace, learner, flat):                   # after a correct trial neither agent leans at all
        assert abs(score.towards_choice(choices, pooled, 'correct')[0]) < 0.05
    with pytest.raises(ValueError, match='after'):
        score.towards_choice(trace, pooled, 'errors')


def test_towards_choice_needs_enough_pairs(long_session):
    pooled = {k: (v[:60] if isinstance(v, np.ndarray) and len(v) == len(long_session['stimuli']) else v)
              for k, v in long_session.items()}
    value, n_a, n_b = score.towards_choice(pooled['choices'], pooled, 'error', correct=pooled['correct'])
    assert np.isnan(value) and n_a + n_b < 2 * score.AFTER_ERRORS_MIN_PAIRS


def test_after_errors_reads_the_library_pairs(long_session):
    """The mouse's own choices as one draw: its pairs are the library's post-error pairs, and thin columns are NaN."""
    pooled = long_session
    out = score.after_errors([pooled['choices']], pooled, correct=pooled['correct'])
    value, n_a, n_b, n_draws = out['towards']['error']
    assert value > 0.15 and n_draws == 1
    _, _, info = score.choice_matrices(pooled['choices'], pooled, score.AFTER_ERRORS_N_BINS,
                                       correct=pooled['correct'], trial_filter='post_error')
    assert n_a + n_b == info['total_trials'] == out['n_pairs'].sum()
    assert out['matrix'].shape == (score.AFTER_ERRORS_N_BINS,) * 2
    thin = out['n_pairs'] < score.AFTER_ERRORS_MIN_PAIRS
    assert np.isnan(out['matrix'][:, thin]).all() and np.isfinite(out['matrix'][:, ~thin]).any()
    profile = np.nanmean(out['matrix'], axis=0)             # after an error on an A sound it chose B: P(B) up
    assert profile[1] > 0.1 and profile[2] < -0.1
    # scored by the task, the simulated draws' way, the mouse's own choices give the same
    again = score.after_errors([pooled['choices']], pooled)
    assert again['towards']['error'][0] == pytest.approx(value)


def test_fit_readouts_keep_the_post_correct_matrices(records):
    """BE and SC are simulated once for both readouts; their post-correct matrix is what it was before."""
    from sound_categorisation.inference.selection import simulated_target
    record = next(r for r in records if r.true_model == 'BE')
    pooled = pool_arrays(fold_sessions(record.sessions, 2)[0][1])
    theta = dict(record.true_params)
    matrix, after = score._fit_readouts('BE', theta, pooled, 3, 7)
    before = score.mean_matrix([np.asarray(simulated_target('be', theta, pooled, score.FIT_TARGET, GS_N_BINS,
                                                            SBI_BURN_IN, 7 + k), dtype=float) for k in range(3)])
    np.testing.assert_array_equal(matrix, before)
    assert set(after['towards']) == set(score.AFTER) and after['towards']['error'][3] <= 3


def test_after_errors_tables(records):
    record = records[0]
    train, test = fold_sessions(record.sessions, 2)[0]
    pooled = pool_arrays(test)
    held_out = empirical_target(pooled, score.FIT_TARGET, GS_N_BINS)
    rng = np.random.default_rng(5)
    draws = [_agent(pooled['stimuli'], rng, lean='choice') for _ in range(2)]
    one, two = score.after_errors(draws[:1], pooled), score.after_errors(draws[1:], pooled)
    chosen = pd.DataFrame([{'fold': 0, 'network': n, 'kind': 'disrnn', 'rule': r, 'value': 1e-3, 'step': 10}
                           for n, r in ((record.animal_id, 'own'), ('all', 'own'))])
    scores = pd.DataFrame([{'task': t, 'fold': 0, 'network': n, 'kind': 'disrnn', 'value': 1e-3, 'step': 10,
                            'copy': c, 'animal': record.animal_id}
                           for t, (n, c) in enumerate(((record.animal_id, 0), (record.animal_id, 1), ('all', 0)))])
    after = {0: {record.animal_id: one}, 1: {record.animal_id: two}, 2: {record.animal_id: one}}
    parts = {0: {'sequences': None, 'animals': {record.animal_id: (pooled, held_out, pool_arrays(train))}}}
    towards, matrices = score.after_errors_tables(after, scores, chosen, parts, {(0, record.animal_id, 'SC'): two})
    assert list(towards.columns) == list(score.AFTER_ERRORS_COLUMNS)
    assert list(matrices.columns) == list(score.POST_ERROR_COLUMNS)
    models = {score.MOUSE, 'disrnn own', 'disrnn common', 'disrnn all', 'SC (SBI pooled)'} - {'disrnn common'}
    assert set(towards['model']) == set(matrices['model']) == models
    assert len(towards) == len(models) * len(score.AFTER)
    own = towards[(towards['model'] == 'disrnn own') & (towards['after'] == 'error')].iloc[0]
    values = [r['towards']['error'][0] for r in (one, two) if np.isfinite(r['towards']['error'][0])]
    assert own['towards_choice'] == pytest.approx(np.mean(values)) and own['n_draws'] == len(values)
    mouse = score.after_errors([pooled['choices']], pooled, correct=pooled['correct'])
    np.testing.assert_allclose(score.matrix(matrices, record.animal_id, score.MOUSE), mouse['matrix'], equal_nan=True)


def test_reading_the_after_errors_tables(draws):
    towards = pd.DataFrame(
        [{'animal': a, 'fold': f, 'model': m, 'after': 'error', 'towards_choice': v + 0.01 * f, 'n_after_a': 50,
          'n_after_b': 50, 'n_draws': 1}
         for a, base in (('M1', 0.10), ('M2', 0.20), ('M3', 0.15), ('M4', 0.12), ('M5', 0.18), ('M6', 0.11))
         for f in (0, 1)
         for m, v in ((score.MOUSE, base), ('BE (SBI pooled)', -base), ('SC (SBI pooled)', base - 0.3))])
    wide = score.towards_by_mouse(towards)
    assert wide.loc['M1', score.MOUSE] == pytest.approx(0.105) and wide.loc['M2', 'BE (SBI pooled)'] == pytest.approx(-0.195)
    tests = score.towards_tests(towards).set_index('model')
    assert set(tests.index) == {'BE (SBI pooled)', 'SC (SBI pooled)'}
    assert tests.loc['BE (SBI pooled)', 'n'] == 6 and tests.loc['BE (SBI pooled)', 'p'] == pytest.approx(0.03125)
    assert tests.loc['SC (SBI pooled)', 'difference'] == pytest.approx(0.3)

    cells = []
    for a, fill in (('M1', 0.1), ('M2', 0.3), ('M3', np.nan)):
        for f in (0, 1):
            for i in range(2):
                for j in range(2):
                    v = np.nan if (a == 'M2' and j == 1) else fill
                    cells.append({'animal': a, 'fold': f, 'model': score.MOUSE, 'row': i, 'col': j, 'value': v,
                                  'n_pairs': 30.0 if j == 0 else 10.0})
    table = pd.DataFrame(cells, columns=list(score.POST_ERROR_COLUMNS))
    average, pairs = score.cohort_matrix(table, score.MOUSE)
    assert average.matrix[0, 0] == pytest.approx(0.2)                       # M1 and M2; M3 has none
    assert np.isnan(average.matrix[0, 1])                                  # only M1 of three: below half
    np.testing.assert_array_equal(average.coverage[0], [2, 1])
    np.testing.assert_array_equal(pairs, [180.0, 60.0])                     # 3 mice x 2 folds
    with pytest.raises(KeyError, match='after errors'):
        score.cohort_matrix(table, 'gru all')
    draws(plot_towards_choice, wide)                                        # both tables draw
    draws(plot_after_error_matrix, average, pairs, title='mice, after errors')


def test_fit_readouts_reads_the_saved_fits(records, tmp_path):
    """``fit_readouts`` reads each saved posterior median once and returns both readouts under the same keys; a mouse
    without a saved fit is left out."""
    from sound_categorisation.inference.blocked_update import posterior_path
    from sound_categorisation.inference.cv_utils import save_cv_result
    record = next(r for r in records if r.true_model == 'BE')
    theta = dict(record.true_params)
    save_cv_result(posterior_path(tmp_path, record.animal_id, 'BE'), record.animal_id, 'BE', [], 'update_matrix',
                   posterior={'point_estimate': theta})
    folds = cohort_folds(records, 'session')
    parts = score.test_parts(records, folds, 'session')
    matrices, after = score.fit_readouts(parts, tmp_path, n_sims=2, seed=11)
    assert set(matrices) == set(after) == {(f, record.animal_id, 'BE') for f in parts}
    for (fold, animal, model), m in matrices.items():
        pooled = parts[fold]['animals'][animal][0]
        expected = score._fit_readouts(model, theta, pooled, 2, 11 + 1000 * fold)
        np.testing.assert_array_equal(m, expected[0])
        assert after[(fold, animal, model)]['towards'] == expected[1]['towards']
    again, _ = score.fit_readouts(parts, tmp_path, n_sims=2, seed=11, jobs=2)
    for key, m in matrices.items():
        np.testing.assert_array_equal(again[key], m)


def test_group_matrix_averages_the_mice_given():
    cells = []
    for a, fill, model in (('M1', 0.1, score.MOUSE), ('M2', 0.3, score.MOUSE), ('M3', -0.2, score.MOUSE),
                           ('M1', 0.0, 'BE (SBI pooled)')):
        for f in (0, 1):
            for i in range(2):
                for j in range(2):
                    v = np.nan if (a == 'M2' and j == 1) else fill + 0.1 * f
                    cells.append({'animal': a, 'fold': f, 'model': model, 'row': i, 'col': j, 'value': v})
    table = pd.DataFrame(cells, columns=list(score.MATRIX_COLUMNS))
    both = score.group_matrix(table, score.MOUSE, ['M1', 'M2'])
    assert both.n_sources == 2 and both.trial_filter == 'post_correct'
    assert both.matrix[0, 0] == pytest.approx(0.25)                          # folds, then mice, averaged
    assert both.matrix[1, 1] == pytest.approx(0.15)                          # M1 alone: half of two
    everyone = score.group_matrix(table, score.MOUSE)
    assert everyone.n_sources == 3 and everyone.matrix[0, 0] == pytest.approx((0.15 + 0.35 - 0.15) / 3)
    assert everyone.matrix[0, 1] == pytest.approx(0.0) and everyone.coverage[0, 1] == 2   # M1 and M3: 2 of 3
    assert np.isnan(score.group_matrix(table, score.MOUSE, min_share=1.0).matrix[0, 1])    # every mouse needed
    fit = score.group_matrix(table, 'BE (SBI pooled)', ['M1', 'M2'])         # M2 has no fit: left out
    assert fit.n_sources == 1 and fit.matrix[0, 0] == pytest.approx(0.05)
    assert score.group_matrix(table, score.MOUSE, trial_filter='post_error').trial_filter == 'post_error'
    with pytest.raises(KeyError, match='no'):
        score.group_matrix(table, 'BE (SBI pooled)', ['M2', 'M3'])
