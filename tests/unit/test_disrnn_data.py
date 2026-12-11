"""disrnn.data: sessions as the networks' arrays, built from behav_utils' sessions, trial filter and
previous-trial view."""

import numpy as np
import pytest
from behav_utils.data import TrialArrays, filter_trials, session_from_arrays
from sound_categorisation.data.cohort import AnimalRecord
from sound_categorisation.disrnn.data import (
    FEATURES,
    NO_TARGET,
    cohort_folds,
    session_arrays,
    trial_features,
)
from sound_categorisation.inference.selection import fold_sessions

STIM, PREV_STIM, PREV_CHOICE, PREV_OUTCOME = range(len(FEATURES))


def _session(stimuli, choices, idx=0, abort=None, animal='M1'):
    return session_from_arrays(np.asarray(stimuli, float), np.asarray(choices, float), session_idx=idx,
                               abort=None if abort is None else np.asarray(abort, bool), animal_id=animal)


def _long(stimuli, choices, abort=None, n_more=10):
    """The given trials, then ``n_more`` correct B trials, so that filter_trials' 10-trial minimum keeps the
    session."""
    abort = np.zeros(len(stimuli), bool) if abort is None else np.asarray(abort, bool)
    return _session(np.r_[stimuli, np.full(n_more, 0.5)], np.r_[choices, np.ones(n_more)],
                    abort=np.r_[abort, np.zeros(n_more, bool)])


def _random_session(idx, rng, n=40, animal='M1', p_no_response=0.1):
    stim = rng.uniform(-1, 1, n)
    stim[np.abs(stim) < 0.02] = 0.5                       # keep stimuli off the boundary
    choice = (rng.random(n) < 1 / (1 + np.exp(-stim / 0.2))).astype(float)
    choice[rng.random(n) < p_no_response] = np.nan
    return _session(stim, choice, idx=idx, animal=animal)


def _record(animal, n_sessions, rng, n=40):
    return AnimalRecord(animal, [_random_session(i, rng, n=n, animal=animal) for i in range(n_sessions)], None, None)


def test_features_code_the_current_and_previous_trial():
    # trial 2 is a no-response; stimuli A, B, B, A, B; choices A, B, -, A, B, all correct when made
    session = _long([-0.5, 0.3, 0.8, -0.2, 0.6], [0, 1, np.nan, 0, 1])
    x, target = trial_features(session_arrays([session])[0])
    x, target = x[:5], target[:5]
    np.testing.assert_allclose(x[:, STIM], [-0.5, 0.3, 0.8, -0.2, 0.6], rtol=1e-6)
    np.testing.assert_allclose(x[:, PREV_STIM], [0.0, -0.5, 0.3, 0.8, -0.2], rtol=1e-6)
    np.testing.assert_array_equal(x[:, PREV_CHOICE], [0, -1, 1, 0, -1])
    np.testing.assert_array_equal(x[:, PREV_OUTCOME], [0, 1, 1, 0, 1])
    np.testing.assert_array_equal(target, [0, 1, NO_TARGET, 0, 1])
    assert x.dtype == np.float32 and target.dtype == np.int32


def test_previous_trial_inputs_are_behav_utils_view_and_the_row_before():
    rng = np.random.default_rng(0)
    sessions = [_random_session(i, rng) for i in range(3)]
    for arrays in session_arrays(sessions):
        x, target = trial_features(arrays)
        np.testing.assert_array_equal(x[:, PREV_CHOICE], np.where(np.isnan(arrays.prev_choice), 0,
                                                                  2 * arrays.prev_choice - 1))
        np.testing.assert_array_equal(x[:, PREV_OUTCOME], np.where(np.isnan(arrays.prev_correct), 0,
                                                                   2 * arrays.prev_correct - 1))
        np.testing.assert_allclose(x[1:, PREV_STIM], x[:-1, STIM], rtol=1e-6)
        responded = target[:-1] != NO_TARGET
        np.testing.assert_array_equal(x[1:, PREV_CHOICE][responded], 2 * target[:-1][responded] - 1)
        np.testing.assert_array_equal(x[1:, PREV_CHOICE][~responded], 0)
        np.testing.assert_array_equal(x[1:, PREV_OUTCOME][responded], 2 * arrays.correct[:-1][responded] - 1)
        assert x[0, PREV_STIM] == x[0, PREV_CHOICE] == x[0, PREV_OUTCOME] == 0
        assert set(np.unique(target)) <= {NO_TARGET, 0, 1}


def test_aborts_are_dropped_and_bridged():
    session = _long([-0.5, 0.3, 0.8, -0.2], [0, np.nan, 1, 0], abort=[False, True, False, False])
    arrays = session_arrays([session])[0]
    x, target = trial_features(arrays)
    assert len(target) == 3 + 10                                 # the abort is not a row
    np.testing.assert_allclose(x[:3, STIM], [-0.5, 0.8, -0.2], rtol=1e-6)
    np.testing.assert_allclose(x[1, [PREV_STIM, PREV_CHOICE, PREV_OUTCOME]], [-0.5, -1, 1], rtol=1e-6)
    expected = TrialArrays.from_sessions(filter_trials([session], trial_type='all'))
    np.testing.assert_array_equal(np.isnan(arrays.prev_choice), np.isnan(expected.prev_choice))


def test_a_session_that_filtering_would_drop_raises():
    with pytest.raises(ValueError, match='dropped 1 of 1'):
        session_arrays([_session([-0.5, 0.3, 0.8], [0, 1, 1])])     # fewer than 10 trials


def test_splits_are_the_fits_splits():
    rng = np.random.default_rng(1)
    sessions = [_random_session(i, rng) for i in range(5)]
    (train, test), = fold_sessions(sessions, split='last')                       # the one definition, in selection
    assert train == sessions[:4] and test == sessions[4:]
    with pytest.raises(ValueError, match='splits'):
        fold_sessions(sessions, split='even_odd')


def _pairs(sequences):
    return {(a, i) for a, i in zip(sequences.animals, sequences.session_index)}


def test_folds_hold_back_each_mouse_latest_training_session():
    rng = np.random.default_rng(2)
    records = [_record('M2', 5, rng), _record('M1', 4, rng)]
    folds = cohort_folds(records, 'session')
    assert [f.fold for f in folds] == [0, 1]
    for f, fold in enumerate(folds):
        expected = {name: set() for name in ('choose', 'held_back', 'train', 'test')}
        for r in records:
            train, test = fold_sessions(r.sessions)[f]
            index = [r.sessions.index(s) for s in train]
            expected['train'] |= {(r.animal_id, i) for i in index}
            expected['held_back'] |= {(r.animal_id, max(index))}            # the latest training session
            expected['choose'] |= {(r.animal_id, i) for i in index if i != max(index)}
            expected['test'] |= {(r.animal_id, r.sessions.index(s)) for s in test}
        for name, pairs in expected.items():
            assert _pairs(getattr(fold, name)) == pairs, (f, name)
        assert not _pairs(fold.train) & _pairs(fold.test)
    (last,) = cohort_folds(records, 'last')
    assert _pairs(last.test) == {('M2', 4), ('M1', 3)}
    assert _pairs(last.held_back) == {('M2', 3), ('M1', 2)}
    assert _pairs(last.choose) == {('M2', 0), ('M2', 1), ('M2', 2), ('M1', 0), ('M1', 1)}


def test_arrays_pad_and_mask_and_subjects_are_stable():
    rng = np.random.default_rng(3)
    records = [_record('M2', 4, rng, n=50), _record('M1', 4, rng, n=30)]
    fold = cohort_folds(records, 'session')[0]
    xs, ys, real = fold.train.arrays()
    n = fold.train.n_trials
    assert xs.shape == (n.max(), fold.train.n_sessions, len(FEATURES)) and ys.shape == (n.max(), len(n), 1)
    for j, k in enumerate(n):
        assert real[:k, j].all() and not real[k:, j].any()
        assert (ys[k:, j, 0] == NO_TARGET).all() and (xs[k:, j] == 0).all()
    assert fold.train.animal_ids == ('M1', 'M2')
    np.testing.assert_array_equal(fold.train.subjects, [1 if a == 'M2' else 0 for a in fold.train.animals])
    category = fold.train.category_array()                  # the task's category: B above the boundary
    for j, k in enumerate(n):
        np.testing.assert_array_equal(category[:k, j], (xs[:k, j, STIM] > 0).astype(float))
        assert np.isnan(category[k:, j]).all()
    one = fold.train.select(['M1'])
    assert set(one.animals) == {'M1'} and (one.subjects == 0).all()
    assert one.arrays()[0].shape[0] == one.n_trials.max() < n.max()
    assert one.category_array().shape == one.arrays()[2].shape
    with pytest.raises(ValueError, match='unknown animals'):
        fold.train.select(['M9'])


def test_too_few_training_sessions_to_hold_one_back_raises():
    rng = np.random.default_rng(4)
    with pytest.raises(ValueError, match='at least two'):
        cohort_folds([_record('M1', 2, rng)], 'session')


def test_one_session_of_a_mouse():
    rng = np.random.default_rng(5)
    records = [_record('M2', 4, rng, n=50), _record('M1', 4, rng, n=30)]
    fold = cohort_folds(records, 'session')[0]
    first = fold.train.session('M2')
    indices = [int(i) for a, i in zip(fold.train.animals, fold.train.session_index) if a == 'M2']
    assert first.animals == ('M2',) and first.session_index == (indices[0],)
    assert first.animal_ids == ('M1', 'M2') and list(first.subjects) == [1]                  # subject kept
    j = list(zip(fold.train.animals, fold.train.session_index)).index(('M2', indices[1]))
    later = fold.train.session('M2', indices[1])
    np.testing.assert_array_equal(later.features[0], fold.train.features[j])
    np.testing.assert_array_equal(later.categories[0], fold.train.categories[j])
    with pytest.raises(ValueError, match='no session 99'):
        fold.train.session('M2', 99)
    with pytest.raises(ValueError, match='unknown animals'):
        fold.train.session('M9')
