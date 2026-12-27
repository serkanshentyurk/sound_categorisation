"""Tests for inference.selection.condition_sbi (held-out UM/CP CV producer).

A stub net stands in for a trained AmortisedSBI (returning a fixed point
estimate), so the conditioning machinery -- fold split, within-session trial
split, fit_update_matrix, simulate_choices, matrix_error -- is exercised without
torch. condition_sbi only PRODUCES per-rep MSE results; the BE-vs-SC winner is
cv_utils.compare_models and is tested there, not here.
"""

import numpy as np
import pytest
from behav_utils.data import pool_arrays, session_from_arrays
from sound_categorisation.data.stimuli import sample_distribution
from sound_categorisation.inference.selection import condition_sbi, fold_sessions
from sound_categorisation.inference.types import ModelType
from sound_categorisation.models.priors import prior_bounds
from sound_categorisation.models.simulate import simulate_choices


def _mid(m):
    return {n: 0.5 * (lo + hi) for n, (lo, hi) in prior_bounds(m).items()}


class _StubNet:
    """Mimics AmortisedSBI.condition: returns a fixed point estimate.

    ``N`` selects the path in condition_sbi (1 -> single-session, else multi).
    ``raise_on_condition`` emulates a degenerate (NaN-stat) observation, which
    the real condition() rejects with ValueError -- used to test skipping.
    """

    def __init__(self, params, N=15, burn_in=200, raise_on_condition=False):
        self.params = dict(params)
        self.N = N
        self.burn_in = burn_in
        self._raise = raise_on_condition

    def condition(self, sessions, n_samples=50):
        if self._raise:
            raise ValueError('non-finite stats (stub)')
        return {
            'point_estimate': dict(self.params),
            'param_names': list(self.params),
            'theta_median': np.array(list(self.params.values())),
        }


def _be_sessions(n=6, n_trials=300, seed0=100):
    be = _mid(ModelType.BE)
    out = []
    for i in range(n):
        rng = np.random.default_rng(seed0 + i)
        s, c = sample_distribution(n_trials, 'uniform', rng=rng)
        ch = simulate_choices(ModelType.BE, be, s, c, burn_in=200, seed=seed0 + i)
        out.append(session_from_arrays(s, ch, c, session_idx=i,
                                       distribution='uniform'))
    return out, be


# ── multi-session path (pooled / moments; net.N > 1) ─────────────────────────

class TestConditionMulti:

    def test_result_structure(self):
        sessions, be = _be_sessions()
        res = condition_sbi(sessions, _StubNet(be, N=15), ModelType.BE,
                            n_repeats=4, n_posterior_samples=10, seed=0)
        assert isinstance(res, list) and len(res) == 4          # one per repeat
        assert [r['rep'] for r in res] == [0, 1, 2, 3]
        for r in res:
            assert set(r) == {'rep', 'test_error', 'best_params', 'fold_errors'}
            assert np.isfinite(r['test_error'])
            assert isinstance(r['best_params'], dict)           # all-session theta
            assert len(r['fold_errors']) == 2                   # one per CV half, fold order
            assert r['test_error'] == pytest.approx(np.mean(r['fold_errors']))

    def test_best_params_stable_across_reps(self):
        # one all-session conditioning -> identical recovered params every rep
        sessions, be = _be_sessions()
        res = condition_sbi(sessions, _StubNet(be, N=15), ModelType.BE,
                            n_repeats=3, n_posterior_samples=10)
        assert all(r['best_params'] == res[0]['best_params'] for r in res)

    def test_conditional_psych_target(self):
        sessions, be = _be_sessions()
        res = condition_sbi(sessions, _StubNet(be, N=15), ModelType.BE,
                            fit_target='conditional_psych',
                            n_repeats=2, n_posterior_samples=10)
        assert len(res) == 2 and all(np.isfinite(r['test_error']) for r in res)

    def test_too_few_sessions_raises(self):
        sessions, be = _be_sessions(n=1)
        with pytest.raises(ValueError):
            condition_sbi(sessions, _StubNet(be, N=15), ModelType.BE)

    def test_degenerate_obs_skipped(self):
        sessions, be = _be_sessions()
        res = condition_sbi(sessions, _StubNet(be, N=15, raise_on_condition=True),
                            ModelType.BE, n_repeats=4, n_posterior_samples=10)
        assert res == []                                        # every rep skipped

    def test_split_last_conditions_on_the_sessions_before_the_last(self):
        sessions, be = _be_sessions(n=5)
        seen = []

        class Recording(_StubNet):
            def condition(self, sessions, n_samples=50):
                seen.append(tuple(s.session_idx for s in sessions))
                return super().condition(sessions, n_samples)

        res = condition_sbi(sessions, Recording(be, N=15), ModelType.BE, n_repeats=2, n_posterior_samples=10,
                            seed=0, best_params=be, split='last')
        assert len(res) == 2 and all(len(r['fold_errors']) == 1 for r in res)      # one fold
        assert set(seen) == {(0, 1, 2, 3)}                                          # never the last session
        (train, test), = fold_sessions(sessions, split='last')
        assert [s.session_idx for s in train] == [0, 1, 2, 3] and [s.session_idx for s in test] == [4]


# ── single-session path (net.N == 1) ─────────────────────────────────────────

class TestConditionSingle:

    def test_per_session_entries(self):
        sessions, be = _be_sessions(n=5)
        res = condition_sbi(sessions, _StubNet(be, N=1), ModelType.BE,
                            n_posterior_samples=10, seed=0)
        assert isinstance(res, list) and 1 <= len(res) <= 5     # one per usable session
        for r in res:
            assert set(r) == {'rep', 'test_error', 'best_params', 'n_valid'}
            assert r['rep'] in range(5)
            assert np.isfinite(r['test_error'])
            assert r['n_valid'] > 0
            assert isinstance(r['best_params'], dict)

    def test_rep_is_session_index_and_n_valid_correct(self):
        sessions, be = _be_sessions(n=3, n_trials=300)
        res = condition_sbi(sessions, _StubNet(be, N=1), ModelType.BE,
                            n_posterior_samples=10)
        for r in res:
            ch = sessions[r['rep']].get_arrays()['choices']     # rep maps back to session
            assert r['n_valid'] == int(np.sum(~np.isnan(ch)))

    def test_single_does_not_require_two_sessions(self):
        sessions, be = _be_sessions(n=1)                        # unlike the multi path
        res = condition_sbi(sessions, _StubNet(be, N=1), ModelType.BE,
                            n_posterior_samples=10)
        assert len(res) == 1

    def test_short_session_skipped(self):
        sessions, be = _be_sessions(n=1, n_trials=6)            # < 8 trials -> unsplittable
        res = condition_sbi(sessions, _StubNet(be, N=1), ModelType.BE,
                            n_posterior_samples=10)
        assert res == []

    def test_degenerate_session_skipped(self):
        sessions, be = _be_sessions(n=3)
        res = condition_sbi(sessions, _StubNet(be, N=1, raise_on_condition=True),
                            ModelType.BE, n_posterior_samples=10)
        assert res == []                                        # all sessions skipped


# ── shared guards ────────────────────────────────────────────────────────────

class TestConditionGuards:

    def test_bad_fit_target_raises(self):
        sessions, be = _be_sessions()
        with pytest.raises(ValueError):
            condition_sbi(sessions, _StubNet(be, N=15), ModelType.BE,
                          fit_target='bogus')

    def test_single_session_network_has_no_split_2(self):
        sessions, be = _be_sessions()
        with pytest.raises(ValueError, match='no split'):
            condition_sbi(sessions, _StubNet(be, N=1), ModelType.BE, split='last')


# ── trials without an answer ─────────────────────────────────────────────────

def test_unanswered_trials_are_skipped_as_in_the_grid_search():
    """A fit's held-out simulation makes no choice and learns nothing on the trials the animal did not answer, so SBI
    and the grid search score the same parameters alike."""
    from sound_categorisation.inference.grid_search import simulate_model_matrices
    from sound_categorisation.inference.selection import simulated_choices, simulated_target
    rng = np.random.default_rng(3)
    s, c = sample_distribution(400, 'uniform', rng=rng)
    choices = c.astype(float)
    choices[rng.random(400) < 0.15] = np.nan
    pooled = pool_arrays([session_from_arrays(s, choices, c, session_idx=0, distribution='uniform')])
    skipped = pooled['no_response']
    for model in ('be', 'sc'):
        params = _mid(ModelType(model))
        got = simulated_choices(model, params, pooled, 200, 5)
        np.testing.assert_array_equal(np.isnan(got), skipped)
        assert not np.array_equal(got[~skipped], simulate_choices(model, params, s, c, burn_in=200, seed=5)[~skipped])
        um, _ = simulate_model_matrices(model, pooled['stimuli'], pooled['categories'], skipped,
                                        pooled['prev_has_prev'], params, seed=5, burn_in=200, n_bins=6)
        np.testing.assert_array_equal(simulated_target(model, params, pooled, 'update_matrix', 6, 200, 5), um)


# ── update_matrices (the figures' matrices with their conditional curves) ────

def test_update_matrices_for_the_data_and_each_fit():
    from behav_utils.data import pool_arrays
    from sound_categorisation.inference.selection import empirical_target, simulated_target, update_matrices
    sessions, be = _be_sessions(n=3, n_trials=400)
    pooled = pool_arrays(sessions)
    sc = _mid(ModelType.SC)
    got = update_matrices(pooled, {'BE': be, 'SC': sc}, 6, n_sims=3, burn_in=200, seed=7)
    assert set(got) == {'data', 'BE', 'SC'}
    data = got['data']
    np.testing.assert_allclose(data.matrix, empirical_target(pooled, 'update_matrix', 6), equal_nan=True)
    assert data.trial_filter == 'post_correct' and data.conditional.shape == (6, 6)
    np.testing.assert_allclose(data.matrix, data.conditional - data.unconditional[:, None], atol=1e-12)
    assert data.n_pairs.sum() <= data.n_trials and data.n_sources == 1
    # a fit: the cell-wise mean of its simulations, each seeded seed + k, as simulated_target makes one
    one = [simulated_target('be', be, pooled, 'update_matrix', 6, burn_in=200, seed=7 + k) for k in range(3)]
    np.testing.assert_allclose(got['BE'].matrix, np.nanmean(one, axis=0), atol=1e-12)
    assert got['BE'].n_sources == 3 and np.isfinite(got['SC'].unconditional).all()


def test_animal_update_matrices_per_animal_and_jobs():
    from types import SimpleNamespace

    from behav_utils.data import pool_arrays
    from sound_categorisation.inference.selection import animal_update_matrices, update_matrices
    sessions, be = _be_sessions(n=2, n_trials=300)
    records = [SimpleNamespace(animal_id='M2', sessions=sessions[1:]), SimpleNamespace(animal_id='M1', sessions=sessions),
               SimpleNamespace(animal_id='M3', sessions=sessions)]                  # M3: no fits, left out
    fits = {'M1': {'BE': be}, 'M2': {'BE': be, 'SC': _mid(ModelType.SC)}}
    got = animal_update_matrices(records, fits, 6, n_sims=2, burn_in=200, seed=3)
    assert list(got) == ['M1', 'M2'] and set(got['M2']) == {'data', 'BE', 'SC'}
    want = update_matrices(pool_arrays(sessions), fits['M1'], 6, n_sims=2, burn_in=200, seed=3)
    np.testing.assert_allclose(got['M1']['BE'].matrix, want['BE'].matrix, equal_nan=True)
    two = animal_update_matrices(records, fits, 6, n_sims=2, burn_in=200, seed=3, jobs=2)
    np.testing.assert_allclose(two['M2']['SC'].matrix, got['M2']['SC'].matrix, equal_nan=True)


def test_model_matrix_is_the_model_on_fresh_uniform_sessions():
    from behav_utils.data import pool_arrays
    from sound_categorisation.inference.selection import empirical_target, model_matrix
    from sound_categorisation.inference.simulator import simulate_sessions
    be = _mid(ModelType.BE)
    got = model_matrix('BE', be, 6, n_sessions=3, n_trials=200, burn_in=100, seed=5)
    assert got.shape == (6, 6) and np.isfinite(got).any()
    sessions = simulate_sessions('be', be, ['uniform'] * 3, 200, 100, np.random.default_rng(5))
    np.testing.assert_allclose(got, empirical_target(pool_arrays(sessions), 'update_matrix', 6), equal_nan=True)
    np.testing.assert_allclose(model_matrix('be', be, 6, n_sessions=3, n_trials=200, burn_in=100, seed=5), got,
                               equal_nan=True)                                    # seeded; the name in any case
