"""Tests for models.simulate.simulate_choices (the single params->choices core) and boundary_log_odds (a model's state
on a session whose choices are known, as the log-odds of B at the category boundary)."""

import numpy as np
import pytest
from sound_categorisation.inference.types import ModelType, get_default_param_configs
from sound_categorisation.models.simulate import _core, boundary_log_odds, simulate_choices


def _mid(model):
    return {n: 0.5 * (c.bounds[0] + c.bounds[1])
            for n, c in get_default_param_configs(model).items()}


def _stim(n=300, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.uniform(-1, 1, n)
    return s, (s > 0).astype(int)


class TestSimulateChoices:

    @pytest.mark.parametrize('model', [ModelType.BE, ModelType.SC])
    def test_shape_and_binary(self, model):
        s, c = _stim()
        ch = simulate_choices(model, _mid(model), s, c, burn_in=200, seed=1)
        assert ch.shape == (300,)
        finite = ch[np.isfinite(ch)]
        assert set(np.unique(finite)) <= {0.0, 1.0}

    @pytest.mark.parametrize('model_id', ['be', 'sc'])
    def test_string_id_accepted(self, model_id):
        model = ModelType.BE if model_id == 'be' else ModelType.SC
        s, c = _stim()
        ch = simulate_choices(model_id, _mid(model), s, c, burn_in=200, seed=1)
        assert ch.shape == (300,)

    def test_reproducible(self):
        s, c = _stim(seed=3)
        a = simulate_choices(ModelType.BE, _mid(ModelType.BE), s, c,
                             burn_in=200, seed=7)
        b = simulate_choices(ModelType.BE, _mid(ModelType.BE), s, c,
                             burn_in=200, seed=7)
        assert np.array_equal(a, b)

    def test_enum_equals_string(self):
        s, c = _stim(seed=5)
        a = simulate_choices(ModelType.BE, _mid(ModelType.BE), s, c,
                             burn_in=200, seed=9)
        b = simulate_choices('be', _mid(ModelType.BE), s, c,
                             burn_in=200, seed=9)
        assert np.array_equal(a, b)

    def test_unknown_model_raises(self):
        s, c = _stim()
        with pytest.raises(ValueError):
            simulate_choices('xyz', {}, s, c)


class TestBoundaryLogOdds:

    @staticmethod
    def _free_run(model, s, c, seed=7, burn_in=200, params=None):
        core, p = _core(model, params or _mid(ModelType(model)))
        state = core.create_initial_state(burn_in=burn_in, params=p, seed=seed)
        return core.simulate_session(p, state, s, c, np.random.default_rng(seed), return_history=True)

    @pytest.mark.parametrize('model', ['be', 'sc'])
    def test_forcing_its_own_choices_replays_the_run(self, model):
        s, c = _stim(seed=4)
        choices, p_b, _, _ = self._free_run(model, s, c)
        assert np.array_equal(choices, simulate_choices(model, _mid(ModelType(model)), s, c, burn_in=200, seed=7))
        core, p = _core(model, _mid(ModelType(model)))
        state = core.create_initial_state(burn_in=200, params=p, seed=7)
        forced = core.simulate_session(p, state, s, c, np.random.default_rng(7), return_history=True,
                                       forced_choices=choices.astype(int))
        np.testing.assert_array_equal(forced[0], choices)
        np.testing.assert_array_equal(forced[1], p_b)

    @pytest.mark.parametrize('model', ['be', 'sc'])
    def test_predicts_the_choices_at_the_boundary(self, model):
        """On sounds near the boundary, the log-odds (the percept noise averaged) predicts the model's own choices
        better than chance."""
        s, c = _stim(n=600, seed=4)
        choices = self._free_run(model, s, c)[0]
        odds = boundary_log_odds(model, _mid(ModelType(model)), s, c, choices, burn_in=200, seed=7)
        assert odds.shape == s.shape and np.isfinite(odds).all()
        near = np.abs(s) < 0.05
        p = 1 / (1 + np.exp(-odds[near]))
        log_lik = np.mean(np.where(choices[near] == 1, np.log(p), np.log(1 - p)))
        assert log_lik > np.log(0.5) + 0.03

    def test_the_choices_drive_sc_and_not_be(self):
        s, c = _stim(seed=4)
        for model, changes in (('be', False), ('sc', True)):
            own = self._free_run(model, s, c)[0]
            a = boundary_log_odds(model, _mid(ModelType(model)), s, c, own, burn_in=200, seed=7)
            b = boundary_log_odds(model, _mid(ModelType(model)), s, c, 1.0 - own, burn_in=200, seed=7)
            assert (not np.allclose(a, b)) == changes
        own = self._free_run('sc', s, c)[0]
        own[::5] = np.nan                                                    # no response: skipped
        assert np.isfinite(boundary_log_odds('sc', _mid(ModelType.SC), s, c, own, burn_in=200, seed=7)).all()
        with pytest.raises(ValueError, match='category'):
            boundary_log_odds('be', _mid(ModelType.BE), s, np.where(c > 0, np.nan, 0.0), own, burn_in=200)
