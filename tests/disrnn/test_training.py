"""Training one network on plain arrays (``sound_categorisation.disrnn.training``): the held-back scores at each
checkpoint, log-probabilities that add up, a stopped run that resumes exactly, a diverging segment trained again with
a fresh key, and no behav_utils or data code.

Needs the ``[disrnn]`` extra; skips itself where JAX, Haiku or disentangled-rnns is missing.
"""

import subprocess
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.disrnn

pytest.importorskip('jax')
pytest.importorskip('haiku')
pytest.importorskip('disentangled_rnns')

import jax  # noqa: E402
from sound_categorisation.disrnn import networks, training  # noqa: E402

N_TRIALS, N_SEQUENCES = 40, 6
MEMORY_NAMES = ['prev_stimulus', 'prev_choice', 'prev_outcome']


def _data(seed=0):
    rng = np.random.default_rng(seed)
    xs = np.zeros((N_TRIALS, N_SEQUENCES, 4), dtype=np.float32)
    xs[..., 0] = rng.uniform(-1, 1, (N_TRIALS, N_SEQUENCES))
    xs[..., 1:] = rng.choice([-1.0, 0.0, 1.0], (N_TRIALS, N_SEQUENCES, 3))
    ys = (rng.random((N_TRIALS, N_SEQUENCES)) < 1 / (1 + np.exp(-xs[..., 0] / 0.2))).astype(np.int32)[..., None]
    ys[:5, 0] = training.NO_TARGET
    return networks.network_inputs(xs), ys


def _disrnn(noiseless=False):
    return networks.make_disrnn(networks.disrnn_config(MEMORY_NAMES, noiseless=noiseless), [0], [1, 2, 3])


def _train(**kw):
    inputs, ys = _data()
    return training.train(_disrnn(), inputs, ys, loss='penalized_categorical', strength=1e-3,
                          schedule=training.Schedule((10, 20, 30), warmup=10), seed=3,
                          make_quiet=_disrnn(noiseless=True), held_back=(inputs, ys), **kw)


def test_held_back_scored_at_each_checkpoint():
    state = _train()
    inputs, ys = _data()
    assert state.done == 3 and len(state.held_back) == 3 and len(state.train_loss) == 3
    for scores in state.held_back:
        assert scores.shape == (N_TRIALS, N_SEQUENCES)
        assert np.isnan(scores[:5, 0]).all()
        assert np.isfinite(scores[ys[..., 0] != training.NO_TARGET]).all() and np.nanmax(scores) <= 0
    apply = training.forward(_disrnn(noiseless=True))
    both = [training.trial_log_likelihoods(apply, state.params, inputs, np.full_like(ys, c)) for c in (0, 1)]
    np.testing.assert_allclose(np.exp(both[0]) + np.exp(both[1]), 1.0, rtol=1e-6)


def test_a_stopped_run_resumes_exactly(tmp_path):
    full = _train()
    path = tmp_path / 'state.npz'

    class Stop(Exception):
        pass

    def stop_after_two(state):
        training.save_state(path, state)
        if state.done == 2:
            raise Stop

    with pytest.raises(Stop):
        _train(on_checkpoint=stop_after_two)
    resumed = _train(state=training.load_state(path, training.Schedule((10, 20, 30), warmup=10)))
    for module, values in full.params.items():
        for name, value in values.items():
            np.testing.assert_array_equal(resumed.params[module][name], value)
    for a, b in zip(full.held_back, resumed.held_back):
        np.testing.assert_array_equal(a, b)
    assert resumed.train_loss == full.train_loss


def _assert_same(a, b):
    assert a.keys() == b.keys()
    for module, values in a.items():
        assert values.keys() == b[module].keys()
        for name, value in values.items():
            np.testing.assert_array_equal(np.asarray(b[module][name]), np.asarray(value))


def test_parameters_kept_at_each_checkpoint_and_through_a_stop(tmp_path):
    kept = _train(keep_params=True)
    assert len(kept.snapshots) == 3 and not _train().snapshots
    _assert_same(kept.snapshots[-1], kept.params)
    arrays = training.stack_params(kept.snapshots)
    assert all(v.shape[0] == 3 for v in arrays.values())
    for i, snapshot in enumerate(kept.snapshots):
        _assert_same(training.params_at(arrays, i), snapshot)
    with pytest.raises(KeyError, match='no checkpoint parameters'):
        training.params_at(training.params_arrays(kept.params), 0)

    path = tmp_path / 'state.npz'

    class Stop(Exception):
        pass

    def stop_after_two(state):
        training.save_state(path, state)
        if state.done == 2:
            raise Stop

    with pytest.raises(Stop):
        _train(keep_params=True, on_checkpoint=stop_after_two)
    schedule = training.Schedule((10, 20, 30), warmup=10)
    resumed = _train(keep_params=True, state=training.load_state(path, schedule))
    for a, b in zip(kept.snapshots, resumed.snapshots, strict=True):
        _assert_same(a, b)

    with pytest.raises(Stop):
        _train(on_checkpoint=stop_after_two)                     # a state that did not keep them
    with pytest.raises(ValueError, match='must start from one that kept them'):
        _train(keep_params=True, state=training.load_state(path, schedule))


def _diverging(monkeypatch, fail):
    """The library's trainer, raising its NaN error on the calls numbered in ``fail`` (1 = the first) instead."""
    real, calls = training._library_train, []

    def library_train(make, data, opt, key, *args):
        calls.append(np.asarray(jax.random.key_data(key) if hasattr(jax.random, 'key_data') else key).tolist())
        if len(calls) in fail:
            raise ValueError('NaN in params')
        return real(make, data, opt, key, *args)

    monkeypatch.setattr(training, '_library_train', library_train)
    return calls


def test_a_diverging_segment_is_trained_again_with_a_fresh_key(monkeypatch, tmp_path, capsys):
    full = _train()
    calls = _diverging(monkeypatch, fail={3})                  # warm-up, checkpoint 0, then checkpoint 1 diverges
    saved = tmp_path / 'state.npz'
    state = _train(keep_params=True, on_checkpoint=lambda s: training.save_state(saved, s))
    assert state.retried == [(1, 1)] and 'segment 1: NaN in params' in capsys.readouterr().out
    assert calls[2] != calls[3] and len(calls) == 5             # the same start, another key, then checkpoint 2
    np.testing.assert_array_equal(state.held_back[0], full.held_back[0])      # unchanged before it
    assert not np.allclose(np.nan_to_num(state.held_back[1]), np.nan_to_num(full.held_back[1]))
    assert training.load_state(saved, training.Schedule((10, 20, 30), warmup=10)).retried == [(1, 1)]
    np.testing.assert_array_equal(training.retried_array(state.retried), [[1, 1]])
    np.testing.assert_array_equal(training.retried_array([]), np.zeros((0, 2), dtype=int))


def test_divergence_past_the_retries_and_other_errors_stop_the_run(monkeypatch):
    _diverging(monkeypatch, fail={2, 3, 4})
    with pytest.raises(ValueError, match='NaN in params'):
        _train(retries=2)                                   # checkpoint 0 diverges three times: two retries
    _diverging(monkeypatch, fail={2})
    assert _train(retries=1).retried == [(0, 1)]

    def broken(*args):
        raise ValueError('something else')

    monkeypatch.setattr(training, '_library_train', broken)
    with pytest.raises(ValueError, match='something else'):
        _train()


def test_schedule_and_parameter_files(tmp_path):
    with pytest.raises(ValueError, match='positive and increasing'):
        training.Schedule((10, 10))
    with pytest.raises(ValueError, match='warmup'):
        training.Schedule((10,), warmup=-1)
    params = _train().params
    path = training.save_npz(tmp_path / 'p.npz', training.params_arrays(params))
    with np.load(path) as f:
        back = training.params_from_arrays(f)
    assert back.keys() == params.keys()
    assert not list(tmp_path.glob('*.tmp.npz'))


def test_training_needs_neither_behav_utils_nor_the_data_code():
    code = ('import sys; import sound_categorisation.disrnn.training; '
            'bad = [m for m in sys.modules if m.startswith(("behav_utils", "sound_categorisation.data", '
            '"sound_categorisation.disrnn.data"))]; print(bad); sys.exit(1 if bad else 0)')
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
