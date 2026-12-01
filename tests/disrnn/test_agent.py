"""A trained network playing sessions itself (``sound_categorisation.disrnn.agent``): fed the mouse's choices it
gives the network's own probabilities on ``data``'s inputs (so its inputs are coded as in training), and its plays
have the right shape, padding and seeding.

Needs the ``[disrnn]`` extra; skips itself where JAX, Haiku or disentangled-rnns is missing.
"""

import numpy as np
import pytest

pytestmark = pytest.mark.disrnn

jax = pytest.importorskip('jax')
pytest.importorskip('haiku')
pytest.importorskip('disentangled_rnns')

from behav_utils.data import session_from_arrays  # noqa: E402
from sound_categorisation.data.cohort import AnimalRecord  # noqa: E402
from sound_categorisation.disrnn import agent, data, networks, sweep, training  # noqa: E402


def _record(animal, n_sessions, rng, n=50):
    sessions = []
    for i in range(n_sessions):
        stim = rng.uniform(-1, 1, n)
        stim[np.abs(stim) < 0.02] = 0.5
        choice = (rng.random(n) < 1 / (1 + np.exp(-stim / 0.2))).astype(float)
        choice[rng.random(n) < 0.1] = np.nan                       # no-response trials
        sessions.append(session_from_arrays(stim, choice, session_idx=i, animal_id=animal))
    return AnimalRecord(animal, sessions, None, None)


@pytest.fixture(scope='module')
def sequences():
    rng = np.random.default_rng(5)
    records = [_record('M1', 4, rng, n=40), _record('M2', 4, rng, n=60)]
    return data.cohort_folds(records, 'session')[0].train


def test_features_are_the_data_features():
    assert agent.FEATURES == data.FEATURES


@pytest.mark.parametrize('kind,all_mice', [('disrnn', False), ('disrnn', True), ('gru', False), ('gru', True)])
def test_fed_the_mouse_choices_it_is_the_trained_network(sequences, kind, all_mice):
    n_subjects = len(sequences.animal_ids) if all_mice else None
    _, quiet, _, _ = sweep.constructors(kind, 1e-3 if kind == 'disrnn' else 4, n_subjects)
    xs, ys, real = sequences.arrays()
    inputs = networks.network_inputs(xs, real, sequences.subjects)
    params = _trained(quiet, inputs, ys, kind)
    logits = np.asarray(training.forward(quiet)(params, inputs))[..., :networks.N_CHOICES]
    expected = np.exp(logits[..., 1]) / np.exp(logits).sum(axis=-1)
    mouse = np.where(ys[..., 0] == training.NO_TARGET, np.nan, ys[..., 0]).astype(float)
    p_b = agent.follow(quiet, params, xs[..., 0], sequences.category_array(), real, sequences.subjects,
                       choices=mouse)
    np.testing.assert_allclose(p_b[real], expected[real], rtol=1e-5, atol=1e-6)
    assert np.isnan(p_b[~real]).all()


def test_plays(sequences):
    _, quiet, _, _ = sweep.constructors('gru', 4, None)
    xs, ys, real = sequences.arrays()
    params = _trained(quiet, networks.network_inputs(xs, real), ys, 'gru')
    args = (quiet, params, xs[..., 0], sequences.category_array(), real, sequences.subjects)
    choices = agent.play(*args, n_plays=3, seed=1)
    assert choices.shape == (3,) + real.shape
    assert np.isnan(choices[:, ~real]).all() and set(np.unique(choices[:, real])) <= {0.0, 1.0}
    np.testing.assert_array_equal(choices, agent.play(*args, n_plays=3, seed=1))
    assert not np.array_equal(choices, agent.play(*args, n_plays=3, seed=2))
    assert not np.array_equal(choices[0], choices[1])                 # the plays are independent
    with pytest.raises(ValueError, match='same shape'):
        agent.play(quiet, params, xs[..., 0], sequences.category_array()[:-1], real)


def _trained(make, inputs, ys, kind):
    """Parameters after a few steps (any parameters would do; trained ones are less of a special case)."""
    loss = 'penalized_categorical' if kind == 'disrnn' else 'categorical'
    return training.train(make, inputs, ys, loss=loss, strength=1e-3, schedule=training.Schedule((5,), warmup=0),
                          seed=0).params
