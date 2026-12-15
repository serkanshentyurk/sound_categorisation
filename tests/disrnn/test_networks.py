"""The four networks of thesis analysis 5 (``sound_categorisation.disrnn.networks``), on plain arrays: without the
two changes the disRNNs are the library's, the penalty is zero on padding, with the latents shut off from the choice
history has no effect, the library's tools read the parameters, all four learn from random arrays with the library's
trainer, and the module needs neither behav_utils nor the project's data code.

Needs the ``[disrnn]`` extra; skips itself where JAX, Haiku or disentangled-rnns is missing.
"""

import subprocess
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.disrnn

jax = pytest.importorskip('jax')
hk = pytest.importorskip('haiku')
pytest.importorskip('disentangled_rnns')

import jax.numpy as jnp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import optax  # noqa: E402
from disentangled_rnns.library import bottleneck_graph, disrnn, multisubject_disrnn, plotting, rnn_utils  # noqa: E402
from sound_categorisation.disrnn import networks  # noqa: E402

MEMORY_NAMES = ['prev_stimulus', 'prev_choice', 'prev_outcome']
CHOICE, MEMORY = [0], [1, 2, 3]     # the project's roles: the sound to the choice, the previous trial to the memory
N_TRIALS, N_SEQUENCES, N_SUBJECTS = 40, 6, 3


def _arrays(padded=True, seed=0):
    """Random features (trials, sequences, 4) in the project's order, which trials are real (the first three
    sequences end at trial 30 when ``padded``), and a subject per sequence."""
    rng = np.random.default_rng(seed)
    xs = np.zeros((N_TRIALS, N_SEQUENCES, 4), dtype=np.float32)
    xs[..., 0] = rng.uniform(-1, 1, (N_TRIALS, N_SEQUENCES))
    xs[..., 1:] = rng.choice([-1.0, 0.0, 1.0], (N_TRIALS, N_SEQUENCES, 3))
    real = np.ones((N_TRIALS, N_SEQUENCES), dtype=bool)
    if padded:
        real[30:, :3] = False
        xs[30:, :3] = 0.0
    return xs, real, np.arange(N_SEQUENCES) % N_SUBJECTS


def _config(all_mice, **fields):
    return networks.disrnn_config(MEMORY_NAMES, n_subjects=N_SUBJECTS if all_mice else None, **fields)


def _model(make):
    def unroll(xs):
        core = make()
        return hk.dynamic_unroll(core, xs, core.initial_state(xs.shape[1]))[0]
    return hk.transform(unroll)


def test_network_inputs_layout_and_checks():
    xs, real, subjects = _arrays()
    inputs = networks.network_inputs(jnp.asarray(xs), real, subjects)        # a JAX array is read like numpy
    assert inputs.shape == (N_TRIALS, N_SEQUENCES, 6) and inputs.dtype == np.float32
    np.testing.assert_array_equal(inputs[..., networks.REAL], real)
    np.testing.assert_array_equal(inputs[0, :, networks.SUBJECT], subjects)
    np.testing.assert_array_equal(inputs[..., networks.N_LEADING:], xs)
    assert (networks.network_inputs(xs)[..., :networks.N_LEADING] == [1, 0]).all()
    with pytest.raises(ValueError, match='trials, sequences, features'):
        networks.network_inputs(xs[0])
    with pytest.raises(ValueError, match='real must be'):
        networks.network_inputs(xs, real[:-1])
    with pytest.raises(ValueError, match='one index per sequence'):
        networks.network_inputs(xs, None, subjects[:-1])
    with pytest.raises(ValueError, match='integers from 0'):
        networks.network_inputs(xs, None, subjects - 1)


@pytest.mark.parametrize('all_mice', [False, True])
def test_without_the_changes_it_is_the_library_network(all_mice):
    xs, _, subjects = _arrays(padded=False)
    config = _config(all_mice)
    ours = _model(networks.make_disrnn(config, choice=(), memory=MEMORY))
    inputs = networks.network_inputs(xs, None, subjects)
    params = ours.init(jax.random.PRNGKey(0), inputs)
    if all_mice:
        library = _model(lambda: multisubject_disrnn.MultisubjectDisRnn(config))
        library_xs = np.concatenate([inputs[..., networks.SUBJECT:networks.SUBJECT + 1], xs[..., MEMORY]], axis=-1)
    else:
        library = _model(lambda: disrnn.HkDisentangledRNN(config))
        library_xs = xs[..., MEMORY]
    key = jax.random.PRNGKey(1)
    np.testing.assert_array_equal(ours.apply(params, key, inputs), library.apply(params, key, library_xs))


@pytest.mark.parametrize('all_mice', [False, True])
def test_penalty_zero_on_padding_and_nothing_else_changes(all_mice):
    xs, real, subjects = _arrays()
    model = _model(networks.make_disrnn(_config(all_mice), CHOICE, MEMORY))
    padded = networks.network_inputs(xs, real, subjects)
    params = model.init(jax.random.PRNGKey(0), padded)
    key = jax.random.PRNGKey(1)
    out = np.asarray(model.apply(params, key, padded))
    assert (out[~real, -1] == 0).all() and (out[real, -1] > 0).all()
    all_real = np.asarray(model.apply(params, key, networks.network_inputs(xs, None, subjects)))
    np.testing.assert_array_equal(out[real], all_real[real])


@pytest.mark.parametrize('all_mice', [False, True])
def test_latents_shut_off_from_the_choice_leave_a_psychometric(all_mice):
    xs, _, subjects = _arrays(padded=False)
    model = _model(networks.make_disrnn(_config(all_mice, noiseless=True), CHOICE, MEMORY))
    params = hk.data_structures.to_mutable_dict(
        model.init(jax.random.PRNGKey(0), networks.network_inputs(xs, None, subjects)))
    module, key = (('multisubject_dis_rnn', 'choice_net_latent_multipliers') if all_mice
                   else ('hk_disentangled_rnn', 'choice_net_multipliers'))
    params[module][key] = jnp.zeros_like(params[module][key])

    def logits(features):
        return np.asarray(model.apply(params, None, networks.network_inputs(features, None, subjects)))[..., :2]

    other_history = xs.copy()
    other_history[..., 1:] = np.random.default_rng(9).choice([-1.0, 0.0, 1.0], (N_TRIALS, N_SEQUENCES, 3))
    np.testing.assert_allclose(logits(xs), logits(other_history), atol=1e-6)
    other_sound = xs.copy()
    other_sound[..., 0] = -other_sound[..., 0]
    assert not np.allclose(logits(xs), logits(other_sound))


@pytest.mark.parametrize('all_mice', [False, True])
def test_library_tools_read_the_parameters(all_mice):
    xs, _, subjects = _arrays(padded=False)
    config = _config(all_mice)
    model = _model(networks.make_disrnn(config, CHOICE, MEMORY))
    params = model.init(jax.random.PRNGKey(0), networks.network_inputs(xs, None, subjects))
    if all_mice:
        assert multisubject_disrnn.get_auxiliary_metrics(params)['latent_bottlenecks_open'] == config.latent_size
    else:
        assert disrnn.log_bottlenecks(params)['latent_bottlenecks_open'] == config.latent_size
        assert bottleneck_graph.get_bottleneck_graph(config, params).number_of_nodes() > 0   # single-subject only
    plotting.plot_bottlenecks(params, config)
    library_view = networks.library_params(params, len(CHOICE))
    subject = 0 if all_mice else None
    rules = plotting.compute_update_rules(library_view, config, observation_types=[[0, -1, -1], [0, 1, 1]],
                                          subj_ind=subject)
    assert rules
    plotting.compute_choice_rule(library_view, config)
    plt.close('all')


@pytest.mark.parametrize('kind', ['disrnn_one', 'disrnn_all', 'gru_one', 'gru_all', 'gru_linear_one',
                                  'gru_linear_all'])
def test_each_network_learns_from_plain_arrays(kind):
    """No sessions and no behav_utils: the choice follows the first feature (a psychometric), and each network's loss
    falls over a few steps of the library's trainer."""
    xs, real, subjects = _arrays()
    p_b = 1 / (1 + np.exp(-xs[..., 0] / 0.2))
    ys = (np.random.default_rng(3).random(p_b.shape) < p_b).astype(np.int32)[..., None]
    ys[~real] = -1
    all_mice = kind.endswith('_all')
    if kind.startswith('disrnn'):
        make, loss = networks.make_disrnn(_config(all_mice), CHOICE, MEMORY), 'penalized_categorical'
    elif kind.startswith('gru_linear'):
        make, loss = networks.make_gru(4, 8, N_SUBJECTS if all_mice else None), 'categorical'
    else:
        make, loss = networks.make_gru(4, 8, N_SUBJECTS if all_mice else None, CHOICE, MEMORY), 'categorical'
    data = rnn_utils.DatasetRNNCategorical(networks.network_inputs(xs, real, subjects), ys, batch_mode='single',
                                           rng=np.random.default_rng(0))
    _, _, losses = rnn_utils.train_network(make, data, None, opt=optax.adam(5e-3), loss=loss, loss_param=1e-3,
                                           n_steps=200, report_progress_by='none')
    assert losses['training_loss'][-1] < losses['training_loss'][0]


@pytest.mark.parametrize('all_mice', [False, True])
def test_the_gru_reads_the_sound_at_its_readout_and_the_history_in_its_memory(all_mice):
    """The GRU of 15 December 2026: a change to one trial's sound changes that trial's choice and no later one
    (the sound does not enter the memory); a change to its previous-trial features changes later choices. The
    linear GRU of the runs before carries the sound in its memory, so later choices move too."""
    xs, real, subjects = _arrays(padded=False)
    n_subjects = N_SUBJECTS if all_mice else None
    moved = xs.copy()
    moved[10, :, 0] += 0.8                                 # the sound on trial 10
    later = xs.copy()
    later[10, :, 1:] = -later[10, :, 1:] + 0.5             # the previous-trial features on trial 10
    for make, carries_sound in ((networks.make_gru(4, 4, n_subjects, CHOICE, MEMORY), False),
                                (networks.make_gru(4, 4, n_subjects), True)):
        model = _model(make)
        params = model.init(jax.random.PRNGKey(0), networks.network_inputs(xs, real, subjects))
        out = {k: np.asarray(model.apply(params, None, networks.network_inputs(v, real, subjects)))
               for k, v in (('base', xs), ('sound', moved), ('history', later))}
        assert not np.allclose(out['sound'][10], out['base'][10])
        assert np.allclose(out['sound'][11:], out['base'][11:]) != carries_sound
        assert np.allclose(out['history'][:10], out['base'][:10])
        assert not np.allclose(out['history'][11:], out['base'][11:])


def test_the_readouts_keep_apart_by_their_parameters():
    """The linear GRU's parameters keep the names of the runs before 15 December 2026, so those runs load; the
    new GRU's readout is the library's ``ResMLP`` at disRNN's choice-network size."""
    xs, real, subjects = _arrays()
    inputs = networks.network_inputs(xs, real, subjects)
    linear = _model(networks.make_gru(4, 3)).init(jax.random.PRNGKey(0), inputs)
    assert set(linear) == {'gru/~/gru', 'gru/~/linear'}
    sound = _model(networks.make_gru(4, 3, N_SUBJECTS, CHOICE, MEMORY)).init(jax.random.PRNGKey(0), inputs)
    assert set(sound) == {'gru/~/gru', 'gru/readout'}
    assert sound['gru/~/gru']['w_i'].shape[0] == len(MEMORY) + N_SUBJECTS                 # history and the mouse
    assert sound['gru/readout']['input_weights'].shape == (3 + len(CHOICE) + N_SUBJECTS,
                                                           networks.SIZES['choice_net_n_units_per_layer'])
    assert sum(k.startswith('layer_') and k.endswith('_weights') for k in sound['gru/readout']) == \
        networks.SIZES['choice_net_n_layers']
    with pytest.raises(ValueError, match='both to the choice and to the memory'):
        networks.make_gru(4, 3, None, [0], [0, 1])
    with pytest.raises(ValueError, match='at least one memory feature'):
        networks.make_gru(1, 3, None, [0])


def test_wrong_columns_are_errors():
    xs, _, _ = _arrays(padded=False)
    with pytest.raises(ValueError, match='network reads feature 5'):
        _model(networks.make_disrnn(_config(False), CHOICE, [1, 2, 5])).init(
            jax.random.PRNGKey(0), networks.network_inputs(xs))
    with pytest.raises(ValueError, match='this GRU reads 5'):
        _model(networks.make_gru(5, 4)).init(jax.random.PRNGKey(0), networks.network_inputs(xs))
    with pytest.raises(ValueError, match='both to the choice and to the memory'):
        networks.make_disrnn(_config(False), [1], MEMORY)
    with pytest.raises(ValueError, match='memory has 2 features'):
        networks.make_disrnn(_config(False), CHOICE, [1, 2])


def test_networks_need_neither_behav_utils_nor_the_data_code():
    code = ('import sys; import sound_categorisation.disrnn.networks; '
            'bad = [m for m in sys.modules if m.startswith(("behav_utils", "sound_categorisation.data", '
            '"sound_categorisation.disrnn.data"))]; print(bad); sys.exit(1 if bad else 0)')
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
