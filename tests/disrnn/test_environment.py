"""The disRNN environment (thesis analysis 5): the pinned stack is what is installed, a small disRNN and a GRU train
on simulated sessions, and the project's scoring code imports beside them without torch.

Needs the ``[disrnn]`` extra (the ``sound_cat_disrnn`` environment, SETUP.md). The module skips itself where JAX,
Haiku or disentangled-rnns is missing, as ``tests/fit`` does without torch.

    pytest tests/disrnn -q
"""

import importlib.metadata
import subprocess
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.disrnn

jax = pytest.importorskip('jax')
hk = pytest.importorskip('haiku')
pytest.importorskip('disentangled_rnns')

import optax  # noqa: E402
from disentangled_rnns.library import disrnn, rnn_utils  # noqa: E402
from sound_categorisation.data.stimuli import sample_distribution  # noqa: E402
from sound_categorisation.models.simulate import simulate_choices  # noqa: E402

# A BE mouse in the middle of the range (the example in models/be_core.py); 4 sessions of 300 trials.
BE_PARAMS = {'sigma_percep': 0.15, 'A_repulsion': 0.1, 'eta_learning': 0.35, 'eta_relax': 0.12}
N_SESSIONS, N_TRIALS = 4, 300


def _pins() -> dict:
    """The [disrnn] extra as installed with the project: distribution name -> pinned version."""
    pins = {}
    for req in importlib.metadata.requires('sound-categorisation') or []:
        spec, _, marker = req.partition(';')
        if 'disrnn' in marker and '==' in spec:
            name, _, version = spec.partition('==')
            pins[name.strip()] = version.strip()
    return pins


def _dataset() -> rnn_utils.DatasetRNNCategorical:
    """Simulated BE sessions in the library's layout, [trial, session, feature]: the current stimulus, then the
    previous trial's stimulus, choice (-1 A, +1 B) and outcome (-1 error, +1 correct), zero on each first trial.
    Targets are the choices (0 A, 1 B)."""
    xs, ys = [], []
    for i in range(N_SESSIONS):
        rng = np.random.default_rng(i)
        stim, cat = sample_distribution(N_TRIALS, 'uniform', rng=rng)
        choice = simulate_choices('be', BE_PARAMS, stim, cat, burn_in=200, seed=i)
        signed = 2 * choice - 1
        outcome = np.where(choice == cat, 1.0, -1.0)
        prev = [np.concatenate([[0.0], a[:-1]]) for a in (stim, signed, outcome)]
        xs.append(np.stack([stim, *prev], axis=-1))
        ys.append(choice[:, None])
    return rnn_utils.DatasetRNNCategorical(np.stack(xs, axis=1), np.stack(ys, axis=1).astype(int),
                                           batch_mode='single', rng=np.random.default_rng(0))


def _train(make_network, loss: str, n_steps: int):
    dataset = _dataset()
    params, _, losses = rnn_utils.train_network(make_network, dataset, None, opt=optax.adam(5e-3),
                                                random_key=jax.random.PRNGKey(0), loss=loss, n_steps=n_steps,
                                                report_progress_by='none')
    return dataset, params, np.asarray(losses['training_loss'], float)


def test_pinned_versions_are_installed():
    pins = _pins()
    assert set(pins) == {'disentangled-rnns', 'jax', 'dm-haiku'}, pins
    for name, version in pins.items():
        assert importlib.metadata.version(name) == version, (
            f'{name} {importlib.metadata.version(name)} is installed, the [disrnn] extra pins {version}: '
            f'pip install -e ".[dev,disrnn]"')


def test_scoring_code_imports_without_torch():
    code = ('import sys\n'
            'from sound_categorisation.inference import hard_predictions, noise_floor, selection\n'
            "print('torch' in sys.modules)")
    done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == 'False'


def test_disrnn_trains_and_reports_its_bottlenecks():
    config = disrnn.DisRnnConfig(obs_size=4, output_size=2, latent_size=5, update_net_n_units_per_layer=5,
                                 update_net_n_layers=3, choice_net_n_units_per_layer=2, choice_net_n_layers=2,
                                 latent_penalty=1e-3, update_net_obs_penalty=1e-3, update_net_latent_penalty=1e-3,
                                 choice_net_latent_penalty=1e-3,
                                 x_names=['stimulus', 'prev_stimulus', 'prev_choice', 'prev_outcome'])
    _, params, losses = _train(lambda: disrnn.HkDisentangledRNN(config), 'penalized_categorical', 30)
    assert np.all(np.isfinite(losses))
    bottlenecks = disrnn.log_bottlenecks(params)
    assert bottlenecks['latent_bottlenecks_open'] + bottlenecks['latent_bottlenecks_closed'] <= config.latent_size


def test_gru_learns_the_stimulus():
    def make_network():
        return hk.DeepRNN([hk.GRU(4), hk.Linear(output_size=2)])

    dataset, params, losses = _train(make_network, 'categorical', 200)
    data = dataset.get_all()
    logits = rnn_utils.eval_network(make_network, params, data['xs'], return_states=False)
    assert np.all(np.isfinite(losses))
    assert losses[-1] < losses[0] - 0.1                         # 0.72 -> 0.52 in the sandbox
    assert float(rnn_utils.normalized_likelihood(data['ys'], logits)) > 0.55    # chance 0.5; 0.60 in the sandbox
