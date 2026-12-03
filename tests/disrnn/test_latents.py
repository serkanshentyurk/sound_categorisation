"""Running a disRNN to read its latents (``sound_categorisation.disrnn.latents``): the latents fed a history, one
step and the choice network on their own give exactly what the whole network gives, and the bottleneck graph is the
library's with the sound's path added.

Needs the ``[disrnn]`` extra; skips itself where JAX, Haiku or disentangled-rnns is missing.
"""

import numpy as np
import pytest

pytestmark = pytest.mark.disrnn

pytest.importorskip('jax')
pytest.importorskip('haiku')
pytest.importorskip('disentangled_rnns')

import haiku as hk  # noqa: E402
import jax  # noqa: E402
from disentangled_rnns.library import bottleneck_graph  # noqa: E402
from sound_categorisation.disrnn import latents, networks, sweep, training  # noqa: E402

N_TRIALS, N_SEQUENCES, N_SUBJECTS = 30, 6, 3


def _inputs(seed=0):
    rng = np.random.default_rng(seed)
    xs = np.zeros((N_TRIALS, N_SEQUENCES, 4), dtype=np.float32)
    xs[..., 0] = rng.uniform(-1, 1, (N_TRIALS, N_SEQUENCES))
    xs[1:, :, 1] = xs[:-1, :, 0]
    xs[1:, :, 2] = rng.choice([-1.0, 1.0], (N_TRIALS - 1, N_SEQUENCES))
    xs[1:, :, 3] = rng.choice([-1.0, 1.0], (N_TRIALS - 1, N_SEQUENCES))
    real = np.ones((N_TRIALS, N_SEQUENCES), dtype=np.float32)
    real[-5:, 0] = 0
    return networks.network_inputs(xs, real, np.arange(N_SEQUENCES) % N_SUBJECTS)


def _params(n_subjects, seed=1):
    """A network's parameters at their random start, with the bottlenecks spread so some are open and some shut."""
    _, quiet, _, _ = sweep.constructors('disrnn', 1e-3, n_subjects)

    def unroll(xs):
        core = quiet()
        return hk.dynamic_unroll(core, xs, core.initial_state(xs.shape[1]))[0]

    params = hk.data_structures.to_mutable_dict(hk.transform(unroll).init(jax.random.PRNGKey(seed), _inputs()))
    rng = np.random.default_rng(seed)
    module = latents.ALL_MICE if n_subjects else latents.ONE
    for name, value in params[module].items():
        if name.endswith('log_sigmas'):
            params[module][name] = np.log(rng.uniform(0.02, 1.0, np.shape(value))).astype(np.float32)
    return params


@pytest.mark.parametrize('n_subjects', [None, N_SUBJECTS], ids=['one mouse', 'all mice'])
def test_the_programs_are_the_network(n_subjects):
    params, inputs = _params(n_subjects), _inputs()
    _, quiet, _, _ = sweep.constructors('disrnn', 1e-3, n_subjects)
    out = np.asarray(training.forward(quiet)(params, inputs), dtype=float)
    logits = out[..., 1] - out[..., 0]
    values = latents.latent_values(params, inputs)
    assert values.shape == (N_TRIALS, N_SEQUENCES, 5)
    for j in range(N_SEQUENCES):
        subject = int(inputs[0, j, latents.SUBJECT]) if n_subjects else 0
        np.testing.assert_allclose(latents.choice_logits(params, values[:, j], inputs[:, j, 2], subject),
                                   logits[:, j], rtol=1e-4, atol=1e-5)
    for t in range(1, N_TRIALS):
        np.testing.assert_allclose(latents.step_latents(params, inputs[t], values[t - 1]), values[t],
                                   rtol=1e-4, atol=1e-5)


def test_the_graph_is_the_library_graph():
    params = _params(None)
    b = latents.bottleneck_table(params)
    config = networks.disrnn_config(sweep.MEMORY_FEATURES)
    graph = bottleneck_graph.get_bottleneck_graph(config, params, open_threshold=latents.DISRNN_OPEN_SIGMA,
                                                  sort_latents=False)
    name = {f'Latent {j + 1}': latents.latent_name(j) for j in range(5)} | {'Output': 'choice'}
    library = {(name.get(a, a), name.get(b, b)) for a, b in graph.edges}
    ours = set(map(tuple, latents.graph_edges(b).to_numpy()))
    assert ours == library | {('stimulus', 'choice')}
    assert library, 'the spread sigmas should leave some of the graph open'


@pytest.mark.parametrize('n_subjects', [None, N_SUBJECTS], ids=['one mouse', 'all mice'])
def test_read_network(n_subjects):
    params, inputs = _params(n_subjects), _inputs()
    table = latents.latent_table(latents.bottleneck_table(params))
    animals = [f'M{int(s)}' for s in inputs[0, :, latents.SUBJECT]] if n_subjects else ['M0'] * N_SEQUENCES
    readouts, rules, choice_rules = latents.read_network(params, inputs, animals, table, points=7)
    n_open, n_mice = int(table['open'].sum()), len(set(animals))
    assert len(readouts) == n_open * n_mice
    assert len(rules) == n_open * n_mice * len(latents.previous_trials()) * 7
    assert len(choice_rules) == n_open * n_mice * len(latents.DISRNN_RULE_SOUNDS) * 7
    assert (readouts['p10'] <= readouts['p50']).all() and (readouts['p50'] <= readouts['p90']).all()
    shut = latents.latent_table(latents.bottleneck_table(params)).assign(open=False)
    assert all(t.empty for t in latents.read_network(params, inputs, animals, shut))
