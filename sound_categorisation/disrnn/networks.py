"""The four networks of thesis analysis 5 (disRNN and the GRU, one mouse and all mice), on plain arrays.

Nothing here reads behav_utils or the project's data code: every function takes arrays, so data from anywhere can
be used, and ``data`` is only the adaptor from behav_utils sessions. An array may be numpy or anything
``np.asarray`` reads (a JAX array, a CPU torch tensor).

One input layout for all four networks, (trials, sequences, 2 + features):

    column 0      1 on a real trial, 0 on padding
    column 1      the subject index (the all-mice networks; the one-mouse networks ignore it)
    2, 3, ...     the features

``network_inputs`` builds it from ``xs`` (trials, sequences, features). Targets stay as the library takes them:
``ys`` (trials, sequences, 1), the choice 0 or 1, -1 where there is none.

disRNN (Miller et al. 2023; the ``disentangled_rnns`` library) with two changes, made by subclassing, not copying:

    - the features in ``choice`` go straight to the choice network, beside the latents and without a bottleneck;
      the features in ``memory`` feed the update networks. With no ``choice`` features the network is the library's.
    - the bottleneck penalty is zeroed on padding. The library sums it over every step, so padding would make the
      bottleneck stronger the longer a set's longest sequence.

The parameters keep the library's names, so its bottleneck tools read them. Its update- and choice-rule plots rebuild
the library's own network; ``library_params`` gives them the parameters without the ``choice`` features' weights,
which the update rules do not use (the choice rule is then the one at those features' zero).

Every bottleneck is penalised alike: weight 1 each, one strength for all (the paper's beta), given to the trainer as
``loss_param`` of the ``'penalized_categorical'`` loss. No L2 penalty on the weights, as in the paper.

    make = make_disrnn(disrnn_config(['prev_stimulus', 'prev_choice', 'prev_outcome']), choice=[0], memory=[1, 2, 3])
    xs_in = network_inputs(xs, real)
    params, _, losses = rnn_utils.train_network(make, DatasetRNNCategorical(xs_in, ys, ...), None,
                                                loss='penalized_categorical', loss_param=beta)

The GRU (``make_gru``) has no bottleneck and is trained with the ``'categorical'`` loss. As the disRNN, it takes the
``choice`` features (the current sound) beside its memory: the ``memory`` features feed the GRU, and its state goes
with the ``choice`` features to a readout network the size of disRNN's choice network (the library's ``ResMLP``,
2 layers of 4 units). With no ``choice`` features it is the GRU of the runs before 15 December 2026: every feature
through the GRU and a linear readout of its state, so the sound reached the choice only through the recurrence
(``sweep.GRU_READOUTS``; a run's ``plan.json`` says which it trained).
"""

from __future__ import annotations

from typing import Callable, Sequence

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
from disentangled_rnns.library import disrnn, multisubject_disrnn

REAL, SUBJECT = 0, 1   # the layout's two leading columns
N_LEADING = 2
N_CHOICES = 2

# The paper's sizes (5 latents, update networks of 3 layers x 5 units), the choice network widened from 2 to 4
# units because it also reads the sound (the thesis plan, analysis 5).
SIZES = dict(latent_size=5, update_net_n_layers=3, update_net_n_units_per_layer=5,
             choice_net_n_layers=2, choice_net_n_units_per_layer=4)
SUBJECT_EMBEDDING = 2   # the library's multisubject notebook
PENALTY_WEIGHTS = ('latent_penalty', 'update_net_obs_penalty', 'update_net_latent_penalty',
                   'choice_net_latent_penalty')
SUBJECT_PENALTY_WEIGHTS = ('subj_penalty', 'update_net_subj_penalty', 'choice_net_subj_penalty')


def network_inputs(xs, real=None, subjects=None) -> np.ndarray:
    """The networks' input layout from plain arrays.

    Args:
        xs: Features, (trials, sequences, features).
        real: Which trials exist, (trials, sequences); None for all.
        subjects: Each sequence's subject index, (sequences,), integers from 0; None for 0 throughout.

    Returns:
        (trials, sequences, 2 + features) float32: the real-trial marker, the subject index, the features.
    """
    xs = np.asarray(xs, dtype=np.float32)
    if xs.ndim != 3:
        raise ValueError(f'xs must be (trials, sequences, features); got shape {xs.shape}')
    n, k, _ = xs.shape
    real = np.ones((n, k), dtype=np.float32) if real is None else np.asarray(real, dtype=np.float32)
    if real.shape != (n, k):
        raise ValueError(f'real must be (trials, sequences) = {(n, k)}; got {real.shape}')
    subjects = np.zeros(k) if subjects is None else np.asarray(subjects)
    if subjects.shape != (k,):
        raise ValueError(f'subjects must have one index per sequence ({k}); got shape {subjects.shape}')
    if np.any(subjects < 0) or np.any(subjects != np.round(subjects)):
        raise ValueError('subjects must be integers from 0')
    subject_column = np.broadcast_to(subjects.astype(np.float32)[None, :], (n, k))
    return np.concatenate([real[..., None], subject_column[..., None], xs], axis=-1)


def disrnn_config(memory_names: Sequence[str], *, n_subjects: int | None = None, noiseless: bool = False,
                  **fields) -> disrnn.DisRnnConfig:
    """The library's config for a disRNN whose memory reads ``memory_names``: the sizes in ``SIZES``, every bottleneck
    penalty weight 1, no L2.

    Args:
        memory_names: Names of the features that feed the update networks, in ``memory`` order.
        n_subjects: None for a one-mouse network; the number of subjects for the all-mice one.
        noiseless: The bottlenecks off, for evaluation.
        **fields: Any field of the library's config, overriding the above.
    """
    settings = dict(SIZES, obs_size=len(memory_names), output_size=N_CHOICES, x_names=list(memory_names),
                    y_names=['choice'], noiseless_mode=noiseless, l2_scale=0.0)
    settings.update({name: 1.0 for name in PENALTY_WEIGHTS})
    if n_subjects is None:
        settings.update(fields)
        return disrnn.DisRnnConfig(**settings)
    settings.update(max_n_subjects=int(n_subjects), subject_embedding_size=SUBJECT_EMBEDDING)
    settings.update({name: 1.0 for name in SUBJECT_PENALTY_WEIGHTS})
    settings.update(fields)
    return multisubject_disrnn.MultisubjectDisRnnConfig(**settings)


def _layout_columns(indices: Sequence[int]) -> np.ndarray:
    return N_LEADING + np.asarray(list(indices), dtype=np.int32).reshape(-1)


def _check_width(inputs: jnp.ndarray, *column_sets: np.ndarray):
    """JAX clamps an index past the end instead of failing, so a feature index the inputs do not have is caught
    here (shapes are static while tracing)."""
    width = inputs.shape[1]
    used = np.concatenate([c for c in column_sets if c.size] or [np.zeros(0, dtype=np.int32)])
    if width < N_LEADING or (used.size and used.max() >= width):
        raise ValueError(f'inputs have {width - N_LEADING} features after the {N_LEADING} leading columns; the '
                         f'network reads feature {int(used.max()) - N_LEADING if used.size else 0}')


class _ChoiceFeatures(disrnn.HkDisentangledRNN):
    """The library's choice network, given the trial's ``choice`` features beside its inputs.

    ``__call__`` of a subclass stores the step's features in ``_choice_features`` before running the library's step,
    which calls ``predict_targets``. The multisubject network reaches this through ``super()`` as well, since this
    class sits between it and the library's disRNN in the method resolution order.
    """

    _choice_features: jnp.ndarray

    def predict_targets(self, choice_net_inputs: jnp.ndarray):
        return super().predict_targets(jnp.concatenate([choice_net_inputs, self._choice_features], axis=1))


def _check_columns(config: disrnn.DisRnnConfig, choice: Sequence[int], memory: Sequence[int]):
    choice, memory = [int(i) for i in choice], [int(i) for i in memory]
    if len(memory) != config.obs_size:
        raise ValueError(f'memory has {len(memory)} features; the config expects {config.obs_size}')
    both = sorted(set(choice) & set(memory))
    if both:
        raise ValueError(f'a feature cannot go both to the choice and to the memory: {both}')
    if any(i < 0 for i in choice + memory):
        raise ValueError('feature indices start at 0')
    return _layout_columns(choice), _layout_columns(memory)


class DisRnnOne(_ChoiceFeatures):
    """disRNN for one mouse: the library's ``HkDisentangledRNN`` with the ``choice`` features and the padding rule."""

    name = 'hk_disentangled_rnn'   # the library's parameter names, so its tools read these parameters

    def __init__(self, config: disrnn.DisRnnConfig, choice: Sequence[int], memory: Sequence[int]):
        if isinstance(config, multisubject_disrnn.MultisubjectDisRnnConfig):
            raise TypeError('a multisubject config builds DisRnnAll')
        super().__init__(config)
        self._choice_cols, self._memory_cols = _check_columns(config, choice, memory)

    def __call__(self, inputs: jnp.ndarray, prev_latents: jnp.ndarray):
        _check_width(inputs, self._choice_cols, self._memory_cols)
        self._choice_features = inputs[:, self._choice_cols]
        output, latents = super().__call__(inputs[:, self._memory_cols], prev_latents)
        return output.at[:, -1].multiply(inputs[:, REAL]), latents


class DisRnnAll(multisubject_disrnn.MultisubjectDisRnn, _ChoiceFeatures):
    """disRNN for all mice: the library's ``MultisubjectDisRnn`` (a subject embedding shared across mice) with the
    ``choice`` features and the padding rule."""

    name = 'multisubject_dis_rnn'

    def __init__(self, config: multisubject_disrnn.MultisubjectDisRnnConfig, choice: Sequence[int],
                 memory: Sequence[int]):
        super().__init__(config)
        self._choice_cols, self._memory_cols = _check_columns(config, choice, memory)
        self._library_cols = np.concatenate([[SUBJECT], self._memory_cols]).astype(np.int32)

    def __call__(self, inputs: jnp.ndarray, prev_latents: jnp.ndarray):
        _check_width(inputs, self._choice_cols, self._memory_cols)
        self._choice_features = inputs[:, self._choice_cols]
        output, latents = super().__call__(inputs[:, self._library_cols], prev_latents)
        return output.at[:, -1].multiply(inputs[:, REAL]), latents


def make_disrnn(config: disrnn.DisRnnConfig, choice: Sequence[int] = (),
                memory: Sequence[int] | None = None) -> Callable[[], hk.RNNCore]:
    """The zero-argument constructor the library's trainer and ``eval_network`` take: ``DisRnnAll`` for a multisubject
    config, else ``DisRnnOne``.

    Args:
        config: From ``disrnn_config``.
        choice: Indices (into the features) of those that go straight to the choice network.
        memory: Indices of those that feed the update networks; None for ``range(config.obs_size)``.
    """
    memory = tuple(range(config.obs_size)) if memory is None else tuple(memory)
    choice = tuple(choice)
    _check_columns(config, choice, memory)
    if isinstance(config, multisubject_disrnn.MultisubjectDisRnnConfig):
        return lambda: DisRnnAll(config, choice, memory)
    return lambda: DisRnnOne(config, choice, memory)


def _gru_columns(n_features: int, choice: Sequence[int], memory: Sequence[int] | None) -> tuple:
    """``(choice, memory)`` feature indices of a GRU, checked: ``memory`` None is every feature not in ``choice``."""
    choice = tuple(int(i) for i in choice)
    memory = (tuple(i for i in range(n_features) if i not in choice) if memory is None
              else tuple(int(i) for i in memory))
    both = sorted(set(choice) & set(memory))
    if both:
        raise ValueError(f'a feature cannot go both to the choice and to the memory: {both}')
    if any(not 0 <= i < n_features for i in choice + memory):
        raise ValueError(f'feature indices must be in 0-{n_features - 1}; got choice {choice}, memory {memory}')
    if not memory:
        raise ValueError('the GRU needs at least one memory feature')
    return choice, memory


class Gru(hk.RNNCore):
    """A GRU and its readout of the choice logits; with ``n_subjects``, the subject as a one-hot input too (the
    all-mice GRU), to the GRU and to the readout.

    With ``choice`` features: the ``memory`` features feed the GRU, and the readout is a network the size of
    disRNN's choice network (``SIZES``; the library's ``ResMLP`` and activation) on the GRU's state and the
    ``choice`` features, so the sound reaches the choice as directly as in disRNN. Without (``choice`` empty and
    ``memory`` None): every feature feeds the GRU and the readout is linear in its state (the runs before 15
    December 2026).
    """

    def __init__(self, n_hidden: int, n_features: int, n_subjects: int | None = None, choice: Sequence[int] = (),
                 memory: Sequence[int] | None = None, name: str | None = None):
        super().__init__(name=name)
        choice, memory = _gru_columns(n_features, choice, memory)
        self._n_features = n_features
        self._memory_cols = _layout_columns(memory)
        self._choice_cols = _layout_columns(choice) if choice else np.zeros(0, dtype=np.int32)
        self._n_subjects = n_subjects
        self._gru = hk.GRU(n_hidden)
        self._readout = None if choice else hk.Linear(N_CHOICES)

    def initial_state(self, batch_size: int | None):
        return self._gru.initial_state(batch_size)

    def __call__(self, inputs: jnp.ndarray, state):
        if inputs.shape[1] != N_LEADING + self._n_features:
            raise ValueError(f'inputs have {inputs.shape[1] - N_LEADING} features; this GRU reads '
                             f'{self._n_features}')
        x = inputs[:, self._memory_cols]
        subject = None
        if self._n_subjects is not None:
            subject = jax.nn.one_hot(inputs[:, SUBJECT].astype(jnp.int32), self._n_subjects)
            x = jnp.concatenate([x, subject], axis=1)
        hidden, state = self._gru(x, state)
        if self._readout is not None:
            return self._readout(hidden), state
        parts = [hidden, inputs[:, self._choice_cols]] + ([subject] if subject is not None else [])
        readout_inputs = jnp.concatenate(parts, axis=1)
        logits, _ = disrnn.ResMLP(input_size=readout_inputs.shape[1], output_size=N_CHOICES,
                                  n_layers=SIZES['choice_net_n_layers'],
                                  n_units_per_layer=SIZES['choice_net_n_units_per_layer'],
                                  activation_fn=getattr(jax.nn, disrnn.DisRnnConfig.activation),
                                  name='readout')(readout_inputs)
        return logits, state


def make_gru(n_features: int, n_hidden: int, n_subjects: int | None = None, choice: Sequence[int] = (),
             memory: Sequence[int] | None = None) -> Callable[[], hk.RNNCore]:
    """The zero-argument constructor of a ``Gru``: one mouse with ``n_subjects`` None, all mice otherwise.

    Args:
        n_features: Features in the inputs (after the two leading columns).
        n_hidden: The GRU's units.
        n_subjects: None for one mouse; the number of subjects for the all-mice GRU.
        choice: Indices of the features that go straight to the readout network beside the GRU's state; none for
            the linear readout of the runs before 15 December 2026.
        memory: Indices of the features that feed the GRU; None for every feature (with ``choice`` given, the
            features not in it).
    """
    if n_hidden < 1 or n_features < 1:
        raise ValueError('n_hidden and n_features must be at least 1')
    choice, memory = _gru_columns(n_features, choice, memory)
    return lambda: Gru(n_hidden, n_features, n_subjects, choice, memory)


def library_params(params, n_choice_features: int):
    """``params`` with the ``choice`` features' weights taken out of the choice network, for the library's update- and
    choice-rule plots, which rebuild the library's own network. The update rules do not use those weights; the choice
    rule is then the one at those features' zero."""
    out = hk.data_structures.to_mutable_dict(params)
    if n_choice_features:
        for module, weights in out.items():
            if module.endswith('/~predict_targets/choice_net'):
                weights['input_weights'] = weights['input_weights'][:-n_choice_features]
    return hk.data_structures.to_immutable_dict(out)
