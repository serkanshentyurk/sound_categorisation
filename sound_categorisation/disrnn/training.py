"""Training one network of thesis analysis 5 on plain arrays: the library's trainer, a warm-up, the held-back
sessions' log-likelihood at set steps, and a restart from the last checkpoint.

Nothing here reads behav_utils or the project's data code (``networks`` builds the networks, ``sweep`` brings the
data).

    schedule = Schedule(steps=(1_000, 2_000, 5_000), warmup=1_000, learning_rate=5e-3)
    state = train(make, inputs, ys, loss='penalized_categorical', strength=1e-3, schedule=schedule, seed=42,
                  make_quiet=make_noiseless, held_back=(held_inputs, held_ys), on_checkpoint=save)
    state.held_back[i]     the held-back trials' log-likelihoods after schedule.steps[i] steps (NaN: no choice)
    state.snapshots[i]     the parameters after schedule.steps[i] steps (with keep_params=True)

Training runs on the whole training set at every step. First ``schedule.warmup`` steps with the learning rate
ramped up from 0, the library notebook's warm-up, on ``make_quiet`` (a disRNN's noiseless twin: no bottleneck noise
or penalty; a GRU is its own); then Adam at ``schedule.learning_rate`` on ``make``. After each step in
``schedule.steps`` the held-back sessions are scored on ``make_quiet``, the parameters are kept if asked
(``keep_params``; ``stack_params`` and ``params_at`` store and read them), and ``on_checkpoint`` gets the state; a run
stopped there continues from that state (``save_state``, ``load_state``) exactly as if it had not stopped.

A segment between checkpoints that diverges (the library stops on NaN parameters or loss, or a loss above 1e50) is
trained again from its start with a fresh random key, the bottleneck noise being the only randomness, up to
``retries`` times; ``state.retried`` records each segment that needed it, so it can be reported. A segment that does
not diverge keeps its first key, so a run that never diverges is unchanged.
"""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import haiku as hk
import jax
import numpy as np
import optax
from disentangled_rnns.library import rnn_utils

from sound_categorisation.disrnn.networks import N_CHOICES

NO_TARGET = -1
RETRIES = 3                                           # fresh keys for a segment that diverges
DIVERGED = ('NaN in params', 'NaN in loss', 'Loss is too large')   # the library's errors when it does


@dataclass(frozen=True)
class Schedule:
    """``steps``: where the network is checkpointed (and scored on the held-back sessions), counted after the
    warm-up, increasing. ``warmup``: steps of the warm-up. ``learning_rate``: Adam's, after the warm-up."""

    steps: tuple
    warmup: int = 1_000
    learning_rate: float = 5e-3

    def __post_init__(self):
        steps = tuple(int(s) for s in self.steps)
        if not steps or steps[0] < 1 or any(b <= a for a, b in zip(steps, steps[1:])):
            raise ValueError(f'steps must be positive and increasing; got {self.steps}')
        if self.warmup < 0:
            raise ValueError(f'warmup must be 0 or more; got {self.warmup}')
        object.__setattr__(self, 'steps', steps)


@dataclass
class TrainState:
    """A network part-way through ``train``: its parameters, the optimiser's state, how many of the schedule's
    checkpoints are done (0: the warm-up only), and per checkpoint the held-back trials' log-likelihoods (None
    without held-back sessions), the last training loss the library logged and, with ``keep_params``, the
    parameters (empty otherwise); ``retried``: ``(segment, attempts)`` for each segment trained again after
    diverging, segment -1 being the warm-up and i the one ending at checkpoint i."""

    params: dict
    opt_state: object
    done: int = 0
    held_back: list = field(default_factory=list)
    train_loss: list = field(default_factory=list)
    snapshots: list = field(default_factory=list)
    retried: list = field(default_factory=list)


def optimiser(schedule: Schedule) -> optax.GradientTransformation:
    """Adam at ``schedule.learning_rate``, scaled by a ramp from 0 to 1 over the warm-up (the library notebook's)."""
    adam = optax.adam(schedule.learning_rate)
    if not schedule.warmup:
        return adam
    ramp = optax.linear_schedule(init_value=0.0, end_value=1.0, transition_steps=schedule.warmup)
    return optax.chain(adam, optax.scale_by_schedule(ramp))


def forward(make: Callable[[], hk.RNNCore]) -> Callable:
    """``apply(params, inputs)``: the network run over (trials, sequences, ...) inputs, jitted once. Built without a
    random key, so a network that would draw noise (a disRNN not in noiseless mode) fails instead of guessing."""
    def unroll(xs):
        core = make()
        return hk.dynamic_unroll(core, xs, core.initial_state(xs.shape[1]))[0]
    return jax.jit(hk.without_apply_rng(hk.transform(unroll)).apply)


def trial_log_likelihoods(apply: Callable, params, inputs, ys) -> np.ndarray:
    """(trials, sequences): the log-probability the network gives the choice made; NaN where there is none.

    Args:
        apply: From ``forward``.
        params: The network's parameters.
        inputs: (trials, sequences, ...) in the networks' layout (``networks.network_inputs``).
        ys: (trials, sequences, 1): the choice 0 or 1, -1 where there is none.
    """
    out = np.asarray(apply(params, np.asarray(inputs, dtype=np.float32)), dtype=np.float64)
    logits = out[..., :N_CHOICES]
    top = logits.max(axis=-1, keepdims=True)
    log_p = logits - top - np.log(np.exp(logits - top).sum(axis=-1, keepdims=True))
    ys = np.asarray(ys)[..., 0]
    chosen = np.take_along_axis(log_p, np.clip(ys, 0, N_CHOICES - 1)[..., None], axis=-1)[..., 0]
    return np.where(ys == NO_TARGET, np.nan, chosen)


def train(make: Callable[[], hk.RNNCore], inputs, ys, *, loss: str, strength: float, schedule: Schedule, seed: int,
          make_quiet: Callable[[], hk.RNNCore] | None = None, held_back: tuple | None = None,
          state: TrainState | None = None, on_checkpoint: Callable[[TrainState], None] | None = None,
          keep_params: bool = False, retries: int = RETRIES) -> TrainState:
    """Train one network through ``schedule``, or the rest of it from ``state``.

    Args:
        make: The network trained after the warm-up (``networks.make_disrnn`` or ``make_gru``).
        inputs: (trials, sequences, ...) training inputs in the networks' layout.
        ys: (trials, sequences, 1) training targets.
        loss: The library's loss: ``'penalized_categorical'`` (disRNN) or ``'categorical'`` (GRU).
        strength: The bottleneck strength (the library's ``loss_param``); a GRU ignores it.
        schedule: The steps.
        seed: Seeds the parameters' initial values and the bottleneck noise.
        make_quiet: The network of the warm-up and of the held-back scores: a disRNN's noiseless twin. None: ``make``.
        held_back: ``(inputs, ys)`` scored at each checkpoint; None for none.
        state: A state from an earlier, stopped run of the same arguments, to continue from.
        on_checkpoint: Called with the state after each checkpoint (to save it).
        keep_params: Keep the parameters of every checkpoint in ``state.snapshots``.
        retries: How many times a diverging segment is trained again with a fresh key.

    Raises:
        ValueError: ``keep_params`` with a ``state`` that did not keep its earlier checkpoints' parameters; a
            segment still diverging after ``retries`` fresh keys (the library's error).
    """
    if keep_params and state is not None and len(state.snapshots) != state.done:
        raise ValueError(f'the state has the parameters of {len(state.snapshots)} of its {state.done} checkpoints; '
                         f'a run that keeps them must start from one that kept them')
    make_quiet = make_quiet or make
    opt = optimiser(schedule)
    data = rnn_utils.DatasetRNNCategorical(np.asarray(inputs, dtype=np.float32), np.asarray(ys, dtype=np.int32),
                                           batch_mode='single', rng=np.random.default_rng(seed))
    key = jax.random.PRNGKey(seed)
    apply = forward(make_quiet) if held_back is not None else None
    if state is None:
        params, opt_state, _, attempts = _segment(make_quiet, data, opt, jax.random.fold_in(key, 0), None, None,
                                                  schedule.warmup, loss, strength, retries, -1)
        state = TrainState(params, opt_state, retried=[(-1, attempts)] if attempts else [])
    for i in range(state.done, len(schedule.steps)):
        n_steps = schedule.steps[i] - (schedule.steps[i - 1] if i else 0)
        params, opt_state, losses, attempts = _segment(make, data, opt, jax.random.fold_in(key, i + 1),
                                                       state.params, state.opt_state, n_steps, loss, strength,
                                                       retries, i)
        scores = None if held_back is None else trial_log_likelihoods(apply, params, *held_back)
        logged = np.asarray(losses.get('training_loss', []), dtype=float)
        state = TrainState(params, opt_state, i + 1, state.held_back + [scores],
                           state.train_loss + [float(logged[-1]) if logged.size else float('nan')],
                           state.snapshots + [params] if keep_params else state.snapshots,
                           state.retried + ([(i, attempts)] if attempts else []))
        if on_checkpoint is not None:
            on_checkpoint(state)
    return state


def _segment(make, data, opt, key, params, opt_state, n_steps, loss, strength, retries, segment):
    """``(params, opt_state, losses, attempts)``: the library's trainer for one segment, from the same start with
    a fresh key (``key`` folded with 1, 2, ...) each time it diverges, ``attempts`` being how many times it did."""
    for attempt in range(retries + 1):
        try:
            out = _library_train(make, data, opt, key if attempt == 0 else jax.random.fold_in(key, attempt),
                                 params, opt_state, n_steps, loss, strength)
            return (*out, attempt)
        except ValueError as error:
            if str(error) not in DIVERGED or attempt == retries:
                raise
            print(f'  segment {segment}: {error}; trained again from its start with a fresh key '
                  f'({attempt + 1} of {retries})', flush=True)


def _library_train(make, data, opt, key, params, opt_state, n_steps, loss, strength):
    return rnn_utils.train_network(make, data, None, opt=opt, random_key=key, params=params, opt_state=opt_state,
                                   n_steps=n_steps, loss=loss, loss_param=strength, report_progress_by='none',
                                   log_losses_every=max(1, min(n_steps, 100)))


def params_arrays(params) -> dict:
    """Haiku parameters as flat arrays, ``params/<module>/<name>``, for ``np.savez``."""
    return {f'params/{module}/{name}': np.asarray(value)
            for module, values in params.items() for name, value in values.items()}


def params_from_arrays(arrays) -> dict:
    """The inverse of ``params_arrays``, from a mapping such as an open ``np.load`` file."""
    params = defaultdict(dict)
    for key in arrays:
        if key.startswith('params/'):
            module, _, name = key[len('params/'):].rpartition('/')
            params[module][name] = np.asarray(arrays[key])
    return dict(params)


def stack_params(snapshots: list) -> dict:
    """Several checkpoints' parameters as flat arrays, the checkpoints on a leading axis:
    ``step_params/<module>/<name>``, for ``np.savez``; ``params_at`` reads one back. Empty for none."""
    if not snapshots:
        return {}
    return {f'step_params/{module}/{name}': np.stack([np.asarray(s[module][name]) for s in snapshots])
            for module, values in snapshots[0].items() for name in values}


def params_at(arrays, index: int) -> dict:
    """The parameters of checkpoint ``index`` from ``stack_params``' arrays (a mapping such as an open ``np.load``
    file).

    Raises:
        KeyError: ``arrays`` holds no checkpoint parameters.
    """
    params = defaultdict(dict)
    for key in arrays:
        if key.startswith('step_params/'):
            module, _, name = key[len('step_params/'):].rpartition('/')
            params[module][name] = np.asarray(arrays[key][index])
    if not params:
        raise KeyError('no checkpoint parameters (step_params/...) in these arrays')
    return dict(params)


def save_npz(path: Path, arrays: dict) -> Path:
    """``np.savez`` through a temporary file and a rename, so a stopped job never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.tmp.npz')
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    return path


def save_state(path: Path, state: TrainState) -> Path:
    arrays = params_arrays(state.params)
    arrays['done'] = np.array(state.done)
    arrays['train_loss'] = np.asarray(state.train_loss, dtype=float)
    for i, leaf in enumerate(jax.tree_util.tree_leaves(state.opt_state)):
        arrays[f'opt/{i}'] = np.asarray(leaf)
    for i, scores in enumerate(state.held_back):
        if scores is not None:
            arrays[f'held_back/{i}'] = scores
    arrays.update(stack_params(state.snapshots))
    arrays['retried'] = retried_array(state.retried)
    return save_npz(path, arrays)


def retried_array(retried: list) -> np.ndarray:
    """``TrainState.retried`` as an (n, 2) integer array: segment, attempts."""
    return np.asarray(retried, dtype=int).reshape(-1, 2)


def load_state(path: Path, schedule: Schedule) -> TrainState:
    """A state ``save_state`` wrote, for a run of ``schedule``: the optimiser's state is rebuilt on the structure
    ``optimiser(schedule)`` gives these parameters."""
    with np.load(path) as f:
        params = params_from_arrays(f)
        structure = jax.tree_util.tree_structure(optimiser(schedule).init(params))
        opt_state = jax.tree_util.tree_unflatten(structure, [f[f'opt/{i}'] for i in range(structure.num_leaves)])
        done = int(f['done'])
        held_back = [f[f'held_back/{i}'] if f'held_back/{i}' in f.files else None for i in range(done)]
        train_loss = [float(v) for v in f['train_loss']]
        kept = any(k.startswith('step_params/') for k in f.files)
        snapshots = [params_at(f, i) for i in range(done)] if kept else []
        retried = [tuple(int(v) for v in row) for row in f['retried']] if 'retried' in f.files else []
    return TrainState(params, opt_state, done, held_back, train_loss, snapshots, retried)
