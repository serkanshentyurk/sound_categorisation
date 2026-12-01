"""A trained network playing sessions itself (thesis analysis 5): on each trial it hears the stimulus, draws its
choice from its own probabilities and gets the feedback that choice earns, and its next trial's inputs carry that
choice and feedback, not the mouse's. Plain arrays only, like ``networks`` and ``training``.

The inputs are built as ``data`` builds them from a mouse's sessions (``FEATURES``, the same order): the current
stimulus; the previous trial's stimulus, choice (-1 A, +1 B; 0 after none) and outcome (-1 error, +1 correct; 0 after
none); zeros on a sequence's first trial. Each sequence starts from the network's own starting state, as in
training. Run the noiseless network (``networks.disrnn_config(..., noiseless=True)``): no bottleneck noise.

    choices = play(make_quiet, params, stimuli, categories, real, subjects, n_plays=16, seed=0)
        (plays, trials, sequences): 0 (A) or 1 (B), NaN on padding
    p_b = follow(make_quiet, params, stimuli, categories, real, subjects, choices=mouse_choices)
        (trials, sequences): the network's P(B) on each trial, fed the given choices instead of its own

``follow`` is the check that a play's inputs are the trained network's: fed the mouse's choices, it gives the
probabilities the network gives on ``data``'s inputs.
"""

from __future__ import annotations

from typing import Callable

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from sound_categorisation.disrnn.networks import N_CHOICES, network_inputs

FEATURES = ('stimulus', 'prev_stimulus', 'prev_choice', 'prev_outcome')   # data.FEATURES (tests check they agree)


def _program(make: Callable[[], hk.RNNCore], sample: bool) -> Callable:
    """The jitted closed loop over (trials, sequences): sampling the network's own choices (``sample``), or
    following given ones."""
    def run(stimuli, categories, real, subjects, per_step):
        core = make()
        n = stimuli.shape[1]
        zeros = jnp.zeros((n,), dtype=jnp.float32)

        def step(carry, x):
            state, prev_stimulus, prev_choice, prev_outcome = carry
            stimulus, category, is_real, given = x
            inputs = jnp.stack([is_real, subjects, stimulus, prev_stimulus, prev_choice, prev_outcome], axis=1)
            out, state = core(inputs, state)
            p_b = jax.nn.softmax(out[:, :N_CHOICES], axis=-1)[:, 1]
            if sample:
                choice = (jax.random.uniform(given, (n,)) < p_b).astype(jnp.float32)
            else:
                choice = given
            made = ~jnp.isnan(choice)
            signed = jnp.where(made, 2.0 * choice - 1.0, 0.0)
            outcome = jnp.where(made, jnp.where(choice == category, 1.0, -1.0), 0.0)
            return (state, stimulus, signed, outcome), (choice, p_b)

        init = (core.initial_state(n), zeros, zeros, zeros)
        _, (choices, p_b) = hk.scan(step, init, (stimuli, categories, real, per_step))
        return choices, p_b

    return jax.jit(hk.without_apply_rng(hk.transform(run)).apply)


def _layout(stimuli, categories, real, subjects):
    """The arrays as the loop takes them, checked: (trials, sequences) float32, subjects (sequences,)."""
    stimuli = np.asarray(stimuli, dtype=np.float32)
    if stimuli.ndim != 2:
        raise ValueError(f'stimuli must be (trials, sequences); got shape {stimuli.shape}')
    real = np.ones(stimuli.shape, dtype=bool) if real is None else np.asarray(real, dtype=bool)
    categories = np.asarray(categories, dtype=np.float32)
    if categories.shape != stimuli.shape or real.shape != stimuli.shape:
        raise ValueError('stimuli, categories and real must have the same shape (trials, sequences)')
    subjects = np.zeros(stimuli.shape[1]) if subjects is None else np.asarray(subjects)
    network_inputs(stimuli[..., None], real, subjects)                    # the layout's own checks
    return stimuli, np.nan_to_num(categories), real, subjects.astype(np.float32)


def play(make: Callable[[], hk.RNNCore], params, stimuli, categories, real=None, subjects=None, *,
         n_plays: int = 1, seed: int = 0) -> np.ndarray:
    """The network's own choices on each sequence, ``n_plays`` times, independently.

    Args:
        make: The network, noiseless (a disRNN's ``make_quiet``; a GRU as it is).
        params: Its parameters.
        stimuli: (trials, sequences).
        categories: (trials, sequences): 0 (A) or 1 (B), the category the feedback is scored by.
        real: (trials, sequences): which trials exist; None for all.
        subjects: (sequences,) subject indices (the all-mice networks); None for 0.
        n_plays: Plays per sequence.
        seed: Seeds the choices.

    Returns:
        (n_plays, trials, sequences): 0 or 1, NaN on padding.
    """
    stimuli, categories, real, subjects = _layout(stimuli, categories, real, subjects)
    n_trials, n_sequences = stimuli.shape
    tile = lambda a: np.tile(a, (1, n_plays))                              # noqa: E731
    keys = jax.random.split(jax.random.PRNGKey(seed), n_trials)
    choices, _ = _program(make, sample=True)(params, tile(stimuli), tile(categories), tile(real.astype(np.float32)),
                                             np.tile(subjects, n_plays), keys)
    choices = np.asarray(choices, dtype=float).reshape(n_trials, n_plays, n_sequences).transpose(1, 0, 2)
    return np.where(real[None], choices, np.nan)


def follow(make: Callable[[], hk.RNNCore], params, stimuli, categories, real=None, subjects=None, *,
           choices) -> np.ndarray:
    """The network's P(B) on each trial when the previous-trial inputs carry the given ``choices`` (0, 1, or NaN for
    no response) and the feedback they earned. (trials, sequences); NaN on padding."""
    stimuli, categories, real, subjects = _layout(stimuli, categories, real, subjects)
    given = np.asarray(choices, dtype=np.float32)
    if given.shape != stimuli.shape:
        raise ValueError('choices must have the shape of stimuli')
    _, p_b = _program(make, sample=False)(params, stimuli, categories, real.astype(np.float32), subjects, given)
    return np.where(real, np.asarray(p_b, dtype=float), np.nan)
