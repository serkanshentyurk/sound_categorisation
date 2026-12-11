"""What BE and SC do with one trial, for the chapter's model figure (Fig 4.1 C-D), drawn as the lab's manuscript draws
it (its Fig 4A-B): each model's state over the sound axis after a burn-in, and the same state after one more trial,
an easy one (a sound far from the boundary) and a hard one (near it).

    updates = trial_updates('be', params)                              # the easy and the hard trial
    plot_trial_update(updates[updates['trial'] == 'hard'], ax=ax)      # plotting.models

Both trials are A sounds, answered correctly, each applied to the same state (the one after ``burn_in`` trials of
uniform sounds, as every simulation starts). The percept is the sound itself: no noise and no repulsion, so what
changes is the model's own update rule and nothing random. BE learns from the category whatever the choice; SC
updates the distribution of the category it chose, here A.

numpy, pandas and the models only.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from sound_categorisation.models.be_core import BEModel, BEParams
from sound_categorisation.models.sc_core import SCModel, SCParams
from sound_categorisation.settings import BASE_SEED, SBI_BURN_IN

__all__ = ['TRIALS', 'UPDATE_COLUMNS', 'trial_updates']

TRIALS: Tuple[Tuple[str, float], ...] = (('easy', -0.8), ('hard', -0.1))    # A sounds, far from and near 0
UPDATE_COLUMNS = ('trial', 'stimulus', 'curve', 'x', 'before', 'after')
CATEGORY_A = CHOICE_A = 0             # each trial: an A sound, answered A (correct)


def trial_updates(model: str, params: dict, *, trials: Sequence[Tuple[str, float]] = TRIALS,
                  burn_in: int = SBI_BURN_IN, seed: int = BASE_SEED) -> pd.DataFrame:
    """For each trial (a name and an A sound): the model's curves over its sound grid before the trial and after it,
    long (``UPDATE_COLUMNS``). BE has one curve, ``boundary`` (its belief over where the boundary lies); SC has two,
    ``A`` and ``B`` (its category distributions; only A, the one chosen, changes). ``percept`` is the percept's
    density, N(sound, sigma_percep), the same before and after.

    Args:
        model: 'be' or 'sc'.
        params: The model's parameters, e.g. a mouse's posterior median.
        trials: (name, sound) pairs; each sound must be below 0 (category A).
        burn_in: Trials of uniform sounds before the trial, seeded by ``seed``.
        seed: The burn-in's seed.

    Raises:
        ValueError: an unknown model, or a sound that is not in category A.
    """
    key = str(model).lower()
    if key not in ('be', 'sc'):
        raise ValueError(f"model is 'be' or 'sc', not {model!r}")
    if any(s >= 0 for _, s in trials):
        raise ValueError(f'every sound must be below 0 (category A): {list(trials)}')
    core, p = (BEModel, BEParams(**params)) if key == 'be' else (SCModel, SCParams(**params))
    state = core.create_initial_state(burn_in=burn_in, params=p, seed=seed)
    x = np.asarray(state.x, dtype=float)
    parts = []
    for name, s in trials:
        if key == 'be':
            after = BEModel.update_belief(s, CATEGORY_A, p, state)
            curves = {'boundary': (state.boundary_belief, after.boundary_belief)}
        else:
            after = SCModel.update_belief(s, CATEGORY_A, CHOICE_A, p, state)
            curves = {'A': (state.A_distribution, after.A_distribution),
                      'B': (state.B_distribution, after.B_distribution)}
        percept = norm.pdf(x, loc=s, scale=p.sigma_percep)
        curves['percept'] = (percept, percept)
        for curve, (before, later) in curves.items():
            parts.append(pd.DataFrame({'trial': name, 'stimulus': float(s), 'curve': curve, 'x': x,
                                       'before': np.asarray(before, dtype=float),
                                       'after': np.asarray(later, dtype=float)}))
    return pd.concat(parts, ignore_index=True)[list(UPDATE_COLUMNS)]
