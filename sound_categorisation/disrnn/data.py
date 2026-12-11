"""Trial sequences for disRNN and the GRU (thesis analysis 5): a cohort's sessions as the arrays the networks train
on, one row per trial and one column per session.

Everything starts from behav_utils. The sessions are the BE/SC fits' (``cohort.select_animals``, preset
``model_id_uniform``), split as their fits split them (``selection.fold_sessions``). ``filter_trials(trial_type=
'all')`` drops the aborts, and each session's trials are read as ``TrialArrays``, with behav_utils' previous-trial
view: aborts bridged, no-response trials kept. Nothing here filters, pools or shifts trials itself. numpy only: JAX
is not imported, so this module runs and is tested in the main environment.

This is the adaptor from behav_utils. The networks (``networks``) and everything after them take only the arrays
it returns, so data from elsewhere, in the same layout, skips this module.

One row per trial:

    stimulus        the current stimulus, on the library's axis            to the choice network
    prev_stimulus   the previous trial's stimulus                          ┐
    prev_choice     its choice: -1 A, +1 B; 0 after a no-response          │ to the memory (update networks)
    prev_outcome    its score: -1 error, +1 correct; 0 where there is none ┘
    target          the choice: 0 A, 1 B; -1 after none (a no-response, or padding)

The previous-trial inputs are 0 on each session's first trial. A set of sessions is padded to its longest session;
``real`` marks the trials that exist.

    records, _ = select_animals('all-mice')
    for fold in cohort_folds(records, 'session'):
        xs, ys, real = fold.train.arrays()
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from behav_utils.data import TrialArrays, filter_trials

from sound_categorisation.data.cohort import select_animals
from sound_categorisation.inference.fold_utils import SPLITS
from sound_categorisation.inference.selection import fold_sessions

FEATURES = ('stimulus', 'prev_stimulus', 'prev_choice', 'prev_outcome')
NO_TARGET = -1
SETS = ('choose', 'held_back', 'train', 'test')


def session_arrays(sessions: Sequence) -> List[TrialArrays]:
    """Each session's trials as ``TrialArrays``, aborts dropped by ``filter_trials(trial_type='all')``.

    Raises:
        ValueError: ``filter_trials`` dropped a session (fewer than 10 trials left), so the sessions would no longer
            be the BE/SC fits'.
    """
    sessions = list(sessions)
    kept = filter_trials(sessions, trial_type='all')
    if len(kept) != len(sessions):
        raise ValueError(f'filter_trials dropped {len(sessions) - len(kept)} of {len(sessions)} sessions '
                         f'(fewer than 10 trials left); the sequences would no longer match the BE/SC fits\' sessions')
    return [TrialArrays.from_sessions([s]) for s in kept]


def _signed(values: np.ndarray) -> np.ndarray:
    """0/1 (A/B, error/correct) as -1/+1; NaN (none) as 0."""
    values = np.asarray(values, dtype=float)
    return np.where(np.isnan(values), 0.0, 2.0 * values - 1.0)


def trial_features(arrays: TrialArrays) -> Tuple[np.ndarray, np.ndarray]:
    """``(x, target)`` for one session's ``TrialArrays``: ``x`` (trials, 4) in ``FEATURES`` order, float32;
    ``target`` (trials,) int32."""
    x = np.column_stack([
        arrays.stimulus,
        np.nan_to_num(np.asarray(arrays.prev_stimulus, dtype=float), nan=0.0),
        _signed(arrays.prev_choice),
        _signed(arrays.prev_correct),
    ]).astype(np.float32)
    target = np.where(arrays.responded, np.nan_to_num(arrays.choice, nan=0.0), NO_TARGET).astype(np.int32)
    return x, target


@dataclass(frozen=True)
class Sequences:
    """A set of sessions, each with its animal, its position in that animal's record, its features (trials, 4), its
    targets (trials,) and its trials' categories (trials,; the task's, by which a network playing the session is
    given feedback). ``animal_ids`` lists the cohort's animals, sorted: an animal's position in it is its subject
    index in the all-mice networks."""

    animals: Tuple[str, ...]
    session_index: Tuple[int, ...]
    features: Tuple[np.ndarray, ...]
    targets: Tuple[np.ndarray, ...]
    animal_ids: Tuple[str, ...]
    categories: Tuple[np.ndarray, ...] = ()

    @property
    def n_sessions(self) -> int:
        return len(self.animals)

    @property
    def n_trials(self) -> np.ndarray:
        """Trials per session."""
        return np.array([len(t) for t in self.targets], dtype=int)

    @property
    def subjects(self) -> np.ndarray:
        """Each session's subject index (its animal's position in ``animal_ids``)."""
        return np.array([self.animal_ids.index(a) for a in self.animals], dtype=np.int32)

    def arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(xs, ys, real)`` padded to the longest session: ``xs`` (trial, session, feature) float32 and 0 on
        padding; ``ys`` (trial, session, 1) int32 and -1 on padding; ``real`` (trial, session) bool."""
        if not self.n_sessions:
            raise ValueError('no sessions in this set')
        n, k = int(self.n_trials.max()), self.n_sessions
        xs = np.zeros((n, k, len(FEATURES)), dtype=np.float32)
        ys = np.full((n, k, 1), NO_TARGET, dtype=np.int32)
        real = np.zeros((n, k), dtype=bool)
        for j, (x, y) in enumerate(zip(self.features, self.targets)):
            xs[:len(y), j] = x
            ys[:len(y), j, 0] = y
            real[:len(y), j] = True
        return xs, ys, real

    def category_array(self) -> np.ndarray:
        """(trial, session) float, padded as ``arrays``: each trial's category, 0 (A) or 1 (B); NaN on padding."""
        if len(self.categories) != self.n_sessions:
            raise ValueError('these sequences carry no categories')
        out = np.full((int(self.n_trials.max()), self.n_sessions), np.nan)
        for j, c in enumerate(self.categories):
            out[:len(c), j] = c
        return out

    def select(self, animals: Sequence[str]) -> Sequences:
        """The sessions of ``animals`` only; subject indices are kept, and ``arrays`` pads to these sessions."""
        unknown = sorted(set(animals) - set(self.animal_ids))
        if unknown:
            raise ValueError(f'unknown animals {unknown}; animals: {list(self.animal_ids)}')
        keep = [j for j, a in enumerate(self.animals) if a in set(animals)]
        return Sequences(tuple(self.animals[j] for j in keep), tuple(self.session_index[j] for j in keep),
                         tuple(self.features[j] for j in keep), tuple(self.targets[j] for j in keep),
                         self.animal_ids, tuple(self.categories[j] for j in keep) if self.categories else ())

    def session(self, animal: str, session_index: int | None = None) -> Sequences:
        """One session of ``animal`` (``session_index``, its position in the animal's record; by default the
        animal's first here) as a set of its own, subject indices kept.

        Raises:
            ValueError: the animal has no sessions here, or none with ``session_index``.
        """
        mine = self.select([animal])
        indices = [int(i) for i in mine.session_index]
        if not indices:
            raise ValueError(f'{animal} has no sessions here')
        index = indices[0] if session_index is None else int(session_index)
        if index not in indices:
            raise ValueError(f'{animal} has no session {index} here; sessions: {indices}')
        j = indices.index(index)
        return Sequences((animal,), (index,), (mine.features[j],), (mine.targets[j],), mine.animal_ids,
                         (mine.categories[j],) if mine.categories else ())


@dataclass(frozen=True)
class Fold:
    """One fold of a split for a cohort, as the four sets a network needs:

    choose      the training sessions without each mouse's latest one, for the networks that choose the strength
    held_back   each mouse's latest training session, on which strength and step count are chosen
    train       all training sessions, for the networks that are scored
    test        the test sessions, on which they are scored
    """

    split: str
    fold: int
    choose: Sequences
    held_back: Sequences
    train: Sequences
    test: Sequences


def cohort_folds(records: Sequence, split: str) -> List[Fold]:
    """Every fold of ``split`` (``fold_utils.SPLITS``, as the BE/SC fits split each animal's sessions:
    ``selection.fold_sessions``) for ``records`` (``AnimalRecord``s, as ``select_animals`` returns them), each with
    every animal in its four sets.

    Raises:
        ValueError: an animal has a fold with fewer than two training sessions, so none can be held back.
    """
    animal_ids = tuple(sorted(r.animal_id for r in records))
    rows: Dict[Tuple[int, str], list] = defaultdict(list)
    for record in records:
        arrays = session_arrays(record.sessions)
        features = {id(s): (i, trial_features(a), np.asarray(a.category, dtype=float))
                    for i, (s, a) in enumerate(zip(record.sessions, arrays))}
        for f, (train, test) in enumerate(fold_sessions(list(record.sessions), split=split)):
            if len(train) < 2:
                raise ValueError(f'{record.animal_id}: fold {f} of split {split!r} has {len(train)} training '
                                 f'session(s); holding one back needs at least two')
            parts = {'choose': train[:-1], 'held_back': train[-1:], 'train': train, 'test': test}
            for name, sessions in parts.items():
                for s in sessions:
                    i, (x, y), c = features[id(s)]
                    rows[(f, name)].append((record.animal_id, i, x, y, c))
    n_folds = 1 + max(f for f, _ in rows) if rows else 0
    return [Fold(split, f, *(_sequences(rows[(f, name)], animal_ids) for name in SETS)) for f in range(n_folds)]


def _sequences(rows: list, animal_ids: Tuple[str, ...]) -> Sequences:
    animals, index, features, targets, categories = zip(*rows) if rows else ((), (), (), (), ())
    return Sequences(tuple(animals), tuple(index), tuple(features), tuple(targets), animal_ids, tuple(categories))


def load_folds(cohort: str, split: str, preset: str = 'model_id_uniform') -> List[Fold]:
    """``cohort_folds`` for a cohort by name: the animals and sessions ``select_animals`` gives the BE/SC fits."""
    if split not in SPLITS:
        raise ValueError(f'unknown split {split!r}; splits: {list(SPLITS)}')
    records, _ = select_animals(cohort, preset=preset)
    return cohort_folds(records, split)
