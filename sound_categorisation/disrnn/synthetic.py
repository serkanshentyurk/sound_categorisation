"""
The synthetic check of thesis analysis 5 (step 7): the whole pipeline on synthetic mice whose generating model is
known (a subset of the k100 validation cohort, ``sc-make-synthetic-cohort --subset-of``), read as Miller et al.
(2023, NeurIPS) read their synthetic agents.

Their Fig. A3: the fit, and the open latent and update bottlenecks, against the bottleneck strength (``fit_gaps``,
``latents.open_counts``; ``plotting.disrnn.plot_by_strength`` draws them by true model). They score the counts
against the agent's true counts; BE and SC have none (their state is a distribution over the sound axis), so the
counts are compared between BE and SC mice, and across copies and neighbouring strengths.

Their Figs 3-4: the latents beside the generating model's variables. Here one variable, defined for both models
whatever their state's shape: the true model's log-odds of B at the category boundary before each trial
(``models.simulate.boundary_log_odds``), on the mouse's own test sessions and choices, averaged over plays since the
cohort kept no percepts (``true_log_odds``). ``tracking_table`` sets each open latent of each scored disRNN against
it (Pearson r over the mouse's test trials) beside how far the previous trial alone gives it (``last_trial_r``):
BE's boundary moves a lot on every trial, so much of its log-odds is the previous trial, which any network's latents
carry; a latent shows more of the model's state only where its r is above that. ``session_trace`` gives one session
trial by trial, for ``plotting.disrnn.plot_tracking``.

Numpy, pandas and the models; the networks run through ``latents.latent_values`` (JAX, imported there).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from sound_categorisation.disrnn.choose import likelihood_at_best
from sound_categorisation.disrnn.data import FEATURES, NO_TARGET, Sequences
from sound_categorisation.models.simulate import boundary_log_odds
from sound_categorisation.settings import BASE_SEED, DISRNN_PLAYS, SBI_BURN_IN

GAP_COLUMNS = ('fold', 'network', 'value', 'gap')
TRACKING_COLUMNS = ('fold', 'task', 'network', 'value', 'step', 'copy', 'animal', 'true_model', 'latent', 'r',
                    'r_last', 'n_trials')
PREVIOUS = tuple(FEATURES.index(f) for f in ('prev_stimulus', 'prev_choice', 'prev_outcome'))


def fit_gaps(curves: pd.DataFrame) -> pd.DataFrame:
    """Per fold, network and disRNN strength (``curves.csv``): its likelihood per trial at its best step (the
    copies' mean) minus the best GRU's (the best size, at its best step), as ``GAP_COLUMNS``. Networks without both
    kinds are left out."""
    rows = []
    for (fold, network), d in curves.groupby(['fold', 'network']):
        best = likelihood_at_best(d).groupby(['kind', 'value'])['likelihood'].mean()
        kinds = set(best.index.get_level_values('kind'))
        if not {'disrnn', 'gru'} <= kinds:
            continue
        gru = float(best['gru'].max())
        rows += [{'fold': int(fold), 'network': network, 'value': float(v), 'gap': float(lik) - gru}
                 for v, lik in best['disrnn'].items()]
    return pd.DataFrame(rows, columns=list(GAP_COLUMNS))


def _truths(records) -> dict:
    out = {}
    for r in records:
        model, params = getattr(r, 'true_model', None), getattr(r, 'true_params', None)
        if model not in ('BE', 'SC') or not params:
            raise ValueError(f'{r.animal_id} has no true model: the synthetic check needs a synthetic cohort')
        out[r.animal_id] = (model, dict(params))
    return out


def _session_log_odds(model: str, params: dict, stimuli, categories, choices, plays: int, burn_in: int,
                      seed: int) -> np.ndarray:
    return np.mean([boundary_log_odds(model.lower(), params, stimuli, categories, choices, burn_in, seed + k)
                    for k in range(plays)], axis=0)


def true_log_odds(records: Sequence, sessions: Sequences, *, plays: int = DISRNN_PLAYS, burn_in: int = SBI_BURN_IN,
                  seed: int = BASE_SEED, jobs: int = 1) -> dict:
    """``{(animal, session index): (trials,)}``: each session's true-model log-odds of B at the category boundary
    before each trial, on its sounds, categories and the mouse's choices, averaged over ``plays`` plays (each from a
    fresh burn-in; seeds ``seed + 1000 * session index + play``). ``records``: the cohort's (``select_animals``),
    with their truths; ``jobs`` sessions at a time.

    Raises:
        ValueError: a mouse of ``sessions`` has no true model.
    """
    truths = _truths(records)
    work = []
    for j, (animal, index) in enumerate(zip(sessions.animals, sessions.session_index)):
        if animal not in truths:
            raise ValueError(f'{animal} is not among the records')
        model, params = truths[animal]
        target = np.asarray(sessions.targets[j])
        choices = np.where(target == NO_TARGET, np.nan, target).astype(float)
        stimuli = np.asarray(sessions.features[j][:, FEATURES.index('stimulus')], dtype=float)
        work.append(((animal, int(index)),
                     (model, params, stimuli, np.asarray(sessions.categories[j], dtype=float), choices, plays,
                      burn_in, seed + 1000 * int(index))))
    if jobs == 1:
        values = [_session_log_odds(*args) for _, args in work]
    else:
        from joblib import Parallel, delayed
        values = Parallel(n_jobs=jobs)(delayed(_session_log_odds)(*args) for _, args in work)
    return {key: v for (key, _), v in zip(work, values)}


def _series(params, network: str, sessions: Sequences, odds: dict) -> tuple:
    """``(latents (n, L), true (n,))`` over the sessions' trials, one session after another."""
    from sound_categorisation.disrnn import latents, sweep
    inputs, _, _ = sweep.network_data(sessions, network)
    values = latents.latent_values(params, inputs)
    v, t = [], []
    for j, (animal, index) in enumerate(zip(sessions.animals, sessions.session_index)):
        n = len(sessions.targets[j])
        v.append(values[:n, j, :])
        t.append(odds[(animal, int(index))])
    return np.concatenate(v), np.concatenate(t)


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float('nan')


def last_trial_r(sessions: Sequences, odds: dict) -> float:
    """How far the previous trial alone gives the true model's log-odds (``true_log_odds``) over these sessions'
    trials: its correlation with its least-squares fit on the previous trial's sound, choice and outcome and their
    products (the multiple correlation). The reference for a latent's r: a latent that carries only the previous
    trial reaches about this much."""
    previous, true = [], []
    for j, (animal, index) in enumerate(zip(sessions.animals, sessions.session_index)):
        previous.append(np.asarray(sessions.features[j], dtype=float)[:, PREVIOUS])
        true.append(odds[(animal, int(index))])
    s, c, o = np.concatenate(previous).T
    true = np.concatenate(true)
    design = np.column_stack([np.ones_like(s), s, c, o, s * c, s * o, c * o, s * c * o])
    return _correlation(design @ np.linalg.lstsq(design, true, rcond=None)[0], true)


def _open(params) -> list:
    from sound_categorisation.disrnn import latents
    table = latents.latent_table(latents.bottleneck_table(params))
    return [int(j) for j in table.loc[table['open'], 'latent']]


def tracking_table(directory, folds: Sequence, records: Sequence, *, plays: int = DISRNN_PLAYS,
                   burn_in: int = SBI_BURN_IN, seed: int = BASE_SEED, jobs: int = 1) -> pd.DataFrame:
    """Each open latent of each scored disRNN (round 2 of the run in ``directory``, a split's folder) against the
    true model's log-odds at the boundary (``true_log_odds``), mouse by mouse on its fold's test sessions: Pearson r
    over the trials, beside ``r_last``, the previous trial's own (``last_trial_r``; ``TRACKING_COLUMNS``; the
    all-mice network gives a row per mouse). A network with no open latent gives no row. ``folds``:
    ``data.load_folds`` of the run's cohort and split; ``records``: its ``select_animals``.
    """
    from sound_categorisation.disrnn import sweep
    plan, chosen = sweep.read_plan(directory), pd.read_csv(directory / 'chosen.csv')
    grid = sweep.score_grid(sweep.score_rows(chosen), plan)
    truth = {animal: model for animal, (model, _) in _truths(records).items()}
    odds = {}
    for fold in folds:
        odds.update(true_log_odds(records, fold.test, plays=plays, burn_in=burn_in, seed=seed, jobs=jobs))
    rows, last = [], {}
    for task_id in range(grid.n):
        params, labels = sweep.load_scored(directory, task_id)
        if labels['kind'] != 'disrnn':
            continue
        open_latents = _open(params)
        if not open_latents:
            continue
        test = folds[labels['fold']].test
        animals = sorted(set(test.animals)) if labels['network'] == sweep.ALL else [labels['network']]
        for animal in animals:
            mine = test.select([animal])
            key = (int(labels['fold']), animal)
            if key not in last:
                last[key] = last_trial_r(mine, odds)
            values, true = _series(params, labels['network'], mine, odds)
            for j in open_latents:
                rows.append({'fold': int(labels['fold']), 'task': int(task_id), 'network': labels['network'],
                             'value': float(labels['value']), 'step': int(labels['step']),
                             'copy': int(labels['copy']), 'animal': animal, 'true_model': truth[animal],
                             'latent': j, 'r': _correlation(values[:, j], true), 'r_last': last[key],
                             'n_trials': len(true)})
    return pd.DataFrame(rows, columns=list(TRACKING_COLUMNS))


def session_trace(params, network: str, sessions: Sequences, odds: dict, animal: str,
                  session_index: int | None = None) -> pd.DataFrame:
    """One session of ``animal`` (its first in ``sessions`` by default), trial by trial: ``trial``, ``true`` (the
    true model's log-odds at the boundary, ``true_log_odds``) and the network's open latents (``latent <j>``)."""
    mine = sessions.select([animal])
    indices = [int(i) for i in mine.session_index]
    if not indices:
        raise ValueError(f'{animal} has no sessions here')
    index = indices[0] if session_index is None else int(session_index)
    if index not in indices:
        raise ValueError(f'{animal} has no session {index} here; sessions: {indices}')
    j = indices.index(index)
    one = Sequences((animal,), (index,), (mine.features[j],), (mine.targets[j],), mine.animal_ids,
                    (mine.categories[j],) if mine.categories else ())
    values, true = _series(params, network, one, odds)
    out = pd.DataFrame({'trial': np.arange(len(true)), 'true': true})
    for k in _open(params):
        out[f'latent {k}'] = values[:, k]
    return out
