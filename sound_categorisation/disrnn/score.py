"""Scoring the trained disRNNs and GRUs on the test sessions, beside BE and SC (thesis analysis 5, step 5).

Every round-2 network (``sweep``) is scored on its fold's test sessions, which neither round of training touched,
mouse by mouse (the all-mice network on each mouse's), in two measures:

    update-matrix error   exactly as BE and SC are scored (``selection``): the network plays the mouse's test
                          sessions itself (``agent.play``), its matrix from each play goes through
                          ``target_from_choices`` and ``matrix_error`` against the mouse's held-out matrix, and the
                          errors are averaged over the plays (``settings.DISRNN_PLAYS``, as the noise floor's 16).
    held-out likelihood   the log-probability the network gives each choice the mouse made, fed the mouse's own
                          history (``training.trial_log_likelihoods``). No history: the mouse's psychometric fitted
                          on the fold's training sessions (behav_utils' ``fit_psychometric``, as the noise floor's
                          reference). BE and SC have none.

Both run the network without bottleneck noise. ``summary`` gathers one row per mouse, model and measure: the floor
and no history from a noise-floor run, BE and SC from a model-identification run (grid search and pooled SBI), and
the six networks (disRNN and GRU: the mouse's own setting, the common one, the all-mice network). The update-matrix
error is the mean over the copies and then the folds, as a fit's (NaN if a fold has none, as for a fit and the
floor); the likelihood is ``exp`` of the mean log-likelihood per trial over every test trial, the copies averaged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from behav_utils.data import pool_arrays
from behav_utils.readouts import cumulative_gaussian, fit_psychometric, matrix_error

from sound_categorisation.disrnn import sweep
from sound_categorisation.disrnn.data import FEATURES, Fold, split_folds
from sound_categorisation.inference.selection import empirical_target, target_from_choices
from sound_categorisation.settings import BASE_SEED, GS_N_BINS

FIT_TARGET = 'update_matrix'
STIMULUS = FEATURES.index('stimulus')
EPS = 1e-6   # the no-history psychometric's probabilities kept inside (EPS, 1 - EPS): a fit with no lapse can give 0
SCORE_COLUMNS = ('task', 'fold', 'network', 'kind', 'value', 'step', 'copy', 'animal', 'um_error', 'log_lik',
                 'n_trials', 'n_plays')
SUMMARY_COLUMNS = ('animal', 'model', 'stat', 'value')


def test_parts(records, folds: list[Fold], split: str) -> dict:
    """Per fold: ``{'sequences': the fold's test sessions as the networks take them, 'animals': {animal: (pooled,
    held_out, train_pooled)}}``, with each mouse's test sessions as behav_utils pools them, its held-out matrix, and
    its training sessions pooled (no history). ``records`` must be those ``folds`` were built from (``cohort_folds``):
    the two views are then the same sessions in the same order, and ``score_network`` checks that the trials line
    up."""
    parts = {f: {'sequences': fold.test, 'animals': {}} for f, fold in enumerate(folds)}
    for record in records:
        for f, (train, test) in enumerate(split_folds(record.sessions, split)):
            pooled = pool_arrays(test)
            parts[f]['animals'][record.animal_id] = (pooled, empirical_target(pooled, FIT_TARGET, GS_N_BINS),
                                                     pool_arrays(train))
    return parts


def _flat(values: np.ndarray, n_trials, columns) -> np.ndarray:
    """(trials, sequences) -> the real trials of ``columns``, session after session, as ``pool_arrays`` orders
    them."""
    return np.concatenate([values[:n_trials[j], j] for j in columns])


def um_errors(draws, pooled: dict, held_out) -> list:
    """The update-matrix error of each draw of choices on ``pooled``'s trials against the held-out matrix: a fit's
    held-out error (``selection.target_from_choices``, behav_utils' ``matrix_error``), one per draw."""
    return [matrix_error(held_out, target_from_choices(np.asarray(c, float), pooled, FIT_TARGET, GS_N_BINS))
            for c in draws]


def score_network(task_id: int, params, labels: dict, parts: dict, n_plays: int) -> list:
    """One round-2 network on its fold's test sessions, mouse by mouse: rows of ``SCORE_COLUMNS``. The network plays
    all its sequences at once, ``n_plays`` times each."""
    from sound_categorisation.disrnn import agent, networks, training
    fold, network = int(labels['fold']), str(labels['network'])
    tests = parts[fold]['sequences']
    sequences = tests if network == sweep.ALL else tests.select([network])
    n_subjects = len(tests.animal_ids) if network == sweep.ALL else None
    _, quiet, _, _ = sweep.constructors(labels['kind'], labels['value'], n_subjects)
    xs, ys, real = sequences.arrays()
    log_lik = training.trial_log_likelihoods(training.forward(quiet), params,
                                             networks.network_inputs(xs, real, sequences.subjects), ys)
    plays = agent.play(quiet, params, xs[..., STIMULUS], sequences.category_array(), real, sequences.subjects,
                       n_plays=n_plays, seed=BASE_SEED + 1000 * task_id)
    n_trials = sequences.n_trials
    rows = []
    for animal in sorted(set(sequences.animals)):
        columns = [j for j, a in enumerate(sequences.animals) if a == animal]
        pooled, held_out, _ = parts[fold]['animals'][animal]
        if not np.allclose(_flat(xs[..., STIMULUS], n_trials, columns), pooled['stimuli']):
            raise ValueError(f'{animal}, fold {fold}: the sequences and the pooled test sessions do not line up')
        errors = um_errors([_flat(c, n_trials, columns) for c in plays], pooled, held_out)
        scored = _flat(log_lik, n_trials, columns)
        scored = scored[np.isfinite(scored)]
        rows.append({'task': task_id, 'fold': fold, 'network': network, 'kind': labels['kind'],
                     'value': float(labels['value']), 'step': int(labels['step']), 'copy': int(labels['copy']),
                     'animal': animal, 'um_error': _finite_mean(errors), 'log_lik': float(scored.mean()),
                     'n_trials': int(scored.size), 'n_plays': n_plays})
    return rows


def no_history(parts: dict) -> pd.DataFrame:
    """Per fold and mouse, the no-history reference's mean log-likelihood per test trial: the psychometric of the
    fold's training sessions (their responded trials), with no dependence on the previous trial."""
    rows = []
    for fold, animal, (pooled, _, train) in sorted((f, a, v) for f, p in parts.items() for a, v in p['animals'].items()):
        ok = ~np.asarray(train['no_response'], bool)
        fit = fit_psychometric(np.asarray(train['stimuli'])[ok], np.asarray(train['choices'])[ok])
        responded = ~np.asarray(pooled['no_response'], bool)
        if not fit.get('success', False):
            rows.append({'fold': fold, 'animal': animal, 'log_lik': np.nan, 'n_trials': int(responded.sum())})
            continue
        p_b = cumulative_gaussian(np.asarray(pooled['stimuli'], float)[responded], fit['mu'], fit['sigma'],
                                  fit['lapse_low'], fit['lapse_high'])
        p_b = np.clip(p_b, EPS, 1 - EPS)
        chose_b = np.asarray(pooled['choices'], float)[responded] == 1
        log_lik = np.where(chose_b, np.log(p_b), np.log(1 - p_b))
        rows.append({'fold': fold, 'animal': animal, 'log_lik': float(log_lik.mean()), 'n_trials': int(log_lik.size)})
    return pd.DataFrame(rows, columns=['fold', 'animal', 'log_lik', 'n_trials'])


def _finite_mean(values) -> float:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else np.nan


def _pooled_likelihood(frame: pd.DataFrame) -> float:
    """``exp`` of the mean log-likelihood per trial over every test trial in ``frame`` (one row per fold)."""
    n = frame['n_trials'].to_numpy(float)
    ok = np.isfinite(frame['log_lik'].to_numpy(float))
    return float(np.exp(np.sum(frame['log_lik'][ok] * n[ok]) / n[ok].sum())) if ok.any() else np.nan


def network_models(chosen: pd.DataFrame) -> pd.DataFrame:
    """Which trained network each summary model is, per fold and mouse: ``<kind> own``, ``<kind> common`` (the
    mouse's networks under each rule) and ``<kind> all`` (the all-mice network's own setting)."""
    rows = []
    for row in chosen.itertuples(index=False):
        model = f'{row.kind} all' if row.network == sweep.ALL else f'{row.kind} {row.rule}'
        rows.append({'model': model, 'fold': row.fold, 'network': row.network, 'kind': row.kind,
                     'value': float(row.value), 'step': int(row.step)})
    return pd.DataFrame(rows)


def summary(scores: pd.DataFrame, chosen: pd.DataFrame, references: pd.DataFrame,
            floor: pd.DataFrame | None = None, errors: dict | None = None) -> pd.DataFrame:
    """One row per mouse, model and stat (``SUMMARY_COLUMNS``): ``um_error``, ``over_floor`` (with ``floor``) and
    ``likelihood``.

    Args:
        scores: ``score_network``'s rows for every round-2 network.
        chosen: ``chosen.csv``.
        references: ``no_history``.
        floor: A noise-floor run's ``noise_floor.csv``, for the floor and no history's update-matrix error (the
            session split).
        errors: ``{model name: noise_floor.model_errors(...)}`` for BE and SC.
    """
    rows = []
    models = network_models(chosen)
    keys = ['fold', 'network', 'kind', 'value', 'step']
    for model, group in models.groupby('model'):
        picked = scores.merge(group[keys].drop_duplicates(), on=keys)
        for animal, per_animal in picked.groupby('animal'):
            by_fold = per_animal.groupby('fold')['um_error'].mean()          # the copies' finite errors
            rows.append({'animal': animal, 'model': model, 'stat': 'um_error',
                         'value': float(by_fold.mean(skipna=False))})           # NaN if a fold has none, as a fit's
            by_copy = [_pooled_likelihood(c) for _, c in per_animal.groupby('copy')]
            rows.append({'animal': animal, 'model': model, 'stat': 'likelihood', 'value': float(np.mean(by_copy))})
    for animal, per_animal in references.groupby('animal'):
        rows.append({'animal': animal, 'model': 'no history', 'stat': 'likelihood',
                     'value': _pooled_likelihood(per_animal)})
    if floor is not None:
        session = floor[floor['split'] == 'session']
        for r in session.itertuples(index=False):
            rows.append({'animal': r.animal, 'model': 'floor', 'stat': 'um_error', 'value': float(r.floor)})
            rows.append({'animal': r.animal, 'model': 'no history', 'stat': 'um_error', 'value': float(r.no_history)})
    for name, table in (errors or {}).items():
        for r in table.itertuples(index=False):
            rows.append({'animal': r.animal, 'model': f'{r.model} ({name})', 'stat': 'um_error',
                         'value': float(r.error)})
    out = pd.DataFrame(rows, columns=list(SUMMARY_COLUMNS))
    if floor is not None:
        floors = out[(out['model'] == 'floor') & (out['stat'] == 'um_error')].set_index('animal')['value']
        ratio = out[(out['stat'] == 'um_error') & (out['model'] != 'floor')].copy()
        ratio['value'] = ratio['value'] / ratio['animal'].map(floors)
        ratio['stat'] = 'over_floor'
        out = pd.concat([out, ratio], ignore_index=True)
    return out
