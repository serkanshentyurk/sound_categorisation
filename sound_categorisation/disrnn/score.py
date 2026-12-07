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

``matrix_table`` keeps the matrices themselves, per fold and mouse, for the figures: the mouse's held-out matrix,
each of the six networks' (the mean over the plays and then the copies) and, from a model-identification run, BE's
and SC's. The fits keep no parameters per fold, so on the session split BE and SC are simulated at the all-session
posterior median of the pooled network (``DISRNN_PLAYS`` simulations): their matrices are not held out, their errors
in the summary are. On the last split the saved posterior is conditioned on the sessions before the last
(``sc-sbi-condition --split last``), so their matrices are held out too. ``floor_view`` puts the summary in the shape of ``noise_floor.floor_ratios``, for ``plot_noise_floor``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from behav_utils.data import pool_arrays
from behav_utils.readouts import cumulative_gaussian, fit_psychometric, matrix_error

from sound_categorisation.disrnn import sweep
from sound_categorisation.disrnn.data import FEATURES, Fold
from sound_categorisation.inference.selection import empirical_target, fold_sessions, target_from_choices
from sound_categorisation.settings import BASE_SEED, DISRNN_PLAYS, GS_N_BINS

FIT_TARGET = 'update_matrix'
STIMULUS = FEATURES.index('stimulus')
EPS = 1e-6   # the no-history psychometric's probabilities kept inside (EPS, 1 - EPS): a fit with no lapse can give 0
SCORE_COLUMNS = ('task', 'fold', 'network', 'kind', 'value', 'step', 'copy', 'animal', 'um_error', 'log_lik',
                 'n_trials', 'n_plays')
SUMMARY_COLUMNS = ('animal', 'model', 'stat', 'value')
MATRIX_COLUMNS = ('animal', 'fold', 'model', 'row', 'col', 'value')
MOUSE = 'mouse'
FITS = ('BE', 'SC')


def test_parts(records, folds: list[Fold], split: str) -> dict:
    """Per fold: ``{'sequences': the fold's test sessions as the networks take them, 'animals': {animal: (pooled,
    held_out, train_pooled)}}``, with each mouse's test sessions as behav_utils pools them, its held-out matrix, and
    its training sessions pooled (no history). ``records`` must be those ``folds`` were built from (``cohort_folds``):
    the two views are then the same sessions in the same order, and ``score_network`` checks that the trials line
    up."""
    parts = {f: {'sequences': fold.test, 'animals': {}} for f, fold in enumerate(folds)}
    for record in records:
        for f, (train, test) in enumerate(fold_sessions(list(record.sessions), split=split)):
            pooled = pool_arrays(test)
            parts[f]['animals'][record.animal_id] = (pooled, empirical_target(pooled, FIT_TARGET, GS_N_BINS),
                                                     pool_arrays(train))
    return parts


def _flat(values: np.ndarray, n_trials, columns) -> np.ndarray:
    """(trials, sequences) -> the real trials of ``columns``, session after session, as ``pool_arrays`` orders
    them."""
    return np.concatenate([values[:n_trials[j], j] for j in columns])


def play_matrices(draws, pooled: dict) -> list:
    """The matrix of each draw of choices on ``pooled``'s trials (``selection.target_from_choices``)."""
    return [np.asarray(target_from_choices(np.asarray(c, float), pooled, FIT_TARGET, GS_N_BINS), dtype=float)
            for c in draws]


def um_errors(draws, pooled: dict, held_out) -> list:
    """The update-matrix error of each draw of choices on ``pooled``'s trials against the held-out matrix: a fit's
    held-out error (``selection.target_from_choices``, behav_utils' ``matrix_error``), one per draw."""
    return [matrix_error(held_out, m) for m in play_matrices(draws, pooled)]


def mean_matrix(matrices) -> np.ndarray:
    """The cell-wise mean of the finite values (NaN where no matrix has one)."""
    stack = np.asarray(list(matrices), dtype=float)
    finite = np.isfinite(stack)
    with np.errstate(invalid='ignore'):
        return np.where(finite.any(axis=0), np.nansum(stack, axis=0) / finite.sum(axis=0), np.nan)


def score_network(task_id: int, params, labels: dict, parts: dict, n_plays: int) -> tuple:
    """One round-2 network on its fold's test sessions, mouse by mouse: ``(rows, matrices)``, rows of
    ``SCORE_COLUMNS`` and ``{mouse: the mean of its plays' matrices}``. The network plays all its sequences at once,
    ``n_plays`` times each."""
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
    rows, matrices = [], {}
    for animal in sorted(set(sequences.animals)):
        columns = [j for j, a in enumerate(sequences.animals) if a == animal]
        pooled, held_out, _ = parts[fold]['animals'][animal]
        if not np.allclose(_flat(xs[..., STIMULUS], n_trials, columns), pooled['stimuli']):
            raise ValueError(f'{animal}, fold {fold}: the sequences and the pooled test sessions do not line up')
        played = play_matrices([_flat(c, n_trials, columns) for c in plays], pooled)
        errors = [matrix_error(held_out, m) for m in played]
        matrices[animal] = mean_matrix(played)
        scored = _flat(log_lik, n_trials, columns)
        scored = scored[np.isfinite(scored)]
        rows.append({'task': task_id, 'fold': fold, 'network': network, 'kind': labels['kind'],
                     'value': float(labels['value']), 'step': int(labels['step']), 'copy': int(labels['copy']),
                     'animal': animal, 'um_error': _finite_mean(errors), 'log_lik': float(scored.mean()),
                     'n_trials': int(scored.size), 'n_plays': n_plays})
    return rows, matrices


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
            floor: pd.DataFrame | None = None, errors: dict | None = None, split: str = 'session') -> pd.DataFrame:
    """One row per mouse, model and stat (``SUMMARY_COLUMNS``): ``um_error``, ``over_floor`` (with ``floor``) and
    ``likelihood``.

    Args:
        scores: ``score_network``'s rows for every round-2 network.
        chosen: ``chosen.csv``.
        references: ``no_history``.
        floor: A noise-floor run's ``noise_floor.csv``, for the floor and no history's update-matrix error (its
            rows of ``split``).
        errors: ``{model name: noise_floor.model_errors(...)}`` for BE and SC.
        split: The networks' split, the floor rows read.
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
        for r in floor[floor['split'] == split].itertuples(index=False):
            rows.append({'animal': r.animal, 'model': 'floor', 'stat': 'um_error', 'value': float(r.floor)})
            rows.append({'animal': r.animal, 'model': 'no history', 'stat': 'um_error', 'value': float(r.no_history)})
            true_model = getattr(r, 'true_model', np.nan)                  # a synthetic cohort's
            if np.isfinite(true_model):
                rows.append({'animal': r.animal, 'model': 'true model', 'stat': 'um_error',
                             'value': float(true_model)})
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


def fit_matrices(parts: dict, fits_run, *, distribution: str = 'uniform', n_sims: int = DISRNN_PLAYS,
                 seed: int = BASE_SEED, jobs: int = 1) -> dict:
    """``{(fold, mouse, model): matrix}`` for BE and SC on each fold's test sessions: the pooled network's
    saved posterior median (``sc-sbi-condition``'s fit: on all sessions, or with ``--split last`` on the sessions
    before the last) simulated ``n_sims`` times, the matrices averaged; ``jobs`` mice and models at a time. A mouse
    or model without a saved fit is left out."""
    from sound_categorisation.inference.blocked_update import posterior_path
    from sound_categorisation.inference.cv_utils import read_cv_result

    work = []
    animals = sorted({a for p in parts.values() for a in p['animals']})
    for animal in animals:
        for model in FITS:
            path = posterior_path(fits_run, animal, model, distribution=distribution)
            if not path.exists():
                continue
            theta = ((read_cv_result(path) or {}).get('posterior') or {}).get('point_estimate')
            if not theta:
                continue
            for fold, p in parts.items():
                if animal in p['animals']:
                    work.append(((fold, animal, model), (model, dict(theta), p['animals'][animal][0], n_sims,
                                                         seed + 1000 * fold)))
    if jobs == 1:
        matrices = [_fit_matrix(*args) for _, args in work]
    else:
        from joblib import Parallel, delayed
        matrices = Parallel(n_jobs=jobs)(delayed(_fit_matrix)(*args) for _, args in work)
    return {key: m for (key, _), m in zip(work, matrices)}


def _fit_matrix(model: str, theta: dict, pooled, n_sims: int, seed: int) -> np.ndarray:
    from sound_categorisation.inference.selection import simulated_target
    from sound_categorisation.settings import SBI_BURN_IN
    sims = [np.asarray(simulated_target(model.lower(), theta, pooled, FIT_TARGET, GS_N_BINS, SBI_BURN_IN, seed + k),
                       dtype=float) for k in range(n_sims)]
    return mean_matrix(sims)


def _matrix_rows(matrix, animal: str, fold: int, model: str) -> list:
    m = np.asarray(matrix, dtype=float)
    return [{'animal': animal, 'fold': int(fold), 'model': model, 'row': int(i), 'col': int(j), 'value': float(v)}
            for (i, j), v in np.ndenumerate(m)]


def matrix_table(matrices: dict, scores: pd.DataFrame, chosen: pd.DataFrame, parts: dict,
                 fits: dict | None = None) -> pd.DataFrame:
    """The matrices for the figures, long (``MATRIX_COLUMNS``), per mouse, fold and model: ``mouse`` (its held-out
    matrix), the six networks (``network_models``: each task's mean over the plays, then the mean over the copies),
    and BE and SC (``fit_matrices``, as ``BE (SBI pooled)``, ``SC (SBI pooled)``).

    Args:
        matrices: ``{task id: score_network's matrices}``.
        scores: ``score_network``'s rows (for each task's fold, network, kind, value and step).
        chosen: ``chosen.csv``.
        parts: ``test_parts``.
        fits: ``fit_matrices``, or None.
    """
    rows = []
    for fold, p in sorted(parts.items()):
        for animal, (_, held_out, _) in sorted(p['animals'].items()):
            rows += _matrix_rows(held_out, animal, fold, MOUSE)
    keys = ['fold', 'network', 'kind', 'value', 'step']
    tasks = scores[keys + ['task']].drop_duplicates()
    for model, group in network_models(chosen).groupby('model'):
        picked = tasks.merge(group[keys].drop_duplicates(), on=keys)
        by_fold_animal = {}
        for task, fold in zip(picked['task'], picked['fold']):
            for animal, m in matrices.get(int(task), {}).items():
                by_fold_animal.setdefault((int(fold), animal), []).append(m)
        for (fold, animal), ms in sorted(by_fold_animal.items()):
            rows += _matrix_rows(mean_matrix(ms), animal, fold, model)
    for (fold, animal, model), m in sorted((fits or {}).items()):
        rows += _matrix_rows(m, animal, fold, f'{model} (SBI pooled)')
    return pd.DataFrame(rows, columns=list(MATRIX_COLUMNS))


def matrix(table: pd.DataFrame, animal: str, model: str, fold: int | None = None) -> np.ndarray:
    """One matrix from ``matrix_table``'s rows: a fold's, or with ``fold`` None the cell-wise mean over the folds."""
    rows = table[(table['animal'] == animal) & (table['model'] == model)]
    if fold is not None:
        rows = rows[rows['fold'] == fold]
    if rows.empty:
        raise KeyError(f'no {model!r} matrix of {animal}' + ('' if fold is None else f', fold {fold}'))
    shape = (int(rows['row'].max()) + 1, int(rows['col'].max()) + 1)
    per_fold = []
    for _, r in rows.groupby('fold'):
        m = np.full(shape, np.nan)
        m[r['row'].to_numpy(int), r['col'].to_numpy(int)] = r['value'].to_numpy(float)
        per_fold.append(m)
    return mean_matrix(per_fold)


def floor_view(summary_table: pd.DataFrame) -> pd.DataFrame:
    """The summary's errors over the floor in the shape of ``noise_floor.floor_ratios``, for ``plot_noise_floor``:
    one row per mouse with its ``floor`` (the update-matrix error) and one column per model (``no_history``; on a
    synthetic cohort ``true_model``; BE and SC from pooled SBI as ``BE``, ``SC``; the others under their summary
    names)."""
    t = summary_table
    floors = t[(t['model'] == 'floor') & (t['stat'] == 'um_error')].set_index('animal')['value']
    ratios = t[t['stat'] == 'over_floor'].pivot_table(index='animal', columns='model', values='value',
                                                      aggfunc='first')
    ratios = ratios.rename(columns={'no history': 'no_history', 'true model': 'true_model', 'BE (SBI pooled)': 'BE',
                                    'SC (SBI pooled)': 'SC'})
    out = ratios.reset_index()
    out.insert(1, 'floor', out['animal'].map(floors))
    out.columns.name = None
    return out
