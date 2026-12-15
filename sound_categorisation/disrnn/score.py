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
(``sc-sbi-condition --split last``), so their matrices are held out too. ``group_matrix`` averages one model's
matrices over a group of mice (e.g. those given one call). ``floor_view`` puts the summary in the shape of
``noise_floor.floor_ratios``, for ``plot_noise_floor``.

The after-errors check reads the same plays a second way. Every matrix above is
post-correct, where the previous choice is the previous category, so a trace of the choices and BE's learning predict
a shift towards the same side. After an error they part: a choice trace leans towards the side just chosen, BE (which
learns the true category) towards the other. ``towards_choice`` is one number per draw of choices: after errors (and,
for reference, after correct trials), P(B | previous choice B) - P(B | previous choice A), averaged over the bin
centres; above 0 towards the previous choice, below 0 away from it. ``after_errors`` adds the update matrix after
errors (coarser bins, thin columns left out); ``after_errors_tables`` lays out both for the mouse, the networks and BE
and SC, and ``towards_by_mouse``, ``towards_tests`` and ``cohort_matrix`` read them. Neither is scored against a
floor. The sign alone does not identify a choice trace, so the mice are read against BE's and SC's plays, which carry
the following at their fits, not against 0. A criterion that drifts slowly, with no trial-to-trial update at all,
gives a number above 0 after errors (an error on an A sound is likelier while the criterion leans B, and so is the
next B choice). Both models' repulsion from the previous percept, on its own, gives a number below 0 after correct
trials and above 0 after errors. Where each model ends up depends on its parameters: over the priors BE's learning
can outweigh the repulsion by far, so the models are read at the mice's own fits. A number above the models' says that the mice repeat their previous choice after an error more than the
models do, not why: a habit of repeating choices and a slowly drifting side bias give the same number. The same
number from further back (lags) would tell them apart; it is not computed here.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from behav_utils.analysis import rank_test
from behav_utils.data import pool_arrays
from behav_utils.readouts import UpdateMatrix, cumulative_gaussian, fit_psychometric, matrix_error

from sound_categorisation.disrnn import sweep
from sound_categorisation.disrnn.data import FEATURES, Fold
from sound_categorisation.inference.grid_search import score_choices
from sound_categorisation.inference.selection import (
    choice_matrices,
    empirical_target,
    fold_sessions,
    target_from_choices,
)
from sound_categorisation.settings import (
    AFTER_ERRORS_MIN_PAIRS,
    AFTER_ERRORS_N_BINS,
    BASE_SEED,
    DISRNN_PLAYS,
    GS_N_BINS,
)

FIT_TARGET = 'update_matrix'
STIMULUS = FEATURES.index('stimulus')
EPS = 1e-6   # the no-history psychometric's probabilities kept inside (EPS, 1 - EPS): a fit with no lapse can give 0
SCORE_COLUMNS = ('task', 'fold', 'network', 'kind', 'value', 'step', 'copy', 'animal', 'um_error', 'log_lik',
                 'n_trials', 'n_plays')
SUMMARY_COLUMNS = ('animal', 'model', 'stat', 'value')
MATRIX_COLUMNS = ('animal', 'fold', 'model', 'row', 'col', 'value')
MOUSE = 'mouse'
FITS = ('BE', 'SC')
AFTER = ('error', 'correct')              # the previous trial's outcome the after-errors check reads, its reference
AFTER_ERRORS_COLUMNS = ('animal', 'fold', 'model', 'after', 'towards_choice', 'n_after_a', 'n_after_b', 'n_draws')
POST_ERROR_COLUMNS = MATRIX_COLUMNS + ('n_pairs',)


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
    """One round-2 network on its fold's test sessions, mouse by mouse: ``(rows, matrices, after)``, rows of
    ``SCORE_COLUMNS``, ``{mouse: the mean of its plays' matrices}`` and ``{mouse: after_errors of its plays}``. The
    network plays all its sequences at once, ``n_plays`` times each."""
    from sound_categorisation.disrnn import agent, networks, training
    fold, network = int(labels['fold']), str(labels['network'])
    tests = parts[fold]['sequences']
    sequences = tests if network == sweep.ALL else tests.select([network])
    n_subjects = len(tests.animal_ids) if network == sweep.ALL else None
    _, quiet, _, _ = sweep.constructors(labels['kind'], labels['value'], n_subjects,
                                        labels.get('gru_readout', 'linear'))
    xs, ys, real = sequences.arrays()
    log_lik = training.trial_log_likelihoods(training.forward(quiet), params,
                                             networks.network_inputs(xs, real, sequences.subjects), ys)
    plays = agent.play(quiet, params, xs[..., STIMULUS], sequences.category_array(), real, sequences.subjects,
                       n_plays=n_plays, seed=BASE_SEED + 1000 * task_id)
    n_trials = sequences.n_trials
    rows, matrices, after = [], {}, {}
    for animal in sorted(set(sequences.animals)):
        columns = [j for j, a in enumerate(sequences.animals) if a == animal]
        pooled, held_out, _ = parts[fold]['animals'][animal]
        if not np.allclose(_flat(xs[..., STIMULUS], n_trials, columns), pooled['stimuli']):
            raise ValueError(f'{animal}, fold {fold}: the sequences and the pooled test sessions do not line up')
        draws = [_flat(c, n_trials, columns) for c in plays]
        played = play_matrices(draws, pooled)
        errors = [matrix_error(held_out, m) for m in played]
        matrices[animal] = mean_matrix(played)
        after[animal] = after_errors(draws, pooled)
        scored = _flat(log_lik, n_trials, columns)
        scored = scored[np.isfinite(scored)]
        rows.append({'task': task_id, 'fold': fold, 'network': network, 'kind': labels['kind'],
                     'value': float(labels['value']), 'step': int(labels['step']), 'copy': int(labels['copy']),
                     'animal': animal, 'um_error': _finite_mean(errors), 'log_lik': float(scored.mean()),
                     'n_trials': int(scored.size), 'n_plays': n_plays})
    return rows, matrices, after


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


def fit_readouts(parts: dict, fits_run, *, distribution: str = 'uniform', n_sims: int = DISRNN_PLAYS,
                 seed: int = BASE_SEED, jobs: int = 1) -> tuple:
    """BE and SC on each fold's test sessions: ``(matrices, after)``, each keyed ``(fold, mouse, model)``. The pooled
    network's saved posterior median (``sc-sbi-condition``'s fit: on all sessions, or with ``--split last`` on the
    sessions before the last) is simulated ``n_sims`` times; ``matrices`` holds the mean of those simulations'
    matrices, ``after`` their ``after_errors``. ``jobs`` mice and models at a time. A mouse or model without a saved
    fit is left out."""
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
        read = [_fit_readouts(*args) for _, args in work]
    else:
        from joblib import Parallel, delayed
        read = Parallel(n_jobs=jobs)(delayed(_fit_readouts)(*args) for _, args in work)
    return ({key: m for (key, _), (m, _) in zip(work, read)}, {key: a for (key, _), (_, a) in zip(work, read)})


def _fit_readouts(model: str, theta: dict, pooled, n_sims: int, seed: int) -> tuple:
    """One fit's simulations on ``pooled``'s trials, read both ways: ``(mean matrix, after_errors)``."""
    from sound_categorisation.inference.selection import simulated_choices
    from sound_categorisation.settings import SBI_BURN_IN
    sims = [np.asarray(simulated_choices(model.lower(), theta, pooled, SBI_BURN_IN, seed + k), dtype=float)
            for k in range(n_sims)]
    return mean_matrix(play_matrices(sims, pooled)), after_errors(sims, pooled)


def _matrix_rows(matrix, animal: str, fold: int, model: str) -> list:
    m = np.asarray(matrix, dtype=float)
    return [{'animal': animal, 'fold': int(fold), 'model': model, 'row': int(i), 'col': int(j), 'value': float(v)}
            for (i, j), v in np.ndenumerate(m)]


def _by_network_model(per_task: dict, scores: pd.DataFrame, chosen: pd.DataFrame) -> dict:
    """``{(model, fold, mouse): [one value per task]}``: each task's value of each mouse (``per_task``: ``{task id:
    {mouse: value}}``) gathered under the summary model it is (``network_models``), so a setting's copies sit
    together."""
    keys = ['fold', 'network', 'kind', 'value', 'step']
    tasks = scores[keys + ['task']].drop_duplicates()
    gathered = {}
    for model, group in network_models(chosen).groupby('model'):
        picked = tasks.merge(group[keys].drop_duplicates(), on=keys)
        for task, fold in zip(picked['task'], picked['fold']):
            for animal, v in per_task.get(int(task), {}).items():
                gathered.setdefault((model, int(fold), animal), []).append(v)
    return gathered


def matrix_table(matrices: dict, scores: pd.DataFrame, chosen: pd.DataFrame, parts: dict,
                 fits: dict | None = None) -> pd.DataFrame:
    """The matrices for the figures, long (``MATRIX_COLUMNS``), per mouse, fold and model: ``mouse`` (its held-out
    matrix), the six networks (``network_models``: each task's mean over the plays, then the mean over the copies),
    and BE and SC (``fit_readouts``' matrices, as ``BE (SBI pooled)``, ``SC (SBI pooled)``).

    Args:
        matrices: ``{task id: score_network's matrices}``.
        scores: ``score_network``'s rows (for each task's fold, network, kind, value and step).
        chosen: ``chosen.csv``.
        parts: ``test_parts``.
        fits: ``fit_readouts``' matrices, or None.
    """
    rows = []
    for fold, p in sorted(parts.items()):
        for animal, (_, held_out, _) in sorted(p['animals'].items()):
            rows += _matrix_rows(held_out, animal, fold, MOUSE)
    for model, group in _groups_in_order(_by_network_model(matrices, scores, chosen)):
        for (fold, animal), ms in group:
            rows += _matrix_rows(mean_matrix(ms), animal, fold, model)
    for (fold, animal, model), m in sorted((fits or {}).items()):
        rows += _matrix_rows(m, animal, fold, f'{model} (SBI pooled)')
    return pd.DataFrame(rows, columns=list(MATRIX_COLUMNS))


def _groups_in_order(gathered: dict) -> list:
    """``_by_network_model``'s values as ``[(model, [((fold, mouse), values), ...]), ...]``, models in name order and
    each model's folds and mice in order: the order the tables were written in before 9 December 2026."""
    models = sorted({model for model, _, _ in gathered})
    return [(model, sorted(((f, a), v) for (m, f, a), v in gathered.items() if m == model)) for model in models]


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


# ── after errors ─────────────────────────────────────────────────────────────

def _centres(n_bins: int) -> np.ndarray:
    edges = np.linspace(-1, 1, n_bins + 1)
    return (edges[:-1] + edges[1:]) / 2


def towards_choice(choices, pooled: dict, after: str = 'error', correct=None) -> tuple:
    """The after-errors check's number on one draw of ``choices`` made on ``pooled``'s trials: ``(value, pairs after
    an A choice, pairs after a B choice)``.

    The pairs are ``fit_update_matrix``'s (``selection.choice_matrices``): both trials responded, not across a session
    start, the previous trial an error (``after='error'``, scored 0) or correct (``'correct'``). They are split by
    the previous choice, a psychometric is fitted to each half (behav_utils' ``fit_psychometric``), and the value is
    the mean over the ``GS_N_BINS`` bin centres of P(B | previous choice B) - P(B | previous choice A). Above 0 the
    next choice leans towards the previous choice, below 0 away from it (after an error, towards the previous
    category); what moves it besides a choice trace is in the module docstring. NaN when a half has fewer than
    ``AFTER_ERRORS_MIN_PAIRS`` pairs or its fit fails. Scored by the task, or by ``correct`` (the mouse's own score,
    ``pooled['correct']``).
    """
    if after not in AFTER:
        raise ValueError(f'after must be one of {AFTER}, got {after!r}')
    choices = np.asarray(choices, dtype=float)
    if correct is None:
        correct = score_choices(choices, pooled['truth'], pooled['task'])
    correct = np.asarray(correct, dtype=float)
    if choices.size < 2:
        return np.nan, 0, 0
    responded = ~np.asarray(pooled['no_response'], dtype=bool)
    pairs = (responded[1:] & responded[:-1] & np.asarray(pooled['prev_has_prev'], dtype=bool)[1:]
             & (correct[:-1] == (0.0 if after == 'error' else 1.0)))
    previous, current = choices[:-1], choices[1:]
    stimuli = np.asarray(pooled['stimuli'], dtype=float)[1:]
    centres = _centres(GS_N_BINS)
    curves, counts = {}, {}
    for side in (0.0, 1.0):
        half = pairs & (previous == side)
        counts[side] = int(half.sum())
        if counts[side] < AFTER_ERRORS_MIN_PAIRS:
            continue
        fit = fit_psychometric(stimuli[half], current[half], centres)
        if fit.get('success', False):
            curves[side] = np.asarray(fit['y_fit'], dtype=float)
    value = float(np.mean(curves[1.0] - curves[0.0])) if len(curves) == 2 else np.nan
    return value, counts[0.0], counts[1.0]


def after_errors(draws, pooled: dict, correct=None) -> dict:
    """The after-errors check on draws of choices made on ``pooled``'s trials (a network's plays, a fit's
    simulations; the mouse: its own choices as one draw, with ``correct`` its score).

    Returns:
        ``{'towards': {after: (value, pairs after A, pairs after B, draws)}, 'matrix': ..., 'n_pairs': ...}``.
        ``towards``: ``towards_choice`` after errors and after correct trials, the value the mean over the draws that
        give one (``draws`` of them), the pairs the mean over all the draws. ``matrix``: the update matrix after
        errors (``selection.choice_matrices`` with 'post_error', ``AFTER_ERRORS_N_BINS`` bins), the mean over the
        draws, with a column NaN where its pairs (the mean over the draws) fall below ``AFTER_ERRORS_MIN_PAIRS``;
        ``n_pairs``: those pairs per column.
    """
    draws = [np.asarray(c, dtype=float) for c in draws]
    towards = {}
    for after in AFTER:
        read = [towards_choice(c, pooled, after, correct) for c in draws]
        values = np.asarray([v for v, _, _ in read], dtype=float)
        towards[after] = (_finite_mean(values), float(np.mean([a for _, a, _ in read])),
                          float(np.mean([b for _, _, b in read])), int(np.isfinite(values).sum()))
    fits = [choice_matrices(c, pooled, AFTER_ERRORS_N_BINS, correct=correct, trial_filter='post_error')
            for c in draws]
    n_pairs = np.mean([info['bin_counts'] for _, _, info in fits], axis=0)
    matrix = mean_matrix([um for um, _, _ in fits])
    matrix[:, n_pairs < AFTER_ERRORS_MIN_PAIRS] = np.nan
    return {'towards': towards, 'matrix': matrix, 'n_pairs': n_pairs}


def _combined(readouts: list) -> dict:
    """Several ``after_errors`` (a setting's copies) as one: values and matrices the mean over those that have one,
    pairs the mean, draws summed."""
    towards = {}
    for after in AFTER:
        parts = [r['towards'][after] for r in readouts]
        towards[after] = (_finite_mean([p[0] for p in parts]), float(np.mean([p[1] for p in parts])),
                          float(np.mean([p[2] for p in parts])), int(sum(p[3] for p in parts)))
    return {'towards': towards, 'matrix': mean_matrix([r['matrix'] for r in readouts]),
            'n_pairs': np.mean([r['n_pairs'] for r in readouts], axis=0)}


def after_errors_tables(after: dict, scores: pd.DataFrame, chosen: pd.DataFrame, parts: dict,
                        fits: dict | None = None) -> tuple:
    """The after-errors check's two tables, per mouse, fold and model, the models named as in ``matrix_table``:
    ``(towards, matrices)``. ``towards`` (``AFTER_ERRORS_COLUMNS``, written as ``after_errors.csv``): the
    ``towards_choice`` value after errors and after correct trials, with the mean pairs after an A and a B choice and
    the draws that gave a value. ``matrices`` (``POST_ERROR_COLUMNS``, ``matrices_post_error.csv``): the update
    matrices after errors, with each column's pairs. The mouse: its own choices on its test sessions, scored as the
    rig scored them; the networks: their plays (``score_network``), the copies combined; BE and SC: ``fit_readouts``.

    Args:
        after: ``{task id: score_network's after}``.
        scores: ``score_network``'s rows.
        chosen: ``chosen.csv``.
        parts: ``test_parts``.
        fits: ``fit_readouts``' after, or None.
    """
    entries = []
    for fold, p in sorted(parts.items()):
        for animal, (pooled, _, _) in sorted(p['animals'].items()):
            entries.append((animal, fold, MOUSE,
                            after_errors([pooled['choices']], pooled, correct=pooled['correct'])))
    for model, group in _groups_in_order(_by_network_model(after, scores, chosen)):
        for (fold, animal), readouts in group:
            entries.append((animal, fold, model, _combined(readouts)))
    for (fold, animal, model), r in sorted((fits or {}).items()):
        entries.append((animal, fold, f'{model} (SBI pooled)', r))
    towards, cells = [], []
    for animal, fold, model, r in entries:
        for kind in AFTER:
            value, n_a, n_b, n_draws = r['towards'][kind]
            towards.append({'animal': animal, 'fold': int(fold), 'model': model, 'after': kind,
                            'towards_choice': value, 'n_after_a': n_a, 'n_after_b': n_b, 'n_draws': n_draws})
        for row in _matrix_rows(r['matrix'], animal, fold, model):
            cells.append({**row, 'n_pairs': float(r['n_pairs'][row['col']])})
    return (pd.DataFrame(towards, columns=list(AFTER_ERRORS_COLUMNS)),
            pd.DataFrame(cells, columns=list(POST_ERROR_COLUMNS)))


def towards_by_mouse(table: pd.DataFrame, after: str = 'error') -> pd.DataFrame:
    """``after_errors.csv`` as one row per mouse and one column per model: ``towards_choice`` after errors (or after
    correct trials), the mean over the folds that have one."""
    t = table[table['after'] == after]
    out = t.pivot_table(index='animal', columns='model', values='towards_choice', aggfunc='mean', dropna=False)
    out.columns.name = None
    return out


def towards_tests(table: pd.DataFrame, models=None, after: str = 'error') -> pd.DataFrame:
    """The mice's ``towards_choice`` against each model's on the same mice (``towards_by_mouse``), paired by mouse:
    behav_utils' ``rank_test`` (Wilcoxon signed-rank, two-sided). One row per model: the mice with both values, both
    medians, the median of the differences (mouse - model), p and the smallest p possible with that many mice."""
    wide = towards_by_mouse(table, after)
    if MOUSE not in wide:
        raise KeyError('no mouse rows in the table')
    models = [m for m in (models or wide.columns) if m != MOUSE and m in wide]
    rows = []
    for model in models:
        test = rank_test(wide[MOUSE], wide[model], paired=True)
        both = wide[[MOUSE, model]].dropna()
        rows.append({'model': model, 'n': test.n_a, 'mouse': test.median_a, 'model_value': test.median_b,
                     'difference': float((both[MOUSE] - both[model]).median()) if len(both) else np.nan,
                     'p': test.p, 'min_p': test.min_p, 'note': test.note})
    return pd.DataFrame(rows, columns=['model', 'n', 'mouse', 'model_value', 'difference', 'p', 'min_p', 'note'])


def cohort_matrix(table: pd.DataFrame, model: str, *, min_share: float = 0.5) -> tuple:
    """One model's update matrix after errors over the mice (``matrices_post_error.csv``): ``(UpdateMatrix, pairs per
    column)``. Each mouse's matrix (``matrix``: the mean over its folds) enters behav_utils' ``UpdateMatrix.average``
    with equal weight, keeping the cells that at least ``min_share`` of the mice have (its ``coverage`` says how
    many); the pairs per column are summed over the mice and folds."""
    rows = table[table['model'] == model]
    if rows.empty:
        raise KeyError(f'no {model!r} matrices after errors')
    average = group_matrix(rows, model, min_share=min_share, trial_filter='post_error')
    n_bins = average.n_bins
    pairs = (rows.drop_duplicates(['animal', 'fold', 'col']).groupby('col')['n_pairs'].sum()
             .reindex(range(n_bins), fill_value=0.0).to_numpy(dtype=float))
    return average, pairs


def group_matrix(table: pd.DataFrame, model: str, animals=None, *, min_share: float = 0.5,
                 trial_filter: str = 'post_correct') -> UpdateMatrix:
    """One model's update matrix averaged over mice (``matrix_table``'s rows, or ``matrices_post_error.csv``'s with
    ``trial_filter='post_error'``): each mouse's matrix (``matrix``: the mean over its folds) enters behav_utils'
    ``UpdateMatrix.average`` with equal weight, keeping the cells that at least ``min_share`` of the mice have (its
    ``coverage`` says how many). ``animals``: the mice to average (e.g. those given one call; default every mouse
    the model has); a mouse without the model's matrix is left out, and its ``n_sources`` says how many entered.

    Raises:
        KeyError: no mouse of ``animals`` has the model's matrix.
    """
    rows = table[table['model'] == model]
    present = set(rows['animal'])
    animals = sorted(present if animals is None else set(animals) & present)
    if not animals:
        raise KeyError(f'no {model!r} matrix for these mice')
    items = [UpdateMatrix.from_matrix(matrix(rows, a, model), trial_filter=trial_filter) for a in animals]
    with warnings.catch_warnings():                   # the wrapped matrices carry no conditional curves: all NaN
        warnings.simplefilter('ignore', RuntimeWarning)
        return UpdateMatrix.average(items, min_sources=max(1, int(np.ceil(min_share * len(items)))))


def replace_kind(base: pd.DataFrame | None, other: pd.DataFrame | None, kind: str = 'gru') -> pd.DataFrame | None:
    """``base``, one table of a disrnn run's split, with its ``kind`` networks taken from ``other``, the same table of
    another run (a GRU-only one, ``sc-disrnn-train --gru-only``): by the ``kind`` column (``curves.csv``,
    ``chosen.csv``, ``scores.csv``) or by the ``model`` column, the models ``'<kind> own|common|all'``
    (``summary.csv``, ``matrices.csv``, ``after_errors.csv``, ``matrices_post_error.csv``). Every other row (the
    mouse, the floor, no history, BE and SC, the other kind's networks) stays ``base``'s, so both runs must be scored
    against the same floor and fits. Every ``kind`` network of ``base`` goes, also those ``other`` has none of (the
    one-mouse ones, when ``other`` trained the all-mice network alone). ``other`` None: ``base`` as it is."""
    if other is None or base is None:
        return base
    if 'kind' in base.columns and 'kind' in other.columns:
        mine, theirs = base['kind'] == kind, other['kind'] == kind
    elif 'model' in base.columns and 'model' in other.columns:
        mine = base['model'].astype(str).str.startswith(f'{kind} ')
        theirs = other['model'].astype(str).str.startswith(f'{kind} ')
    else:
        raise ValueError(f"the tables have neither a 'kind' nor a 'model' column: {list(base.columns)}")
    if list(base.columns) != list(other.columns):
        raise ValueError(f'the tables have different columns: {list(base.columns)} and {list(other.columns)}')
    return pd.concat([base[~mine], other[theirs]], ignore_index=True)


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
