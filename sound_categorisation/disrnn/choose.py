"""Choosing each network's bottleneck strength (disRNN) or size (GRU) from round 1 of the sweep (thesis analysis 5),
by the held-back sessions' log-likelihood. Tables only: numpy and pandas, no JAX.

For each fold, network and setting, the held-back trials' log-likelihoods are averaged over the copies, and the
setting is taken at one step (``chosen_step``): a disRNN at the end of training, where Miller et al. (2023) read
theirs, after the bottleneck penalty has closed what it can; a GRU at its best step, as the reference for the best
fit a history model reaches. (Until 6 December 2026 the disRNNs too were taken at their best step; the synthetic
check found 40 % of them peaking at the first checkpoint, before their bottlenecks had closed.) Then the
one-standard-error rule: of the settings whose mean is within one standard error of the best one's (that error: of
the best setting's mean, across its held-back trials), the strongest bottleneck, or the smallest GRU. Two rules:

    own      each network on its own held-back trials: each mouse's networks, and the all-mice networks
    common   one strength (one size) for every one-mouse network: the rule on all mice's held-back trials together,
             each mouse at its own step for that setting

``chosen.csv``, one row per fold, network, kind and rule: the value and step chosen, the mean held-back
log-likelihood per trial there (``held_back``), the best setting's value and mean (``best_value``,
``best_held_back``), the standard error used (``se``) and the number of held-back trials (``n_trials``).
``curves.csv`` (``curve_table``), for the figures: every round-1 task's mean held-back log-likelihood per trial at
each step.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from sound_categorisation.disrnn.sweep import ALL, Plan, choose_grid, missing, task_path

RULES = ('own', 'common')
CURVE_COLUMNS = ('fold', 'network', 'kind', 'value', 'copy', 'step', 'held_back', 'n_trials')
CHOSEN_COLUMNS = ('fold', 'network', 'kind', 'rule', 'value', 'step', 'held_back', 'best_value', 'best_held_back',
                  'se', 'n_trials')


def read_round(directory: Path, animal_ids, n_folds: int, plan: Plan) -> dict:
    """Round 1's held-back log-likelihoods, averaged over the copies: ``{(fold, network, kind, value): (steps,
    trials) array}``, with the steps as ``plan.steps``.

    Raises:
        FileNotFoundError: a task has no output; the message gives the ids to resubmit.
        ValueError: the copies of one setting were scored on different held-back trials.
    """
    grid = choose_grid(animal_ids, n_folds, plan)
    absent = missing(directory, 'choose', grid)
    if absent:
        raise FileNotFoundError(f'{len(absent)} of {grid.n} round-1 tasks have no output yet (first: {absent[:10]}); '
                                f'resubmit them (slurm/submit.sh disrnn-train ... --missing) before choosing')
    copies = defaultdict(list)
    for i, task in grid.all():
        with np.load(task_path(directory, 'choose', i)) as f:
            if tuple(f['steps']) != tuple(plan.steps):
                raise ValueError(f'task {i} was trained with steps {tuple(f["steps"])}, the plan has {plan.steps}')
            kind, value = task['setting']
            copies[(task['fold'], task['network'], kind, value)].append(np.asarray(f['held_back'], dtype=float))
    curves = {}
    for key, arrays in copies.items():
        if len({a.shape for a in arrays}) != 1:
            raise ValueError(f'{key}: the copies were scored on different held-back trials')
        curves[key] = np.mean(arrays, axis=0)
    return curves


def curve_table(directory: Path, animal_ids, n_folds: int, plan: Plan) -> pd.DataFrame:
    """Every round-1 task at each step (``CURVE_COLUMNS``): the mean held-back log-likelihood per trial and the
    number of held-back trials. ``read_round`` checks the tasks first."""
    rows = []
    for i, task in choose_grid(animal_ids, n_folds, plan).all():
        with np.load(task_path(directory, 'choose', i)) as f:
            held_back = np.asarray(f['held_back'], dtype=float)
        kind, value = task['setting']
        rows += [{'fold': int(task['fold']), 'network': task['network'], 'kind': kind, 'value': float(value),
                  'copy': int(task['copy']), 'step': int(step), 'held_back': float(held_back[k].mean()),
                  'n_trials': int(held_back.shape[1])} for k, step in enumerate(plan.steps)]
    return pd.DataFrame(rows, columns=list(CURVE_COLUMNS))


def likelihood_at_step(curves: pd.DataFrame) -> pd.DataFrame:
    """Per kind and value of ``curves.csv`` rows (one network and fold): each copy's likelihood per trial (exp of
    its mean held-back log-likelihood) at the step ``choose`` takes the setting at (``chosen_step``)."""
    rows = []
    for (kind, value), d in curves.groupby(['kind', 'value']):
        mean = d.groupby('step')['held_back'].mean()
        step = int(mean.index.max()) if kind == 'disrnn' else int(mean.idxmax())
        at = d[d['step'] == step]
        rows += [{'kind': kind, 'value': value, 'copy': c, 'step': step, 'likelihood': float(np.exp(h))}
                 for c, h in zip(at['copy'], at['held_back'])]
    return pd.DataFrame(rows, columns=['kind', 'value', 'copy', 'step', 'likelihood'])


def best_step(curve: np.ndarray) -> int:
    """The index of the step with the highest mean held-back log-likelihood (the first of ties)."""
    return int(np.argmax(curve.mean(axis=1)))


def chosen_step(kind: str, curve: np.ndarray) -> int:
    """The index of the step a setting is taken at: a disRNN's last (the end of training), a GRU's best."""
    return curve.shape[0] - 1 if kind == 'disrnn' else best_step(curve)


def one_standard_error(candidates: list) -> tuple:
    """The rule on ``candidates``, ``[(value, trials), ...]`` in order of preference (strongest bottleneck, or
    smallest GRU, first), ``trials`` being the held-back log-likelihood per trial.

    Returns:
        ``(chosen value, best value, best mean, standard error)``: the first candidate whose mean is at least the
        best mean minus the standard error of the best candidate's mean.
    """
    means = [float(np.mean(t)) for _, t in candidates]
    best = int(np.argmax(means))
    trials = np.asarray(candidates[best][1], dtype=float)
    se = float(np.std(trials, ddof=1) / np.sqrt(trials.size)) if trials.size > 1 else 0.0
    chosen = next(i for i, m in enumerate(means) if m >= means[best] - se)
    return candidates[chosen][0], candidates[best][0], means[best], se


def preference(kind: str, values) -> list:
    """Values in order of preference: the strongest bottleneck first, or the smallest GRU first."""
    return sorted(values, reverse=(kind == 'disrnn'))


def choose(curves: dict, plan: Plan) -> pd.DataFrame:
    """``chosen.csv``'s rows from ``read_round``'s curves."""
    rows = []
    groups = defaultdict(dict)
    for (fold, network, kind, value), curve in curves.items():
        groups[(fold, network, kind)][value] = curve
    for (fold, network, kind), by_value in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
        order = preference(kind, by_value)
        steps = {v: chosen_step(kind, by_value[v]) for v in order}
        candidates = [(v, by_value[v][steps[v]]) for v in order]
        value, best_value, best_mean, se = one_standard_error(candidates)
        rows.append(_row(fold, network, kind, 'own', value, plan.steps[steps[value]], by_value[value][steps[value]],
                         best_value, best_mean, se))
    for fold, kind in sorted({(f, k) for f, n, k in groups if n != ALL}):
        mice = sorted(n for f, n, k in groups if f == fold and k == kind and n != ALL)
        values = preference(kind, groups[(fold, mice[0], kind)])
        steps = {(m, v): chosen_step(kind, groups[(fold, m, kind)][v]) for m in mice for v in values}
        pooled = [(v, np.concatenate([groups[(fold, m, kind)][v][steps[(m, v)]] for m in mice])) for v in values]
        value, best_value, best_mean, se = one_standard_error(pooled)
        for m in mice:
            trials = groups[(fold, m, kind)][value][steps[(m, value)]]
            rows.append(_row(fold, m, kind, 'common', value, plan.steps[steps[(m, value)]], trials, best_value,
                             best_mean, se))
    return pd.DataFrame(rows, columns=list(CHOSEN_COLUMNS))


def _row(fold, network, kind, rule, value, step, trials, best_value, best_mean, se) -> dict:
    return {'fold': int(fold), 'network': network, 'kind': kind, 'rule': rule, 'value': float(value),
            'step': int(step), 'held_back': float(np.mean(trials)), 'best_value': float(best_value),
            'best_held_back': float(best_mean), 'se': se, 'n_trials': int(np.size(trials))}
