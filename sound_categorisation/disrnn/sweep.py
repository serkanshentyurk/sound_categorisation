"""The disRNN and GRU sweep of thesis analysis 5: which networks are trained, on which sessions, and where the
results go. It joins the data (``data``, from behav_utils) to the networks and the training (plain arrays).

Round ``choose``: for each fold, network (each mouse, and ``all`` mice; ``all`` alone with ``Plan.all_mice_only``),
setting (each bottleneck strength, each GRU size) and copy, one network is trained on the training sessions without each mouse's latest one (``Fold.choose``)
and scored on that held-back session (``Fold.held_back``) at each step of the schedule. ``choose.choose`` reads the
scores into ``chosen.csv``. Round ``score``: each chosen setting, trained on all the training sessions
(``Fold.train``) up to its chosen step, in every copy. The test sessions are touched by neither round.

A sweep can train the GRU alone (``--gru-only``: no strengths), as the runs of 15 December 2026 do: the GRU with its
readout of the sound (``networks.Gru``), beside the disRNN runs trained before, whose GRUs read the sound only
through their memory. ``plan.json`` records which GRU a run trained (``Plan.gru_readout``), and so does each task's
output, so a run trained before still loads and scores its own GRUs.

    <results root>/disrnn/<cohort>/<run_id>/<split>/
        plan.json             the settings both rounds use, fixed by round 1's first call
        choose/<i>.npz        round 1, task i: the held-back trials' log-likelihoods and the parameters at each step
        chosen.csv            sc-disrnn-choose
        score/<i>.npz         round 2, task i: the trained network's parameters
                              (both rounds: ``retried``, the segments trained again after diverging)
        state/<round>_<i>.npz a running task's last checkpoint, removed when the task ends

JAX is imported only by the functions that train, so the task grids are read (``--print-array``) without it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sound_categorisation.disrnn.data import FEATURES, Sequences
from sound_categorisation.errors import InputError
from sound_categorisation.inference.tasks import TaskGrid
from sound_categorisation.settings import (
    BASE_SEED,
    DISRNN_COPIES,
    DISRNN_GRU_SIZES,
    DISRNN_LEARNING_RATE,
    DISRNN_STEPS,
    DISRNN_STRENGTHS,
    DISRNN_WARMUP_STEPS,
    FAST_DISRNN_COPIES,
    FAST_DISRNN_GRU_SIZES,
    FAST_DISRNN_STEPS,
    FAST_DISRNN_STRENGTHS,
    FAST_DISRNN_WARMUP_STEPS,
    FAST_GRU_STEPS,
    GRU_STEPS,
)

ROUNDS = ('choose', 'score')
KINDS = ('disrnn', 'gru')
GRU_READOUTS = ('network', 'linear')   # the GRU's readout: a network of its state and the sound (from 15 December
                                       # 2026), or linear in its state alone (the runs before; networks.Gru)
ALL = 'all'   # the all-mice network
CHOICE_FEATURES = ('stimulus',)                                       # straight to the choice network
MEMORY_FEATURES = ('prev_stimulus', 'prev_choice', 'prev_outcome')     # to the update networks
CHOICE = tuple(FEATURES.index(f) for f in CHOICE_FEATURES)
MEMORY = tuple(FEATURES.index(f) for f in MEMORY_FEATURES)
SCORE_COLUMNS = ('fold', 'network', 'kind', 'value', 'step')


@dataclass(frozen=True)
class Plan:
    """The settings of a sweep: the disRNN strengths (none: the GRU alone), the GRU sizes, the copies of each, the
    schedule, whether only the all-mice network is trained (``all_mice_only``: as on split 2, since the one-mouse
    networks overfit on split 1), and the GRU's readout (``GRU_READOUTS``: 'network', of its state and the sound,
    from 15 December 2026; 'linear', of its state alone, in the plans before, which have no such field)."""

    strengths: tuple
    gru_sizes: tuple
    copies: int
    steps: tuple
    warmup: int
    learning_rate: float
    all_mice_only: bool = False
    gru_readout: str = 'network'

    def __post_init__(self):
        if self.gru_readout not in GRU_READOUTS:
            raise ValueError(f"gru_readout must be one of {GRU_READOUTS}; got {self.gru_readout!r}")
        if not self.settings:
            raise ValueError('a plan needs at least one disRNN strength or GRU size')

    @property
    def settings(self) -> tuple:
        """Every (kind, value): the disRNN strengths, then the GRU sizes."""
        return (tuple(('disrnn', float(s)) for s in self.strengths)
                + tuple(('gru', int(n)) for n in self.gru_sizes))

    def schedule(self, last_step: int | None = None):
        """The training schedule; with ``last_step``, its steps up to that one (round 2)."""
        from sound_categorisation.disrnn.training import Schedule
        steps = self.steps if last_step is None else tuple(s for s in self.steps if s <= last_step)
        if last_step is not None and (not steps or steps[-1] != last_step):
            raise ValueError(f'step {last_step} is not one of the plan\'s steps {self.steps}')
        return Schedule(steps, self.warmup, self.learning_rate)


def make_plan(fast: bool = False, strengths=None, gru_sizes=None, copies=None, steps=None,
              all_mice_only: bool = False, gru_only: bool = False, learning_rate=None,
              disrnn_only: bool = False) -> Plan:
    """The settings' defaults (``settings.DISRNN_*``, or ``FAST_DISRNN_*``), with any given value instead.
    ``gru_only``: no disRNN strengths, and the GRU's checkpoints (``GRU_STEPS``, or ``FAST_GRU_STEPS``) unless
    ``steps`` are given. ``disrnn_only``: no GRU sizes, for a run whose GRU comes from a GRU-only run (24 December
    2026). ``learning_rate``: Adam's after the warm-up (``DISRNN_LEARNING_RATE``, the paper's, unless
    given; the GRUs of 8 and 16 units trained unstably at it on the mice, 16 December 2026)."""
    if gru_only and disrnn_only:
        raise ValueError('a plan is GRU-only or disRNN-only, not both')
    if gru_only and strengths:
        raise ValueError('a GRU-only plan takes no strengths')
    if disrnn_only and gru_sizes:
        raise ValueError('a disRNN-only plan takes no GRU sizes')
    if learning_rate is not None and not float(learning_rate) > 0:
        raise ValueError(f'the learning rate must be above 0; got {learning_rate}')
    default_steps = ((FAST_GRU_STEPS if fast else GRU_STEPS) if gru_only
                     else (FAST_DISRNN_STEPS if fast else DISRNN_STEPS))
    return Plan(
        strengths=() if gru_only else tuple(float(s) for s in (strengths or (FAST_DISRNN_STRENGTHS if fast
                                                                            else DISRNN_STRENGTHS))),
        gru_sizes=() if disrnn_only else tuple(int(n) for n in (gru_sizes or (FAST_DISRNN_GRU_SIZES if fast
                                                                            else DISRNN_GRU_SIZES))),
        copies=int(copies or (FAST_DISRNN_COPIES if fast else DISRNN_COPIES)),
        steps=tuple(int(s) for s in (steps or default_steps)),
        warmup=FAST_DISRNN_WARMUP_STEPS if fast else DISRNN_WARMUP_STEPS,
        learning_rate=float(learning_rate or DISRNN_LEARNING_RATE), all_mice_only=bool(all_mice_only))


def split_dir(run: Path, split: str) -> Path:
    return Path(run) / split


def fix_plan(directory: Path, plan: Plan) -> Plan:
    """Write ``plan.json`` if there is none; if there is one, it must be ``plan``, so every task of a sweep runs
    the same settings."""
    path = Path(directory) / 'plan.json'
    if path.exists():
        saved = read_plan(directory)
        if saved != plan:
            raise InputError(f'{path} holds another plan ({saved}); give the same settings as the first call, or '
                             f'use another run id')
        return saved
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('plan.json.tmp')
    tmp.write_text(json.dumps(asdict(plan), indent=2))
    tmp.replace(path)
    return plan


def read_plan(directory: Path) -> Plan:
    path = Path(directory) / 'plan.json'
    if not path.exists():
        raise InputError(f'no {path}: round 1 (sc-disrnn-train --round choose) fixes the plan')
    raw = json.loads(path.read_text())
    return Plan(strengths=tuple(raw['strengths']), gru_sizes=tuple(raw['gru_sizes']), copies=int(raw['copies']),
                steps=tuple(raw['steps']), warmup=int(raw['warmup']), learning_rate=float(raw['learning_rate']),
                all_mice_only=bool(raw.get('all_mice_only', False)),    # plans before 7 December 2026: every mouse
                gru_readout=raw.get('gru_readout', 'linear'))           # before 15 December 2026: the linear one


def read_chosen(directory: Path) -> pd.DataFrame:
    """``chosen.csv``, the settings ``sc-disrnn-choose`` took from round 1. Raises InputError if there is none."""
    path = Path(directory) / 'chosen.csv'
    if not path.exists():
        raise InputError(f'no {path}: run sc-disrnn-choose first')
    return pd.read_csv(path)


def choose_grid(animal_ids, n_folds: int, plan: Plan) -> TaskGrid:
    """Round 1: fold x network (each mouse, then ``all``; ``all`` alone with ``plan.all_mice_only``) x setting x
    copy, the last fastest."""
    networks = (ALL,) if plan.all_mice_only else tuple(animal_ids) + (ALL,)
    return TaskGrid.of(fold=tuple(range(n_folds)), network=networks, setting=plan.settings,
                       copy=tuple(range(plan.copies)))


def score_rows(chosen: pd.DataFrame) -> pd.DataFrame:
    """The distinct (fold, network, kind, value, step) in ``chosen.csv``: one network to train per row and copy
    (a mouse's own and the common setting can be the same)."""
    rows = chosen.loc[:, list(SCORE_COLUMNS)].drop_duplicates()
    return rows.sort_values(list(SCORE_COLUMNS)).reset_index(drop=True)


def score_grid(rows: pd.DataFrame, plan: Plan) -> TaskGrid:
    """Round 2: row of ``score_rows`` x copy."""
    return TaskGrid.of(row=tuple(range(len(rows))), copy=tuple(range(plan.copies)))


def seed(copy: int) -> int:
    """Copy ``c`` of every setting starts from the same random values, so settings are compared from the same
    start; the copies differ."""
    return BASE_SEED + int(copy)


def task_path(directory: Path, round_name: str, task_id: int) -> Path:
    return Path(directory) / round_name / f'{task_id}.npz'


def state_path(directory: Path, round_name: str, task_id: int) -> Path:
    return Path(directory) / 'state' / f'{round_name}_{task_id}.npz'


def missing(directory: Path, round_name: str, grid: TaskGrid) -> list:
    """The task ids of ``grid`` with no output yet."""
    return [i for i in range(grid.n) if not task_path(directory, round_name, i).exists()]


def retried(directory: Path, round_name: str) -> dict:
    """``{task id: (n, 2) array}`` for the round's finished tasks with a segment trained again after diverging
    (``training.train``): each row a segment (-1: the warm-up) and how many fresh keys it took."""
    out = {}
    for path in sorted((Path(directory) / round_name).glob('*.npz'), key=lambda p: int(p.stem)):
        with np.load(path) as f:
            if 'retried' in f.files and f['retried'].size:
                out[int(path.stem)] = f['retried']
    return out


def network_data(sequences: Sequences, network: str):
    """``(inputs, ys, animals)`` for one network: the mouse's sessions (all of them for ``all``) in the networks'
    layout, the targets, and each sequence's animal."""
    from sound_categorisation.disrnn.networks import network_inputs
    chosen = sequences if network == ALL else sequences.select([network])
    xs, ys, real = chosen.arrays()
    return network_inputs(xs, real, chosen.subjects), ys, chosen.animals


def constructors(kind: str, value, n_subjects: int | None, gru_readout: str = 'network'):
    """``(make, make_quiet, loss, strength)`` for ``train``: a disRNN at strength ``value`` and its noiseless twin,
    or a GRU of ``value`` units with its ``gru_readout`` (``Plan.gru_readout``; a trained network's labels carry
    it); ``n_subjects`` for the all-mice network, None for one mouse."""
    from sound_categorisation.disrnn import networks
    if kind == 'disrnn':
        make = networks.make_disrnn(networks.disrnn_config(MEMORY_FEATURES, n_subjects=n_subjects), CHOICE, MEMORY)
        quiet = networks.make_disrnn(networks.disrnn_config(MEMORY_FEATURES, n_subjects=n_subjects, noiseless=True),
                                     CHOICE, MEMORY)
        return make, quiet, 'penalized_categorical', float(value)
    if kind == 'gru':
        if gru_readout == 'network':
            make = networks.make_gru(len(FEATURES), int(value), n_subjects, CHOICE, MEMORY)
        elif gru_readout == 'linear':
            make = networks.make_gru(len(FEATURES), int(value), n_subjects)
        else:
            raise ValueError(f'gru_readout must be one of {GRU_READOUTS}; got {gru_readout!r}')
        return make, make, 'categorical', 0.0
    raise ValueError(f'unknown kind {kind!r}; kinds: {list(KINDS)}')


def run_choose_task(task_id: int, task: dict, fit: Sequences, held_back: Sequences, plan: Plan,
                    directory: Path) -> Path:
    """Round 1, task ``task_id`` (``task``: its ``choose_grid().decode``): train on ``fit``, score ``held_back`` at
    each step, write the held-back trials' log-likelihoods. A task with an output already is skipped; one stopped
    part-way continues from its last checkpoint."""
    from sound_categorisation.disrnn import training
    out = task_path(directory, 'choose', task_id)
    if out.exists():
        return out
    kind, value = task['setting']
    network = task['network']
    n_subjects = len(fit.animal_ids) if network == ALL else None
    inputs, ys, _ = network_data(fit, network)
    held_inputs, held_ys, held_animals = network_data(held_back, network)
    schedule = plan.schedule()
    scored = held_ys[..., 0] != training.NO_TARGET
    state = _train(task, inputs, ys, schedule, directory, 'choose', task_id, n_subjects, plan.gru_readout,
                   held_back=(held_inputs, held_ys), keep_params=True)
    animals = np.broadcast_to(np.asarray(held_animals)[None, :], scored.shape)[scored]
    training.save_npz(out, dict(
        _labels(task, kind, value, plan.gru_readout), steps=np.asarray(schedule.steps), train_loss=np.asarray(state.train_loss),
        held_back=np.stack([s[scored] for s in state.held_back]), trial_animal=animals.astype(str),
        retried=training.retried_array(state.retried), **training.stack_params(state.snapshots)))
    state_path(directory, 'choose', task_id).unlink(missing_ok=True)
    return out


def run_score_task(task_id: int, task: dict, row: pd.Series, fit: Sequences, plan: Plan, directory: Path) -> Path:
    """Round 2, task ``task_id`` (``task``: its ``score_grid().decode``): train ``row``'s setting on ``fit`` (all
    the training sessions) up to its step, in copy ``task['copy']``, and write the parameters."""
    from sound_categorisation.disrnn import training
    out = task_path(directory, 'score', task_id)
    if out.exists():
        return out
    network = row['network']
    n_subjects = len(fit.animal_ids) if network == ALL else None
    inputs, ys, _ = network_data(fit, network)
    full = {'fold': int(row['fold']), 'network': network, 'setting': (row['kind'], row['value']),
            'copy': int(task['copy'])}
    state = _train(full, inputs, ys, plan.schedule(int(row['step'])), directory, 'score', task_id, n_subjects,
                   plan.gru_readout)
    training.save_npz(out, dict(_labels(full, row['kind'], row['value'], plan.gru_readout),
                                step=np.array(int(row['step'])),
                                retried=training.retried_array(state.retried), **training.params_arrays(state.params)))
    state_path(directory, 'score', task_id).unlink(missing_ok=True)
    return out


def _labels(task: dict, kind: str, value, gru_readout: str) -> dict:
    return {'fold': np.array(int(task['fold'])), 'network': np.array(str(task['network'])),
            'kind': np.array(kind), 'value': np.array(float(value)), 'copy': np.array(int(task['copy'])),
            'seed': np.array(seed(task['copy'])), 'gru_readout': np.array(gru_readout)}


def _read_labels(f, names) -> dict:
    """A task file's labels; ``gru_readout`` 'linear' in files written before 15 December 2026, which have none."""
    labels = {k: f[k].item() for k in names}
    labels['gru_readout'] = str(f['gru_readout'].item()) if 'gru_readout' in f.files else 'linear'
    return labels


def _train(task, inputs, ys, schedule, directory, round_name, task_id, n_subjects, gru_readout, held_back=None,
           keep_params=False):
    from sound_categorisation.disrnn import training
    kind, value = task['setting']
    make, quiet, loss, strength = constructors(kind, value, n_subjects, gru_readout)
    saved = state_path(directory, round_name, task_id)
    state = training.load_state(saved, schedule) if saved.exists() else None
    return training.train(make, inputs, ys, loss=loss, strength=strength, schedule=schedule, seed=seed(task['copy']),
                          make_quiet=quiet, held_back=held_back, state=state,
                          on_checkpoint=lambda s: training.save_state(saved, s), keep_params=keep_params)


def load_choose(directory: Path, task_id: int, step: int):
    """A round-1 network after ``step`` steps (one of the plan's): ``(params, labels)``, the labels being its fold,
    network, kind, value, step, copy, seed and GRU readout.

    Raises:
        KeyError: ``step`` is not one of the task's steps, or the task file has no parameters (round 1 kept them
            from 3 December 2026).
    """
    from sound_categorisation.disrnn.training import params_at
    with np.load(task_path(directory, 'choose', task_id)) as f:
        steps = [int(s) for s in f['steps']]
        if int(step) not in steps:
            raise KeyError(f'step {step} is not one of round-1 task {task_id}\'s steps {steps}')
        labels = _read_labels(f, ('fold', 'network', 'kind', 'value', 'copy', 'seed'))
        labels['step'] = int(step)
        return params_at(f, steps.index(int(step))), labels


def load_scored(directory: Path, task_id: int):
    """A round-2 network: ``(params, labels)``, the labels being its fold, network, kind, value, step, copy, seed
    and GRU readout."""
    from sound_categorisation.disrnn.training import params_from_arrays
    with np.load(task_path(directory, 'score', task_id)) as f:
        labels = _read_labels(f, ('fold', 'network', 'kind', 'value', 'step', 'copy', 'seed'))
        return params_from_arrays(f), labels
