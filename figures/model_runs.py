"""
The runs of chapters 4 and 5, read as ``runs.yaml`` pins them: model identification on both splits (calls, fits),
the noise floors, the disRNN runs with the GRU-only runs' GRU in place of their own, where a correct model lands
on the synthetic cohort, and the validation run's tables. Only the build cells use it; the figure cells read
``data/``. The per-mouse rows of the animals ``config.yaml`` leaves out are dropped as the tables are read
(``common.drop_excluded``).

    from model_runs import *
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sound_categorisation.data.paths import model_id_dir
from sound_categorisation.disrnn import score
from sound_categorisation.inference.cv_utils import posterior_medians
from sound_categorisation.inference.noise_floor import true_model_band

from common import RUNS, drop_excluded, find_run

__all__ = ['SPLITS', 'CALL_ORDER', 'COHORT', 'model_run', 'floor_run', 'read_calls', 'read_medians', 'disrnn_dir',
           'disrnn_tables', 'band', 'validation_run', 'read_validation']

SPLITS = {'session': 'split 1', 'last': 'split 2'}       # split 1: two contiguous folds; split 2: the last session
CALL_ORDER = ('BE', 'SC', 'Unclear', 'Split')
TABLES = ('summary', 'matrices', 'curves', 'chosen', 'after_errors')
COHORT = RUNS['cohort']


def model_run(split: str, *, required: bool = True) -> Path | None:
    """The model-identification run of ``split`` (its calls and its fits)."""
    return find_run('model_identification', COHORT, RUNS['model_identification'][split], split, required=required)


def floor_run(split: str, *, required: bool = True) -> Path | None:
    return find_run('noise_floor', COHORT, RUNS['noise_floor'][split], split, required=required)


def validation_run(*, required: bool = True) -> Path | None:
    """The SBI validation run: model identification on the synthetic cohort, with the networks' calibration
    (``sc-sbi-sbc``) and the tables ``sc-validation-tables`` writes (Figs 4.3-4.4)."""
    v = RUNS['validation']
    return find_run('model_identification', v['cohort'], v['model_identification'], 'session', required=required)


def read_validation(run: Path, *names: str) -> dict:
    """The tables ``sc-validation-tables`` wrote into ``<run>/tables/``, by name; a missing one stops the figure."""
    missing = [n for n in names if not (run / 'tables' / f'{n}.csv').exists()]
    if missing:
        raise SystemExit(f"{run.name}/tables has no {', '.join(missing)}: sc-validation-tables --cohort "
                         f'{run.parent.name} --run-id {run.name} writes them')
    return {n: pd.read_csv(run / 'tables' / f'{n}.csv') for n in names}


def read_calls(run: Path, distribution: str = 'uniform') -> pd.DataFrame:
    """The consensus' assignments: each mouse's votes and call (``Consensus``)."""
    return drop_excluded(pd.read_csv(run / 'consensus' / distribution / 'assignments.csv'), 'id', f'{run.name} calls')


def read_medians(run: Path, animals=None) -> pd.DataFrame:
    """Each mouse's pooled-SBI posterior median (``cv_utils.posterior_medians``), for ``animals`` (default all)."""
    medians = posterior_medians(model_id_dir(run, 'sbi', 'update_matrix', 'uniform', 'pooled'))
    if medians.empty:
        raise SystemExit(f'{run.name} has no pooled-SBI fits (sbi/update_matrix/uniform/pooled)')
    medians = drop_excluded(medians, 'animal', f'{run.name} fits')
    return medians if animals is None else medians[medians['animal'].isin(list(animals))]


def disrnn_dir(split: str, *, required: bool = True, entry: str = 'disrnn') -> Path | None:
    """The split's folder of the register's disRNN run (``entry``: 'one_mouse' for the run with the one-mouse
    networks)."""
    run = find_run('disrnn', COHORT, RUNS[entry][split], split, required=required)
    if run is not None and not (run / split).is_dir():
        if required:
            raise SystemExit(f'{run} has no {split}/ folder')
        return None
    return None if run is None else run / split


def _scored_with(directory: Path, split: str) -> bool:
    """Whether a split's scores used the register's fits and floor (``meta_summary.json``); prints the answer."""
    meta = directory / 'meta_summary.json'
    args = json.loads(meta.read_text())['args'] if meta.exists() else {}
    mrun, frun = model_run(split, required=False), floor_run(split, required=False)
    want_fits = f'{COHORT}/{mrun.name}' if mrun is not None else '?'
    want_floor = frun.name if frun is not None else '?'
    same = str(args.get('fits_run_id')) == want_fits and str(args.get('floor_run_id')) == want_floor
    print(f"{directory.parent.name}/{split}: scored with fits {args.get('fits_run_id')} and floor "
          f"{args.get('floor_run_id')}: {'as the register' if same else 'NOT AS THE REGISTER'}")
    return same


def _network_rows(table: pd.DataFrame) -> int:
    """How many rows of a disRNN run's table come from its networks: every row of one with a ``kind`` column
    (``chosen.csv``, ``curves.csv``); in one with a ``model`` column, the networks' models (``'disrnn ...'``,
    ``'gru ...'``). The floor's and BE's and SC's rows of ``summary.csv`` come from the per-mouse runs it was scored
    with, so they can hold a mouse the networks were not trained with."""
    if 'kind' in table.columns:
        return len(table)
    if 'model' in table.columns:
        return int(table['model'].astype(str).str.match(r'(disrnn|gru) ').sum())
    return 0


def _read_split(directory: Path, names, *, all_mice: bool = True) -> dict:
    """A disRNN run's split tables, without the rows of the animals config.yaml leaves out (a mouse's scores, its
    one-mouse networks, the per-mouse runs' rows). ``all_mice``: the figure draws the all-mice networks, so a warning
    is printed when the networks' own rows held such animals (``_network_rows``): those networks were trained with
    them."""
    tables = {n: pd.read_csv(directory / f'{n}.csv') if (directory / f'{n}.csv').exists() else None for n in names}
    what = f'{directory.parent.name}/{directory.name}'
    held = {n: _network_rows(t) for n, t in tables.items() if t is not None}
    tables = {n: drop_excluded(drop_excluded(t, 'animal', f'{what} {n}'), 'network', f'{what} {n}')
              for n, t in tables.items()}
    if all_mice and any(_network_rows(t) < held[n] for n, t in tables.items() if t is not None):
        print(f'WARNING {what}: its all-mice networks were trained with these mice too; the thesis figures read '
              f'networks trained without them (docs/runs.md)')
    return tables


def disrnn_tables(split: str, names=TABLES, *, entry: str = 'disrnn') -> tuple[dict, dict]:
    """The split's tables of the disRNN run (``{name: table or None}``), with the GRU-only run's GRU in place of
    the disRNN run's own (``score.replace_kind``) where the register names one; and the runs read
    (``{'disrnn': path, 'gru': path}``). Prints whether both were scored with the register's fits and floor.
    ``entry``: the register's entry of the disRNN run ('one_mouse': the run that trained the one-mouse networks)."""
    d = disrnn_dir(split, entry=entry)
    tables = _read_split(d, names, all_mice=entry != 'one_mouse')
    _scored_with(d, split)
    used = {'disrnn': d.parent, 'gru': None}
    gru_id = (RUNS.get('gru') or {}).get(split)
    if not gru_id:
        print(f'{SPLITS[split]}: GRU from the disRNN run')
        return tables, used
    g = find_run('disrnn', COHORT, gru_id, split, required=False)
    if g is None or not (g / split).is_dir():
        print(f'{SPLITS[split]}: GRU run missing; the disRNN run\'s GRU is drawn')
        return tables, used
    gru = _read_split(g / split, names, all_mice=entry != 'one_mouse')
    tables = {n: score.replace_kind(t, gru[n]) for n, t in tables.items()}
    _scored_with(g / split, split)
    used['gru'] = g
    return tables, used


def band(split: str) -> tuple | None:
    """Where a correct model lands over its noise floor on the split (the synthetic cohort's true model, 10-90 %),
    or None without the reference floor run."""
    ref = RUNS['reference']
    run = find_run('noise_floor', ref['cohort'], ref['noise_floor'][split], split, required=False)
    return None if run is None else true_model_band(pd.read_csv(run / 'noise_floor.csv'), split)
