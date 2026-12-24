"""
Chapter 6's inputs: the opto-contrast, light-artefact and blocked-update runs, as ``runs.yaml`` pins them. Only the
build cells use it; the figure cells read ``data/``.

    from opto_runs import *

Every table is the report's own, read with ``reports.tables.read_tables`` (the per-animal files of a run, one frame).
A run that holds an animal ``config.yaml`` leaves out stops the figure: its group tests include it.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sound_categorisation.reports.tables import read_tables

from common import RUNS, drop_excluded, find_run

__all__ = ['OPTO_STATS', 'HEADLINE', 'LIGHT_SETS', 'opto_run', 'read_opto', 'read_light', 'read_blocked',
           'condition', 'margins_of']

OPTO_STATS = ('mu', 'sigma', 'accuracy', 'hard_accuracy', 'easy_accuracy', 'side_bias', 'lapse_low', 'lapse_high',
              'recency', 'win_stay', 'lose_shift')        # every statistic with an equivalence margin, in print order
HEADLINE = ('mu', 'sigma', 'accuracy', 'side_bias')      # the forests' four
LIGHT_SETS = ('ppc_opto', 'ppc_sham', 'alm_uni', 'alm_bi')


def opto_run(report: str, *, required: bool = True):
    """(cohort, run directory) of ``report`` ('opto_contrasts', 'light_artefact' or 'blocked_update'): the one
    cohort the register names for it (opto1, or the synthetic cohort)."""
    (cohort, run_id), = RUNS[report].items()
    return cohort, find_run(report, cohort, run_id, required=required)


def read_opto(run: Path) -> dict:
    """An opto-contrasts run's per-animal ``contrasts`` and ``equivalence``, and every group folder's
    ``group_tests``."""
    return {'contrasts': _per_animal(read_tables(run, 'contrasts'), run, 'contrasts'),
            'equivalence': _per_animal(read_tables(run, 'equivalence'), run, 'equivalence'),
            'group_tests': read_tables(run, 'group_tests', exclude_group=False)}


def read_light(run: Path, distribution: str = 'Uniform') -> dict:
    """A light-artefact run's tables for one distribution: per-animal ``light_contrasts`` (kind = the session set,
    or 'site_dod') and ``choice_by_bin``, and the group folder's ``group_tests``."""
    root = Path(run) / distribution
    tests = root / 'group' / 'group_tests.csv'
    return {'light_contrasts': _per_animal(read_tables(root, 'light_contrasts'), run, 'light_contrasts'),
            'choice_by_bin': _per_animal(read_tables(root, 'choice_by_bin'), run, 'choice_by_bin'),
            'group_tests': pd.read_csv(tests) if tests.exists() else pd.DataFrame()}


def read_blocked(run: Path) -> dict:
    """A blocked-update run's ``summary`` (one row per animal, model and statistic: the predicted effect of complete
    blocking, the observed delta-of-deltas, the verdict) and ``sessions`` (the opto sessions simulated)."""
    run = Path(run)
    return {name: _per_animal(pd.read_csv(run / f'{name}.csv'), run, name)
            for name in ('summary', 'sessions') if (run / f'{name}.csv').exists()}


def _per_animal(table: pd.DataFrame, run: Path, name: str) -> pd.DataFrame:
    """A run's per-animal table, checked for animals config.yaml leaves out: the run's group results pool its
    animals, so one there stops the figure (``drop_excluded``)."""
    return drop_excluded(table, 'animal', f'{Path(run).name} {name}', pooled=True)


def condition(table: pd.DataFrame, distribution: str = 'Uniform', site: str = 'ppc', trial_class: str = 'opto',
              **match) -> pd.DataFrame:
    """The rows of one condition (and any other column = value given, e.g. ``kind='within'``, ``unit='trials'``)."""
    if not len(table):
        return table
    keep = (table['distribution'] == distribution) & (table['site'] == site) & (table['trial_class'] == trial_class)
    for column, value in match.items():
        keep &= table[column].isin(value) if isinstance(value, (list, tuple, set)) else table[column] == value
    return table[keep]


def margins_of(equivalence: pd.DataFrame) -> dict:
    """{statistic: margin} as the run applied them (``equivalence.csv``'s ``margin`` column)."""
    if not len(equivalence):
        return {}
    return equivalence.groupby('stat')['margin'].first().astype(float).to_dict()
