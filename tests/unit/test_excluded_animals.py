"""Animals left out of every analysis (``custom.excluded_animals`` in config.yaml, 24 December 2026): read with their
reasons, dropped wherever an analysis takes a cohort's animals (``select_animals``, ``cohort_experiment``, the reports),
named in a printed line, and kept by the lab CSV's ``cohort_experiment(..., keep_excluded=True)``."""

import argparse

import pytest
from sound_categorisation.data.cohort import (
    cohort_experiment,
    ensure_presets,
    excluded_animals,
    select_animals,
    without_excluded,
)
from sound_categorisation.data.synthetic import synthetic_experiment
from sound_categorisation.reports import cli


@pytest.fixture(scope='module')
def experiment():
    ensure_presets()                                  # the project's presets, from the real config.yaml
    return synthetic_experiment()                     # SB00, SB01, ST00 .. ST03


@pytest.fixture
def config(tmp_path):
    path = tmp_path / 'config.yaml'
    path.write_text('cohorts:\n  c: [ST00, SB00, ST01]\ncustom:\n  excluded_animals:\n    ST00: no genotype recorded\n')
    return path


def test_the_reasons_are_read(config, tmp_path):
    assert excluded_animals(config) == {'ST00': 'no genotype recorded'}
    plain = tmp_path / 'plain.yaml'
    plain.write_text('cohorts:\n  c: [ST00]\ncustom:\n  daily_tracker: {days: 14}\n')
    assert excluded_animals(plain) == {} and excluded_animals(tmp_path / 'none.yaml') == {}
    bad = tmp_path / 'bad.yaml'
    bad.write_text('custom:\n  excluded_animals: [ST00]\n')
    with pytest.raises(ValueError, match='reason'):
        excluded_animals(bad)


def test_a_list_loses_them_with_a_line(config, capsys):
    assert without_excluded(['ST01', 'ST00', 'SB00'], config, 'c') == ['ST01', 'SB00']
    assert 'c: left out by config.yaml (custom.excluded_animals): ST00 (no genotype recorded)' in capsys.readouterr().out
    assert without_excluded(['SB00'], config) == ['SB00'] and capsys.readouterr().out == ''


def test_an_analysis_never_sees_them(config, experiment, capsys):
    records, table = select_animals('c', config_path=config, experiment=experiment, min_sessions=0)
    assert [r.animal_id for r in records] == ['SB00', 'ST01']           # the cohort's order, ST00 left out
    assert 'ST00' not in set(table['animal_id'])                         # nor in the table written beside the fits
    assert 'ST00 (no genotype recorded)' in capsys.readouterr().out


def test_the_cohort_experiment_leaves_them_out_unless_kept(config, experiment):
    assert cohort_experiment('c', config_path=config, experiment=experiment).animal_ids == ['SB00', 'ST01']
    kept = cohort_experiment('c', config_path=config, experiment=experiment, keep_excluded=True)
    assert kept.animal_ids == ['SB00', 'ST00', 'ST01']                   # the lab CSV lists every mouse


def test_the_reports_leave_them_out_even_when_named(config, experiment):
    a = argparse.Namespace(cohort='c', animals=None, limit=None, config=config)
    assert cli._animals(experiment, {'c': ['ST00', 'SB00', 'ST01']}, a) == ['SB00', 'ST01']
    a = argparse.Namespace(cohort='c', animals=['ST00', 'ST01'], limit=None, config=config)
    assert cli._animals(experiment, {'c': ['ST00', 'SB00', 'ST01']}, a) == ['ST01']
