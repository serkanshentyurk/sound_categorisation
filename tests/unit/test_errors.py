"""A user's mistake (a mistyped cohort or run id, a missing file) is answered in one line, and leaves no empty run."""

import importlib
import pickle
import tomllib
from pathlib import Path

import pytest
from sound_categorisation.errors import InputError, one_line_errors

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']['scripts']
SYNTHETIC = 'synthetic_small'
GRID = ['--distribution', 'uniform', '--fit-target', 'update_matrix']


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """Empty data and results roots with one (empty) synthetic cohort; returns the results root."""
    monkeypatch.setenv('SC_DATA_ROOT', str(tmp_path / 'data'))
    monkeypatch.setenv('SC_RESULTS_ROOT', str(tmp_path / 'results'))
    monkeypatch.setenv('BEHAV_DATA_DIR', str(tmp_path / 'nowhere'))
    cohorts = tmp_path / 'data' / 'synthetic_cohorts'
    cohorts.mkdir(parents=True)
    (cohorts / f'{SYNTHETIC}.pkl').write_bytes(pickle.dumps({'animals': [], 'generation': {}}))
    return tmp_path / 'results'


def _runs(results):
    return sorted(str(p.relative_to(results)) for p in results.glob('*/*/*'))


def _answer(command, args):
    """What the command prints when it stops on ``args``."""
    module, name = SCRIPTS[command].split(':')
    with pytest.raises(SystemExit) as stopped:
        getattr(importlib.import_module(module), name)([str(a) for a in args])
    assert isinstance(stopped.value.code, str), f'{command} stopped with {stopped.value.code!r}, not a message'
    assert '\n' not in stopped.value.code
    return stopped.value.code


def test_every_command_answers_a_mistake_in_one_line():
    """``one_line_errors`` is on every entry point, so a new command needs it too. The source is read: some commands
    need torch to import."""
    for command, target in SCRIPTS.items():
        module, name = target.split(':')
        source = (ROOT / (module.replace('.', '/') + '.py')).read_text()
        assert f'@one_line_errors\ndef {name}(argv=None)' in source, f'{command}: put @one_line_errors on {name}'


def test_an_input_error_is_one_line_and_a_fault_keeps_its_traceback():
    @one_line_errors
    def main(argv=None):
        raise argv

    with pytest.raises(SystemExit, match='no such cohort'):
        main(InputError('no such cohort'))
    for fault in (ValueError('a fault'), KeyError('a fault'), FileNotFoundError('a fault')):
        with pytest.raises(type(fault)):
            main(fault)
    for kind in (ValueError, FileNotFoundError, FileExistsError, RuntimeError):      # who catches these catches it
        assert issubclass(InputError, kind)


@pytest.mark.parametrize('command, args', [
    ('sc-new-run', ['--report', 'model_identification']),
    ('sc-grid-search', GRID),
    ('sc-noise-floor', []),
    ('sc-sbi-check', []),
    ('sc-sbi-condition', ['--distribution', 'uniform']),
    ('sc-sbi-sbc', ['--distribution', 'uniform']),
    ('sc-sbi-range', ['--distribution', 'uniform']),
    ('sc-disrnn-train', ['--split', 'session', '--round', 'choose']),
])
def test_an_unknown_cohort_is_refused_before_a_run_is_made(folders, command, args):
    answer = _answer(command, ['--cohort', 'behaviour1', *args])
    assert "unknown cohort 'behaviour1'" in answer and 'behaviour1-cohort' in answer and SYNTHETIC in answer
    assert _runs(folders) == []


def test_new_run_takes_a_known_cohort_and_reports_without_one(folders, capsys):
    from sound_categorisation.cli import new_run
    new_run.main(['--report', 'model_identification', '--cohort', 'opto1-cohort'])
    new_run.main(['--report', 'model_identification', '--cohort', SYNTHETIC])
    new_run.main(['--report', 'feature_selection', '--cohort', 'uniform'])        # by distribution, not by cohort
    ids = capsys.readouterr().out.split()
    assert len(ids) == 3 and all((folders / p).is_dir() for p in (
        f'model_identification/opto1-cohort/{ids[0]}', f'model_identification/{SYNTHETIC}/{ids[1]}',
        f'feature_selection/uniform/{ids[2]}'))


@pytest.mark.parametrize('command, args', [
    ('sc-consensus', ['--distribution', 'uniform']),
    ('sc-grid-search', GRID),
    ('sc-grid-search', [*GRID, '--gather']),
    ('sc-grid-search', [*GRID, '--print-missing']),
    ('sc-noise-floor', []),
    ('sc-sbi-range', ['--distribution', 'uniform']),
    ('sc-validation-tables', []),
    ('sc-disrnn-choose', ['--split', 'session']),
    ('sc-disrnn-score', ['--split', 'session']),
])
def test_an_unknown_run_is_named_and_latest_stays(folders, command, args, monkeypatch):
    from sound_categorisation.data.paths import start_run
    report = {'sc-disrnn-choose': 'disrnn', 'sc-disrnn-score': 'disrnn',
              'sc-noise-floor': 'noise_floor'}.get(command, 'model_identification')
    run = start_run(report, SYNTHETIC)
    for module in ('data.cohort', 'cli.grid_search', 'cli.noise_floor'):     # the cohort needs animals to get this far
        monkeypatch.setattr(f'sound_categorisation.{module}.select_animals', lambda *a, **k: ([object()], None))
    answer = _answer(command, ['--cohort', SYNTHETIC, '--run-id', 'nope', *args])
    assert "no run 'nope'" in answer and run.name in answer                 # and which runs there are
    parent = folders / report / SYNTHETIC
    assert not (parent / 'nope').exists() and (parent / 'latest.txt').read_text().strip() == run.name


@pytest.mark.parametrize('command, args, expected', [
    ('sc-noise-floor', ['--cohort', 'all-mice'], 'sc-fetch snapshot'),
    ('sc-reports', ['opto-contrasts', '--distribution', 'Uniform'], 'sc-fetch snapshot'),
    ('sc-export-snapshot', [], 'no raw data at'),
    ('sc-sbi-condition', ['--cohort', SYNTHETIC, '--distribution', 'uniform'], 'no trained network at'),
    ('sc-sbi-sbc', ['--cohort', SYNTHETIC, '--distribution', 'uniform'], 'no trained network at'),
    ('sc-sbi-check', ['--cohort', SYNTHETIC], 'no snpe_*.pkl in'),
    ('sc-sbi-train', ['--task-id', '99'], '--task-id must be from 0 to'),
    ('sc-lab-csv', ['import', 'none.csv', '--output', 'store'], 'no file none.csv'),
    ('sc-make-synthetic-cohort', ['--subset-of', 'nope'], "no synthetic cohort 'nope'"),
])
def test_what_is_missing_is_named_before_a_run_is_made(folders, monkeypatch, command, args, expected):
    monkeypatch.chdir(folders.parent)
    assert expected in _answer(command, args)
    assert _runs(folders) == []


def test_an_unknown_statistic_is_refused(folders, capsys):
    from sound_categorisation.cli import feature_selection
    with pytest.raises(SystemExit):
        feature_selection.main(['--stats', 'accuracy', 'nope'])
    assert "unknown statistics ['nope']" in capsys.readouterr().err and _runs(folders) == []


def test_gather_needs_partials(folders):
    from sound_categorisation.data.paths import start_run
    run = start_run('model_identification', SYNTHETIC)
    assert 'no partials at' in _answer('sc-grid-search', ['--cohort', SYNTHETIC, '--run-id', run.name, *GRID, '--gather'])
