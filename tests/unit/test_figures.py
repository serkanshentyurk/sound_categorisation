"""The thesis figures folder (``figures/``): its data/ tables keep every update-matrix field, the rows of the animals
config.yaml leaves out are dropped from older runs, the register has the same entries in both modes, each figure's
script and notebook hold the same cells, and no notebook here or in ``notebooks/`` carries outputs (the real numbers;
the repository is public)."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from behav_utils.readouts import UpdateMatrix

FIGURES = Path(__file__).resolve().parents[2] / 'figures'
sys.path.insert(0, str(FIGURES))
common = pytest.importorskip('common')
make = pytest.importorskip('make')

PAIRS = make.figures()


def _matrix(seed, n=4):
    rng = np.random.default_rng(seed)
    m = rng.normal(0, 0.1, (n, n))
    m[0, 1] = np.nan
    return UpdateMatrix(matrix=m, conditional=rng.uniform(0, 1, (n, n)), unconditional=rng.uniform(0, 1, n),
                        n_pairs=rng.integers(5, 50, n), n_trials=200, trial_filter='post_correct')


def test_update_matrix_rows_keep_every_field():
    for um in (_matrix(0), UpdateMatrix.average([_matrix(1), _matrix(2), _matrix(3)], min_sources=2)):
        rows = pd.concat([common.um_rows(um, call='BE', row='data'), common.um_rows(_matrix(9), call='SC', row='data')])
        back = common.read_um(rows, call='BE', row='data')
        for field in ('matrix', 'conditional', 'unconditional', 'n_pairs', 'coverage', 'sem'):
            want, got = getattr(um, field), getattr(back, field)
            assert (want is None) == (got is None), field
            if want is not None:
                np.testing.assert_allclose(got, want, equal_nan=True, err_msg=field)
        assert (back.n_trials, back.trial_filter, back.n_sources) == (um.n_trials, um.trial_filter, um.n_sources)
    with pytest.raises(ValueError, match='name it fully'):
        common.read_um(rows, row='data')
    with pytest.raises(KeyError):
        common.read_um(rows, call='Unclear')


def test_matrix_rows_round_trip():
    m = np.arange(9.0).reshape(3, 3)
    m[1, 1] = np.nan
    rows = pd.concat([common.matrix_rows(m, panel='BE'), common.matrix_rows(-m, panel='SC')])
    np.testing.assert_array_equal(common.read_matrix(rows, panel='SC'), -m)


def test_data_folder_and_meta(tmp_path, monkeypatch):
    monkeypatch.delenv('SC_FIG_REBUILD', raising=False)
    data = tmp_path / 'data'
    assert common.needs_build(data)
    common.write_tables(data, a=pd.DataFrame({'x': [1, 2]}), skipped=None)
    assert common.needs_build(data)                                   # no meta.json: not finished
    meta = common.write_meta(data, {'model identification': tmp_path / 'model_identification' / 'all-mice' / 'R1'},
                             seed=3)
    assert meta['runs'] == {'model identification': 'model_identification/all-mice/R1'} and meta['seed'] == 3
    assert meta['excluded_animals'] == common.EXCLUDED                # config.yaml's, as the build saw it
    assert not common.needs_build(data) and common.needs_build(data, rebuild=True)
    monkeypatch.setenv('SC_FIG_REBUILD', '1')
    assert common.needs_build(data)
    assert common.read_table(data, 'a')['x'].tolist() == [1, 2] and not (data / 'skipped.csv').exists()
    assert common.read_table(data, 'none', required=False) is None
    with pytest.raises(FileNotFoundError, match='REBUILD'):
        common.read_table(data, 'none')


def test_rows_of_left_out_animals_are_dropped_or_stop_the_figure(monkeypatch, capsys):
    """A per-animal table of a run made before an animal was left out (config.yaml's custom.excluded_animals) loses
    its rows, with a line; a run that pools its animals stops the figure instead."""
    monkeypatch.setattr(common, 'EXCLUDED', {'M2': 'no genotype recorded'})
    table = pd.DataFrame({'animal': ['M1', 'M2', 'M3'], 'x': [1, 2, 3]})
    kept = common.drop_excluded(table, 'animal', 'run R')
    assert kept['animal'].tolist() == ['M1', 'M3'] and kept.index.tolist() == [0, 1] and len(table) == 3
    assert 'run R: left out M2 (no genotype recorded)' in capsys.readouterr().out
    assert common.drop_excluded(None) is None
    assert common.drop_excluded(table, 'network') is table                  # no such column: as it is
    assert common.drop_excluded(table.iloc[[0, 2]], pooled=True)['animal'].tolist() == ['M1', 'M3']
    with pytest.raises(SystemExit, match='pools its animals'):
        common.drop_excluded(table, 'animal', 'run R', pooled=True)


def test_disrnn_tables_lose_left_out_animals_and_say_how_the_networks_were_trained(monkeypatch, tmp_path, capsys):
    model_runs = pytest.importorskip('model_runs')
    monkeypatch.setattr(common, 'EXCLUDED', {'M2': 'no genotype recorded'})
    split = tmp_path / 'R1' / 'session'
    split.mkdir(parents=True)
    pd.DataFrame({'animal': ['M1', 'M2'], 'model': ['disrnn all'] * 2, 'stat': ['over_floor'] * 2,
                  'value': [1.1, 1.2]}).to_csv(split / 'summary.csv', index=False)
    pd.DataFrame({'fold': [0, 0, 0], 'network': ['M1', 'M2', 'all'], 'kind': ['disrnn'] * 3}).to_csv(
        split / 'chosen.csv', index=False)
    tables = model_runs._read_split(split, ('summary', 'chosen', 'curves'))
    assert tables['summary']['animal'].tolist() == ['M1'] and tables['curves'] is None
    assert tables['chosen']['network'].tolist() == ['M1', 'all']
    assert 'WARNING R1/session: its all-mice networks were trained with these mice too' in capsys.readouterr().out
    model_runs._read_split(split, ('summary',), all_mice=False)          # the one-mouse networks' figure
    assert 'WARNING' not in capsys.readouterr().out
    monkeypatch.setattr(common, 'EXCLUDED', {})
    model_runs._read_split(split, ('summary', 'chosen'))
    assert capsys.readouterr().out == ''


def test_disrnn_tables_do_not_warn_for_the_rows_of_the_per_mouse_runs(monkeypatch, tmp_path, capsys):
    # summary.csv takes the floor and BE's and SC's errors from runs made before a mouse was left out
    model_runs = pytest.importorskip('model_runs')
    monkeypatch.setattr(common, 'EXCLUDED', {'M2': 'no genotype recorded'})
    split = tmp_path / 'R2' / 'session'
    split.mkdir(parents=True)
    pd.DataFrame({'animal': ['M1', 'M1', 'M2', 'M2'], 'model': ['disrnn all', 'floor', 'floor', 'BE (SBI pooled)'],
                  'stat': ['over_floor', 'um_error', 'um_error', 'over_floor'],
                  'value': [1.1, 0.02, 0.03, 0.9]}).to_csv(split / 'summary.csv', index=False)
    tables = model_runs._read_split(split, ('summary',))
    assert tables['summary']['animal'].tolist() == ['M1', 'M1']
    out = capsys.readouterr().out
    assert 'R2/session summary: left out M2' in out and 'WARNING' not in out


BY_COHORT = ('hard_predictions', 'switch_adaptation', 'opto_contrasts', 'light_artefact', 'blocked_update')


def test_register_has_both_modes_alike():
    table = yaml.safe_load((FIGURES / 'runs.yaml').read_text())
    real, synthetic = table['real'], table['synthetic']
    assert set(real) == set(synthetic)
    for key, value in real.items():
        if isinstance(value, dict) and key not in BY_COHORT:      # keyed by cohort, not by split
            assert set(value) == set(synthetic[key]), key


def test_every_figure_is_a_pair_without_outputs():
    assert PAIRS, 'no figures found'
    for folder in PAIRS:
        notebook = folder / f'{folder.name}.ipynb'
        assert notebook.exists(), f'{folder.name}: no notebook (python figures/make.py --sync)'
        nb = json.loads(notebook.read_text())
        dirty = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and c.get('outputs')]
        assert not dirty, f'{folder.name}.ipynb has outputs (python figures/make.py --strip)'


def test_no_notebook_in_git_has_outputs():
    def git(*args):
        return subprocess.run(['git', *args], cwd=FIGURES.parent, capture_output=True)

    listed = git('ls-files', 'notebooks/*.ipynb')
    if listed.returncode != 0:
        pytest.skip('not a git checkout')
    names = listed.stdout.decode().split()
    assert 'notebooks/01_pretrained_networks.ipynb' in names and 'notebooks/dev/model_explorer.ipynb' in names
    held = {n: json.loads(git('cat-file', 'blob', f':{n}').stdout) for n in names}  # git's copy: yours may have outputs
    dirty = [n for n, nb in held.items() if any(c.get('outputs') for c in nb['cells'])]
    assert not dirty, f'outputs in {dirty}: jupyter nbconvert --clear-output --inplace <notebook>, then git add it'


def test_every_notebook_cell_has_an_id():
    """From format 4.5 a cell without an id is only warned about today; a later nbformat will refuse the notebook."""
    for path in sorted((FIGURES.parent / 'notebooks').rglob('*.ipynb')):
        nb = json.loads(path.read_text(encoding='utf-8'))
        if '.ipynb_checkpoints' in path.parts or (nb['nbformat'], nb['nbformat_minor']) < (4, 5):
            continue
        ids = [cell.get('id') for cell in nb['cells']]
        assert all(ids) and len(set(ids)) == len(ids), f'{path.name}: every cell needs an id of its own'


@pytest.mark.skipif(importlib.util.find_spec('jupytext') is None, reason='jupytext not installed')
def test_every_pair_holds_the_same_cells():
    import jupytext
    for folder in PAIRS:
        script = jupytext.read(folder / f'{folder.name}.py')
        notebook = jupytext.read(folder / f'{folder.name}.ipynb')
        cells = [[(c.cell_type, c.source.strip()) for c in nb.cells] for nb in (script, notebook)]
        assert cells[0] == cells[1], f'{folder.name}: script and notebook differ (python figures/make.py --sync)'
        assert 'py:percent' in script.metadata['jupytext'].get('formats', ''), folder.name


def test_make_finds_figures_by_name_and_chapter():
    names = [f.name for f in PAIRS]
    assert {'fig1_1', 'fig2_1', 'tab2_1', 'fig4_1', 'fig5_3', 'figA_sweep', 'figA_per_mouse'} <= set(names)
    assert [f.name for f in make.figures(chapter='A')] == sorted(n for n in names if n.startswith('figA'))
    assert [f.name for f in make.figures(chapter=1)] == ['fig1_1']
    assert [f.name for f in make.figures(chapter=2)] == ['fig2_1', 'tab2_1']
    assert [f.name for f in make.figures(['fig5_2'])] == ['fig5_2']
    with pytest.raises(SystemExit, match='no figure'):
        make.figures(['fig9_9'])
