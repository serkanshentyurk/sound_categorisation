"""The thesis figures folder (``figures/``): its data/ tables keep every update-matrix field, the register has the
same entries in both modes, each figure's script and notebook hold the same cells, and no notebook carries outputs
(the real numbers; the repository is public)."""

import importlib.util
import json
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
    assert not common.needs_build(data) and common.needs_build(data, rebuild=True)
    monkeypatch.setenv('SC_FIG_REBUILD', '1')
    assert common.needs_build(data)
    assert common.read_table(data, 'a')['x'].tolist() == [1, 2] and not (data / 'skipped.csv').exists()
    assert common.read_table(data, 'none', required=False) is None
    with pytest.raises(FileNotFoundError, match='REBUILD'):
        common.read_table(data, 'none')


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
