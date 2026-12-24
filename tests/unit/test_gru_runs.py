"""GRU-only runs and the GRU's readout (15 December 2026), without JAX: the plan records which GRU a run trained
(plans and task files from before have none, and read as the linear readout), a GRU-only plan has no strengths and
the GRU's checkpoints, the command refuses strengths with ``--gru-only``, a disRNN-only plan has no GRU sizes, and
``score.replace_kind`` takes one run's GRU beside another run's disRNN. The networks themselves are tested in
``tests/disrnn``."""

import json

import numpy as np
import pandas as pd
import pytest
from sound_categorisation.cli import disrnn_train
from sound_categorisation.disrnn import score, sweep
from sound_categorisation.settings import DISRNN_GRU_SIZES, DISRNN_STEPS, FAST_GRU_STEPS, GRU_STEPS


def test_a_plan_from_before_reads_as_the_linear_gru(tmp_path):
    old = {'strengths': [1e-3], 'gru_sizes': [2, 4], 'copies': 3, 'steps': [1000, 2000], 'warmup': 1000,
           'learning_rate': 5e-3, 'all_mice_only': True}
    (tmp_path / 'plan.json').write_text(json.dumps(old))
    plan = sweep.read_plan(tmp_path)
    assert plan.gru_readout == 'linear' and plan.gru_sizes == (2, 4)
    with pytest.raises(ValueError, match='another plan'):      # round 1 of an old run is not reopened by new code
        sweep.fix_plan(tmp_path, sweep.make_plan(strengths=[1e-3], gru_sizes=[2, 4], steps=[1000, 2000],
                                                 all_mice_only=True))


def test_a_new_plan_trains_the_gru_with_the_sound_readout(tmp_path):
    plan = sweep.make_plan()
    assert plan.gru_readout == 'network' and plan.gru_sizes == DISRNN_GRU_SIZES == (1, 2, 4, 8, 16)
    assert sweep.fix_plan(tmp_path, plan) == sweep.read_plan(tmp_path) == plan
    assert json.loads((tmp_path / 'plan.json').read_text())['gru_readout'] == 'network'


def test_a_gru_only_plan():
    plan = sweep.make_plan(gru_only=True, all_mice_only=True)
    assert plan.strengths == () and plan.steps == GRU_STEPS and GRU_STEPS[:2] == (250, 500)
    assert GRU_STEPS[2:] == DISRNN_STEPS
    assert {kind for kind, _ in plan.settings} == {'gru'}
    assert sweep.make_plan(fast=True, gru_only=True).steps == FAST_GRU_STEPS
    assert sweep.make_plan(gru_only=True, steps=[100, 200]).steps == (100, 200)
    grid = sweep.choose_grid(['M1', 'M2'], 2, plan)
    assert grid.n == 2 * 1 * len(DISRNN_GRU_SIZES) * plan.copies
    with pytest.raises(ValueError, match='no strengths'):
        sweep.make_plan(gru_only=True, strengths=[1e-3])
    with pytest.raises(ValueError, match='at least one'):
        sweep.Plan(strengths=(), gru_sizes=(), copies=1, steps=(10,), warmup=5, learning_rate=1e-3)
    with pytest.raises(ValueError, match='gru_readout must be one of'):
        sweep.Plan(strengths=(), gru_sizes=(2,), copies=1, steps=(10,), warmup=5, learning_rate=1e-3,
                   gru_readout='lstm')


def test_the_command_takes_no_strengths_with_gru_only(capsys):
    with pytest.raises(SystemExit):
        disrnn_train.main(['--cohort', 'c', '--split', 'session', '--round', 'choose', '--gru-only',
                           '--strengths', '1e-3'])
    assert 'give no --strengths' in capsys.readouterr().err


def test_task_files_from_before_read_as_the_linear_gru(tmp_path):
    new, old = tmp_path / 'new.npz', tmp_path / 'old.npz'
    labels = {'fold': np.array(0), 'network': np.array('all'), 'kind': np.array('gru'), 'value': np.array(4.0),
              'copy': np.array(0), 'seed': np.array(1)}
    np.savez(old, **labels)
    np.savez(new, **labels, gru_readout=np.array('network'))
    names = ('fold', 'network', 'kind', 'value', 'copy', 'seed')
    with np.load(old) as f:
        assert sweep._read_labels(f, names)['gru_readout'] == 'linear'
    with np.load(new) as f:
        read = sweep._read_labels(f, names)
    assert read['gru_readout'] == 'network' and read['network'] == 'all' and read['value'] == 4.0


def _summary(models, value):
    return pd.DataFrame([{'animal': a, 'model': m, 'stat': 'likelihood', 'value': value}
                         for a in ('M1', 'M2') for m in models])


def test_replace_kind_takes_the_other_runs_gru():
    base = _summary(['no history', 'disrnn all', 'disrnn own', 'gru all', 'gru own', 'BE (SBI pooled)'], 0.6)
    other = _summary(['no history', 'gru all', 'BE (SBI pooled)'], 0.7)
    merged = score.replace_kind(base, other)
    by_model = merged.groupby('model')['value'].first()
    assert by_model['gru all'] == 0.7 and by_model['disrnn all'] == 0.6 and by_model['no history'] == 0.6
    assert by_model['BE (SBI pooled)'] == 0.6 and 'gru own' not in by_model   # the old one-mouse GRUs go too
    assert len(merged) == 2 * 5
    curves = pd.DataFrame({'fold': 0, 'network': 'all', 'kind': ['disrnn', 'gru', 'gru'], 'value': [1e-3, 2, 4],
                           'held_back': [-0.6, -0.65, -0.66]})
    new = pd.DataFrame({'fold': 0, 'network': 'all', 'kind': ['gru'], 'value': [1.0], 'held_back': [-0.55]})
    merged = score.replace_kind(curves, new)
    assert merged['kind'].tolist() == ['disrnn', 'gru'] and merged['value'].tolist() == [1e-3, 1.0]
    assert score.replace_kind(curves, None) is curves and score.replace_kind(None, new) is None
    with pytest.raises(ValueError, match='different columns'):
        score.replace_kind(curves, new.drop(columns='held_back'))


def test_the_learning_rate_is_the_plans(tmp_path):
    """A run's learning rate goes into plan.json (round 2 reads it there), and a later call must give the same one."""
    from sound_categorisation.settings import DISRNN_LEARNING_RATE
    assert sweep.make_plan(gru_only=True).learning_rate == DISRNN_LEARNING_RATE == 5e-3
    plan = sweep.make_plan(gru_only=True, all_mice_only=True, learning_rate=1e-3)
    assert plan.learning_rate == 1e-3                       # Plan.schedule() hands it to training (tests/disrnn)
    assert sweep.fix_plan(tmp_path, plan) == sweep.read_plan(tmp_path) == plan
    assert json.loads((tmp_path / 'plan.json').read_text())['learning_rate'] == 1e-3
    with pytest.raises(ValueError, match='another plan'):                       # the call without the option
        sweep.fix_plan(tmp_path, sweep.make_plan(gru_only=True, all_mice_only=True))
    for bad in (0, -1e-3):
        with pytest.raises(ValueError, match='above 0'):
            sweep.make_plan(learning_rate=bad)


def test_the_command_passes_the_learning_rate(monkeypatch):
    seen = {}

    def fake_make_plan(*args, **kwargs):
        seen.update(kwargs)
        raise SystemExit('stop here')

    monkeypatch.setattr(sweep, 'make_plan', fake_make_plan)
    monkeypatch.setattr(disrnn_train, 'THREADS', {})
    monkeypatch.setattr('sound_categorisation.data.paths.start_run', lambda *a, **k: __import__('pathlib').Path('.'))
    monkeypatch.setattr('sound_categorisation.disrnn.data.load_folds', lambda *a, **k: [_FakeFold()])
    with pytest.raises(SystemExit, match='stop here'):
        disrnn_train.main(['--cohort', 'c', '--split', 'session', '--round', 'choose', '--gru-only',
                           '--all-mice-only', '--learning-rate', '1e-3', '--run-id', 'r'])
    assert seen['learning_rate'] == 1e-3 and seen['gru_only'] is True and seen['disrnn_only'] is False


def test_a_disrnn_only_plan(tmp_path, monkeypatch):
    """24 December 2026: a disRNN run whose GRU comes from a GRU-only run trains no GRU (the all-mice networks
    trained again without SS12); plan.json holds no GRU sizes, so a later call must give the option too."""
    from sound_categorisation.settings import DISRNN_STRENGTHS
    plan = sweep.make_plan(disrnn_only=True, all_mice_only=True)
    assert plan.gru_sizes == () and plan.strengths == DISRNN_STRENGTHS and plan.steps == DISRNN_STEPS
    assert {kind for kind, _ in plan.settings} == {'disrnn'}
    assert sweep.choose_grid(['M1', 'M2'], 2, plan).n == 2 * 1 * len(DISRNN_STRENGTHS) * plan.copies
    assert sweep.fix_plan(tmp_path, plan) == sweep.read_plan(tmp_path) == plan
    with pytest.raises(ValueError, match='another plan'):                       # the call without the option
        sweep.fix_plan(tmp_path, sweep.make_plan(all_mice_only=True))
    with pytest.raises(ValueError, match='no GRU sizes'):
        sweep.make_plan(disrnn_only=True, gru_sizes=[2])
    with pytest.raises(ValueError, match='not both'):
        sweep.make_plan(disrnn_only=True, gru_only=True)
    seen = {}

    def fake_make_plan(*args, **kwargs):
        seen.update(kwargs)
        raise SystemExit('stop here')

    monkeypatch.setattr(sweep, 'make_plan', fake_make_plan)
    monkeypatch.setattr(disrnn_train, 'THREADS', {})
    monkeypatch.setattr('sound_categorisation.data.paths.start_run', lambda *a, **k: __import__('pathlib').Path('.'))
    monkeypatch.setattr('sound_categorisation.disrnn.data.load_folds', lambda *a, **k: [_FakeFold()])
    with pytest.raises(SystemExit, match='stop here'):
        disrnn_train.main(['--cohort', 'c', '--split', 'session', '--round', 'choose', '--disrnn-only',
                           '--all-mice-only', '--run-id', 'r'])
    assert seen['disrnn_only'] is True and seen['gru_only'] is False
    for clash in (['--gru-sizes', '2'], ['--gru-only']):
        with pytest.raises(SystemExit) as stopped:
            disrnn_train.main(['--cohort', 'c', '--split', 'session', '--round', 'choose', '--disrnn-only',
                               '--run-id', 'r', *clash])
        assert stopped.value.code == 2                                          # refused by the parser


class _FakeFold:
    class train:
        animal_ids = ('M1',)
