"""Split 2 (the last session held out) through the BE/SC commands: the grid search fits once and records the
run's split, and the SBI conditioning fits its saved posterior on the sessions before the last."""

import pickle
import types
from contextlib import nullcontext

import numpy as np
import pytest
from behav_utils.data import session_from_arrays
from sound_categorisation.data.cohort import AnimalRecord
from sound_categorisation.data.stimuli import sample_distribution
from sound_categorisation.inference.types import ModelType
from sound_categorisation.models.priors import prior_bounds
from sound_categorisation.models.simulate import simulate_choices

BE = {n: 0.5 * (lo + hi) for n, (lo, hi) in prior_bounds(ModelType.BE).items()}


def _record(n_sessions=5, n_trials=300):
    sessions = []
    for i in range(n_sessions):
        rng = np.random.default_rng(100 + i)
        s, c = sample_distribution(n_trials, 'uniform', rng=rng)
        ch = simulate_choices(ModelType.BE, BE, s, c, burn_in=200, seed=100 + i)
        sessions.append(session_from_arrays(s, ch, c, session_idx=i, distribution='uniform'))
    return AnimalRecord('BE0', sessions, 'BE', dict(BE))


class _Net:
    """What ``condition_cohort`` reads of a trained network; records which sessions each conditioning saw."""

    def __init__(self, N=15):
        self.N, self.T, self.mode, self.model, self.burn_in = N, 300, 'pooled', 'be', 200
        self.stat_names = ['stub']
        self.seen = []

    def condition(self, sessions, n_samples=50):
        self.seen.append(tuple(s.session_idx for s in sessions))
        return {'point_estimate': dict(BE), 'param_names': list(BE)}


def _condition(tmp_path, monkeypatch, net, split):
    import sound_categorisation.cli.sbi_condition as R
    (tmp_path / 'net.pkl').write_text('')
    monkeypatch.setattr(R, 'trained_net_path', lambda *a: tmp_path / 'net.pkl')
    monkeypatch.setattr(R, 'AmortisedSBI', types.SimpleNamespace(load=lambda path: net))
    monkeypatch.setattr(R, 'seeded_draws', lambda seed: nullcontext())              # torch is not needed here
    out = tmp_path / split
    R.condition_cohort([_record()], 'pooled', 'be', 'uniform', out, 'update_matrix', n_repeats=2,
                       n_posterior_samples=10, n_posterior_samples_saved=10, split=split)
    return out


def test_conditioning_on_split_2_never_sees_the_last_session(tmp_path, monkeypatch):
    net = _Net()
    out = _condition(tmp_path, monkeypatch, net, 'last')
    assert set(net.seen) == {(0, 1, 2, 3)}                   # the saved posterior and every fold
    with open(out / 'BE0_be.pkl', 'rb') as f:
        saved = pickle.load(f)
    assert saved['posterior']['point_estimate'] == BE and saved['metadata']['split'] == 'last'
    assert all(len(r['fold_errors']) == 1 for r in saved['results'])
    net = _Net()
    _condition(tmp_path, monkeypatch, net, 'session')
    assert (0, 1, 2, 3, 4) in net.seen                        # the session split saves the all-session posterior


def test_the_single_session_network_is_not_run_on_split_2(tmp_path, monkeypatch):
    out = _condition(tmp_path, monkeypatch, _Net(N=1), 'last')
    assert not out.exists() or not list(out.glob('*.pkl'))


def test_grid_search_on_split_2(tmp_path, monkeypatch):
    monkeypatch.setenv('SC_DATA_ROOT', str(tmp_path / 'data'))
    monkeypatch.setenv('SC_RESULTS_ROOT', str(tmp_path / 'results'))
    from sound_categorisation.cli import grid_search
    from sound_categorisation.cli.make_synthetic_cohort import make_cohort
    from sound_categorisation.data.paths import latest_run, model_id_dir, read_split
    make_cohort('synthetic_uniform_split2', n_per_model=1, n_sessions=4, trials=200, burn_in=200)
    args = ['--cohort', 'synthetic_uniform_split2', '--distribution', 'uniform', '--fit-target', 'update_matrix',
            '--fast', '--n-seeds', '1']
    grid_search.main(args + ['--split', 'last'])
    run = latest_run('model_identification', 'synthetic_uniform_split2')
    assert read_split(run) == 'last'
    finals = sorted(model_id_dir(run, 'grid_search', 'update_matrix', 'uniform').glob('*.pkl'))
    assert len(finals) == 4                                   # two animals, two models
    with open(finals[0], 'rb') as f:
        saved = pickle.load(f)
    assert saved['metadata']['args']['split'] == 'last' and len(saved['results'][0]['fold_errors']) == 1
    with pytest.raises(SystemExit):                           # one split per run
        grid_search.main(args + ['--split', 'session', '--run-id', run.name])


def test_the_smoke_check_of_split_2(tmp_path):
    """sc-smoke's split-2 check (the smoke run itself needs torch and sbi, so it runs on the cluster only)."""
    from sound_categorisation.cli.smoke import DISTRIBUTION, SmokeFailure, _Checks, check_split_two
    from sound_categorisation.data.paths import model_id_dir, record_split
    from sound_categorisation.inference.cv_utils import save_cv_result
    from sound_categorisation.settings import MODEL_TYPES
    run = tmp_path / 'run'
    run.mkdir()
    record_split(run, 'last')
    result = [{'rep': 0, 'test_error': 0.1, 'best_params': dict(BE), 'fold_errors': [0.1]}]
    for animal in ('A', 'B'):
        for model in MODEL_TYPES:
            save_cv_result(model_id_dir(run, 'sbi', 'update_matrix', DISTRIBUTION, 'pooled') / f'{animal}_{model}.pkl',
                           animal, model, result, 'update_matrix', metadata={'split': 'last'})
            save_cv_result(model_id_dir(run, 'grid_search', 'update_matrix', DISTRIBUTION) / f'{animal}_{model}.pkl',
                           animal, model, result, 'update_matrix', metadata={'args': {'split': 'last'}})
    check_split_two(_Checks(), run, 2)
    single = model_id_dir(run, 'sbi', 'update_matrix', DISTRIBUTION, 'single')
    save_cv_result(single / 'A_be.pkl', 'A', 'be', result, 'update_matrix')
    with pytest.raises(SmokeFailure, match='single-session'):
        check_split_two(_Checks(), run, 2)
