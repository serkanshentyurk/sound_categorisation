"""The pretrained networks on any animals (inference/pretrained.py, sc-sbi-pretrained), with stand-in networks that
answer fixed parameters: which sessions are used and why others are not, the tables, the notes, and the errors a user
can make. tests/fit/test_pretrained_networks.py runs real networks."""

from contextlib import nullcontext
from datetime import date

import numpy as np
import pandas as pd
import pytest
from behav_utils.data import AnimalData, ExperimentData, SessionMetadata, session_from_arrays
from sound_categorisation.cli import sbi_pretrained
from sound_categorisation.data.lab_csv import export_lab_csv
from sound_categorisation.inference import pretrained
from sound_categorisation.inference.pretrained import (
    choose_animals,
    fit_pretrained,
    load_data,
    load_networks,
)
from sound_categorisation.inference.representation import feature_names, to_stat_vector
from sound_categorisation.inference.simulator import simulate_sessions
from sound_categorisation.inference.training_sets import save_training_set
from sound_categorisation.models.priors import bounds_arrays, prior_bounds
from sound_categorisation.settings import SBI_DESIGN_FEATURES, SBI_STATS

SC = {'sigma_percep': 0.10, 'A_repulsion': 0.10, 'gamma': 0.97, 'sigma_update': 0.30}
WRONG = {'sigma_percep': 0.10, 'A_repulsion': 0.10, 'eta_learning': 0.9, 'eta_relax': 0.01}     # BE at its worst
BURN_IN = 200


class StandIn:
    """What fit_pretrained asks of an AmortisedSBI, answering ``params`` whatever the sessions."""

    N, T, mode, dist_schedule = (2, 5), (250, 600), 'pooled', 'uniform'
    stat_names, design_features, prior_name = list(SBI_STATS), tuple(SBI_DESIGN_FEATURES), 'learning'
    burn_in, min_accuracy, path = BURN_IN, 0.7, None

    def __init__(self, model, params, acceptance=0.9):
        self.model, self.params, self.acceptance = model.lower(), dict(params), acceptance
        self.param_names, self._training_metadata = list(params), {'n_valid': 1000}

    def condition(self, sessions, n_samples=50):
        return {'point_estimate': dict(self.params), 'param_names': self.param_names,
                'posterior_samples': np.tile(list(self.params.values()), (n_samples, 1)),
                'acceptance_rate': self.acceptance}


@pytest.fixture
def networks(monkeypatch):
    monkeypatch.setattr(pretrained, 'seeded_draws', lambda seed: nullcontext())     # torch is not needed here
    return {'BE': StandIn('BE', WRONG), 'SC': StandIn('SC', SC)}


def _mouse(animal_id, schedule, seed):
    """An SC mouse: one session per (distribution, trials) of ``schedule``, on consecutive days."""
    rng, sessions = np.random.default_rng(seed), []
    for i, (distribution, n) in enumerate(schedule):
        trials = simulate_sessions('sc', SC, [distribution], n, BURN_IN, rng)[0].trials
        label = {'uniform': 'Uniform', 'hard_a': 'Hard-A'}[distribution]
        session = session_from_arrays(trials.stimulus, trials.choice, session_idx=i, distribution=label,
                                      animal_id=animal_id, stage='Full_Task_Cont', base_date=date(2026, 3, 2))
        session.source = f'/data/{animal_id}/S{i}'
        session.metadata = SessionMetadata(fields={'animal_id': animal_id, 'stage': 'Full_Task_Cont',
                                                   'distribution': label,
                                                   'sound_contingency': 'Low_Left_High_Right'})
        sessions.append(session)
    return AnimalData(animal_id=animal_id, sessions=sessions)


@pytest.fixture(scope='module')
def experiment():
    """QP001 has seven sessions: the first Uniform one is older than the last five, one is short, one is Hard-A.
    QP002 has too few. SS12 is excluded by config.yaml."""
    long, short, hard = ('uniform', 300), ('uniform', 120), ('hard_a', 300)
    return ExperimentData(animals={
        'QP001': _mouse('QP001', [long, short, long, long, hard, long, long, long], 1),
        'QP002': _mouse('QP002', [long, long, long], 2),
        'SS12': _mouse('SS12', [short], 3)})


def test_the_tables(experiment, networks, capsys):
    fits = fit_pretrained(experiment, networks, n_repeats=8)
    out = capsys.readouterr().out
    assert 'SS12' in out                                        # left out, and said so
    assert 'BE: no training set beside the network' in out      # nor compared with one
    r = fits.results.set_index('animal')
    assert list(r.index) == ['QP001', 'QP002']
    assert (r.loc['QP001', 'winner'], r.loc['QP001', 'n_sessions']) == ('SC', 5)
    assert r.loc['QP001', 'um_error_SC'] < r.loc['QP001', 'um_error_BE'] and r.loc['QP001', 'p_value'] < 0.05
    assert np.isfinite(r.loc['QP001', ['um_error_floor', 'um_error_no_history']].astype(float)).all()
    assert r.loc['QP001', 'note'].startswith('p between 0.001 and 0.2: other random draws can change')      # 8 pairs
    assert r.loc['QP001', 'BE_eta_learning'] == 0.9 and r.loc['QP001', 'SC_gamma'] == 0.97
    assert r.loc['QP002', 'winner'] == 'not fitted' and '3 of its 3 sessions qualify, 4 are needed' in r.loc['QP002', 'note']
    assert r.loc['QP002', ['p_value', 'um_error_BE', 'SC_gamma']].isna().all()
    p = fits.parameters
    assert set(p['animal']) == {'QP001'} and len(p) == 8
    gamma = p[p['parameter'] == 'gamma'].iloc[0]
    assert (gamma['prior_low'], gamma['prior_high']) == prior_bounds('sc', 'learning')['gamma']


def test_every_session_says_why_it_was_not_used(experiment, networks):
    s = fit_pretrained(experiment, networks, ['QP001'], n_repeats=2).sessions
    assert list(s['used']) == [False, False, True, True, False, True, True, True]
    assert list(s.loc[~s['used'], 'why_not']) == ['older than the last 5 that qualify',
                                                  '120 answered trials, fewer than 250',
                                                  'distribution Hard-A, not Uniform']
    assert (s.loc[s['used'], 'why_not'] == '').all()


def test_another_stage_name(experiment, networks):
    fits = fit_pretrained(experiment, networks, ['QP001'], stage='Expert', n_repeats=2)
    assert fits.results['winner'].tolist() == ['not fitted']
    assert set(fits.sessions['why_not']) == {'stage Full_Task_Cont, not Expert'}


@pytest.mark.parametrize('change, says', [(lambda s: 70 + 10 * s, 'its stimuli run from 60'),
                                          (lambda s: (s + 1) / 2, 'its stimuli run from 0'),
                                          (lambda s: 0.4 * s, 'its stimuli run from -0.38')])
def test_stimuli_on_another_scale_are_not_fitted(networks, change, says):
    """The networks would answer, with numbers that look like any others."""
    mouse = _mouse('QP001', [('uniform', 300)] * 4, 1)
    for session in mouse.sessions:
        session.trials.stimulus = change(session.trials.stimulus)
    r = fit_pretrained(ExperimentData(animals={'QP001': mouse}), networks, n_repeats=2).results
    assert r['winner'].tolist() == ['not fitted'] and says in r['note'][0]


def test_no_clear_winner_and_no_parameters(experiment, networks):
    r = fit_pretrained(experiment, networks, ['QP001'], n_repeats=2).results       # two pairs cannot reach p < 0.05
    assert r['winner'].tolist() == ['Unclear'] and r['um_error_SC'][0] < r['um_error_BE'][0]

    class Silent(StandIn):
        def condition(self, sessions, n_samples=50):
            raise ValueError('non-finite stats')
    with pytest.warns(UserWarning, match='conditioning skipped'):
        r = fit_pretrained(experiment, {**networks, 'BE': Silent('BE', WRONG)}, ['QP001'], n_repeats=2).results
    assert r['winner'].tolist() == ['not fitted'] and 'BE: the network gave no parameters' in r['note'][0]
    assert r['SC_gamma'].tolist() == [0.97]                         # what there is, is still given


def test_notes_flag_data_a_network_was_not_trained_for(experiment, networks, tmp_path):
    """Beside its training set, a network is checked: here every simulation had fewer trials than the animal."""
    sessions = pretrained.model_id_sessions(experiment.get_animal('QP001'))
    x = to_stat_vector(sessions, stat_names=SBI_STATS, design_features=SBI_DESIGN_FEATURES)
    rng = np.random.default_rng(0)
    simulated = x + 0.1 * np.abs(x) * rng.standard_normal((200, len(x)))
    simulated[:, -1] = rng.uniform(500, 1000, 200)
    low, high = bounds_arrays('sc', 'learning')
    networks['SC'].path = tmp_path / 'snpe_pooled_SC_uniform.pkl'
    save_training_set(tmp_path / 'snpe_pooled_SC_uniform_training.npz', rng.uniform(low, high, (200, 4)), simulated,
                      config={}, param_names=list(SC), n_drawn=200, n_passed=200, simulation_time=0.0,
                      feature_names=feature_names('pooled', SBI_STATS, SBI_DESIGN_FEATURES))
    networks['BE'].acceptance = 0.002
    note = fit_pretrained(experiment, networks, ['QP001'], n_repeats=2).results['note'][0]
    assert 'SC: outside what the network was trained on: n_valid_trials 1.5e+03' in note
    assert 'BE: the network finds hardly any parameters for these sessions (0.2 %' in note


@pytest.mark.parametrize('p, errors, says', [
    (0.0005, (1.0, 2.0, 3.0), []),
    (0.001, (1.0, 2.0, 3.0), ['other random draws']),
    (0.12, (2.0, 1.0, 3.0), ['other random draws']),
    (0.2, (1.0, 2.0, 3.0), []),
    (0.0005, (1.0, 2.0, 0.9), ['no trial history']),
    (0.026, (2.0, 1.0, 0.9), ['other random draws', 'no trial history']),
    (0.0005, (1.0, 2.0, np.nan), []),
])
def test_what_the_winner_alone_does_not_say(p, errors, says):
    """``errors``: BE's, SC's and the no-history curve's."""
    notes = pretrained._call_notes(p, *errors)
    assert len(notes) == len(says) and all(words in note for words, note in zip(says, notes))


def test_choose_animals(experiment):
    assert choose_animals(experiment) == ['QP001', 'QP002']
    with pytest.raises(ValueError, match='not in the data: QP009. Its animals: QP001'):
        choose_animals(experiment, ['QP001', 'QP009'])
    with pytest.raises(ValueError, match='no animals to fit'):
        choose_animals(experiment, ['SS12'])


def test_a_csv_and_a_store_give_the_same_sessions(experiment, tmp_path):
    export_lab_csv(experiment, tmp_path / 'mice.csv')
    experiment.save(tmp_path / 'store')
    for loaded in (load_data(tmp_path / 'mice.csv'), load_data(tmp_path / 'store')):
        got = pretrained.model_id_sessions(loaded.get_animal('QP001'))
        want = pretrained.model_id_sessions(experiment.get_animal('QP001'))
        assert len(got) == 5
        for a, b in zip(got, want):
            np.testing.assert_array_equal(a.trials.stimulus, b.trials.stimulus)
            np.testing.assert_array_equal(a.trials.choice, b.trials.choice)
            np.testing.assert_array_equal(a.trials.prev_choice, b.trials.prev_choice)


def test_wrong_inputs_say_what_to_do(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match='START_HERE.md'):
        load_networks(tmp_path / 'nowhere')
    (tmp_path / 'snpe_pooled_BE_uniform.pkl').write_bytes(b'not a pickle')
    with pytest.raises(FileNotFoundError, match='does not hold snpe_pooled_SC_uniform.pkl'):
        load_networks(tmp_path)
    (tmp_path / 'snpe_pooled_SC_uniform.pkl').write_bytes(b'not a pickle')
    monkeypatch.setattr(pretrained, 'find_spec', lambda name: None)
    with pytest.raises(ImportError, match=r'torch and sbi not installed.*\[dev,fit\]'):
        load_networks(tmp_path)
    monkeypatch.setattr(pretrained, 'find_spec', lambda name: True)
    with pytest.raises(ValueError, match='snpe_pooled_BE_uniform.pkl does not open here'):
        load_networks(tmp_path)
    with pytest.raises(FileNotFoundError, match='no data at'):
        load_data(tmp_path / 'nothing.csv')
    (tmp_path / 'mice.xlsx').write_bytes(b'')
    with pytest.raises(ValueError, match='Excel file: give the CSV'):
        load_data(tmp_path / 'mice.xlsx')


@pytest.fixture
def command(experiment, networks, tmp_path, monkeypatch):
    """sc-sbi-pretrained on the mice's CSV with the stand-ins, its results root in tmp_path."""
    export_lab_csv(experiment, tmp_path / 'my mice.csv')
    monkeypatch.setenv('SC_RESULTS_ROOT', str(tmp_path / 'results'))
    monkeypatch.setattr(sbi_pretrained, 'load_networks', lambda folder: networks)

    def run(*more):
        sbi_pretrained.main([str(tmp_path / 'my mice.csv'), '--networks', 'folder', '--n-repeats', '6', *more])
    return run


def test_the_command_writes_the_tables_and_explains_every_column(command, tmp_path, capsys):
    command()
    out = capsys.readouterr().out
    assert 'Best parameters, BE' in out and 'Best parameters, SC' in out and 'QP002: 3 of its 3 sessions' in out
    run, = (tmp_path / 'results' / 'pretrained' / 'my-mice').glob('20*')
    assert str(run) in out
    results = pd.read_csv(run / 'results.csv')
    assert results['winner'].tolist() == ['SC', 'not fitted']
    assert len(pd.read_csv(run / 'parameters.csv')) == 8 and len(pd.read_csv(run / 'sessions.csv')) == 11
    assert (run / 'meta.json').exists()
    readme = (run / 'README.md').read_text()
    for column in results.columns:
        name = column.split('_', 1)[1] if column.startswith(('BE_', 'SC_')) else column
        assert name == 'animal' or f'`{name}`' in readme, column


def test_the_command_writes_where_it_is_told_and_never_over_results(command, tmp_path):
    command('--output', str(tmp_path / 'mine'), '--animals', 'QP001')
    assert pd.read_csv(tmp_path / 'mine' / 'results.csv')['animal'].tolist() == ['QP001']
    with pytest.raises(SystemExit, match='already holds a results.csv'):
        command('--output', str(tmp_path / 'mine'))


def test_a_mistake_ends_in_one_line_before_any_folder_is_made(command, tmp_path):
    with pytest.raises(SystemExit, match='not in the data: QP009'):
        command('--animals', 'QP009')
    with pytest.raises(SystemExit):
        command('--n-repeats', '5')                             # five pairs cannot reach p < 0.05
    assert not (tmp_path / 'results').exists()
