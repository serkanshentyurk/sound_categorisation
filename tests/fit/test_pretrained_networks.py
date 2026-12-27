"""The pretrained networks on any animals, with real networks (tiny, trained here): the command's numbers are those of
the notebook's steps and of model identification, a second run and more animals at a time change nothing, and
notebooks/01 runs as it is written. tests/unit/test_pretrained.py has the tables, the notes and the mistakes."""

import re
from datetime import date

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.fit

torch = pytest.importorskip('torch')
pytest.importorskip('sbi')

from behav_utils.data import AnimalData, ExperimentData, SessionMetadata, session_from_arrays  # noqa: E402
from sound_categorisation.cli import sbi_condition, sbi_pretrained, sbi_sbc  # noqa: E402
from sound_categorisation.data.cohort import AnimalRecord, ensure_presets, model_id_sessions  # noqa: E402
from sound_categorisation.data.lab_csv import export_lab_csv  # noqa: E402
from sound_categorisation.data.paths import REPO_ROOT, snpe_net_path, snpe_training_set_path  # noqa: E402
from sound_categorisation.inference.amortised import AmortisedSBI  # noqa: E402
from sound_categorisation.inference.cv_utils import load_cv_results  # noqa: E402
from sound_categorisation.inference.pretrained import (  # noqa: E402
    describe_networks,
    fit_pretrained,
    load_data,
    load_networks,
)
from sound_categorisation.inference.simulator import simulate_sessions  # noqa: E402

NOTEBOOK = REPO_ROOT / 'notebooks' / '01_pretrained_networks.ipynb'
TRUTH = {'QP001': ('be', {'sigma_percep': 0.10, 'A_repulsion': 0.10, 'eta_learning': 0.30, 'eta_relax': 0.01}),
         'QP002': ('sc', {'sigma_percep': 0.10, 'A_repulsion': 0.10, 'gamma': 0.97, 'sigma_update': 0.30})}


@pytest.fixture(scope='module')
def networks_folder(tmp_path_factory):
    """Both networks and their training sets, as sc-sbi-train writes them, from 200 short simulations each."""
    folder = tmp_path_factory.mktemp('networks')
    for model in ('BE', 'SC'):
        net = AmortisedSBI(model, dist_schedule='uniform', N=(2, 5), T=(60, 120), burn_in=20, mode='pooled')
        net.train(n_simulations=200, seed=0, n_jobs=2, show_progress=False,
                  training_set=snpe_training_set_path('pooled', model, 'uniform', folder))
        net.save(snpe_net_path('pooled', model, 'uniform', folder))
    return folder


@pytest.fixture(scope='module')
def data(tmp_path_factory):
    """One BE and one SC mouse with four sessions each, as a lab CSV and as a store."""
    animals = {}
    for seed, (animal_id, (model, params)) in enumerate(TRUTH.items()):
        rng, sessions = np.random.default_rng(seed), []
        for i, simulated in enumerate(simulate_sessions(model, params, ['uniform'] * 4, 300, 200, rng)):
            session = session_from_arrays(simulated.trials.stimulus, simulated.trials.choice, session_idx=i,
                                          distribution='Uniform', animal_id=animal_id, stage='Full_Task_Cont',
                                          base_date=date(2026, 3, 2))
            session.source = f'/data/{animal_id}/S{i}'
            session.metadata = SessionMetadata(fields={'animal_id': animal_id, 'stage': 'Full_Task_Cont',
                                                       'distribution': 'Uniform',
                                                       'sound_contingency': 'Low_Left_High_Right'})
            sessions.append(session)
        animals[animal_id] = AnimalData(animal_id=animal_id, sessions=sessions)
    folder = tmp_path_factory.mktemp('data')
    experiment = ExperimentData(animals=animals)
    export_lab_csv(experiment, folder / 'mice.csv')
    experiment.save(folder / 'store')
    return folder


@pytest.fixture(scope='module')
def fits(networks_folder, data):
    return fit_pretrained(load_data(data / 'mice.csv'), load_networks(networks_folder), n_repeats=6)


def test_every_animal_gets_both_models(networks_folder, fits):
    networks = load_networks(networks_folder)
    assert [net.path.name for net in networks.values()] == ['snpe_pooled_BE_uniform.pkl', 'snpe_pooled_SC_uniform.pkl']
    assert re.match(r'BE: trained on \d+ simulated animals with 2 to 5 uniform sessions of 60 to 120 trials$',
                    describe_networks(networks)[0])
    r = fits.results.set_index('animal')
    assert set(r['winner']) <= {'BE', 'SC', 'Unclear'}
    assert np.isfinite(r.drop(columns=['winner', 'note']).astype(float)).all().all()
    # these mice have more trials than any simulation the networks saw, and the note says so
    assert r['note'].str.contains('n_valid_trials 1.2e+03', regex=False).all()
    p = fits.parameters
    assert ((p['prior_low'] <= p['q05']) & (p['q05'] <= p['best']) & (p['best'] <= p['q95'])
            & (p['q95'] <= p['prior_high'])).all()


def test_the_numbers_repeat(networks_folder, data, fits):
    """One animal alone, two at a time, or read from a store instead of the CSV: the same numbers, and torch's own
    random numbers are left as they were."""
    networks, store = load_networks(networks_folder), load_data(data / 'store')
    torch.manual_seed(7)
    state = torch.get_rng_state()
    alone = fit_pretrained(store, networks, ['QP002'], n_repeats=6)
    assert torch.equal(torch.get_rng_state(), state)
    two_at_a_time = fit_pretrained(store, networks, n_repeats=6, jobs=2)
    pd.testing.assert_frame_equal(two_at_a_time.results, fits.results)
    pd.testing.assert_frame_equal(two_at_a_time.parameters, fits.parameters)
    pd.testing.assert_frame_equal(alone.results, fits.results.iloc[[1]].reset_index(drop=True))


@pytest.fixture
def trained_here(networks_folder, monkeypatch):
    """The model-identification commands take the networks trained here."""
    for command in (sbi_condition, sbi_sbc):
        monkeypatch.setattr(command, 'trained_net_path',
                            lambda rep, model, distribution: snpe_net_path(rep, model, distribution, networks_folder))


def test_a_model_identification_fit_gives_the_same_numbers(trained_here, data, fits, tmp_path):
    """sc-sbi-condition on the same sessions gives the pretrained command's numbers, and gives them again; another
    seed gives others."""
    ensure_presets()
    records = [AnimalRecord(a, model_id_sessions(animal), None, None)
               for a, animal in load_data(data / 'store').animals.items()]
    errors = {}
    for run, seed in (('first', 42), ('again', 42), ('other', 43)):
        for model in ('BE', 'SC'):
            sbi_condition.condition_cohort(records, 'pooled', model, 'uniform', tmp_path / run, 'update_matrix',
                                           n_repeats=6, seed=seed)
        errors[run] = load_cv_results(tmp_path / run)
    pd.testing.assert_frame_equal(errors['first'].long, errors['again'].long)
    assert not np.allclose(errors['first'].long['avg_test_error'], errors['other'].long['avg_test_error'])
    called = errors['first'].comparison.set_index('animal_id')
    expected = fits.results.set_index('animal')
    np.testing.assert_array_equal(called['be_mean'], expected['um_error_BE'])
    np.testing.assert_array_equal(called['sc_mean'], expected['um_error_SC'])
    np.testing.assert_array_equal(called['p_value'], expected['p_value'])


def test_the_calibration_repeats(trained_here, tmp_path):
    for run in ('first', 'again'):
        sbi_sbc.sbc_one('pooled', 'BE', 'uniform', tmp_path / run, 6, 2, 50, 3, None)
    first, again = (pd.read_pickle(tmp_path / run / 'BE.pkl') for run in ('first', 'again'))
    np.testing.assert_array_equal(first['ranks'], again['ranks'])
    np.testing.assert_array_equal(first['theta_quantiles'], again['theta_quantiles'])


def test_the_command(networks_folder, data, fits, tmp_path, capsys):
    sbi_pretrained.main([str(data / 'mice.csv'), '--networks', str(networks_folder), '--output', str(tmp_path / 'out'),
                         '--n-repeats', '6'])
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / 'out' / 'results.csv'), fits.results)
    assert str(networks_folder) in capsys.readouterr().out


def test_the_notebook_runs_and_its_steps_give_the_commands_numbers(networks_folder, data, fits):
    """notebooks/01 as it stands, but for its two inputs and fewer repeats."""
    nbformat, nbclient = pytest.importorskip('nbformat'), pytest.importorskip('nbclient')
    nb = nbformat.read(NOTEBOOK, as_version=4)
    inputs = {'NETWORKS': repr(str(networks_folder)), 'DATA': repr(str(data / 'mice.csv')), 'N_REPEATS': '6'}
    for name, value in inputs.items():
        cell, = [c for c in nb.cells if c.cell_type == 'code' and re.search(rf'(?m)^{name} = ', c.source)]
        cell.source = re.sub(rf'(?m)^{name} = .*$', lambda _, v=f'{name} = {value}': v, cell.source)
    nb.cells.append(nbformat.v4.new_code_cell(
        "import json\n"
        "print('CHECK' + json.dumps({'animal': ANIMAL, 'um_error_BE': comparison['be_mean'][0],\n"
        "    'um_error_SC': comparison['sc_mean'][0], 'p_value': comparison['p_value'][0],\n"
        "    'um_error_floor': floor['floor'], **{f'{m}_{k}': v for m in best for k, v in best[m].items()}}))"))
    nbclient.NotebookClient(nb, timeout=600, kernel_name='python3').execute()
    import json
    by_hand = json.loads(nb.cells[-1].outputs[-1].text.split('CHECK')[1])
    row = fits.results.set_index('animal').loc[by_hand.pop('animal')]
    for name, value in by_hand.items():
        assert value == row[name], name
