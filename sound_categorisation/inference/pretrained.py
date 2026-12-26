"""The pretrained BE and SC networks on any animals (``sc-sbi-pretrained``, ``notebooks/01_pretrained_networks.ipynb``).

The networks are the two pooled ones that model identification uses, trained once with ``sc-sbi-train``:
``snpe_pooled_BE_uniform.pkl`` and ``snpe_pooled_SC_uniform.pkl``. Nothing is trained here.

    networks = load_networks('/path/to/the/networks')        # {'BE': AmortisedSBI, 'SC': AmortisedSBI}
    experiment = load_data('trials.csv')                     # a CSV in the lab's format, or a behav_utils store
    fits = fit_pretrained(experiment, networks)
    fits.results                                             # one row per animal

For each animal, on the sessions the model fits use (``data.cohort.model_id_sessions``):

    best parameters        of BE and of SC: the median of the network's posterior given all those sessions
                           (``selection.condition_posterior``)
    update-matrix error    of BE and of SC: the parameters are estimated from half of the sessions, the model is
                           simulated on the other half, and its update matrix is compared with the animal's there
                           (mean squared error; both directions; ``selection.condition_sbi``)
    winner                 the model with the lower error if a paired Wilcoxon over the repeats gives p < ALPHA,
                           else 'Unclear' (``cv_utils.compare_models``)

These are the functions sc-sbi-condition and sc-consensus run, so a winner here is their pooled SBI vote. The
thesis's call for a mouse also needs the grid search (``inference.consensus``).

The networks know Uniform sessions only, 2 to 5 of them with 250 to 600 trials each, at an accuracy of at least
0.70, and stimuli from -1 to 1 with the category boundary at 0. They answer whatever they are given: an animal whose
stimuli are on another scale is not fitted, and ``results['note']`` says where an animal's statistics leave the range
of the simulations a network was trained on, where other random draws can change the winner, and where neither model
beats a curve with no trial history.
"""

from __future__ import annotations

import pickle
from collections import namedtuple
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import numpy as np
import pandas as pd

from sound_categorisation.data.cohort import (
    ensure_presets,
    model_id_sessions,
    session_preset,
    without_excluded,
)
from sound_categorisation.data.paths import snpe_net_path
from sound_categorisation.inference.amortised import AmortisedSBI
from sound_categorisation.inference.cv_utils import compare_models
from sound_categorisation.inference.noise_floor import animal_noise_floor
from sound_categorisation.inference.prior_range import is_outside, percentile_of
from sound_categorisation.inference.representation import to_stat_vector
from sound_categorisation.inference.selection import condition_posterior, condition_sbi
from sound_categorisation.inference.training_sets import read_training_set
from sound_categorisation.settings import (
    BASE_SEED,
    GS_N_BINS,
    GS_N_FOLDS,
    MODEL_ID_MIN_SESSIONS,
    MODEL_TYPES,
    SBI_N_CV_REPEATS,
    SBI_N_POSTERIOR_SAMPLES,
    SBI_N_POSTERIOR_SAMPLES_SAVED,
)

__all__ = ['load_networks', 'describe_networks', 'load_data', 'choose_animals', 'fit_pretrained', 'PretrainedFits',
           'PRESET', 'SEEDS', 'ALPHA']

PRESET = 'model_id_uniform'         # config.yaml: which sessions of an animal are used
SEEDS = {'BE': BASE_SEED, 'SC': BASE_SEED + 1}      # torch's seed before each step, so a second run gives the same
                                    # numbers, and an animal's do not depend on which others are fitted
ALPHA = 0.05                        # the winner is called below this p, as in inference.consensus
UNSURE_P = (0.001, 0.2)             # other random draws can change a call with p in between. The thesis's 18 mice fitted
                                    # twice: two calls changed (p 0.12 and 0.003 for one mouse, 0.026 and 0.17 for the
                                    # other), none with p < 0.001
LOW_ACCEPTANCE = 0.01               # fewer posterior draws than this inside the prior: sbi's own warning level

# results: one row per animal. parameters: one row per animal, model and parameter. sessions: one row per session of
# each animal, with why it was not used.
PretrainedFits = namedtuple('PretrainedFits', ['results', 'parameters', 'sessions'])

PARAMETER_COLUMNS = ['animal', 'model', 'parameter', 'best', 'q05', 'q95', 'prior_low', 'prior_high']
SESSION_COLUMNS = ['animal', 'session', 'date', 'used', 'why_not', 'n_valid', 'accuracy']


# ── the networks and the data ────────────────────────────────────────────────

def load_networks(folder) -> Dict[str, AmortisedSBI]:
    """The two pretrained networks in ``folder``, as ``{'BE': network, 'SC': network}``.

    A network file is a Python pickle, and opening one runs what is in it: load networks only from a folder you
    trust.

    Raises:
        FileNotFoundError: the folder, or one of the two files, is not there.
        ImportError: torch or sbi is not installed.
        ValueError: a file does not open with the torch and sbi installed here.
    """
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise FileNotFoundError(f'no folder {folder}. If the networks are on ceph and this machine does not see ceph, '
                                'copy them first (START_HERE.md, "Run the pretrained networks")')
    files = {model: snpe_net_path('pooled', model, 'uniform', folder) for model in MODEL_TYPES}
    missing = [file.name for file in files.values() if not file.is_file()]
    if missing:
        raise FileNotFoundError(f'{folder} does not hold {" or ".join(missing)}')
    not_installed = [package for package in ('torch', 'sbi') if find_spec(package) is None]
    if not_installed:
        raise ImportError(f'{" and ".join(not_installed)} not installed; the networks need them. In the repository: '
                          'pip install -e ".[dev,fit]"')
    networks = {}
    for model, file in files.items():
        try:
            networks[model] = AmortisedSBI.load(file)
        except (pickle.UnpicklingError, EOFError, AttributeError, ImportError, TypeError) as e:
            raise ValueError(f'{file} does not open here ({type(e).__name__}: {e}). It needs the torch and sbi it was '
                             'saved with. In the repository: pip install -e ".[dev,fit]"') from e
    return networks


def describe_networks(networks: Dict[str, AmortisedSBI]) -> List[str]:
    """What each network was trained on, one line each."""
    def span(value):
        return f'{value[0]} to {value[1]}' if isinstance(value, (tuple, list)) else str(value)

    lines = []
    for model, net in networks.items():
        n = (net._training_metadata or {}).get('n_valid')
        trained_on = 'simulated animals' if n is None else f'{n:,} simulated animals'
        rule = '' if net.min_accuracy is None else f', accuracy at least {net.min_accuracy:.2f}'
        lines.append(f'{model}: trained on {trained_on} with {span(net.N)} {net.dist_schedule} sessions of '
                     f'{span(net.T)} trials{rule}')
    return lines


def load_data(path):
    """The animals to fit: a CSV in the lab's format (docs/lab_csv.md), or a behav_utils store (a folder, such as the
    snapshot or anything ``experiment.save`` wrote). Trials whose sound was never sent are removed where a store
    holds the check.

    Raises:
        FileNotFoundError: nothing at ``path``.
        ValueError: neither a lab-format CSV nor a store.
    """
    import warnings

    from behav_utils.data import ExperimentData

    from sound_categorisation.data.lab_csv import load_lab_csv
    from sound_categorisation.data.snapshot import apply_stimulus_check
    path = Path(path).expanduser()
    if path.is_dir():
        experiment = ExperimentData.load(path)
        apply_stimulus_check(experiment)
        return experiment
    if not path.exists():
        raise FileNotFoundError(f'no data at {path}')
    if path.suffix.lower() in ('.xls', '.xlsx'):
        raise ValueError(f'{path} is an Excel file: give the CSV it was made from')
    with warnings.catch_warnings():         # one per session with many aborted trials, which the fits leave out anyway
        warnings.filterwarnings('ignore', message='.*of choices are no-response')
        return load_lab_csv(path)


# ── one animal ───────────────────────────────────────────────────────────────

@contextmanager
def _seeded(model: str):
    """torch's random numbers start at ``SEEDS[model]`` inside, and are left as they were after."""
    import torch
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEEDS[model])
        yield


def _why_not(session, rule) -> str:
    """Why ``rule`` (a behav_utils SessionFilter) leaves a session out, for one it leaves out."""
    s = session.summary()
    if s.stage != rule.stage:
        return f'stage {s.stage}, not {rule.stage}'
    if s.distribution != rule.distribution:
        return f'distribution {s.distribution}, not {rule.distribution}'
    if s.session_type != rule.session_type:
        return f'{s.session_type} session'
    if s.accuracy < rule.min_accuracy:
        return f'accuracy {s.accuracy:.2f} is below {rule.min_accuracy:.2f}'
    if s.n_valid < rule.min_trials:
        return f'{s.n_valid} answered trials, fewer than {rule.min_trials}'
    return f'older than the last {rule.last_n_qualifying} that qualify'


def _why_not_fitted(used: Sequence, n_sessions: int) -> str:
    """Why an animal whose rule selected ``used`` of its ``n_sessions`` is not fitted; '' if it is."""
    if len(used) < MODEL_ID_MIN_SESSIONS:
        return (f'{len(used)} of its {n_sessions} sessions qualify, {MODEL_ID_MIN_SESSIONS} are needed; the sessions '
                'table says which do not, and why')
    low, high = np.nanpercentile(np.concatenate([s.trials.stimulus for s in used]), [1, 99])
    if not (-1.05 < low < -0.5 and 0.5 < high < 1.05):
        return (f'its stimuli run from {low:.3g} to {high:.3g}; the networks know -1 to 1, with the category boundary '
                'at 0')
    return ''


def _session_rows(animal, used: Sequence, rule) -> List[dict]:
    """Every session of ``animal``: used, or why not (``SESSION_COLUMNS``)."""
    used = {s.session_id for s in used}
    rows = []
    for session in animal.sessions:
        s = session.summary()
        rows.append({'animal': animal.animal_id, 'session': s.session_id, 'date': s.date,
                     'used': s.session_id in used,
                     'why_not': '' if s.session_id in used else _why_not(session, rule),
                     'n_valid': s.n_valid, 'accuracy': s.accuracy})
    return rows


def _training_sets(networks) -> Dict[str, object]:
    """The simulations each network was trained on, for the networks that have the file beside them
    (``snpe_..._training.npz``)."""
    files = {model: net.path.with_name(f'{net.path.stem}_training.npz') for model, net in networks.items() if net.path}
    return {model: read_training_set(file) for model, file in files.items() if file.is_file()}


def _outside_training(sessions, net, training) -> List[str]:
    """The statistics of ``sessions`` outside the central 99 % of the simulations ``net`` was trained on."""
    x = to_stat_vector(sessions, mode=net.mode, stat_names=net.stat_names, design_features=net.design_features)
    return [f'{name} {value:.3g}' for name, value, simulated in zip(training.feature_names, x, training.x.T)
            if is_outside(percentile_of(value, simulated), len(simulated))]


def _call_notes(p_value: float, um_error_BE: float, um_error_SC: float, um_error_no_history: float) -> List[str]:
    """What the winner alone does not say: whether the call is firm, and whether the animal's updating shows at all."""
    notes = []
    if UNSURE_P[0] <= p_value < UNSURE_P[1]:
        notes.append(f'p between {UNSURE_P[0]} and {UNSURE_P[1]}: other random draws can change this call')
    if min(um_error_BE, um_error_SC) >= um_error_no_history:
        notes.append('neither model beats the curve with no trial history: the updating is too weak to show')
    return notes


def _fit_animal(animal_id: str, sessions, networks, training_sets, n_repeats: int):
    """One animal: ``(its results row, its parameter rows)``."""
    floor = animal_noise_floor(sessions, animal=animal_id, splits=('session',))[0][0]
    row = {'um_error_floor': floor['floor'], 'um_error_no_history': floor['no_history']}
    parameters, errors, notes = [], {}, []
    for model, net in networks.items():
        with _seeded(model):
            posterior = condition_posterior(sessions, net, SBI_N_POSTERIOR_SAMPLES_SAVED)
        if posterior is None:
            notes.append(f'{model}: the network gave no parameters for these sessions')
            errors[model] = {}
            continue
        best = posterior['point_estimate']
        with _seeded(model):
            repeats = condition_sbi(sessions, net, model, n_folds=GS_N_FOLDS, n_repeats=n_repeats,
                                    n_posterior_samples=SBI_N_POSTERIOR_SAMPLES, n_bins=GS_N_BINS, seed=BASE_SEED,
                                    best_params=best)
        errors[model] = {r['rep']: r['test_error'] for r in repeats}
        low, high = np.quantile(posterior['posterior_samples'], [0.05, 0.95], axis=0)
        for i, name in enumerate(posterior['param_names']):
            row[f'{model}_{name}'] = best[name]
            parameters.append(dict(zip(PARAMETER_COLUMNS, (animal_id, model, name, best[name], low[i], high[i],
                                                           *posterior['prior_bounds'][name]))))
        if model in training_sets:
            outside = _outside_training(sessions, net, training_sets[model])
            if outside:
                notes.append(f'{model}: outside what the network was trained on: {", ".join(outside)}')
        if posterior['acceptance_rate'] < LOW_ACCEPTANCE:
            notes.append(f'{model}: the network finds hardly any parameters for these sessions '
                         f'({100 * posterior["acceptance_rate"]:.2g} % of its draws inside the prior)')
    _, comparison = compare_models(animal_id, errors['BE'], errors['SC'])
    if comparison is None:
        row['winner'] = 'not fitted'
        notes.append('no update-matrix error for both models')
    else:
        c = comparison.iloc[0]
        row.update(winner=c['winner'] if c['p_value'] < ALPHA else 'Unclear', p_value=c['p_value'],
                   um_error_BE=c['be_mean'], um_error_SC=c['sc_mean'])
        notes = _call_notes(c['p_value'], c['be_mean'], c['sc_mean'], floor['no_history']) + notes
    row['note'] = '; '.join(notes)
    return row, parameters


# ── all animals ──────────────────────────────────────────────────────────────

def choose_animals(experiment, animals: Sequence[str] | None = None) -> List[str]:
    """The animals to fit: ``animals``, or all of them, without those ``config.yaml`` excludes.

    Raises:
        ValueError: an animal is not in the data, or none is left.
    """
    animals = sorted(experiment.animals) if animals is None else [str(a) for a in animals]
    unknown = [a for a in animals if a not in experiment.animals]
    if unknown:
        raise ValueError(f'not in the data: {", ".join(unknown)}. Its animals: {", ".join(sorted(experiment.animals))}')
    animals = without_excluded(animals, what='the data')
    if not animals:
        raise ValueError('no animals to fit')
    return animals


def result_columns(networks) -> List[str]:
    """The columns of ``PretrainedFits.results``, in order."""
    return ['animal', 'n_sessions', 'n_trials', 'winner', 'p_value', 'um_error_BE', 'um_error_SC', 'um_error_floor',
            'um_error_no_history', *(f'{model}_{name}' for model, net in networks.items() for name in net.param_names),
            'note']


def fit_pretrained(experiment, networks: Dict[str, AmortisedSBI], animals: Sequence[str] | None = None,
                   stage: str | None = None, n_repeats: int = SBI_N_CV_REPEATS, jobs: int = 1,
                   log: Callable[[str], None] = print) -> PretrainedFits:
    """Fit BE and SC to each animal with the pretrained networks and call the winner.

    Args:
        experiment: The animals (``load_data``).
        networks: ``load_networks``' two networks.
        animals: The animals to fit (``choose_animals``); default all.
        stage: The name of the full task's stage in these data; default the preset's (``Full_Task_Cont``).
        n_repeats: Repeats of the held-out comparison. The thesis's fits use the default, 64.
        jobs: Animals at a time (joblib). The numbers do not depend on it.
        log: Receives one line per animal as it is done, and one per network without its training set.

    Returns:
        ``PretrainedFits(results, parameters, sessions)``. An animal with fewer than ``MODEL_ID_MIN_SESSIONS``
        sessions that qualify, or with stimuli on another scale than -1 to 1, has the winner 'not fitted'.

    Raises:
        ValueError: an animal is not in the data, or none is left to fit.
    """
    from joblib import Parallel, delayed
    ensure_presets()
    animals = choose_animals(experiment, animals)
    override = {} if stage is None else {'stage': stage}
    rule = session_preset(PRESET).with_overrides(**override)
    used = {a: model_id_sessions(experiment.get_animal(a), PRESET, **override) for a in animals}
    not_fitted = {a: _why_not_fitted(used[a], len(experiment.get_animal(a).sessions)) for a in animals}
    training_sets = _training_sets(networks)
    for model in networks:
        if model not in training_sets:
            log(f'{model}: no training set beside the network, so no note will say where an animal lies outside it')
    fits = Parallel(n_jobs=jobs, return_as='generator')(
        delayed(_fit_animal)(a, used[a], networks, training_sets, n_repeats) for a in animals if not not_fitted[a])

    results, parameters, sessions = [], [], []
    for a in animals:
        sessions += _session_rows(experiment.get_animal(a), used[a], rule)
        if not_fitted[a]:
            row = {'winner': 'not fitted', 'note': not_fitted[a]}
        else:
            row, rows = next(fits)
            parameters += rows
        results.append({'animal': a, 'n_sessions': len(used[a]),
                        'n_trials': sum(s.summary().n_valid for s in used[a]), **row})
        log(f'{a}: {row["winner"]}')
    return PretrainedFits(pd.DataFrame(results).reindex(columns=result_columns(networks)),
                          pd.DataFrame(parameters, columns=PARAMETER_COLUMNS),
                          pd.DataFrame(sessions, columns=SESSION_COLUMNS))
