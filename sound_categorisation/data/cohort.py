"""
Cohort assembly: load the experiment, read genotypes, collect per-animal session sets.

    experiment = load_experiment_any()                  # snapshot if present, else CSV
    mice = without_excluded(cohorts['all-mice'])        # the cohort without config.yaml's custom.excluded_animals
    by_animal, groups = gather_genotypes(experiment)    # {'SS15': 'het'}, {'het': [...]}
    counts = mouse_counts({'expert': [...]}, cohort_of, by_animal)   # mice per cohort and genotype
    sets = collect_sessions_ppc(animal, 'Uniform')      # {'opto': [...], 'masking': [...]}

Torch-free. Session selection is ``behav_utils.select_sessions`` on the session
types defined in ``config.yaml``; this module only names the sets the project
compares.
"""

from __future__ import annotations

import pickle
import warnings
from collections import namedtuple
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from behav_utils.config import load_cohorts
from behav_utils.data import (
    filter_trials,
    list_presets,
    load_experiment,
    register_presets_from_config,
    select_sessions,
    session_from_arrays,
)

from sound_categorisation.data.paths import REPO_ROOT, cohort_path
from sound_categorisation.errors import InputError
from sound_categorisation.settings import MODEL_ID_MIN_SESSIONS

__all__ = ['load_experiment_any', 'check_cohort', 'cohort_experiment', 'excluded_animals', 'without_excluded',
           'gather_genotypes', 'mouse_counts', 'collect_sessions_ppc', 'collect_sessions_alm',
           'ensure_presets', 'SITE_TYPE', 'GENOTYPES', 'CONTROL_TYPES', 'AnimalRecord', 'load_animals',
           'select_animals', 'model_id_sessions', 'is_synthetic_cohort', 'session_preset',
           'preset_min_accuracy', 'LASER_TYPES']

GENOTYPES = ('wt', 'het')
SITE_TYPE = {'uni': 'alm_control_uni', 'bi': 'alm_control_bi'}
CONTROL_TYPES = ('masking', 'washout', 'alm_control_uni', 'alm_control_bi')
LASER_TYPES = ('opto', 'alm_control_uni', 'alm_control_bi')     # sessions with the laser on at the tissue


def ensure_presets(config_path: Path | None = None) -> None:
    """Register the project's session presets from config.yaml if they aren't yet.

    Presets are project vocabulary (``expert_uniform`` …) and live in the config;
    loading an experiment registers them, but code paths that build data in
    memory (tests, synthetic cohorts) need this call.
    """
    if 'expert_uniform' in list_presets():
        return
    import yaml
    path = Path(config_path) if config_path else REPO_ROOT / 'config.yaml'
    if path.exists():
        register_presets_from_config(yaml.safe_load(path.read_text()))


def load_experiment_any(config_path: Path | None = None, snapshot_path: Path | None = None):
    """Load the experiment: the snapshot if it exists, else the CSV loader via config.

    ``snapshot_path`` defaults to the store ``<data root>/behaviour/snapshots/sound_cat_store``
    (``snapshot.default_output_path``; ``SC_DATA_ROOT`` overrides the data root), so a normal call
    needs no argument. Without a snapshot the CSVs are loaded and the trials whose sound was never
    sent are removed, as loading the snapshot does, so both paths give the same trials. Raises InputError,
    naming both places, if neither is on this machine.
    """
    config_path = Path(config_path) if config_path else REPO_ROOT / 'config.yaml'
    if snapshot_path is None:
        try:
            from sound_categorisation.data.snapshot import default_output_path
            snapshot_path = default_output_path(REPO_ROOT)
        except Exception:
            snapshot_path = None
    snapshot_path = Path(snapshot_path) if snapshot_path else None
    if snapshot_path and snapshot_path.exists():
        from sound_categorisation.data.snapshot import load_snapshot
        experiment, _ = load_snapshot(
            snapshot_path, config_path=config_path if config_path.exists() else None)
        print(f'loaded snapshot: {snapshot_path}')
        return experiment
    if not config_path.exists():
        raise InputError(f'no snapshot at {snapshot_path} and no config at {config_path}')
    from behav_utils.config import load_config
    config = load_config(str(config_path))
    if not Path(config.reader.data_dir).is_dir():
        raise InputError(f'no snapshot at {snapshot_path}, and no raw data at {config.reader.data_dir} either. Fetch the '
                         'snapshot (sc-fetch snapshot), or say where it is (--snapshot, or snapshot_path=...)')
    if snapshot_path is not None:
        warnings.warn(f'no snapshot at {snapshot_path}; loading the CSVs instead (silent trials are removed as when '
                      'loading the snapshot)', stacklevel=2)
    return _load_csv_as_exported(config)


def excluded_animals(config_path: Path | None = None) -> Dict[str, str]:
    """``custom.excluded_animals`` of ``config.yaml``: ``{animal_id: reason}``, the animals left out of every analysis
    (none when the block or the file is absent).

    Every analysis takes its animals through ``without_excluded``, which leaves these out and prints who and why
    (``select_animals``, so model identification, the noise floor, the range check and the networks;
    ``cohort_experiment``; the reports, hard predictions and the blocked-update test), and the thesis figures drop
    their rows from runs made before (``figures/common.py``). The lab CSV export and the daily tracker keep them: they
    describe the cohort, not an analysis.

    Raises:
        InputError: the block is not a mapping of animal ids to reasons.
    """
    import yaml
    path = Path(config_path) if config_path else REPO_ROOT / 'config.yaml'
    if not path.exists():
        return {}
    block = ((yaml.safe_load(path.read_text()) or {}).get('custom') or {}).get('excluded_animals') or {}
    if not isinstance(block, dict):
        raise InputError(f'custom.excluded_animals in {path} must map each animal id to its reason, '
                         f'e.g. {{SS12: no genotype recorded}}; got {type(block).__name__}')
    return {str(animal): str(reason) for animal, reason in block.items()}


def without_excluded(animals: Iterable[str], config_path: Path | None = None, what: str = 'animals') -> List[str]:
    """``animals``, in order, without those ``custom.excluded_animals`` leaves out (``excluded_animals``); a printed
    line names them, with the reason. ``what``: whose animals they are (a cohort's name), for that line."""
    excluded = excluded_animals(config_path)
    animals = [str(a) for a in animals]
    left_out = [a for a in animals if a in excluded]
    if left_out:
        print(f'[cohort] {what}: left out by config.yaml (custom.excluded_animals): '
              + ', '.join(f'{a} ({excluded[a]})' for a in left_out))
    return [a for a in animals if a not in excluded]


def cohort_experiment(cohort: str, config_path: Path | None = None, experiment=None, *,
                      keep_excluded: bool = False):
    """The experiment cut to one cohort of ``config.yaml``: the animals the cohort lists that the experiment
    holds, with its metadata and config (the animals themselves are shared, not copied). The animals
    ``custom.excluded_animals`` leaves out are left out too (``without_excluded``), unless ``keep_excluded``: the lab
    CSV export describes the cohort, so it keeps them.

    ``experiment`` defaults to ``load_experiment_any`` (the snapshot). Raises InputError for a cohort the
    config does not name.
    """
    from behav_utils.data import ExperimentData
    cfg = Path(config_path) if config_path else REPO_ROOT / 'config.yaml'
    cohorts = load_cohorts(cfg)
    if cohort not in cohorts:
        raise InputError(f'unknown cohort {cohort!r}; cohorts in config.yaml: {sorted(cohorts)}')
    animals = cohorts[cohort] if keep_excluded else without_excluded(cohorts[cohort], cfg, cohort)
    full = experiment if experiment is not None else load_experiment_any(config_path=cfg)
    return ExperimentData(animals={a: full.animals[a] for a in animals if a in full.animals},
                          metadata=dict(full.metadata), config=full.config)


def _load_csv_as_exported(config):
    """The CSV loader plus the clean-up loading the snapshot applies (``remove_silent_trials``)."""
    from sound_categorisation.data.snapshot import remove_silent_trials
    experiment = load_experiment(config)
    remove_silent_trials(experiment, config)
    return experiment


def gather_genotypes(experiment) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    """``({animal_id: genotype}, {genotype: [animal_id, ...]})`` from ``animal.metadata['genotype']``.

    Genotype comes from ``animal_metadata.json`` — the single source of truth.
    Missing -> 'unknown' (warned).
    """
    by_animal = {aid: str(a.metadata.get('genotype') or 'unknown').lower()
                 for aid, a in experiment.animals.items()}
    unknown = sorted(a for a, g in by_animal.items() if g in ('unknown', 'none', ''))
    if unknown:
        warnings.warn(f"{len(unknown)} animal(s) without genotype: {', '.join(unknown)}", stacklevel=2)
    groups: Dict[str, List[str]] = {}
    for aid, g in by_animal.items():
        groups.setdefault(g, []).append(aid)
    for g in groups:
        groups[g].sort()
    return by_animal, groups


def mouse_counts(sets: Dict[str, Iterable[str]], cohort_of: Dict[str, str], genotype_of: Dict[str, str],
                 cohorts: Sequence[str] = ()):
    """How many mice of each cohort and genotype each named set of mice holds: a long table with one row per set,
    cohort and genotype (columns ``set``, ``cohort``, ``genotype``, ``n``, ``animals``; ``animals`` the set's mice
    in that cell, sorted and space-separated).

    ``sets``: {name: animal ids}, in the order wanted (say the cohorts' mice, then each analysis's); ``cohort_of``
    and ``genotype_of``: animal -> cohort, animal -> genotype (``gather_genotypes``). A mouse with no cohort counts
    under 'other', one with no genotype under 'unknown'. Every (cohort, genotype) pair that any set holds gets a row
    in every set, with n = 0 where the set has none, so the table pivots to a full grid. Cohorts come in ``cohorts``
    order, then in the order ``cohort_of`` first names them, then 'other'; genotypes HET, WT, then any other."""
    import pandas as pd
    members = {name: sorted({str(a) for a in ids}) for name, ids in sets.items()}

    def cell(animal: str) -> Tuple[str, str]:
        return (str(cohort_of.get(animal, 'other')),
                str(genotype_of.get(animal) or 'unknown').lower())

    seen = {cell(a) for ids in members.values() for a in ids}
    cohort_order = list(dict.fromkeys([*cohorts, *map(str, cohort_of.values()), 'other']))
    genotype_order = [g for g in GENOTYPES[::-1] if g in {g for _, g in seen}]
    genotype_order += sorted({g for _, g in seen} - set(genotype_order))
    pairs = [(c, g) for c in cohort_order for g in genotype_order if (c, g) in seen]
    rows = []
    for name, ids in members.items():
        for c, g in pairs:
            animals = [a for a in ids if cell(a) == (c, g)]
            rows.append({'set': name, 'cohort': c, 'genotype': g, 'n': len(animals), 'animals': ' '.join(animals)})
    return pd.DataFrame(rows, columns=['set', 'cohort', 'genotype', 'n', 'animals'])


SITES = ('ppc', 'alm_uni', 'alm_bi')      # what the CLI, folders and tables call a condition's site


def split_site(site: str) -> Tuple[str, str | None]:
    """'ppc' -> ('ppc', None); 'alm_uni' -> ('alm', 'uni'); 'alm_bi' -> ('alm', 'bi'). The internal
    (design, sub-site) pair the session collectors and contrasts work with."""
    if site == 'ppc':
        return 'ppc', None
    if site in ('alm_uni', 'alm_bi'):
        return 'alm', site.split('_')[1]
    raise ValueError(f'unknown site {site!r}; one of {SITES}')


def site_label(design: str, site: str | None) -> str:
    """Inverse of split_site."""
    return design if design == 'ppc' else f'{design}_{site}'


def collect_sessions_ppc(animal, distribution: str) -> Dict[str, list]:
    """PPC design: ``{'opto': [...], 'masking': [...]}`` at one distribution."""
    return {
        'opto': select_sessions(animal, distribution=distribution, session_type='opto'),
        'masking': select_sessions(animal, distribution=distribution, session_type='masking'),
    }


def collect_sessions_alm(animal, distribution: str, site: str) -> Dict[str, list]:
    """ALM design: ``{'alm': [...], 'masking': [...], 'opto': [...]}``; ``site`` in SITE_TYPE."""
    return {
        'alm': select_sessions(animal, distribution=distribution, session_type=SITE_TYPE[site]),
        'masking': select_sessions(animal, distribution=distribution, session_type='masking'),
        'opto': select_sessions(animal, distribution=distribution, session_type='opto'),
    }


# ── model-identification records (real or synthetic) ───────────────────────
# One AnimalRecord shape for both sources, so the GS and SBI runners are identical downstream.
# Synthetic: cohort pickle -> per-session arrays -> SessionData, with ground truth populated.
# Real: the snapshot -> preset session selection per animal, truth None.
# Either way an animal is kept only with >= min_sessions selected sessions, and ``select_animals``
# returns a per-session table (kept and dropped animals alike) so a run can show which sessions
# each fit saw.

AnimalRecord = namedtuple('AnimalRecord',
                          ['animal_id', 'sessions', 'true_model', 'true_params'])


def _synthetic_records(cohort):
    with open(cohort_path(cohort), 'rb') as f:
        data = pickle.load(f)
    records = []
    for a in data['animals']:
        sessions = [
            session_from_arrays(
                s['stimuli'], s['choices'], s['categories'],
                animal_id=a['animal_id'], session_idx=i,
            )
            for i, s in enumerate(a['sessions'])
        ]
        records.append(AnimalRecord(
            a['animal_id'], sessions, a['true_model'], a['true_params'],
        ))
    return records


def model_id_sessions(animal, preset: str = 'model_id_uniform', **overrides) -> list:
    """The sessions the model fits use: those ``preset`` selects (``overrides`` change its fields, e.g.
    ``stage='...'``), their aborted trials dropped, as pool_arrays and to_stat_vector require: the rig writes the
    previous trial's lick on an aborted row, so one left in counts as a response. No-response trials stay (choice
    NaN). An animal with fewer than ``MODEL_ID_MIN_SESSIONS`` of them is not fitted."""
    # min_trials=0 keeps every session the preset chose
    return filter_trials(select_sessions(animal, preset, **overrides), trial_type='all', min_trials=0)


def _real_records(cohort, config_path=None, preset='model_id_uniform', experiment=None):
    cfg = Path(config_path) if config_path else REPO_ROOT / 'config.yaml'
    check_cohort(cohort, cfg)
    cohorts = load_cohorts(cfg)
    if experiment is None:
        experiment = load_experiment_any(config_path=cfg)      # the snapshot (cleaned trials), else CSV
    ensure_presets(cfg)
    if preset not in list_presets():
        raise InputError(f'unknown preset {preset!r}; presets: {sorted(list_presets())}')
    records = []
    for aid in without_excluded(cohorts[cohort], cfg, cohort):
        if aid not in experiment.animals:
            continue
        records.append(AnimalRecord(aid, model_id_sessions(experiment.get_animal(aid), preset), None, None))
    return records


def is_synthetic_cohort(cohort: str) -> bool:
    """A cohort is synthetic when its pickle exists under <data root>/synthetic_cohorts/."""
    return cohort_path(cohort).exists()


def check_cohort(cohort: str, config_path: Path | None = None) -> None:
    """Raise InputError unless ``cohort`` exists: in config.yaml, or as a synthetic cohort on disk. For a command that
    writes under a cohort's name without loading its animals (loading them checks the name)."""
    if is_synthetic_cohort(cohort):
        return
    cohorts = load_cohorts(Path(config_path) if config_path else REPO_ROOT / 'config.yaml')
    if cohort not in cohorts:
        synthetic = sorted(p.stem for p in cohort_path(cohort).parent.glob('*.pkl'))
        raise InputError(f'unknown cohort {cohort!r}; cohorts in config.yaml: {sorted(cohorts)}; '
                         f'synthetic cohorts on disk: {synthetic}')


def _session_rows(record, kept: bool, reason: str):
    rows = []
    for s in record.sessions:
        summ = s.summary()
        rows.append({'animal_id': record.animal_id, 'kept': kept, 'reason': reason,
                     'n_sessions': len(record.sessions), 'session_idx': summ.session_idx,
                     'date': summ.date, 'n_valid': summ.n_valid, 'accuracy': summ.accuracy,
                     'true_model': record.true_model})
    if not record.sessions:
        rows.append({'animal_id': record.animal_id, 'kept': kept, 'reason': reason, 'n_sessions': 0,
                     'session_idx': None, 'date': None, 'n_valid': 0, 'accuracy': float('nan'),
                     'true_model': record.true_model})
    return rows


def select_animals(cohort, config_path=None, preset='model_id_uniform', experiment=None,
                   min_sessions=MODEL_ID_MIN_SESSIONS):
    """``(records, table)`` for a cohort: the AnimalRecords with at least ``min_sessions``
    selected sessions, and a per-session DataFrame covering every animal (``kept`` says whether
    the animal is in ``records``; ``reason`` why not). Writers put the table next to the fits.

    ``cohort`` is either a synthetic cohort (``sc-make-synthetic-cohort``; truth populated) or a
    cohort name from ``config.yaml`` (real animals, without those ``custom.excluded_animals`` leaves out, which
    are in neither the records nor the table; sessions selected with ``preset``, their aborted
    trials dropped with ``filter_trials(trial_type='all')``; no-response trials stay, choice NaN).
    A name that is both raises.
    """
    import pandas as pd
    if is_synthetic_cohort(cohort):
        cfg = Path(config_path) if config_path else REPO_ROOT / 'config.yaml'
        if cfg.exists() and cohort in load_cohorts(cfg):
            raise InputError(f'{cohort!r} is both a synthetic cohort ({cohort_path(cohort)}) and a cohort in {cfg}: '
                             'rename the synthetic one, so that the real mice are not silently replaced')
        all_records = _synthetic_records(cohort)
    else:
        all_records = _real_records(cohort, config_path=config_path, preset=preset, experiment=experiment)
    kept, rows = [], []
    for r in all_records:
        ok = len(r.sessions) >= min_sessions
        reason = '' if ok else f'{len(r.sessions)} sessions < {min_sessions}'
        rows += _session_rows(r, ok, reason)
        if ok:
            kept.append(r)
    dropped = [r.animal_id for r in all_records if len(r.sessions) < min_sessions]
    if dropped:
        print(f'[cohort] {cohort}: {len(kept)}/{len(all_records)} animals kept; dropped (< {min_sessions} '
              f'sessions): {", ".join(f"{r.animal_id}({len(r.sessions)})" for r in all_records if r.animal_id in dropped)}')
    return kept, pd.DataFrame(rows)


def load_animals(cohort, config_path=None, preset='model_id_uniform', experiment=None,
                 min_sessions=MODEL_ID_MIN_SESSIONS):
    """One list of AnimalRecord for a cohort, whichever kind it is (see ``select_animals``)."""
    return select_animals(cohort, config_path=config_path, preset=preset, experiment=experiment,
                          min_sessions=min_sessions)[0]


def session_preset(name: str):
    """The session preset ``name`` as ``config.yaml`` states it: a behav_utils ``SessionFilter``, whose fields say
    what a session must be to be selected."""
    import yaml
    from behav_utils.data import preset_from_spec

    from sound_categorisation.data.paths import DEFAULT_CONFIG
    spec = ((yaml.safe_load(DEFAULT_CONFIG.read_text()) or {}).get('session_presets') or {}).get(name)
    if not isinstance(spec, dict):
        raise InputError(f'config.yaml has no session preset {name}')
    return preset_from_spec(name, spec)


def preset_min_accuracy(distribution: str) -> float:
    """min_accuracy of the model_id_<distribution> session preset (config.yaml): the accuracy
    every selected session of a model-identification run reaches."""
    acc = session_preset(f'model_id_{distribution}').min_accuracy
    if acc is None:
        raise ValueError(f'preset model_id_{distribution} has no min_accuracy')
    return float(acc)
