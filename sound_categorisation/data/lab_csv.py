"""
The lab's flat trial CSV: the experiment written as one, and one read back into an experiment.

The format is the one the lab shares between projects (the mouse file ``preprocessedV2_Data_mouse_*.csv``): one
row per trial, the 25 columns of ``LAB_COLUMNS`` in that order and nothing else. docs/lab_csv.md says where each
column comes from.

    from sound_categorisation.data.lab_csv import export_lab_csv, load_lab_csv
    export_lab_csv(experiment, 'sound_cat_all-mice.csv')     # this project's mice, as the lab shares them
    experiment = load_lab_csv('some_file.csv')                # any file in the format, ours or another project's

Writing keeps every trial the animal was given, aborts included, with ``choice`` and ``choice_cat_int`` empty on
them (the rig keeps the previous trial's lick on an aborted row). Sessions with light (laser, masking, ALM) are left
out unless asked for, because no column says that a trial had light. ``block`` is the session's number in the
animal's history, from 0, so it skips the sessions left out.

Reading uses behav_utils' table reader with ``config_lab_csv.yaml``. The file has no abort column, so a trial whose
Trial_Outcome is in the config's ``abort_outcomes`` is an abort. A jump in ``Trial`` means rows were taken out (the
silent trials, in this project's files), so the next trial gets no lag-1 history, as loading the snapshot gives it.
The file cannot say what kind of session a day was, so every session is read as 'regular', except on the days that
``config.yaml``'s ``session_types`` lists for this project's mice (their washout days, above all): those get their type
back, and a session preset selects the same sessions from the file as from the snapshot.
The columns this module computes are computed again on writing; File_ID, block, Cohort_ID, WN_Amp and
Trial_End_Time are kept as read (``TrialData.extra``) and written back unchanged, so a file read and written again
comes out the same.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Union

import numpy as np
import pandas as pd

from sound_categorisation.data.cohort import LASER_TYPES
from sound_categorisation.data.paths import DEFAULT_CONFIG, REPO_ROOT
from sound_categorisation.errors import InputError

__all__ = ['LAB_COLUMNS', 'LAB_CONFIG', 'LIGHT_TYPES', 'KEPT_AS_READ', 'has_light', 'choose_sessions', 'lab_table',
           'export_lab_csv', 'load_lab_csv', 'FileCheck', 'compare_with_file', 'import_lab_csv']

# The format's columns, in its order (the mouse file the lab shared, March 2025).
LAB_COLUMNS = (
    'Date', 'Participant_ID', 'Trial', 'Trial_End_Time', 'File_ID', 'choice', 'correct', 'Trial_Outcome',
    'No_response', 'Response_Latency', 'stim_type', 'Distribution', 'Stim_Dur', 'stim_relative', 'WN_Amp', 'Stage',
    'Protocol', 'Sound_Contingency', 'Datetime', 'block', 'Category', 'stim_relative_binned', 'Cohort_ID',
    'choice_cat_int', 'Stim_Dur_ms',
)
LAB_CONFIG = REPO_ROOT / 'config_lab_csv.yaml'
KEPT_AS_READ = ('Trial_End_Time', 'File_ID', 'WN_Amp', 'block', 'Cohort_ID')   # written back as read, if read
LIGHT_TYPES = (*LASER_TYPES, 'masking')       # session types with light: the laser at the tissue, or the LED alone
N_BINS = 8                                    # stim_relative_binned: centres of 8 bins 0.25 wide on [-1, 1]
NO_RESPONSE_OUTCOME = 'Abort'                 # the rig's label for no lick in the response window
_OUTCOME_LABELS = {0: 'Incorrect', 1: 'Correct', 2: NO_RESPONSE_OUTCOME, 3: NO_RESPONSE_OUTCOME, 4: ''}
_EMPTY = ('', 'nan', 'none', '<na>', 'nat')


# ── which sessions ───────────────────────────────────────────────────────────

def has_light(session) -> bool:
    """Whether the session had light on any trial: a laser or masking session type, or a trial with the Zapit flag."""
    return session.session_type in LIGHT_TYPES or bool(np.any(np.asarray(session.trials.opto_on, dtype=bool)))


def choose_sessions(experiment, preset: str | None = None, include_light: bool = False) -> Dict[str, List]:
    """
    The sessions to write, ``{animal_id: [session, ...]}`` in chronological order: each animal's sessions, or the
    ones ``preset`` selects (``select_sessions``), without the sessions with light unless ``include_light``.
    Animals left with no session are left out.
    """
    from behav_utils.data import select_sessions

    out = {}
    for animal_id in sorted(experiment.animals):
        animal = experiment.animals[animal_id]
        sessions = select_sessions(animal, preset) if preset else list(animal.sessions)
        sessions = [s for s in sessions if s.n_trials > 0 and (include_light or not has_light(s))]
        if sessions:
            out[animal_id] = sessions
    return out


# ── writing ──────────────────────────────────────────────────────────────────

def _text(value) -> str:
    return '' if value is None or str(value).strip().lower() in _EMPTY else str(value)


def _seconds(value) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return np.nan
    return out if np.isfinite(out) else np.nan


def _timespan(seconds: float) -> str:
    """Seconds as the rig (.NET TimeSpan) writes them: ``00:00:00.1500000``; '' for none."""
    if not np.isfinite(seconds):
        return ''
    ticks = int(round(seconds * 10_000_000))
    hours, ticks = divmod(ticks, 3600 * 10_000_000)
    minutes, ticks = divmod(ticks, 60 * 10_000_000)
    whole, ticks = divmod(ticks, 10_000_000)
    return f'{hours:02d}:{minutes:02d}:{whole:02d}' + (f'.{ticks:07d}' if ticks else '')


def _binned(stimulus: np.ndarray) -> np.ndarray:
    edges = np.linspace(-1.0, 1.0, N_BINS + 1)
    index = np.clip(np.digitize(stimulus, edges) - 1, 0, N_BINS - 1)
    out = (edges[:-1] + edges[1:])[index] / 2
    return np.where(np.isfinite(stimulus), out, np.nan)


def _side_of_b(config_path: Union[str, Path]) -> Dict[str, int]:
    """For each sound contingency, the lick side (0 left, 1 right) that means category B, from config.yaml's
    contingency rules (the rig's ``First_Lick`` to category)."""
    from behav_utils.config import load_config

    rules = load_config(str(config_path)).task.choice_mapping.contingency_rules
    out = {}
    for contingency, rule in rules.items():
        sides = {str(raw).lower(): int(cat) for raw, cat in rule.items()}
        if sides.get('right') == 1 and sides.get('left') == 0:
            out[contingency] = 1
        elif sides.get('left') == 1 and sides.get('right') == 0:
            out[contingency] = 0
    return out


def _cohort_of(cohorts: Mapping[str, Sequence[str]] | None) -> Dict[str, str]:
    """Each animal's cohort: the first cohort of config.yaml that lists it."""
    out: Dict[str, str] = {}
    for name, animals in (cohorts or {}).items():
        for animal in animals:
            out.setdefault(str(animal), name)
    return out


def _as_read(trials, name: str, n: int):
    values = (trials.extra or {}).get(name)
    return None if values is None or len(values) != n else np.asarray(values)


def _file_ids(session) -> np.ndarray:
    """File_ID per trial: as read, else the session's folder (a session can span several Trial_Summary files)."""
    n = session.trials.n_trials
    read = _as_read(session.trials, 'File_ID', n)
    return np.full(n, _text(session.source), dtype=object) if read is None else read


def _session_rows(animal_id: str, session, cohort: str, side_of_b: Mapping[str, int],
                  rig_names: Mapping[str, str]) -> pd.DataFrame:
    """One session's rows, in the format's columns."""
    t = session.trials
    n = t.n_trials
    meta = session.metadata
    abort = np.asarray(t.abort, dtype=bool)
    stimulus = np.asarray(t.stimulus, dtype=float)
    category_choice = np.where(abort, np.nan, np.asarray(t.choice, dtype=float))

    contingency = _text(meta.get('sound_contingency'))
    if contingency not in side_of_b:
        raise InputError(f'{animal_id} {session.session_id}: sound contingency {contingency!r} is not in the '
                         f'contingency rules of config.yaml ({sorted(side_of_b)}); cannot write the lick side')
    side = category_choice if side_of_b[contingency] == 1 else 1 - category_choice

    recorded = np.asarray(getattr(t, 'outcome_recorded', []))
    if len(recorded) == n:
        outcome = np.array([_text(v) for v in recorded], dtype=object)
    else:
        outcome = np.array([_OUTCOME_LABELS.get(int(c), '') for c in t.outcome], dtype=object)

    distribution = np.asarray(t.distribution) if len(t.distribution) == n else np.full(n, session.distribution)
    distribution = np.array([rig_names.get(_text(d), _text(d)) for d in distribution], dtype=object)

    duration = _seconds(meta.get('sound_duration'))
    block = _as_read(t, 'block', n)
    cohort_read = _as_read(t, 'Cohort_ID', n)
    end_time = _as_read(t, 'Trial_End_Time', n)
    wn_amp = _as_read(t, 'WN_Amp', n)

    return pd.DataFrame({
        'Date': f'{session.date:%Y/%m/%d}',
        'Participant_ID': animal_id,
        'Trial': np.asarray(t.trial_number, dtype=np.int64),
        'Trial_End_Time': np.full(n, np.nan) if end_time is None else pd.to_numeric(end_time, errors='coerce'),
        'File_ID': _file_ids(session),
        'choice': side,
        'correct': np.asarray(t.correct, dtype=float),
        'Trial_Outcome': outcome,
        'No_response': (outcome == NO_RESPONSE_OUTCOME) | (~abort & np.isnan(category_choice)),
        'Response_Latency': np.asarray(t.reaction_time, dtype=float),
        'stim_type': _text(meta.get('stim_type')),
        'Distribution': distribution,
        'Stim_Dur': _timespan(duration),
        'stim_relative': stimulus,
        'WN_Amp': np.full(n, np.nan) if wn_amp is None else pd.to_numeric(wn_amp, errors='coerce'),
        'Stage': _text(meta.get('stage')),
        'Protocol': _text(meta.get('protocol')),
        'Sound_Contingency': contingency,
        'Datetime': f'{session.date:%Y-%m-%d} 00:00:00',
        'block': pd.array(np.full(n, session.session_idx) if block is None else pd.to_numeric(block, errors='coerce'),
                          dtype='Int64'),
        'Category': np.where(np.isnan(stimulus), '', np.where(stimulus > 0, 'Higher', 'Lower')),
        'stim_relative_binned': _binned(stimulus),
        'Cohort_ID': np.full(n, cohort) if cohort_read is None else cohort_read,
        'choice_cat_int': pd.array(category_choice, dtype='Float64').astype('Int64'),
        'Stim_Dur_ms': duration * 1000.0,
    }, columns=list(LAB_COLUMNS))


def lab_table(sessions: Mapping[str, Sequence], cohorts: Mapping[str, Sequence[str]] | None = None,
              config_path: Union[str, Path, None] = None) -> pd.DataFrame:
    """
    The sessions as the lab's table: one row per trial, ``LAB_COLUMNS`` in order, animals sorted, sessions and
    trials in order.

    Args:
        sessions: ``{animal_id: [session, ...]}`` (``choose_sessions``).
        cohorts: ``{cohort: [animal_id, ...]}`` for ``Cohort_ID`` (``load_cohorts(config.yaml)``); an animal takes
            the first cohort that lists it. Ignored where the trials carry a Cohort_ID as read.
        config_path: The project config, for its contingency rules; default config.yaml.

    Returns:
        The table.
    """
    from behav_utils.config import load_config

    side_of_b = _side_of_b(config_path or DEFAULT_CONFIG)
    mapping = load_config(str(LAB_CONFIG)).columns['distribution'].mapping or {}
    rig_names = {ours: rig for rig, ours in mapping.items()}
    cohort_of = _cohort_of(cohorts)
    frames = [_session_rows(animal_id, s, cohort_of.get(animal_id, ''), side_of_b, rig_names)
              for animal_id in sorted(sessions) for s in sessions[animal_id]]
    if not frames:
        return pd.DataFrame(columns=list(LAB_COLUMNS))
    return pd.concat(frames, ignore_index=True)


def export_lab_csv(experiment, path: Union[str, Path], *, cohorts: Mapping[str, Sequence[str]] | None = None,
                   preset: str | None = None, include_light: bool = False,
                   config_path: Union[str, Path, None] = None) -> pd.DataFrame:
    """
    Write the experiment as the lab's CSV (``choose_sessions``, then ``lab_table``) and return the table.

    Args:
        experiment: The experiment (the snapshot, ``load_experiment_any``; cut it to a cohort first with
            ``cohort_experiment``).
        path: The CSV to write (its folder is made).
        cohorts: For ``Cohort_ID``; see ``lab_table``.
        preset: A session preset to select with; None for every session.
        include_light: Keep the sessions with light (they are not marked in the file).
        config_path: The project config; default config.yaml.

    Returns:
        The table written.
    """
    table = lab_table(choose_sessions(experiment, preset, include_light), cohorts, config_path)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


# ── reading ──────────────────────────────────────────────────────────────────

def _lab_settings(config_path: Path) -> dict:
    import yaml
    raw = yaml.safe_load(Path(config_path).read_text()) or {}
    return dict((raw.get('custom') or {}).get('lab_csv') or {})


def _break_at_gaps(experiment) -> int:
    """Give no lag-1 history to each trial whose predecessor (the latest earlier non-abort trial) is not the row
    numbered just before the rows between them: rows were taken out there. Returns how many trials lost it."""
    from sound_categorisation.data.snapshot import break_history

    total = 0
    for animal in experiment.animals.values():
        for session in animal.sessions:
            t = session.trials
            numbers = np.asarray(t.trial_number, dtype=np.int64)
            gap_before = np.r_[False, np.diff(numbers) != 1]          # rows missing just before this row
            lose = np.zeros(t.n_trials, dtype=bool)
            gap_since_prev = False
            for i in range(t.n_trials):
                gap_since_prev = gap_since_prev or gap_before[i]
                if t.abort[i]:
                    continue
                lose[i] = gap_since_prev and bool(t.prev_has_prev[i])
                gap_since_prev = False
            break_history(t, lose)
            total += int(lose.sum())
    return total


def load_lab_csv(path: Union[str, Path], config_path: Union[str, Path, None] = None, strict: bool = True,
                 gaps_break_history: bool = True):
    """
    Read a CSV in the lab's format into an ExperimentData, with behav_utils' table reader and
    ``config_lab_csv.yaml``.

    Args:
        path: The CSV.
        config_path: The lab-format config; default ``config_lab_csv.yaml``.
        strict: Raise on a session that does not load (the default); False skips it with a warning.
        gaps_break_history: A trial after a jump in ``Trial`` gets no lag-1 history (rows were taken out there).

    Returns:
        The experiment: sessions are one Participant_ID and File_ID each, distributions are Uniform, Hard-A and
        Hard-B, and every session is 'regular' (the format has no column for light or for the kind of session),
        except on the days config.yaml's ``session_types`` lists for this project's mice.

    Raises:
        InputError: there is no such file, a needed column is missing, or a date does not start with the year.
    """
    from behav_utils.config import load_config
    from behav_utils.data import load_experiment, table_reader

    if not Path(path).is_file():
        raise InputError(f'no file {path}')
    config_path = Path(config_path) if config_path else LAB_CONFIG
    config = load_config(str(config_path))
    config.session_types = {**load_config(str(DEFAULT_CONFIG)).session_types, **config.session_types}
    keys = (config.reader.animal_column, config.reader.session_column, config.reader.date_column)
    table = pd.read_csv(path, dtype={keys[0]: str, keys[1]: str}, low_memory=False)
    required = [*keys, *(m.csv_name for m in config.columns.values() if not m.optional and m.csv_name != '_abort')]
    missing = [c for c in required if c not in table.columns]
    if missing:
        raise InputError(f'{path}: not in the lab format; missing column(s) {missing}')
    dates = table[keys[2]].astype(str)
    odd = dates[~dates.str.match(r'\d{4}[/-]\d{1,2}[/-]\d{1,2}')]
    if len(odd):                    # 02/01/2025 would be read as 1 February, and the sessions' order would be wrong
        raise InputError(f'{path}: {keys[2]} holds {odd.iloc[0]!r}, not YYYY/MM/DD. Excel rewrites the dates when it '
                         'saves a CSV: use the original file')
    table['_abort'] = table['Trial_Outcome'].isin(_lab_settings(config_path).get('abort_outcomes', []))
    experiment = load_experiment(config, reader=table_reader(table, animal=keys[0], session=keys[1], date=keys[2]),
                                 strict=strict)
    if gaps_break_history:
        experiment.metadata['lab_csv_history_breaks'] = _break_at_gaps(experiment)
    return experiment


# ── checking a written file ──────────────────────────────────────────────────

@dataclass(frozen=True)
class FileCheck:
    """
    What ``compare_with_file`` found.

    Attributes:
        problems: What differs between the file read back and the sessions it was written from; empty when nothing
            does.
        bridged: Trials that read back with no lag-1 history where the sessions bridge to the trial before: the
            trial after a removed silent abort. Expected: the file cannot say that the removed row was an abort.
    """
    problems: List[str]
    bridged: int


def _bridged_over_gap(trials) -> np.ndarray:
    """The non-abort trials whose history bridges a jump in trial numbers: the rows between them and their
    predecessor (the latest earlier non-abort trial) were taken out, and the trial still has that predecessor."""
    numbers = np.asarray(trials.trial_number, dtype=np.int64)
    abort = np.asarray(trials.abort, dtype=bool)
    has_prev = np.asarray(trials.prev_has_prev, dtype=bool)
    out = np.zeros(trials.n_trials, dtype=bool)
    last = -1
    for i in np.flatnonzero(~abort):
        out[i] = last >= 0 and has_prev[i] and numbers[i] - numbers[last] != i - last
        last = i
    return out


def compare_with_file(sessions: Mapping[str, Sequence], path: Union[str, Path], table: pd.DataFrame | None = None,
                      config_path: Union[str, Path, None] = None) -> FileCheck:
    """
    Read the written file back and compare it with the sessions it was written from: the trials, aborts,
    choices and scores on responded trials, distributions and lag-1 history, then the file written again
    from what was read.

    One difference is expected and counted, not listed: a trial right after a removed silent abort. The sessions
    bridge its history to the trial before the abort (an abort is no one's predecessor); the file shows only a
    jump in ``Trial``, so reading it gives the trial no history.

    Returns:
        A ``FileCheck``: what differs, and how many trials read back unbridged.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='.*no-response.*')     # the early stages ask for no response
        read = load_lab_csv(path)
    problems: List[str] = []
    bridged = 0
    found = {}
    for animal_id, animal in read.animals.items():
        for s in animal.sessions:
            found[(animal_id, s.source_id)] = s
    side = ('stimulus', 'abort', 'distribution', 'reaction_time')
    scores = ('choice', 'correct')
    history = ('prev_has_prev', 'prev_stimulus', 'prev_choice', 'prev_correct')
    for animal_id, animal_sessions in sessions.items():
        for s in animal_sessions:
            r = found.get((animal_id, _text(_file_ids(s)[0])))
            if r is None:
                problems.append(f'{animal_id} {s.session_id}: not found in the file')
                continue
            a, b = s.trials, r.trials
            if a.n_trials != b.n_trials or not np.array_equal(a.trial_number, b.trial_number):
                problems.append(f'{animal_id} {s.session_id}: trials differ ({a.n_trials} written, {b.n_trials} read)')
                continue
            if s.date != r.date:
                problems.append(f'{animal_id} {s.session_id}: date {s.date} read as {r.date}')
            for name in side:
                x, y = np.asarray(getattr(a, name)), np.asarray(getattr(b, name))
                same = np.array_equal(x, y) if x.dtype.kind in 'OUSb' else np.allclose(x, y, equal_nan=True)
                if not same:
                    problems.append(f'{animal_id} {s.session_id}: {name} differs')
            responded = ~np.asarray(a.abort, dtype=bool)
            unbridged = _bridged_over_gap(a) & ~np.asarray(b.prev_has_prev, dtype=bool)
            bridged += int(unbridged.sum())
            for names, keep in ((scores, responded), (history, responded & ~unbridged)):
                for name in names:
                    x = np.asarray(getattr(a, name), dtype=float)[keep]
                    y = np.asarray(getattr(b, name), dtype=float)[keep]
                    if not np.allclose(x, y, equal_nan=True):
                        problems.append(f'{animal_id} {s.session_id}: {name} differs on '
                                        f'{int(np.sum(~np.isclose(x, y, equal_nan=True)))} responded trial(s)')
    if table is not None:
        again = lab_table(choose_sessions(read, include_light=True), config_path=config_path)
        if table.to_csv(index=False) != again.to_csv(index=False):
            problems.append('the file read and written again is not the same file')
    return FileCheck(problems, bridged)


# ── a store from a file ──────────────────────────────────────────────────────

def import_lab_csv(path: Union[str, Path], output: Union[str, Path], overwrite: bool = False,
                   verbose: bool = True) -> Path:
    """
    Read a lab-format CSV and save it as a snapshot store that ``load_snapshot`` and
    ``load_experiment_any(snapshot_path=...)`` read. The store records the CSV as its data source and skips the
    config.yaml check (it was not loaded through config.yaml). Refuses an existing ``output`` unless
    ``overwrite``.
    """
    from sound_categorisation.data.snapshot import snapshot_metadata

    path, output = Path(path), Path(output)
    if output.exists() and not overwrite:
        raise InputError(f'{output} exists; pass overwrite=True (--overwrite) to replace it')
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='.*no-response.*')
        experiment = load_lab_csv(path)
    experiment.metadata.update(snapshot_metadata(experiment, LAB_CONFIG, data_dir=str(path.resolve()),
                                                 check_config=False))
    experiment.metadata['source_format'] = 'lab_csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    experiment.save(output, overwrite=overwrite)
    if verbose:
        meta = experiment.metadata
        print(f'Store from {path.name}: {meta["n_animals"]} animals, {meta["n_sessions_total"]} sessions, '
              f'{meta["n_trials_total"]} trials -> {output}')
    return output
