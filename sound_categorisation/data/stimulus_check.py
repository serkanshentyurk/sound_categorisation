"""
Was each trial's sound actually sent? Read from a rig session's own Bonsai logs.

Specific to this rig's Bonsai output. Each run writes, next to its trial table (``Trial_Summary*.csv``), an
epoch log (``Trial_Epochs*.csv``: ``Epoch``, ``Time``) and an event log (``Long_Form_Timestamps*.csv``:
``Label``, ``Data``, ``Time``). Every trial starts with the ``Sound`` epoch, and the workflow logs a ``Sound``
event each time it triggers the sound card. A trial whose span holds no such event had no sound sent: in
Asym_Left / Asym_Right sessions run before 5 Oct 2026 this happened on about 6 % of trials (all on the hard
side), and the trial's row then carries the previous trial's ``Stim_Relative``.

Self-contained (numpy and pandas only), so the file can be copied and used on its own. One session folder:

    python stimulus_check.py <session_folder>                 # prints each run's silent trials
    python stimulus_check.py <session_folder> --out silent.csv

or, from Python, a loop over your own animals and sessions:

    from pathlib import Path
    import pandas as pd
    from stimulus_check import find_silent_trials

    raw = Path('<your raw data folder>')                       # holds <animal>/<protocol>_<animal>_<Y>_<M>_<D>/
    sessions = sorted({f.parent for f in raw.glob('*/*/Trial_Summary*.csv')})
    trials = pd.concat([find_silent_trials(s) for s in sessions], ignore_index=True)
    silent = trials[~trials['sound_sent'].fillna(True)]       # NA (cannot tell) is not counted as silent
    print(silent.groupby('session').size())

Files named differently: pass the start of each name (``summary=``, ``epochs=``, ``events=``; ``--summary``,
``--epochs``, ``--events`` on the command line). One trial table:

    df = pd.read_csv(path_to_trial_summary)
    df['sound_sent'] = check_stimulus_delivery(path_to_trial_summary)
"""

from __future__ import annotations

import argparse
import re
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

__all__ = ['check_stimulus_delivery', 'find_silent_trials']

SUMMARY_PREFIX = 'Trial_Summary'
EPOCHS_PREFIX = 'Trial_Epochs'
EVENTS_PREFIX = 'Long_Form_Timestamps'
TRIAL_START = 'Sound'               # epoch that starts every trial
SOUND_EVENT = 'Sound'               # event logged when the sound card is triggered
TRIAL_END_COLUMN = 'Trial_End_Time'
MAX_STAMP_GAP_S = 5.0               # one run's files can be stamped a second or two apart
TOLERANCE_S = 0.002                 # an event may be logged this long before its trial's start epoch

_STAMP = re.compile(r'(\d{4}-\d{2}-\d{2}T\d{2}_\d{2}_\d{2})')


def _stamp(path: Path) -> datetime | None:
    m = _STAMP.search(path.name)
    return datetime.strptime(m.group(1), '%Y-%m-%dT%H_%M_%S') if m else None


def _sibling(trial_summary: Path, pattern: str) -> Path | None:
    """The file matching ``pattern`` in the same folder from the same run: the closest file-name stamp
    within MAX_STAMP_GAP_S (a folder can hold several runs, e.g. after a restart)."""
    candidates = sorted(trial_summary.parent.glob(pattern))
    t0 = _stamp(trial_summary)
    if not candidates:
        return None
    if t0 is None:
        return candidates[0] if len(candidates) == 1 else None
    timed = [(abs((s - t0).total_seconds()), c) for c in candidates if (s := _stamp(c)) is not None]
    if not timed:
        return None
    gap, best = min(timed, key=lambda x: x[0])
    return best if gap <= MAX_STAMP_GAP_S else None


def _read_log(path: Path | None, needed: tuple) -> pd.DataFrame | None:
    """A log with numeric ``Time``, or None if absent, empty or unreadable. Logs of runs that ended with
    Bonsai being killed stop mid-line; malformed lines are skipped."""
    if path is None:
        return None
    try:
        df = pd.read_csv(path, on_bad_lines='skip', low_memory=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, OSError):
        return None
    if not set(needed) <= set(df.columns):
        return None
    df = df.assign(Time=pd.to_numeric(df['Time'], errors='coerce'))
    return df[df['Time'].notna()]


def check_stimulus_delivery(trial_summary_csv: Union[str, Path],
                            trial_summary: pd.DataFrame | None = None,
                            epochs: str = EPOCHS_PREFIX,
                            events: str = EVENTS_PREFIX) -> pd.Series:
    """
    Whether each trial of one run had its sound sent.

    Row ``k`` of the trial table is the ``k``-th ``Sound`` epoch; the trial spans from that epoch to the next
    one (the last row: to its ``Trial_End_Time``).

    Args:
        trial_summary_csv: The run's ``Trial_Summary*.csv``; its folder is searched for the run's logs.
        trial_summary:     That table already read, so the result lines up with exactly those rows
                           (read with ``pd.read_csv`` if omitted).
        epochs:            How the epoch log's file name starts (``Epoch``, ``Time`` columns).
        events:            How the event log's file name starts (``Label``, ``Data``, ``Time`` columns).

    Returns:
        A nullable-boolean Series on the table's index, named ``stimulus_delivered``:
            True   a ``Sound`` event was logged during the trial;
            False  the logs cover the whole trial and hold none: no sound was sent;
            <NA>   cannot tell: a log is missing, a log ends before the trial does (killed runs lose the end
                   of every file), the stage does not start trials with ``Sound``, or the rows cannot be
                   lined up with the epochs.
    """
    path = Path(trial_summary_csv)
    if trial_summary is None:
        trial_summary = pd.read_csv(path, low_memory=False)
    n = len(trial_summary)
    out = pd.Series(pd.array([pd.NA] * n, dtype='boolean'), index=trial_summary.index, name='stimulus_delivered')
    if n == 0:
        return out

    epochs = _read_log(_sibling(path, f'{epochs}*.csv'), ('Epoch', 'Time'))
    events = _read_log(_sibling(path, f'{events}*.csv'), ('Label', 'Time'))
    if epochs is None or events is None:
        return out

    # Logs only ever lose their end, each file at a different point, so extra starts after the last row are
    # trials whose rows were lost and rows after the last start are trials whose epochs were lost; neither
    # shifts the alignment. A shift anywhere else shows up in the end-time check below.
    starts = epochs.loc[epochs['Epoch'] == TRIAL_START, 'Time'].to_numpy(dtype=float)
    if len(starts) == 0:
        return out

    end_time = np.full(n, np.nan)
    if TRIAL_END_COLUMN in trial_summary.columns:
        end_time = pd.to_numeric(trial_summary[TRIAL_END_COLUMN], errors='coerce').to_numpy(dtype=float)
        k = min(n, len(starts))
        nxt = np.append(starts[1:], np.inf)[:k]          # the next trial's start, or inf for the last one
        ok = np.isnan(end_time[:k]) | ((starts[:k] <= end_time[:k] + TOLERANCE_S)
                                       & (end_time[:k] <= nxt + TOLERANCE_S))
        if not ok.all():
            warnings.warn(f'{path.name}: trial end times do not fall between consecutive trial starts; '
                          f'cannot line the rows up with the epochs', stacklevel=2)
            return out

    sounds = np.sort(events.loc[events['Label'] == SOUND_EVENT, 'Time'].to_numpy(dtype=float))
    covered_until = min(epochs['Time'].max(), events['Time'].max())

    values = [pd.NA] * n
    for k in range(min(n, len(starts))):
        start = starts[k]
        end = starts[k + 1] if k + 1 < len(starts) else end_time[k]
        if np.isnan(end):
            continue
        lo, hi = np.searchsorted(sounds, [start - TOLERANCE_S, end])
        if hi > lo:
            values[k] = True
        elif end <= covered_until:
            values[k] = False
    out[:] = pd.array(values, dtype='boolean')
    return out


def _prefixes(folder: Path) -> list[str]:
    """How the CSV files in ``folder`` are named, without their stamps: what a wrong prefix could have been."""
    return sorted({_STAMP.split(f.stem)[0] or f.stem for f in folder.glob('*.csv')})


def find_silent_trials(session_folder: Union[str, Path],
                       summary: str = SUMMARY_PREFIX,
                       epochs: str = EPOCHS_PREFIX,
                       events: str = EVENTS_PREFIX) -> pd.DataFrame:
    """
    Every trial of every run in one session folder, with whether its sound was sent.

    Each trial table (``<summary>*.csv``) is checked against its own run's logs (``<epochs>*.csv``,
    ``<events>*.csv``), matched by the stamp in the file names, so a folder holding several runs (a restart, or
    two sessions on one day) is handled. Empty trial tables (a run stopped before its first trial) are skipped.

    Args:
        session_folder: The session's folder, e.g. ``.../SS16/SOUND_CAT_SS16_2026_5_23``.
        summary:        How the trial tables' file names start.
        epochs:         How the epoch logs' file names start.
        events:         How the event logs' file names start.

    Returns:
        One row per row of every trial table, in file order: ``session`` (the folder's name), ``file``, ``row``
        (0-based position in the file), ``Trial_Number`` and ``Stim_Relative`` (NA if the table has no such
        column), and ``sound_sent``: True (sent), False (no sound was sent: a silent trial), or NA (cannot
        tell; see ``check_stimulus_delivery``). A run whose logs are missing warns and comes out all NA.

    Raises:
        FileNotFoundError: The folder does not exist, or holds no ``<summary>*.csv`` (the message lists how
                           the CSV files there are named).
    """
    folder = Path(session_folder)
    if not folder.is_dir():
        raise FileNotFoundError(f'{folder}: no such folder')
    tables = sorted(folder.glob(f'{summary}*.csv'))
    if not tables:
        raise FileNotFoundError(f'{folder}: no {summary}*.csv. The CSV files there start with: '
                                f'{", ".join(_prefixes(folder)) or "(none)"}')
    columns = ['session', 'file', 'row', 'Trial_Number', 'Stim_Relative', 'sound_sent']
    parts = []
    for path in tables:
        try:
            df = pd.read_csv(path, low_memory=False)
        except pd.errors.EmptyDataError:
            continue
        if df.empty:
            continue
        for prefix in (epochs, events):
            if _sibling(path, f'{prefix}*.csv') is None:
                warnings.warn(f'{folder.name}/{path.name}: no {prefix}*.csv from the same run; '
                              f'its trials cannot be checked', stacklevel=2)
        sent = check_stimulus_delivery(path, df, epochs=epochs, events=events)
        n = len(df)
        trial_number = pd.Series(pd.NA, index=df.index, dtype='Int64')
        if 'Trial_Number' in df.columns:
            trial_number = pd.to_numeric(df['Trial_Number'], errors='coerce').round().astype('Int64')
        stimulus = pd.Series(np.nan, index=df.index)
        if 'Stim_Relative' in df.columns:
            stimulus = pd.to_numeric(df['Stim_Relative'], errors='coerce')
        parts.append(pd.DataFrame({'session': folder.name, 'file': path.name, 'row': np.arange(n),
                                   'Trial_Number': trial_number.array, 'Stim_Relative': stimulus.to_numpy(float),
                                   'sound_sent': sent.array}))
    if not parts:
        return pd.DataFrame({c: pd.Series(dtype=t) for c, t in zip(
            columns, ['object', 'object', 'int64', 'Int64', 'float64', 'boolean'])})
    return pd.concat(parts, ignore_index=True)[columns]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='List the trials of one session folder whose sound was never sent (Bonsai logs).')
    parser.add_argument('session_folder', type=Path)
    parser.add_argument('--summary', default=SUMMARY_PREFIX, help='how the trial tables\' names start')
    parser.add_argument('--epochs', default=EPOCHS_PREFIX, help='how the epoch logs\' names start')
    parser.add_argument('--events', default=EVENTS_PREFIX, help='how the event logs\' names start')
    parser.add_argument('--out', type=Path, help='write the silent trials to this CSV')
    args = parser.parse_args(argv)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            trials = find_silent_trials(args.session_folder, args.summary, args.epochs, args.events)
    except FileNotFoundError as e:
        parser.exit(2, f'{parser.prog}: error: {e}\n')
    silent = trials[~trials['sound_sent'].fillna(True)]
    print(args.session_folder.name)
    for w in caught:
        print(f'  warning: {w.message}')
    for name, run in trials.groupby('file', sort=False):
        bad = run[~run['sound_sent'].fillna(True)]
        print(f'  {name}: {len(run)} trials, {len(bad)} silent, {int(run["sound_sent"].isna().sum())} cannot tell')
        if len(bad):
            print('    silent Trial_Number: ' + ' '.join(str(v) for v in bad['Trial_Number']))
    if args.out is not None:
        silent.to_csv(args.out, index=False)
        print(f'  {len(silent)} silent trials written to {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
