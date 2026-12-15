"""data/stimulus_check + snapshot: finding trials whose sound was never sent, listing them per session folder
(also as a script on its own), keeping the check in the snapshot store and removing those trials when it is loaded.

Driven by small synthetic Bonsai runs in tmp_path (a trial table, an epoch log and an event log per run): silent
trials, logs cut off at the end (killed runs), file stamps a second apart, two runs in one folder (a restart), a
misaligned table, files named differently.
"""
import shutil
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
import yaml
from behav_utils.config import load_config
from behav_utils.data import load_experiment
from sound_categorisation.data import stimulus_check
from sound_categorisation.data.snapshot import (
    SNAPSHOT_FORMAT_VERSION,
    export_snapshot,
    load_snapshot,
    remove_silent_trials,
)
from sound_categorisation.data.stimulus_check import check_stimulus_delivery, find_silent_trials, main

STAMP = '2026-05-23T10_12_44'
SESSION = ('A1', 'SOUND_CAT_A1_2026_5_23')


def _write_run(folder, stamp=STAMP, n=8, silent=(), abort=(), t0=100.0, stim_offset=0.0, summary_stamp=None,
               events_until=None, extra_starts=0, end_times=None):
    """One run: trial k starts at t0 + 5k, ends 4 s later, then its inter-trial interval (an epoch at the end
    and a lick 0.5 s into it). `silent` trials get no Sound event; `events_until` cuts the event log off."""
    folder.mkdir(parents=True, exist_ok=True)
    starts = t0 + 5.0 * np.arange(n + extra_starts)
    ends = starts[:n] + 4.0 if end_times is None else np.asarray(end_times, dtype=float)
    pd.DataFrame({'Trial_Number': range(1, n + 1), 'Stim_Relative': np.linspace(-0.9, 0.9, n) + stim_offset,
                  'Choice': np.tile([0, 1], n)[:n], 'Abort_Trial': [k in abort for k in range(n)],
                  'Trial_End_Time': ends}).to_csv(folder / f'Trial_Summary{summary_stamp or stamp}.csv', index=False)
    epochs = ([('Sound', t) for t in starts] + [('Go_Cue', t + 0.3) for t in starts]
              + [('Response_Window', t + 0.6) for t in starts] + [('Inter_Trial_Interval', t + 4.0) for t in starts])
    pd.DataFrame(epochs, columns=['Epoch', 'Time']).sort_values('Time').to_csv(
        folder / f'Trial_Epochs{stamp}.csv', index=False)
    events = [('Sound', 0.0, t0 - 2.0)]                                       # value logged at start-up
    events += [('Sound', 0.5, t + 0.005) for k, t in enumerate(starts) if k not in silent]
    events += [('Lick', 1.0, t + 1.0) for t in starts] + [('Lick', 1.0, t + 4.5) for t in starts]
    ev = pd.DataFrame(events, columns=['Label', 'Data', 'Time']).sort_values('Time')
    if events_until is not None:
        ev = ev[ev.Time <= events_until]
    ev.to_csv(folder / f'Long_Form_Timestamps{stamp}.csv', index=False)
    return folder / f'Trial_Summary{summary_stamp or stamp}.csv'


def _as_list(s):
    return [None if pd.isna(v) else bool(v) for v in s]


# ── check_stimulus_delivery ──────────────────────────────────────────────────
def test_all_sent(tmp_path):
    assert _as_list(check_stimulus_delivery(_write_run(tmp_path))) == [True] * 8


def test_silent_trials_are_false(tmp_path):
    s = check_stimulus_delivery(_write_run(tmp_path, silent=(0, 5)))      # 0: the start-up event does not count
    assert _as_list(s) == [False, True, True, True, True, False, True, True]
    assert s.dtype == 'boolean' and s.name == 'stimulus_delivered'


def test_cut_off_log_gives_na_after_the_cut(tmp_path):
    # trial k spans [100 + 5k, 105 + 5k); the event log ends at 117, inside trial 3
    s = check_stimulus_delivery(_write_run(tmp_path, silent=(1, 3, 5), events_until=117.0))
    assert _as_list(s) == [True, False, True, None, None, None, None, None]


def test_extra_starts_after_the_last_row_keep_the_alignment(tmp_path):
    assert _as_list(check_stimulus_delivery(_write_run(tmp_path, silent=(6,), extra_starts=4))) == [True] * 6 + [False, True]


def test_last_row_is_closed_by_its_end_time(tmp_path):
    assert _as_list(check_stimulus_delivery(_write_run(tmp_path, silent=(7,))))[-1] is False


def test_files_stamped_a_second_apart_are_one_run(tmp_path):
    path = _write_run(tmp_path, silent=(4,), summary_stamp='2026-05-23T10_12_45')
    assert _as_list(check_stimulus_delivery(path))[4] is False


def test_two_runs_in_one_folder_use_their_own_logs(tmp_path):
    a = _write_run(tmp_path, stamp='2026-05-23T10_12_44', silent=(1,))
    b = _write_run(tmp_path, stamp='2026-05-23T11_30_02', silent=(6,), t0=900.0)
    assert _as_list(check_stimulus_delivery(a)) == [True, False] + [True] * 6
    assert _as_list(check_stimulus_delivery(b)) == [True] * 6 + [False, True]


def test_missing_logs_give_na(tmp_path):
    path = _write_run(tmp_path)
    next(tmp_path.glob('Long_Form*')).write_text('')
    assert _as_list(check_stimulus_delivery(path)) == [None] * 8


def test_misaligned_table_gives_na_and_warns(tmp_path):
    ends = 104.0 + 5.0 * np.arange(8)
    ends[3] += 30.0                                     # row 3 ends after the next trial has started
    with pytest.warns(UserWarning, match='cannot line'):
        s = check_stimulus_delivery(_write_run(tmp_path, end_times=ends))
    assert _as_list(s) == [None] * 8


# ── find_silent_trials and the command line ──────────────────────────────────
def _silent(trials):
    return trials[~trials['sound_sent'].fillna(True)]


def test_find_silent_trials_lists_every_run_in_the_folder(tmp_path):
    _write_run(tmp_path, stamp='2026-05-23T10_12_44', silent=(1,))
    _write_run(tmp_path, stamp='2026-05-23T11_30_02', silent=(4, 6), t0=900.0)
    (tmp_path / 'Trial_Summary2026-05-23T09_00_00.csv').write_text('')        # a run stopped before trial 1
    t = find_silent_trials(tmp_path)
    assert list(t.columns) == ['session', 'file', 'row', 'Trial_Number', 'Stim_Relative', 'sound_sent']
    assert len(t) == 16 and set(t['session']) == {tmp_path.name}
    assert list(t['row']) == list(range(8)) * 2 and t['sound_sent'].dtype == 'boolean'
    bad = _silent(t)
    assert list(zip(bad['file'], bad['Trial_Number'])) == [('Trial_Summary2026-05-23T10_12_44.csv', 2),
                                                           ('Trial_Summary2026-05-23T11_30_02.csv', 5),
                                                           ('Trial_Summary2026-05-23T11_30_02.csv', 7)]
    assert bad['Stim_Relative'].tolist() == pytest.approx(np.linspace(-0.9, 0.9, 8)[[1, 4, 6]])


def test_find_silent_trials_agrees_with_the_check_and_keeps_na(tmp_path):
    path = _write_run(tmp_path, silent=(1, 3, 5), events_until=117.0)
    t = find_silent_trials(tmp_path)
    assert _as_list(t['sound_sent']) == _as_list(check_stimulus_delivery(path))
    assert list(_silent(t)['Trial_Number']) == [2] and int(t['sound_sent'].isna().sum()) == 5


def test_files_named_differently_are_found_by_their_prefixes(tmp_path):
    _write_run(tmp_path, silent=(3,))
    for old, new in [('Trial_Summary', 'Trials_'), ('Trial_Epochs', 'Epochs_'), ('Long_Form_Timestamps', 'Events_')]:
        f = next(tmp_path.glob(f'{old}*.csv'))
        f.rename(f.with_name(f.name.replace(old, new)))
    with pytest.raises(FileNotFoundError, match='start with: Epochs_, Events_, Trials_'):
        find_silent_trials(tmp_path)
    t = find_silent_trials(tmp_path, summary='Trials_', epochs='Epochs_', events='Events_')
    assert list(_silent(t)['Trial_Number']) == [4]


def test_a_run_without_its_logs_warns_and_cannot_be_told(tmp_path):
    _write_run(tmp_path, silent=(3,))
    next(tmp_path.glob('Trial_Epochs*.csv')).unlink()
    with pytest.warns(UserWarning, match='no Trial_Epochs'):
        t = find_silent_trials(tmp_path)
    assert t['sound_sent'].isna().all()


def test_a_missing_folder_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match='no such folder'):
        find_silent_trials(tmp_path / 'nope')


def test_command_line_prints_the_silent_trials_and_writes_them(tmp_path, capsys):
    folder = tmp_path / 'SOUND_CAT_A1_2026_5_23'
    _write_run(folder, silent=(2, 5), events_until=132.0)              # trial 8 is past the cut
    out = tmp_path / 'silent.csv'
    assert main([str(folder), '--out', str(out)]) == 0
    printed = capsys.readouterr().out
    assert 'SOUND_CAT_A1_2026_5_23' in printed
    assert 'Trial_Summary2026-05-23T10_12_44.csv: 8 trials, 2 silent, 1 cannot tell' in printed
    assert 'silent Trial_Number: 3 6' in printed
    written = pd.read_csv(out)
    assert list(written['Trial_Number']) == [3, 6] and list(written['sound_sent']) == [False, False]


def test_command_line_echoes_the_names_it_found_for_a_wrong_prefix(tmp_path, capsys):
    _write_run(tmp_path)
    with pytest.raises(SystemExit) as e:
        main([str(tmp_path), '--summary', 'Trial_Sumary'])
    assert e.value.code == 2
    assert 'Long_Form_Timestamps, Trial_Epochs, Trial_Summary' in capsys.readouterr().err


def test_the_file_runs_on_its_own(tmp_path):
    """Copied anywhere, the file needs only numpy and pandas: no project import."""
    folder = tmp_path / 'session'
    _write_run(folder, silent=(4,))
    script = tmp_path / 'elsewhere' / 'stimulus_check.py'
    script.parent.mkdir()
    shutil.copy(stimulus_check.__file__, script)
    done = subprocess.run([sys.executable, '-I', str(script), str(folder)], capture_output=True, text=True,
                          cwd=script.parent, check=True)
    assert 'silent Trial_Number: 5' in done.stdout


# ── remove_silent_trials ─────────────────────────────────────────────────────
def _config_dict(data_dir, min_trials_per_file=None):
    reader = {'type': 'csv_folders', 'data_dir': str(data_dir), 'behaviour_file': 'Trial_Summary*.csv',
              'drop_last_row': True, 'date_regex': r'(\d{4})_(\d{1,2})_(\d{1,2})'}
    if min_trials_per_file is not None:
        reader['min_trials_per_file'] = min_trials_per_file
    return {'project': {'name': 'test'}, 'reader': reader,
            'columns': {'trial_number': {'csv_name': 'Trial_Number', 'dtype': 'int'},
                        'stimulus': {'csv_name': 'Stim_Relative', 'dtype': 'float'},
                        'choice': {'csv_name': 'Choice', 'dtype': 'float'},
                        'abort': {'csv_name': 'Abort_Trial', 'dtype': 'bool', 'optional': True,
                                  'default': False}},
            'task': {'boundary': 0.0, 'choice_mapping': {'type': 'identity', 'no_response_value': -1}}}


def _config(data_dir):
    path = data_dir / 'test_config.yaml'           # a file there is fine: the reader looks at folders only
    path.write_text(yaml.safe_dump(_config_dict(data_dir, min_trials_per_file=2)))
    return load_config(path)


def _load(tmp_path):
    cfg = _config(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        exp = load_experiment(cfg)
    return exp, cfg, exp.animals['A1'].sessions[0]


def test_removes_silent_trials_and_breaks_the_next_trials_history(tmp_path):
    _write_run(tmp_path.joinpath(*SESSION), silent=(2, 5))
    exp, cfg, sess = _load(tmp_path)
    stim = sess.trials.stimulus.copy()                  # 7 rows: the last row is dropped by the loader
    summary = remove_silent_trials(exp, cfg, verbose=False)
    t = exp.animals['A1'].sessions[0].trials
    assert summary['removed'] == 2 and summary['not_aligned'] == []
    assert list(t.stimulus) == list(np.delete(stim, [2, 5]))
    # survivors 0 1 3 4 6: trials 3 and 6 followed a silent trial
    assert list(t.prev_has_prev) == [False, True, False, True, False]
    assert np.isnan(t.prev_stimulus[2]) and t.prev_stimulus[1] == pytest.approx(stim[0])
    assert np.all(t.extra['stimulus_check'] == 1.0)


def test_an_empty_file_next_to_the_run_changes_nothing(tmp_path):
    """A run stopped before writing anything leaves an empty Trial_Summary; the loader and the check ignore it."""
    folder = tmp_path.joinpath(*SESSION)
    _write_run(folder, silent=(2, 5))
    (folder / 'Trial_Summary2026-05-23T09_00_00.csv').write_text('')
    exp, cfg, sess = _load(tmp_path)
    stim = sess.trials.stimulus.copy()
    summary = remove_silent_trials(exp, cfg, verbose=False)
    assert summary['removed'] == 2 and summary['not_aligned'] == []
    assert list(exp.animals['A1'].sessions[0].trials.stimulus) == list(np.delete(stim, [2, 5]))


def test_a_silent_abort_is_skipped_like_any_abort(tmp_path):
    _write_run(tmp_path.joinpath(*SESSION), silent=(2,), abort=(2,))
    exp, cfg, sess = _load(tmp_path)
    stim = sess.trials.stimulus.copy()
    remove_silent_trials(exp, cfg, verbose=False)
    t = exp.animals['A1'].sessions[0].trials
    assert t.prev_has_prev[2] and t.prev_stimulus[2] == pytest.approx(stim[1])   # trial 3 keeps trial 1


def test_unchecked_trials_are_kept(tmp_path):
    _write_run(tmp_path.joinpath(*SESSION), silent=(1, 5), events_until=117.0)
    exp, cfg, _ = _load(tmp_path)
    summary = remove_silent_trials(exp, cfg, verbose=False)
    t = exp.animals['A1'].sessions[0].trials
    assert summary['removed'] == 1 and summary['unchecked'] == 3          # rows 4-6 (row 7 is dropped)
    assert t.n_trials == 6 and int(np.isnan(t.extra['stimulus_check']).sum()) == 3


def test_restarted_session_removes_the_right_trials(tmp_path):
    folder = tmp_path.joinpath(*SESSION)
    _write_run(folder, stamp='2026-05-23T10_12_44', silent=(1,))
    _write_run(folder, stamp='2026-05-23T11_30_02', silent=(4,), t0=900.0, stim_offset=0.05)
    exp, cfg, sess = _load(tmp_path)
    stim = sess.trials.stimulus.copy()                  # 7 + 7 rows, merged in file order
    remove_silent_trials(exp, cfg, verbose=False)
    assert list(exp.animals['A1'].sessions[0].trials.stimulus) == list(np.delete(stim, [1, 7 + 4]))


def test_session_that_does_not_line_up_is_left_alone(tmp_path):
    path = _write_run(tmp_path.joinpath(*SESSION), silent=(2,))
    exp, cfg, sess = _load(tmp_path)
    df = pd.read_csv(path)
    df.loc[0, 'Stim_Relative'] += 0.5                   # the file changed after loading
    df.to_csv(path, index=False)
    with pytest.warns(UserWarning, match='do not line up'):
        summary = remove_silent_trials(exp, cfg, verbose=False)
    assert summary['not_aligned'] == [sess.session_id] and exp.animals['A1'].sessions[0].trials.n_trials == 7


def _write_config(tmp_path):
    cfg = _config_dict(tmp_path / 'data', min_trials_per_file=2)    # 1.0 applies it to one-file sessions too
    del cfg['columns']['abort']
    (tmp_path / 'config.yaml').write_text(yaml.safe_dump(cfg))
    return tmp_path / 'config.yaml'


def test_the_store_keeps_them_and_loading_removes_them(tmp_path):
    pytest.importorskip('pyarrow')
    _write_run(tmp_path / 'data' / SESSION[0] / SESSION[1], silent=(2,))
    config = _write_config(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = export_snapshot(config, output_path=tmp_path / 'snap', verbose=False)
        exp, meta = load_snapshot(out)
    assert meta['format_version'] == SNAPSHOT_FORMAT_VERSION == 4
    assert meta['stimulus_check']['silent'] == 1
    assert meta['n_trials_total'] == 7                            # stored with the silent one
    assert meta['removed_at_load']['removed'] == 1
    assert exp.animals['A1'].sessions[0].trials.n_trials == 6


def test_a_store_loads_to_the_same_trials_and_history_as_the_csvs(tmp_path):
    """A store rebuilds the lag-1 view from the trials it holds, so the silent trial is removed after
    loading: the trial after it has no history, exactly as when the CSVs are loaded."""
    pytest.importorskip('pyarrow')
    from sound_categorisation.data.cohort import load_experiment_any
    _write_run(tmp_path / 'data' / SESSION[0] / SESSION[1], silent=(2,))
    config = _write_config(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        stored, _ = load_snapshot(export_snapshot(config, output_path=tmp_path / 'snap', verbose=False))
        fresh = load_experiment_any(config_path=config, snapshot_path=tmp_path / 'missing')
    a, b = stored.animals['A1'].sessions[0].trials, fresh.animals['A1'].sessions[0].trials
    for name in ('trial_number', 'stimulus', 'choice', 'prev_stimulus', 'prev_choice', 'prev_correct',
                 'prev_has_prev'):
        np.testing.assert_array_equal(np.asarray(getattr(a, name), dtype=float),
                                      np.asarray(getattr(b, name), dtype=float), err_msg=name)
    assert list(a.prev_has_prev) == [False, True, False, True, True, True]     # the silent trial's successor


def test_a_pickle_snapshot_is_refused(tmp_path):
    old = tmp_path / 'sound_cat_snapshot.pkl'
    old.write_bytes(b'')
    with pytest.raises(ValueError, match='pickle snapshot'):
        load_snapshot(old)
    with pytest.raises(ValueError, match='pickle snapshot'):
        export_snapshot(tmp_path / 'config.yaml', output_path=old, verbose=False)


def test_csv_fallback_removes_them_too(tmp_path):
    """Without a snapshot, load_experiment_any gives the same trials the export would (silent ones removed)."""
    from sound_categorisation.data.cohort import load_experiment_any
    _write_run(tmp_path / 'data' / SESSION[0] / SESSION[1], silent=(2,))
    config = _write_config(tmp_path)
    with pytest.warns(UserWarning, match='no snapshot'):
        exp = load_experiment_any(config_path=config, snapshot_path=tmp_path / 'missing.pkl')
    t = exp.animals['A1'].sessions[0].trials
    assert t.n_trials == 6 and np.all(t.extra['stimulus_check'] == 1.0)
