"""The lab's flat trial CSV (data/lab_csv.py): the format's columns exactly, the lick side and the category, aborts,
the sessions left out, and a file that reads back to the same trials and lag-1 history and writes out unchanged."""

import shutil
import warnings
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from behav_utils.config import load_config
from behav_utils.data import load_experiment
from sound_categorisation.cli.lab_csv import main
from sound_categorisation.data.lab_csv import (
    LAB_COLUMNS,
    choose_sessions,
    compare_with_file,
    export_lab_csv,
    import_lab_csv,
    lab_table,
    load_lab_csv,
)
from sound_categorisation.data.snapshot import apply_stimulus_check, load_snapshot, snapshot_metadata

CONFIG = Path(__file__).resolve().parents[2] / 'config.yaml'
COHORTS = {'test-cohort': ['SS40', 'SS41']}
HEADER = ('Date,Participant_ID,Trial,Trial_End_Time,File_ID,choice,correct,Trial_Outcome,No_response,'
          'Response_Latency,stim_type,Distribution,Stim_Dur,stim_relative,WN_Amp,Stage,Protocol,Sound_Contingency,'
          'Datetime,block,Category,stim_relative_binned,Cohort_ID,choice_cat_int,Stim_Dur_ms')
PRESETS = ['habituation', 'regular', 'regular', 'hard-A', 'opto-hard-A', 'masking-hard-A', 'hard-B']
SILENT = [10, 11, 40, 41]          # rows of SS40's third session whose sound was never sent (and one abort, below)


def _add_rig_columns(folder: Path) -> None:
    """The columns write_rig_session leaves out that the format takes from the rig."""
    for path in folder.glob('Trial_Summary*.csv'):
        df = pd.read_csv(path)
        df['Trial_End_Time'] = 36000.0 + 6.5 * np.arange(1, len(df) + 1)
        df['Sound_Duration'] = '00:00:00.1500000'
        df['Stim_Type'] = 'WN'
        df.to_csv(path, index=False)


@pytest.fixture(scope='module')
def raw(rig_session, tmp_path_factory):
    folder = tmp_path_factory.mktemp('lab_csv') / 'Raw'
    seed = iter(range(100))
    for i, preset in enumerate(PRESETS):
        _add_rig_columns(rig_session(folder, 'SS40', date(2026, 5, 1) + timedelta(days=i), preset, n=200,
                                     light_shift=0.2, seed=next(seed)))
    for i in range(2):
        _add_rig_columns(rig_session(folder, 'SS41', date(2026, 5, 1) + timedelta(days=i), 'regular', n=150,
                                     contingency='Low_Right_High_Left', seed=next(seed)))
    return folder


def _as_exported(raw: Path):
    """The rig sessions as the snapshot store holds them: every trial, with its sound check."""
    config = load_config(CONFIG)
    config.reader.data_dir = str(raw)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loaded = load_experiment(config)
    trials = loaded.animals['SS40'].sessions[2].trials
    check = np.ones(trials.n_trials)
    check[SILENT] = 0
    check[_silent_abort(trials)] = 0
    trials.extra['stimulus_check'] = check
    return loaded


def _silent_abort(trials) -> int:
    """An abort between two trials that were not, away from SILENT: the snapshot bridges the next trial's history
    over it when it is removed."""
    abort = np.asarray(trials.abort, dtype=bool)
    return next(k for k in np.flatnonzero(abort) if k > 50 and not abort[k - 1] and not abort[k + 1])


@pytest.fixture(scope='module')
def experiment(raw):
    """As loading the snapshot gives it: the silent trials removed."""
    loaded = _as_exported(raw)
    apply_stimulus_check(loaded)
    return loaded


@pytest.fixture(scope='module')
def table(experiment):
    return lab_table(choose_sessions(experiment), COHORTS, CONFIG)


def test_the_columns_are_the_format(table, tmp_path, experiment):
    assert tuple(table.columns) == LAB_COLUMNS
    path = tmp_path / 'mice.csv'
    export_lab_csv(experiment, path, cohorts=COHORTS, config_path=CONFIG)
    assert path.read_text().splitlines()[0] == HEADER


def test_light_sessions_are_left_out_unless_asked(experiment, table):
    ss40 = experiment.animals['SS40'].sessions
    light = {s.session_idx for s in ss40 if np.any(s.trials.opto_on)}
    assert light == {4, 5}                                               # opto-hard-A and masking-hard-A
    written = set(table.loc[table.Participant_ID == 'SS40', 'block'])
    assert written == set(range(len(PRESETS))) - light                  # block is the session number: it skips them
    everything = lab_table(choose_sessions(experiment, include_light=True), COHORTS, CONFIG)
    assert set(everything.loc[everything.Participant_ID == 'SS40', 'block']) == set(range(len(PRESETS)))


def test_choice_is_the_lick_side_and_choice_cat_int_the_category(experiment, table):
    for animal_id in ('SS40', 'SS41'):
        sessions = choose_sessions(experiment)[animal_id]
        lick = np.concatenate([np.asarray(s.trials.choice_raw, dtype=object) for s in sessions])
        category = np.concatenate([s.trials.choice for s in sessions])
        abort = np.concatenate([s.trials.abort for s in sessions])
        rows = table[table.Participant_ID == animal_id]
        answered = ~abort & np.isin(lick, ['Left', 'Right'])
        np.testing.assert_array_equal(rows.choice.to_numpy()[answered], (lick[answered] == 'Right').astype(float))
        np.testing.assert_array_equal(rows.choice_cat_int.to_numpy(dtype=float, na_value=np.nan)[~abort],
                                      category[~abort])
    lrhl = table[table.Sound_Contingency == 'Low_Right_High_Left'].dropna(subset=['choice'])
    assert len(lrhl) and (lrhl.choice == 1 - lrhl.choice_cat_int.astype(float)).all()


def test_aborts_have_no_choice_and_a_no_response_is_flagged(table):
    aborted = table.Trial_Outcome == 'Abort'
    assert aborted.any()
    assert table.loc[aborted, 'No_response'].all() and not table.loc[~aborted & (table.Stage != 'Habituation'),
                                                                     'No_response'].any()
    assert table.loc[aborted, 'choice'].isna().all() and table.loc[aborted, 'choice_cat_int'].isna().all()
    assert (table.loc[aborted, 'correct'] == 0).all()


def test_the_columns_computed_from_the_trials(table):
    full = table[table.Stage == 'Full_Task_Cont']
    assert set(full.Distribution) == {'Uniform', 'Asym_Right', 'Asym_Left'}
    assert ((full.stim_relative > 0) == (full.Category == 'Higher')).all()
    assert (np.abs(full.stim_relative - full.stim_relative_binned) <= 0.125 + 1e-12).all()
    assert set(np.round(full.stim_relative_binned * 8) % 2) == {1.0}         # bin centres: odd eighths
    assert set(table.Stim_Dur) == {'00:00:00.1500000'} and set(table.Stim_Dur_ms) == {150.0}
    first = table.iloc[0]
    assert (first.Date, first.Datetime) == ('2026/05/01', '2026-05-01 00:00:00')
    assert set(table.Cohort_ID) == {'test-cohort'} and set(table.stim_type) == {'WN'}
    assert table.File_ID.str.contains('SOUND_CAT_SS4').all()
    silent_session = table[(table.Participant_ID == 'SS40') & (table.block == 2)]
    assert len(silent_session) == 199 - len(SILENT) - 1             # the loader drops each file's last row
    assert not {11, 12, 41, 42} & set(silent_session.Trial)


def test_the_file_reads_back_to_the_same_trials_and_writes_out_unchanged(experiment, table, tmp_path):
    path = tmp_path / 'mice.csv'
    table.to_csv(path, index=False)
    sessions = choose_sessions(experiment)
    check = compare_with_file(sessions, path, table, CONFIG)
    assert check.problems == [] and check.bridged == 1             # the trial after the silent abort
    read = load_lab_csv(path)
    t = read.animals['SS40'].sessions[2].trials                     # block 2: SS40's third session
    first_after = t.trial_number[(t.trial_number > 12) & ~t.abort][0]       # trials 11 and 12 were silent
    assert not t.prev_has_prev[t.trial_number == first_after].any()
    assert read.metadata['lab_csv_history_breaks'] >= 1


def test_a_changed_trial_is_found(experiment, table, tmp_path):
    path = tmp_path / 'mice.csv'
    changed = table.copy()
    changed.loc[changed.index[5], 'stim_relative'] += 0.01
    changed.to_csv(path, index=False)
    problems = compare_with_file(choose_sessions(experiment), path, table, CONFIG).problems
    assert any('stimulus differs' in p for p in problems)


# ── another project's file ───────────────────────────────────────────────────

ROWS = """\
2025/01/02,XX0001,1,10.5,/data/XX0001/S1/Trial_Summary.csv,0.0,1.0,Correct,False,120.0,WN,Asym_Right,00:00:00.1500000,0.6,0.5,Full_Task_Cont,SOUND_CAT,Low_Right_High_Left,2025-01-02 00:00:00,3,Higher,0.625,Cohort_9,1,150.0
2025/01/02,XX0001,2,16.0,/data/XX0001/S1/Trial_Summary.csv,0.0,0.0,Incorrect,False,200.0,WN,Asym_Right,00:00:00.1500000,-0.3,0.5,Full_Task_Cont,SOUND_CAT,Low_Right_High_Left,2025-01-02 00:00:00,3,Lower,-0.375,Cohort_9,1,150.0
2025/01/02,XX0001,3,21.5,/data/XX0001/S1/Trial_Summary.csv,,0.0,Abort,True,0.0,WN,Asym_Right,00:00:00.1500000,0.1,0.5,Full_Task_Cont,SOUND_CAT,Low_Right_High_Left,2025-01-02 00:00:00,3,Higher,0.125,Cohort_9,,150.0
2025/01/02,XX0001,4,27.0,/data/XX0001/S1/Trial_Summary.csv,,0.0,Early,False,0.0,WN,Asym_Right,00:00:00.1500000,-0.9,0.5,Full_Task_Cont,SOUND_CAT,Low_Right_High_Left,2025-01-02 00:00:00,3,Lower,-0.875,Cohort_9,,150.0
2025/01/02,XX0001,6,38.0,/data/XX0001/S1/Trial_Summary.csv,0.0,1.0,Correct,False,90.0,WN,Asym_Right,00:00:00.1500000,0.2,0.5,Full_Task_Cont,SOUND_CAT,Low_Right_High_Left,2025-01-02 00:00:00,3,Higher,0.125,Cohort_9,1,150.0
2025/01/03,XX0001,1,11.0,/data/XX0001/S2/Trial_Summary.csv,1.0,1.0,Correct,False,80.0,WN,Uniform,00:00:00.1500000,0.45,,Full_Task_Cont,SOUND_CAT,Low_Left_High_Right,2025-01-03 00:00:00,4,Higher,0.375,Cohort_9,1,150.0
2025/01/03,XX0001,2,17.0,/data/XX0001/S2/Trial_Summary.csv,0.0,1.0,Correct,False,85.0,WN,Uniform,00:00:00.1500000,-0.7,,Full_Task_Cont,SOUND_CAT,Low_Left_High_Right,2025-01-03 00:00:00,4,Lower,-0.625,Cohort_9,0,150.0
"""


@pytest.fixture
def other_file(tmp_path):
    path = tmp_path / 'other_project.csv'
    path.write_text(HEADER + '\n' + ROWS)
    return path


def test_another_projects_file_loads_and_writes_back_unchanged(other_file):
    read = load_lab_csv(other_file)
    s1, s2 = read.animals['XX0001'].sessions
    assert (s1.date, s1.distribution, s2.distribution) == (date(2025, 1, 2), 'Hard-A', 'Uniform')
    np.testing.assert_array_equal(s1.trials.abort, [False, False, True, True, False])      # Abort and Early
    np.testing.assert_array_equal(s1.trials.choice[~s1.trials.abort], [1, 1, 1])
    assert not s1.trials.prev_has_prev[-1]                     # trial 5 is missing: no history for trial 6
    assert s1.trials.prev_has_prev[1]
    again = lab_table(choose_sessions(read), config_path=CONFIG)
    assert again.to_csv(index=False) == other_file.read_text()


def test_a_file_without_a_needed_column_is_refused(other_file, tmp_path):
    path = tmp_path / 'short.csv'
    pd.read_csv(other_file).drop(columns='choice_cat_int').to_csv(path, index=False)
    with pytest.raises(ValueError, match='choice_cat_int'):
        load_lab_csv(path)


def test_import_writes_a_store_that_loads_as_the_snapshot(other_file, tmp_path):
    store = import_lab_csv(other_file, tmp_path / 'store', verbose=False)
    loaded, meta = load_snapshot(store, config_path=CONFIG)       # no warning: the config check is skipped
    assert meta['source_format'] == 'lab_csv' and meta['n_trials_total'] == 7
    again = lab_table(choose_sessions(loaded), config_path=CONFIG)
    assert again.to_csv(index=False) == other_file.read_text()
    with pytest.raises(FileExistsError):
        import_lab_csv(other_file, store, verbose=False)


def test_this_projects_washout_days_get_their_type_back(tmp_path):
    """The file has no session type; config.yaml's session_types lists SS14's washout days. Read as regular they would
    be among the last five sessions that the model fits take."""
    washout = load_config(CONFIG).session_types['washout']['SS14']
    row = ROWS.splitlines()[5].split(',')
    lines = []
    for i, day in enumerate(['20260511', *washout]):
        row[0], row[1], row[4] = f'{day[:4]}/{day[4:6]}/{day[6:]}', 'SS14', f'/data/SS14/S{i}'
        lines.append(','.join(row))
    path = tmp_path / 'ours.csv'
    path.write_text(HEADER + '\n' + '\n'.join(lines) + '\n')
    sessions = load_lab_csv(path).animals['SS14'].sessions
    assert [s.session_type for s in sessions] == ['regular'] + ['washout'] * len(washout)


@pytest.mark.parametrize('rewritten', ['03/01/2025', '1/3/25'])
def test_dates_that_excel_rewrote_are_refused(other_file, tmp_path, rewritten):
    """Read as they stand, 03/01/2025 would be 1 March, and the sessions' order would be wrong."""
    path = tmp_path / 'saved_in_excel.csv'
    path.write_text(other_file.read_text().replace('2025/01/03,', f'{rewritten},'))
    with pytest.raises(ValueError, match=f"Date holds '{rewritten}', not YYYY/MM/DD. Excel"):
        load_lab_csv(path)


# ── the command ──────────────────────────────────────────────────────────────

def test_the_command_exports_and_checks(raw, tmp_path, capsys):
    config = tmp_path / 'config.yaml'
    shutil.copy(CONFIG, config)
    text = config.read_text().replace('cohorts:\n', 'cohorts:\n  test-cohort: [SS40, SS41]\n', 1)
    config.write_text(text)
    store = tmp_path / 'store'
    exported = _as_exported(raw)
    exported.metadata.update(snapshot_metadata(exported, config, data_dir='test'))
    exported.save(store)
    output = tmp_path / 'out.csv'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        main(['export', '--cohort', 'test-cohort', '--snapshot', str(store), '--config', str(config),
              '--output', str(output)])
    printed = capsys.readouterr().out
    assert 'Check: the file reads back to the same trials' in printed
    assert 'except, as expected, 1 trial(s) right after a removed silent abort' in printed
    assert pd.read_csv(output).shape[1] == len(LAB_COLUMNS)
