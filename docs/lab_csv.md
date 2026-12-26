# The lab's flat trial CSV

The lab shares trial data between projects as one CSV per experiment: one row per trial, every animal and session
in one file, 25 columns in a fixed order (the mouse file `preprocessedV2_Data_mouse_March2025_no079.csv`).
`sc-lab-csv export` writes this project's mice in that format, and `sc-lab-csv import` turns any file in it (ours or
another project's) into a snapshot store. The code is `sound_categorisation/data/lab_csv.py`; the reading side is
behav_utils' table reader with `config_lab_csv.yaml`.

```
sc-lab-csv export                                  # all-mice from the snapshot, no light sessions
sc-lab-csv export --cohort opto1-cohort --output opto1.csv
sc-lab-csv export --preset all_full_task           # only the sessions a preset selects
sc-lab-csv import other_project.csv --output <folder>/lab_store
sc-sbi-pretrained other_project.csv --networks <folder>      # fit BE and SC to its mice (START_HERE.md)
```

```python
from sound_categorisation.data.lab_csv import load_lab_csv
experiment = load_lab_csv('other_project.csv')     # an ExperimentData, as the snapshot gives one
```

## What is written

- The cohort's animals (default `all-mice`), every session the snapshot holds, or those a `--preset` selects.
- Every trial the animal was given, aborts included, minus the trials whose sound was never sent (loading the
  snapshot removes them).
- Sessions with light (opto, masking, ALM) are left out unless `--include-light`: no column says that a trial had
  light, so they would look like ordinary sessions.
- After writing, the command reads the file back and compares it with the snapshot: trials, aborts, choices and
  scores on responded trials, distributions, lag-1 history, and the file written again from what was read. It
  prints what differs (`--no-check` skips this), and counts the one expected difference: the trials right after
  a removed silent abort (see Limits).

## The columns

| # | Column | From this project's data |
|---|---|---|
| 1 | Date | the session's date, `YYYY/MM/DD` |
| 2 | Participant_ID | the animal (SS01 ...) |
| 3 | Trial | the trial number: a session's files merged and numbered from 1, as the loader does; gaps where silent trials were removed |
| 4 | Trial_End_Time | the rig's Trial_End_Time |
| 5 | File_ID | the session's folder (one session can span several Trial_Summary files) |
| 6 | choice | the lick side, 0 left and 1 right; empty on aborts and no-responses |
| 7 | correct | the task's score, 1.0 or 0.0 (0.0 on aborts) |
| 8 | Trial_Outcome | the rig's label: Correct, Incorrect, Abort (no lick in the response window), Early (an early lick) |
| 9 | No_response | True where Trial_Outcome is Abort, or a trial that was not aborted has no choice (the early stages) |
| 10 | Response_Latency | as recorded, in the rig's units (not converted) |
| 11 | stim_type | the session's Stim_Type |
| 12 | Distribution | the rig's names: Uniform, Asym_Right (Hard-A), Asym_Left (Hard-B) |
| 13 | Stim_Dur | the session's Sound_Duration, written as the rig writes a duration (`00:00:00.1500000`) |
| 14 | stim_relative | the stimulus, -1 to 1, the boundary at 0 |
| 15 | WN_Amp | no equivalent in this project's data: empty |
| 16 | Stage | the session's Stage |
| 17 | Protocol | the session's Protocol |
| 18 | Sound_Contingency | the session's Sound_Contingency |
| 19 | Datetime | the date at midnight, `YYYY-MM-DD 00:00:00` |
| 20 | block | the session's number in the animal's history, from 0 (it skips the sessions not written) |
| 21 | Category | the stimulus's category: Higher above 0, Lower at or below it |
| 22 | stim_relative_binned | the centre of the stimulus's bin: 8 bins 0.25 wide on -1 to 1 |
| 23 | Cohort_ID | the first cohort of `config.yaml` that lists the animal |
| 24 | choice_cat_int | the choice as a category, 0 Lower and 1 Higher; empty on aborts and no-responses |
| 25 | Stim_Dur_ms | Sound_Duration in ms |

`choice` and `choice_cat_int` are the same on Low_Left_High_Right and opposite on Low_Right_High_Left. The side
comes from the category choice and `config.yaml`'s contingency rules. In the human switching file `block` is a run
of 50 trials within one session; for mice a session is the block.

## How a file is read

- A session is one Participant_ID and File_ID, dated by Date.
- `choice_cat_int` is the choice; `stim_relative` the stimulus; `correct` and `Trial_Outcome` are kept as recorded
  and the task scores the trials itself.
- The file has no abort column, so a trial whose Trial_Outcome is Abort or Early is an abort
  (`custom.lab_csv.abort_outcomes` in `config_lab_csv.yaml`).
- Asym_Right and Asym_Left become Hard-A and Hard-B, as `config.yaml` maps them.
- A jump in `Trial` means rows were taken out, so the next trial gets no lag-1 history (`load_lab_csv(...,
  gaps_break_history=False)` bridges it instead). In this project's files the jumps are the silent trials, and this
  gives the history that loading the snapshot gives.
- File_ID, block, Cohort_ID, WN_Amp and Trial_End_Time are kept as read and written back unchanged; the other
  columns are computed again. A file read and written again comes out the same.

## Limits

- A store built from a lab CSV has no sound check, session parameters (`Session_Parameters*.csv`) or opto timing
  columns. It serves psychometric curves, update matrices and the model fits. It does not serve the daily tracker,
  the light-artefact report or anything that needs the light.
- The format has no column for light or for the kind of session, so every session read from a lab CSV is 'regular',
  but for the days `config.yaml`'s `session_types` lists for this project's mice: those get their type back. Our export
  holds their washout days, which a preset would otherwise take for ordinary sessions.
- Do not save a file from Excel before reading it: Excel rewrites the dates, and the sessions' order comes from them.
  A file whose `Date` does not start with the year is refused.
- A removed silent trial that was itself an abort also breaks the next trial's history when read back, where the
  snapshot bridges it to the trial before (an abort is no one's predecessor). The file shows only the jump in
  `Trial`, not whether the missing row was an abort. Silent trials are often aborts (no sound, so no lick). The
  export's check counts these trials and prints the number rather than listing them. The
  file itself is unaffected: it only changes the history that `load_lab_csv` rebuilds.
- A file whose own preprocessing removed aborts gets no history after each removed one, rather than the bridge
  this project's loader uses for aborts. Pass `gaps_break_history=False` to bridge them.
