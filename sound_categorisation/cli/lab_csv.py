#!/usr/bin/env python3
"""
The lab's flat trial CSV (data/lab_csv.py; the columns: docs/lab_csv.md).

export: this project's mice from the snapshot, as the lab shares them, then a check that the file reads back to
the same trials. import: a CSV in the format (ours or another project's) saved as a snapshot store.

    sc-lab-csv export                                   # all-mice, no light sessions
    sc-lab-csv export --cohort opto1-cohort --output opto.csv
    sc-lab-csv export --preset all_full_task --include-light
    sc-lab-csv import some_file.csv --output /some/folder/lab_store
"""

import argparse
import sys
from pathlib import Path

from sound_categorisation.errors import InputError, one_line_errors


def _default_output(cohort: str) -> Path:
    from sound_categorisation.data.paths import data_root
    return data_root() / 'behaviour' / 'lab_csv' / f'sound_cat_{cohort}.csv'


def _export(args) -> int:
    from behav_utils.config import load_cohorts
    from behav_utils.data import list_presets

    from sound_categorisation.data.cohort import cohort_experiment, load_experiment_any
    from sound_categorisation.data.lab_csv import choose_sessions, compare_with_file, lab_table
    from sound_categorisation.data.paths import DEFAULT_CONFIG

    config_path = Path(args.config) if args.config else DEFAULT_CONFIG
    experiment = load_experiment_any(config_path=config_path,
                                     snapshot_path=Path(args.snapshot) if args.snapshot else None)
    experiment = cohort_experiment(args.cohort, config_path=config_path, experiment=experiment,
                                   keep_excluded=True)        # the lab's file lists every mouse of the cohort
    if args.preset and args.preset not in list_presets():
        raise InputError(f'unknown preset {args.preset!r}; presets: {sorted(list_presets())}')
    sessions = choose_sessions(experiment, args.preset, args.include_light)
    table = lab_table(sessions, load_cohorts(config_path), config_path)
    output = Path(args.output) if args.output else _default_output(args.cohort)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)

    n_sessions = sum(len(s) for s in sessions.values())
    left_out = sorted(set(experiment.animals) - set(sessions))
    print(f'Wrote {len(table)} trials, {n_sessions} sessions, {len(sessions)} animals -> {output}')
    if left_out:
        print(f'  animals with no session written: {", ".join(left_out)}')
    if not args.include_light:
        print('  sessions with light (opto, masking, ALM) left out; --include-light keeps them, unmarked')
    if args.no_check:
        return 0
    check = compare_with_file(sessions, output, table, config_path)
    if check.problems:
        print(f'Check: {len(check.problems)} difference(s) between the file read back and the snapshot:')
        for line in check.problems[:50]:
            print(f'  {line}')
        if len(check.problems) > 50:
            print(f'  ... and {len(check.problems) - 50} more')
        return 1
    print('Check: the file reads back to the same trials, choices, scores, distributions and lag-1 history, '
          'and writes out again unchanged')
    if check.bridged:
        print(f'  except, as expected, {check.bridged} trial(s) right after a removed silent abort: the snapshot '
              f'bridges their history to the trial before; read from the file they have none (docs/lab_csv.md)')
    return 0


def _import(args) -> int:
    from sound_categorisation.data.lab_csv import import_lab_csv
    import_lab_csv(args.csv, args.output, overwrite=args.overwrite)
    return 0


@one_line_errors
def main(argv=None):
    parser = argparse.ArgumentParser(description="The lab's flat trial CSV: export the mice, or import a file "
                                                 'as a snapshot store')
    sub = parser.add_subparsers(dest='command', required=True)

    exp = sub.add_parser('export', help='write the mice from the snapshot as a lab CSV')
    exp.add_argument('--cohort', default='all-mice', help='cohort of config.yaml (default: all-mice)')
    exp.add_argument('--preset', default=None, help='session preset to select with (default: every session)')
    exp.add_argument('--include-light', action='store_true',
                     help='keep the opto, masking and ALM sessions (the format cannot mark their light)')
    exp.add_argument('--output', default=None,
                     help='the CSV (default: <data root>/behaviour/lab_csv/sound_cat_<cohort>.csv)')
    exp.add_argument('--snapshot', default=None, help='snapshot store (default: the usual one)')
    exp.add_argument('--config', default=None, help='config YAML (default: config.yaml at the repo root)')
    exp.add_argument('--no-check', action='store_true', help='skip reading the file back')

    imp = sub.add_parser('import', help='save a lab CSV as a snapshot store')
    imp.add_argument('csv', help='the CSV, in the lab format')
    imp.add_argument('--output', required=True, help='the store folder to write')
    imp.add_argument('--overwrite', action='store_true', help='replace an existing store at --output')

    args = parser.parse_args(argv)
    code = _export(args) if args.command == 'export' else _import(args)
    if code:
        sys.exit(code)


if __name__ == '__main__':
    main()
