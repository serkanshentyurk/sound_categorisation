"""
sc-disrnn-choose: round 1 of the disRNN and GRU sweep -> ``chosen.csv``, and ``curves.csv`` for the figures (thesis
analysis 5; ``disrnn/choose.py`` says how). Between ``sc-disrnn-train --round choose`` and ``--round score``.

    sc-disrnn-choose --cohort all-mice --split session --run-id ID
    sc-disrnn-choose --cohort all-mice --split session --run-id ID --skip 2190,2539

Every round-1 task needs its output. ``--skip`` leaves out tasks that could not be trained to the end: one that
diverged in every attempt (its log ends in the third fresh key's NaN), or one still unfinished after two 12 h time
limits (a task that ran out of time once is resubmitted instead, docs/runs.md). Each setting hit is averaged over its
other copies. The list is saved as ``skipped.json`` and printed, ``sc-disrnn-latents`` leaves out the same tasks, and
choosing again without ``--skip`` clears it.

Minutes at most, tables only (no JAX): it runs in either environment, on the laptop or the login node.
"""

from __future__ import annotations

import argparse

from sound_categorisation.errors import one_line_errors


def _task_ids(text: str) -> tuple:
    return tuple(int(t) for t in text.split(',') if t.strip())


@one_line_errors
def main(argv=None):
    from sound_categorisation.disrnn.data import SPLITS

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True)
    p.add_argument('--split', required=True, choices=list(SPLITS))
    p.add_argument('--run-id', required=True)
    p.add_argument('--preset', default='model_id_uniform', help="sessions, as the BE/SC fits'")
    p.add_argument('--skip', type=_task_ids, default=(), metavar='IDS',
                   help='round-1 tasks to leave out, comma-separated: networks that diverged in every attempt '
                        'or were unfinished after two 12 h limits')
    a = p.parse_args(argv)

    from sound_categorisation.data.paths import resolve_run
    from sound_categorisation.disrnn import choose, sweep
    from sound_categorisation.disrnn.data import load_folds

    directory = sweep.split_dir(resolve_run('disrnn', a.cohort, a.run_id), a.split)
    plan = sweep.read_plan(directory)
    folds = load_folds(a.cohort, a.split, preset=a.preset)
    animal_ids = folds[0].train.animal_ids
    curves = choose.read_round(directory, animal_ids, len(folds), plan, skip=a.skip)
    choose.write_skipped(directory, a.skip)
    table = choose.choose(curves, plan)
    out = directory / 'chosen.csv'
    table.to_csv(out, index=False)
    choose.curve_table(directory, animal_ids, len(folds), plan, skip=a.skip).to_csv(directory / 'curves.csv',
                                                                                   index=False)
    summary = table.groupby(['kind', 'rule']).agg(networks=('network', 'size'), median_value=('value', 'median'),
                                                   median_step=('step', 'median'))
    print(summary.to_string())
    again = sweep.retried(directory, 'choose')
    grid = sweep.choose_grid(animal_ids, len(folds), plan)
    print(f'networks trained again after diverging: {len(again)} of {grid.n}'
          + (f' (tasks {", ".join(map(str, again))})' if again else ''))
    print(f'left out (could not be trained to the end): {len(a.skip)} of {grid.n}')
    for t in sorted(a.skip):
        task = grid.decode(t)
        kind, value = task['setting']
        print(f'  task {t}: fold {task["fold"]}, {task["network"]}, {kind} {value:g}, copy {task["copy"]}')
    print(f'-> {out}')


if __name__ == '__main__':
    main()
