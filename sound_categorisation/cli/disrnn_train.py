"""
sc-disrnn-train: one round of the disRNN and GRU sweep (thesis analysis 5). ``disrnn/sweep.py`` says what each
round trains; ``sc-disrnn-choose`` comes between them.

    sc-disrnn-train --cohort all-mice --split session --round choose --jobs 8            # locally, a new run
    sc-disrnn-choose --cohort all-mice --split session --run-id ID
    sc-disrnn-train --cohort all-mice --split session --round score --run-id ID --jobs 8

On the cluster the tasks are a Slurm array (``bash slurm/submit.sh disrnn-train --cohort ... --run-id ID``), which
runs ``--task-id i`` per task. ``--print-array`` prints the array's range, ``--print-missing`` the tasks with no
output yet (a check only: it reads an existing run, stops if the id has no round 1, and leaves ``latest`` alone). A
task that stopped part-way continues from its last checkpoint when run again; a stretch of training that diverges
(NaN) is trained again from the checkpoint before it with a fresh random key (``disrnn/training.py``).

Round 1 fixes the settings in ``plan.json`` (``--strengths``, ``--gru-sizes``, ``--copies``, ``--steps``, or the
defaults in ``settings.DISRNN_*``; ``--fast`` the ``FAST_DISRNN_*`` ones and a run id ending in ``_fast``;
``--all-mice-only`` the all-mice network without the one-mouse ones, as on split 2); every later call of the run
must give the same, and round 2 reads them from there.

    sc-disrnn-train --cohort all-mice --split last --round choose --all-mice-only --jobs 8

``--gru-only``: the GRU alone, no disRNN (round 1; kept in plan.json), its checkpoints ``settings.GRU_STEPS`` unless
``--steps`` are given. The GRU of 15 December 2026 on reads the sound beside its state (``disrnn/networks.py``); a
GRU-only run is scored like any other, and the figures take its GRU beside the disRNN of the run trained before:

    sc-disrnn-train --cohort all-mice --split session --round choose --gru-only --all-mice-only --jobs 8

``--disrnn-only``: the disRNN alone, no GRU (round 1; plan.json holds no GRU sizes), for a run whose GRU comes from a
GRU-only run, as the figures take it (24 December 2026: the all-mice networks trained again without SS12):

    sc-disrnn-train --cohort all-mice --split session --round choose --disrnn-only --all-mice-only --jobs 8

``--learning-rate``: Adam's after the warm-up (round 1; kept in plan.json, which round 2 reads), the paper's 5e-3
unless given. The GRUs of 8 and 16 units trained unstably at 5e-3 on the mice (16 December 2026), so the GRU-only
runs after that give a lower one.

Needs the [disrnn] extra (the sound_cat_disrnn environment) to train; ``--print-array`` and ``--print-missing``
do not import JAX. Each task runs on one CPU thread, so ``--jobs`` tasks fit ``--jobs`` cores.
"""

from __future__ import annotations

import argparse
import json
import os
import time

from sound_categorisation.errors import one_line_errors

THREADS = {'XLA_FLAGS': '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1',
           'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}


@one_line_errors
def main(argv=None):
    from sound_categorisation.disrnn.data import SPLITS
    from sound_categorisation.disrnn.sweep import ROUNDS

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True, help='a cohort in config.yaml, or a synthetic cohort')
    p.add_argument('--split', required=True, choices=list(SPLITS))
    p.add_argument('--round', required=True, choices=list(ROUNDS), dest='round_name')
    p.add_argument('--run-id', default=None, help='the run to write into (required with --task-id and --print-*)')
    p.add_argument('--task-id', type=int, default=None, help='one task (the Slurm array index)')
    p.add_argument('--print-array', action='store_true', help="print the Slurm --array range and exit")
    p.add_argument('--print-missing', action='store_true',
                   help="print the tasks with no output as a Slurm --array list, or 'none', and exit")
    p.add_argument('--jobs', type=int, default=1, help='tasks at once in a local run')
    p.add_argument('--fast', action='store_true', help='the FAST_DISRNN_* settings; the run id gets _fast')
    p.add_argument('--strengths', type=float, nargs='+', default=None, help='disRNN bottleneck strengths')
    p.add_argument('--gru-sizes', type=int, nargs='+', default=None, help='GRU hidden units')
    p.add_argument('--copies', type=int, default=None, help='trainings of each setting')
    p.add_argument('--steps', type=int, nargs='+', default=None, help='checkpoint steps, after the warm-up')
    p.add_argument('--all-mice-only', action='store_true',
                   help='round 1: train the all-mice network alone, not the one-mouse ones (kept in plan.json)')
    p.add_argument('--gru-only', action='store_true',
                   help='round 1: train the GRU alone, no disRNN strengths (kept in plan.json)')
    p.add_argument('--disrnn-only', action='store_true',
                   help='round 1: train the disRNN alone, no GRU sizes (kept in plan.json); its GRU comes from a '
                        'GRU-only run')
    p.add_argument('--learning-rate', type=float, default=None,
                   help="round 1: Adam's after the warm-up (default settings.DISRNN_LEARNING_RATE; kept in plan.json)")
    p.add_argument('--preset', default='model_id_uniform', help="sessions, as the BE/SC fits'")
    a = p.parse_args(argv)
    if (a.task_id is not None or a.print_array or a.print_missing) and not a.run_id:
        p.error('--task-id, --print-array and --print-missing need --run-id')
    if a.gru_only and a.strengths:
        p.error('--gru-only trains no disRNN: give no --strengths')
    if a.disrnn_only and (a.gru_sizes or a.gru_only):
        p.error('--disrnn-only trains no GRU: give no --gru-sizes and no --gru-only')
    if a.round_name == 'score' and not a.run_id:
        p.error('--round score needs --run-id: the run that holds round 1')
    for name, value in THREADS.items():
        os.environ.setdefault(name, value)
    run(a)


def run(a):
    from sound_categorisation.data.paths import build_metadata, resolve_run, run_dir, start_run
    from sound_categorisation.disrnn import sweep
    from sound_categorisation.disrnn.data import load_folds
    from sound_categorisation.inference.tasks import slurm_array

    folds = load_folds(a.cohort, a.split, preset=a.preset)          # first: it checks the cohort, before a run is made
    if a.print_missing:                              # a check: it creates no run and leaves `latest` alone
        directory = sweep.split_dir(run_dir('disrnn', a.cohort, a.run_id), a.split)
        if not (directory / 'plan.json').exists():
            raise SystemExit(f'no plan in {directory}: no round 1 was submitted there (check --run-id and --split)')
    elif a.round_name == 'score':                    # it reads round 1, so a mistyped id makes no run either
        directory = sweep.split_dir(resolve_run('disrnn', a.cohort, a.run_id), a.split)
    else:
        directory = sweep.split_dir(start_run('disrnn', a.cohort, a.run_id, fast=a.fast), a.split)
    run_path = directory.parent
    animal_ids = folds[0].train.animal_ids
    if a.round_name == 'choose':
        plan = sweep.fix_plan(directory, sweep.make_plan(a.fast, a.strengths, a.gru_sizes, a.copies, a.steps,
                                                         all_mice_only=a.all_mice_only, gru_only=a.gru_only,
                                                         learning_rate=a.learning_rate, disrnn_only=a.disrnn_only))
        grid = sweep.choose_grid(animal_ids, len(folds), plan)
        rows = None
    else:
        plan = sweep.read_plan(directory)
        rows = sweep.score_rows(sweep.read_chosen(directory))
        grid = sweep.score_grid(rows, plan)
    if a.print_array:
        print(grid.slurm_range())
        return
    todo = sweep.missing(directory, a.round_name, grid)
    if a.print_missing:
        print(slurm_array(todo) if todo else 'none')
        return
    if a.task_id is not None:
        if not 0 <= a.task_id < grid.n:
            raise SystemExit(f'task-id {a.task_id} out of range: the grid has {grid.n} tasks ({grid.describe()})')
        todo = [a.task_id]
    print(f'disrnn/{a.cohort}/{run_path.name}/{a.split}: round {a.round_name}, {grid.describe()}; '
          f'{len(todo)} to run, {a.jobs} at a time')
    jobs = [_job(a.round_name, i, grid.decode(i), folds, rows, plan, directory) for i in todo]
    t0 = time.time()
    if a.jobs == 1 or len(jobs) <= 1:
        for job in jobs:
            _run_job(*job)
    else:
        from joblib import Parallel, delayed
        Parallel(n_jobs=a.jobs)(delayed(_run_job)(*job) for job in jobs)
    if a.task_id is None:
        meta = build_metadata('disrnn_train', vars(a), run_id=run_path.name)
        (directory / f'meta_{a.round_name}.json').write_text(json.dumps(meta, indent=2, default=str))
    print(f'done in {time.time() - t0:.0f} s -> {directory}')


def _job(round_name, task_id, task, folds, rows, plan, directory):
    """The arguments of one task, with only its own sessions, so a local run's workers get small pickles."""
    if round_name == 'choose':
        fold = folds[task['fold']]
        return ('choose', task_id, task, fold.choose, fold.held_back, None, plan, directory)
    row = rows.iloc[task['row']]
    return ('score', task_id, task, folds[int(row['fold'])].train, None, row, plan, directory)


def _run_job(round_name, task_id, task, fit, held_back, row, plan, directory):
    from sound_categorisation.disrnn import sweep
    t0 = time.time()
    if round_name == 'choose':
        out = sweep.run_choose_task(task_id, task, fit, held_back, plan, directory)
    else:
        out = sweep.run_score_task(task_id, task, row, fit, plan, directory)
    print(f'  task {task_id} {task} -> {out.name} ({time.time() - t0:.0f} s)')
    return out


if __name__ == '__main__':
    main()
