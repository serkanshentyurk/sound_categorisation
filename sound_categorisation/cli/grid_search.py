#!/usr/bin/env python3
"""
Grid-search model identification — synthetic or real data, one file.

Three entry points share the per-seed unit (_gs_seed):
  - run_gs_cohort(): serial, all seeds in-process, writes PARTIALS and FINAL pickles
                     (the local run; same layout as a cluster run).
  - main() --task-id: one (animal, model, seed) per SLURM array task, writes a
                      PARTIAL. The full cluster run.
  - main() --gather:  concatenate partials into the FINAL neutral pickle.

Output: <results root>/model_identification/<cohort>/<run_id>/grid_search/<fit_target>/<distribution>/
(``paths.model_id_dir``; sc-sbi-condition writes ``sbi/...`` into the same run, sc-consensus reads both).
  finals:   {animal}_{model}.pkl
  partials: partials/{animal}_{model}_seed{seed}.pkl
<cohort> is a synthetic cohort or a config.yaml cohort; the kind is detected from the name.
All finals are written via save_cv_result (neutral cross-method schema), so
load_cv_results reads quick, full, synthetic and real identically. Each result's
metadata stamps model, distribution and fit_target.

--distribution is required: fit ONE phase per launch (its sessions + its output
subdir). For real data the sessions default to the model_id_<distribution> preset
(config.yaml) unless --preset is given; for synthetic the --cohort name should encode the phase.
Either way the sessions each fit saw are listed in <run>/sessions/<distribution>.csv.

Cluster usage (real, one phase; repeat for hard_a and hard_b). The run id is created once and
shared by every array task — ``slurm/submit.sh grid-search ...`` does all of this:
    RUN=$(sc-new-run --report model_identification --cohort opto1-cohort)
    bash slurm/submit.sh grid-search --cohort opto1-cohort --distribution uniform --fit-target update_matrix --run-id $RUN
    sc-grid-search --cohort opto1-cohort --distribution uniform --fit-target update_matrix --run-id $RUN --gather

Locally: omit --run-id (a new run is created) and --task-id (all seeds run in-process).
--fast: the tiny grid and FAST_GS_N_SEEDS, run id suffixed _fast. --coarse: the coarse grid.
Synthetic cohorts: --cohort <name> (name should encode the phase).

--split: how each animal's sessions are split into training and test sessions (``fold_utils.split_masks``):
'session' (the default: two folds, the first sessions against the last, then the other way round) or 'last'
(split 2: one fold, fitted on the sessions before the last and scored on the last). A run holds one split, recorded
in <run>/split.txt (``paths.record_split``); give the same --split to every stage of a run, --gather included.
"""

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from sound_categorisation.data.cohort import select_animals
from sound_categorisation.data.paths import (
    build_metadata,
    model_id_dir,
    record_split,
    start_run,
    write_sessions_table,
)
from sound_categorisation.inference.cv_utils import save_cv_result
from sound_categorisation.inference.fold_utils import SPLITS
from sound_categorisation.inference.grid_search import (
    COARSE_GRID,
    DEFAULT_GRID,
    FAST_GRID,
    GRIDS,
    compute_grid_search_cv,
)
from sound_categorisation.settings import (
    BASE_SEED,
    DISTRIBUTIONS,
    FAST_GS_N_SEEDS,
    FIT_TARGETS,
    GS_BURN_IN,
    GS_N_BINS,
    GS_N_FOLDS,
    GS_N_SEEDS,
    SBI_PRIOR,
)

MODELS = ('BE', 'SC')


def _gs_seed(record, model, seed, grid, fit_target,
             burn_in=GS_BURN_IN, n_folds=GS_N_FOLDS, n_bins=GS_N_BINS, split='session'):
    """Run one (animal, model, seed) GS-CV; return a neutral result dict.

    Maps the grid-search compute keys (avg_test_error / best_params_single)
    into the neutral schema (test_error / best_params). ``fold_errors`` keeps the held-out
    error of each CV half (fold order; one fold with split 'last'), so a split call can be
    traced to the halves.
    """
    try:
        r = compute_grid_search_cv(
            record.sessions, model, grid=grid, n_folds=n_folds, seed=seed,
            burn_in=burn_in, n_bins=n_bins, fit_target=fit_target, split=split,
        )
        return {'rep': seed, 'test_error': r['avg_test_error'],
                'best_params': r['best_params_single'],
                'fold_errors': [float(e) for e in r['test_errors']]}
    except Exception as e:
        return {'rep': seed, 'test_error': np.nan,
                'best_params': None, 'error_msg': str(e)}


def _save(out_path, animal_id, model, results, fit_target, true_model,
          true_params, distribution, split='session'):
    save_cv_result(
        out_path, animal_id, model, results, fit_target,
        true_model=true_model, true_params=true_params,
        metadata=build_metadata(
            'run_gs.py',
            {'model': model, 'distribution': distribution,
             'n_results': len(results), 'fit_target': fit_target, 'split': split},
        ),
    )


def _save_partial(record, model, seed, result, out_dir, fit_target, distribution, split='session'):
    out_path = Path(out_dir) / 'partials' / f'{record.animal_id}_{model}_seed{seed}.pkl'
    _save(out_path, record.animal_id, model, [result], fit_target,
          record.true_model, record.true_params, distribution, split)
    return out_path


def run_gs_partial(record, model, seed, out_dir, grid, fit_target, distribution, split='session', **kw):
    """Cluster array task: one seed -> a partial pickle under partials/."""
    result = _gs_seed(record, model, seed, grid, fit_target, split=split, **kw)
    return _save_partial(record, model, seed, result, out_dir, fit_target, distribution, split)


def run_gs_cohort(records, out_dir, n_seeds, fit_target, distribution, coarse=True,
                  grid=None, models=MODELS, base_seed=BASE_SEED, n_jobs=1, split='session', **kw):
    """Local run: every (animal, model, seed) in-process, ``n_jobs`` of them at a time (joblib;
    -1 = all cores; results do not depend on n_jobs). Writes the same per-seed partials the
    cluster array writes (``partials/``) and then the FINAL pickle per (animal, model), so a
    local run and a cluster run leave identical directories.

    ``distribution`` (uniform / hard_a / hard_b) is stamped into each result's
    metadata; it must match the phase the sessions were selected for. ``grid``
    overrides the grid explicitly (e.g. FAST_GRID); otherwise COARSE/DEFAULT by
    ``coarse``.
    """
    grid_set = grid or (COARSE_GRID if coarse else DEFAULT_GRID)
    jobs = [(record, model, base_seed + s)
            for record in records for model in models for s in range(1, n_seeds + 1)]
    if n_jobs == 1:
        done = [_gs_seed(r, m, sd, grid_set[m], fit_target, split=split, **kw) for r, m, sd in jobs]
    else:
        from joblib import Parallel, delayed
        done = Parallel(n_jobs=n_jobs)(
            delayed(_gs_seed)(r, m, sd, grid_set[m], fit_target, split=split, **kw) for r, m, sd in jobs)
    by_pair = {}
    for (record, model, sd), result in zip(jobs, done):
        _save_partial(record, model, sd, result, out_dir, fit_target, distribution, split)
        by_pair.setdefault((record.animal_id, model), []).append(result)
    out_paths = []
    for record in records:
        for model in models:
            results = by_pair[(record.animal_id, model)]
            out_path = Path(out_dir) / f'{record.animal_id}_{model}.pkl'
            _save(out_path, record.animal_id, model, results, fit_target,
                  record.true_model, record.true_params, distribution, split)
            errs = [r['test_error'] for r in results if not np.isnan(r['test_error'])]
            mean = np.mean(errs) if errs else np.nan
            print(f'  {record.animal_id} / {model}: mean_error={mean:.5f} '
                  f'({len(errs)}/{n_seeds}) -> {out_path.name}')
            out_paths.append(out_path)
    return out_paths


def missing_task_ids(out_dir, records, n_seeds, base_seed=BASE_SEED):
    """Array indices whose partial pickle does not exist (a task that never ran, was held, or
    died). The index -> (animal, model, seed) mapping is gs_grid's, the same the array uses."""
    pdir = Path(out_dir) / 'partials'
    missing = []
    for t in range(len(records) * len(MODELS) * n_seeds):
        a, model, s = _decode_task(t, len(records), n_seeds)
        if not (pdir / f'{records[a].animal_id}_{model}_seed{base_seed + s + 1}.pkl').exists():
            missing.append(t)
    return missing


def gather_results(out_dir, distribution, n_seeds=None, split='session'):
    """Concatenate partials/ into FINAL {animal}_{model}.pkl per (animal, model). Seeds that stopped with an
    error (NaN in the results, ``error_msg`` set) are listed as a warning, and with ``n_seeds`` given, so is
    every (animal, model) short of it."""
    out_dir = Path(out_dir)
    pdir = out_dir / 'partials'
    if not pdir.exists():
        print(f'No partials directory at {pdir}')
        return []

    groups = {}
    n_partials = 0
    for pkl in sorted(pdir.glob('*.pkl')):
        with open(pkl, 'rb') as f:
            d = pickle.load(f)
        n_partials += 1
        key = (d['animal_id'], d['model'])
        g = groups.setdefault(key, {
            'results': [], 'true_model': d.get('true_model'),
            'true_params': d.get('true_params'), 'fit_target': d.get('fit_target'),
        })
        g['results'].extend(d['results'])

    out_paths = []
    for (aid, model), g in groups.items():
        g['results'].sort(key=lambda r: r['rep'])
        out_path = out_dir / f'{aid}_{model}.pkl'
        _save(out_path, aid, model, g['results'], g['fit_target'],
              g['true_model'], g['true_params'], distribution, split)
        out_paths.append(out_path)

    print(f'Gathered {n_partials} partials -> {len(out_paths)} finals in {out_dir}')
    failed = [(a, m, r['rep'], r['error_msg']) for (a, m), g in sorted(groups.items())
              for r in g['results'] if r.get('error_msg')]
    if failed:
        print(f'WARNING: {len(failed)} seeds stopped with an error and are NaN in the results: '
              + ', '.join(f'{a}/{m}/seed{s}' for a, m, s, _ in failed[:10]) + (' ...' if len(failed) > 10 else ''))
        print(f'  first error: {failed[0][3]}')
    if n_seeds:
        short = {k: len(g['results']) for k, g in groups.items() if len(g['results']) < n_seeds}
        if short:
            print(f'WARNING: {len(short)} (animal, model) pairs have fewer than {n_seeds} seeds: '
                  + ', '.join(f'{a}/{m}={n}' for (a, m), n in sorted(short.items())))
            print('  -> bash slurm/submit.sh grid-search ... --run-id ID --missing resubmits their tasks')
    return out_paths


def _decode_task(task_id, n_animals, n_seeds):
    """Flat SLURM array index -> (animal_idx, model, seed_idx); see sound_categorisation.inference.tasks.gs_grid."""
    from sound_categorisation.inference.tasks import gs_grid
    d = gs_grid(list(range(n_animals)), n_seeds, MODELS).decode(task_id)
    return d['animal'], d['model'], d['seed']


def main(argv=None):
    p = argparse.ArgumentParser(description='GS model identification (synthetic or real)')
    p.add_argument('--cohort', required=True,
                   help='a synthetic cohort (sc-make-synthetic-cohort) or a cohort name from config.yaml')
    p.add_argument('--distribution', default=None, choices=list(DISTRIBUTIONS),
                   help='Phase to fit (required). Selects the sessions (real: '
                        'model_id_<distribution> unless --preset) and the output '
                        'subdir, matching sc-sbi-condition. Fit one phase per launch.')
    p.add_argument('--config', default=None, help='real: config.yaml path')
    p.add_argument('--preset', default=None,
                   help='real: session-selection preset '
                        '(default model_id_<distribution>).')
    p.add_argument('--run-id', default=None, help='existing run id to write into (required with --task-id)')
    p.add_argument('--fast', action='store_true', help='tiny grid + FAST_GS_N_SEEDS; run id gets _fast')
    p.add_argument('--coarse', action='store_true', help='coarse grid instead of the full grid')
    p.add_argument('--fit-target', required=True, choices=list(FIT_TARGETS))
    p.add_argument('--task-id', type=int, default=None, help='SLURM array task id')
    p.add_argument('--print-array', action='store_true', help='print the SLURM --array range and exit')
    p.add_argument('--gather', action='store_true', help='combine partials into finals')
    p.add_argument('--print-missing', action='store_true',
                   help="print the array indices with no partial yet as a SLURM --array list ('0-3,7'), or "
                        "'none', and exit (needs --run-id; slurm/submit.sh ... --missing resubmits them)")
    p.add_argument('--count', action='store_true',
                   help='print the array size (n_animals*n_models*n_seeds) and exit')
    p.add_argument('--n-jobs', type=int, default=1,
                   help='local run only: parallel (animal, model, seed) fits (-1 = all cores)')
    p.add_argument('--grid', default=None, choices=tuple(GRIDS),
                   help=f"full grid to sweep: the ranges of a prior variant (default: the prior in use, "
                        f"'{SBI_PRIOR}'), or 'manuscript' for the grid every run before mid-November "
                        "2026 used. Pass the same value to every stage of a run")
    p.add_argument('--n-seeds', type=int, default=None,
                   help=f'default {GS_N_SEEDS} (real and synthetic cohorts) / '
                        f'{FAST_GS_N_SEEDS} (--fast)')
    p.add_argument('--split', default='session', choices=list(SPLITS),
                   help="the sessions' split into training and test: 'session' (two folds) or 'last' (the last "
                        "session held out); one per run, the same for every stage")
    args = p.parse_args(argv)

    if not args.distribution:
        p.error('--distribution is required (uniform / hard_a / hard_b) — '
                'fit one phase per launch.')
    preset = args.preset or f'model_id_{args.distribution}'

    label = args.cohort
    if args.task_id is not None and not args.run_id:
        p.error('--task-id needs --run-id (every array task must write into the same run)')
    if args.n_seeds:
        n_seeds = args.n_seeds
    elif args.fast:
        n_seeds = FAST_GS_N_SEEDS
    else:
        n_seeds = GS_N_SEEDS
    coarse = args.coarse

    if args.gather:
        if not args.run_id:
            p.error('--gather needs --run-id')
        run = start_run('model_identification', label, args.run_id, fast=args.fast)
        try:
            record_split(run, args.split)
        except ValueError as e:
            p.error(str(e))
        gather_results(model_id_dir(run, 'grid_search', args.fit_target, args.distribution),
                       args.distribution, n_seeds=n_seeds, split=args.split)
        return

    records, sessions_table = select_animals(args.cohort, config_path=args.config, preset=preset)

    if args.print_missing:
        if not args.run_id:
            p.error('--print-missing needs --run-id')
        run = start_run('model_identification', label, args.run_id, fast=args.fast)
        out_dir = model_id_dir(run, 'grid_search', args.fit_target, args.distribution)
        from sound_categorisation.inference.tasks import slurm_array
        missing = missing_task_ids(out_dir, records, n_seeds)
        print(slurm_array(missing) if missing else 'none')
        return
    if args.count:
        print(len(records) * len(MODELS) * n_seeds)
        return
    if args.print_array:
        from sound_categorisation.inference.tasks import gs_grid
        print(gs_grid([r.animal_id for r in records], n_seeds, MODELS).slurm_range())
        return

    run = start_run('model_identification', label, args.run_id, fast=args.fast)
    try:
        record_split(run, args.split)
    except ValueError as e:
        p.error(str(e))
    write_sessions_table(run, args.distribution, sessions_table)
    out_dir = model_id_dir(run, 'grid_search', args.fit_target, args.distribution)
    grid_set = (FAST_GRID if args.fast
                else (COARSE_GRID if coarse else (GRIDS[args.grid] if args.grid else DEFAULT_GRID)))
    ng = (len(grid_set['BE'].sigma_percep_values) *
          len(grid_set['BE'].A_repulsion_values) *
          len(grid_set['BE'].model_param1_values) *
          len(grid_set['BE'].model_param2_values))
    print(f'=== GS [{run.name}] {label} phase={args.distribution} preset={preset} '
          f'/ {args.fit_target} | split={args.split} | grid={ng} pts x {n_seeds} seeds ===')
    print(f'  {len(records)} animals x {len(MODELS)} models x {n_seeds} seeds, '
          f'grid={"fast" if args.fast else ("coarse" if coarse else f"full ({args.grid or SBI_PRIOR})")}')
    print(f'  out={out_dir}')

    t0 = time.time()
    if args.task_id is not None:
        total = len(records) * len(MODELS) * n_seeds
        if args.task_id >= total:
            print(f'task-id {args.task_id} out of range (total {total})')
            sys.exit(1)
        animal_idx, model, seed_idx = _decode_task(args.task_id, len(records), n_seeds)
        record = records[animal_idx]
        seed = BASE_SEED + seed_idx + 1
        path = run_gs_partial(record, model, seed, out_dir, grid_set[model],
                              args.fit_target, args.distribution, split=args.split)
        print(f'  task {args.task_id} -> {record.animal_id}/{model}/seed{seed} -> {path.name}')
    else:
        run_gs_cohort(records, out_dir, n_seeds, args.fit_target,
                      args.distribution, coarse=coarse, grid=grid_set, n_jobs=args.n_jobs, split=args.split)
    print(f'  Done in {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
