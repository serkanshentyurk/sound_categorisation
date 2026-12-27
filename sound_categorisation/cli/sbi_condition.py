#!/usr/bin/env python
"""Condition the trained SBI networks on a cohort -> held-out MSE results.

For each (rep, model) this loads the phase-matched specialist
``snpe_networks/snpe_{rep}_{model}_{distribution}.pkl`` and runs ``condition_sbi``
on every animal, writing one neutral-schema pickle per (animal, model) into the
phase's results directory:

    <results root>/model_identification/<cohort>/<run_id>/sbi/<fit_target>/<distribution>/<rep>/<animal>_<model>.pkl
(``paths.model_id_dir``; sc-grid-search writes ``grid_search/...`` into the same run, sc-consensus reads
both).

Each result stamps which network produced it (rep, model, distribution, the net's
filename and its own stat vector) into the metadata, so a file is self-identifying, and
carries ``posterior``: SBI_N_POSTERIOR_SAMPLES_SAVED samples of the one all-session
conditioning (intervals, narrowing, the example posterior), whose median is the
``best_params`` on every CV rep. The single-session representation has no all-session
conditioning (``posterior`` is None): its results are one per session, each with that
session's own estimate as ``best_params`` and a held-out error from the two halves of the session.

The posterior draws and the simulations are seeded (--seed), so a second run gives the same numbers, and for the
pooled Uniform networks they are sc-sbi-pretrained's. Runs before 27 December 2026, the thesis's among them, drew
without a seed, so a rerun of one gives slightly other errors.

--distribution is required: condition ONE phase per launch (its networks + its
sessions). For real data the sessions default to the model_id_<distribution> preset unless
--preset is given; for synthetic the --cohort name should encode the phase. The sessions each
fit saw are listed in <run>/sessions/<distribution>.csv.

Conditioning is cheap (forward passes + held-out simulation), so this runs
serially -- no partials/gather. The BE-vs-SC winner and recovery come afterwards
from ``load_cv_results`` + ``compare_models`` (run per rep dir); cross-rep /
cross-method consensus from ``inference.consensus`` (sc-consensus).

Local (all six (rep, model) on a synthetic uniform cohort; a new run is created)::

    sc-sbi-condition --cohort synthetic_uniform \
        --distribution uniform --fit-target update_matrix

Cluster (SLURM array, one (rep, model) per task; one phase per submit; the run id is shared)::

    RUN=$(sc-new-run --report model_identification --cohort opto1-cohort)
    bash slurm/submit.sh sbi-condition --cohort opto1-cohort --distribution uniform --run-id $RUN
    bash slurm/submit.sh sbi-condition --cohort opto1-cohort --distribution hard_a  --run-id $RUN

--fast: FAST_N_REPEATS repeats to check the pipeline; run id suffixed _fast.

--split: how each animal's sessions are split into training and test sessions for the pooled network
(``selection.fold_sessions``): 'session' (the default, two folds) or 'last' (split 2: conditioned on the sessions
before the last, scored on the last). With 'last' the saved posterior is conditioned on those training sessions, not
on all of them, so a fit simulated on the last session (``sc-disrnn-score``) is held out; the single-session network
splits each session in half and is not run. A run holds one split (<run>/split.txt, ``paths.record_split``), as
the grid search's.
"""

from __future__ import annotations

import argparse
import time

from sound_categorisation.data.cohort import select_animals
from sound_categorisation.data.paths import (
    build_metadata,
    model_id_dir,
    record_split,
    start_run,
    trained_net_path,
    write_sessions_table,
)
from sound_categorisation.errors import one_line_errors
from sound_categorisation.inference.amortised import AmortisedSBI
from sound_categorisation.inference.cv_utils import save_cv_result
from sound_categorisation.inference.fold_utils import SPLITS
from sound_categorisation.inference.selection import (
    condition_posterior,
    condition_sbi,
    fold_sessions,
    seeded_draws,
)
from sound_categorisation.inference.tasks import CONDITION_GRID
from sound_categorisation.settings import (
    BASE_SEED,
    DISTRIBUTIONS,
    FIT_TARGETS,
    GS_N_BINS,
    GS_N_FOLDS,
    MODEL_TYPES,
    SBI_N_CV_REPEATS,
    SBI_N_POSTERIOR_SAMPLES,
    SBI_N_POSTERIOR_SAMPLES_SAVED,
    SBI_REPRESENTATIONS,
    SBI_TRAIN_REPS,
)

# A net trained by TRAIN_GRID task (rep, model, *) is conditioned by CONDITION_GRID task (rep, model).
REPRESENTATIONS = tuple(SBI_REPRESENTATIONS)
N_TASKS = CONDITION_GRID.n
FAST_N_REPEATS = 2


def decode_task(task_id):
    """SLURM array index -> (rep, model); see sound_categorisation.inference.tasks.CONDITION_GRID."""
    d = CONDITION_GRID.decode(task_id)
    return d['rep'], d['model']


def condition_cohort(records, rep, model, distribution, out_dir, fit_target,
                     n_repeats=SBI_N_CV_REPEATS,
                     n_posterior_samples=SBI_N_POSTERIOR_SAMPLES,
                     n_posterior_samples_saved=SBI_N_POSTERIOR_SAMPLES_SAVED,
                     n_folds=GS_N_FOLDS, n_bins=GS_N_BINS, seed=BASE_SEED,
                     metadata=None, split='session'):
    """Load the (rep, model, distribution) net and condition every animal; one pkl each.

    The network is the phase-matched specialist ``snpe_{rep}_{model}_{distribution}.pkl``.
    A per-animal failure (e.g. fewer than 2 sessions for the multi path) is
    warned and skipped, so one bad animal does not abort the cohort. An animal
    that yields no usable reps (all skipped) still writes an empty result, which
    load_cv_results drops cleanly. With ``split`` 'last' the saved posterior is
    conditioned on the training sessions only, and a single-session network is
    skipped (it has no split 2). ``seed`` starts each animal's posterior draws
    (SC's one higher than BE's) and its simulations (the same for both models,
    which are compared repeat by repeat).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    net_path = trained_net_path(rep, model, distribution)
    net = AmortisedSBI.load(net_path)
    if net.N == 1 and split != 'session':
        print(f'[sbi] {rep}/{model}/{distribution}: the single-session network splits each session in half, '
              f'so it has no split {split!r}: skipped')
        return

    # Per-result metadata: stamp exactly which network produced each file, so a
    # result is self-identifying (rep + model + phase + the net's own stat vector).
    net_meta = dict(metadata or {})
    net_meta.update(
        rep=rep, model=model, distribution=distribution, split=split,
        network_file=net_path.name,
        network_stat_names=list(net.stat_names),
        network_mode=net.mode, network_N=net.N, network_T=net.T,
    )

    draws = seed + MODEL_TYPES.index(str(model).upper())
    written = 0
    for record in records:
        # A single-session network is trained on one session: all of an animal's sessions pooled are
        # outside what it has seen, so it saves no all-session posterior. Its per-session estimates
        # are the best_params of its results.
        try:
            fitted = record.sessions if split == 'session' else fold_sessions(record.sessions, split=split)[0][0]
            with seeded_draws(draws):
                posterior = (None if net.N == 1 else
                             condition_posterior(fitted, net, n_samples=n_posterior_samples_saved))
            best = posterior['point_estimate'] if posterior else None
            with seeded_draws(draws):
                results = condition_sbi(
                    record.sessions, net, model, fit_target=fit_target,
                    n_folds=n_folds, n_repeats=n_repeats,
                    n_posterior_samples=n_posterior_samples,
                    n_bins=n_bins, seed=seed, best_params=best, split=split)
        except ValueError as e:
            print(f'[sbi] {rep}/{model}/{distribution}: SKIP {record.animal_id} ({e})')
            continue
        save_cv_result(
            out_dir / f'{record.animal_id}_{model}.pkl',
            record.animal_id, model, results, fit_target,
            true_model=record.true_model, true_params=record.true_params,
            metadata=net_meta, posterior=posterior)
        written += 1
        print(f'[sbi] {rep}/{model}/{distribution}: {record.animal_id} -> {len(results)} reps')
    print(f'[sbi] {rep}/{model}/{distribution}: wrote {written}/{len(records)} animals -> {out_dir}')


@one_line_errors
def main(argv=None):
    p = argparse.ArgumentParser(
        description='Condition SBI nets on a cohort -> held-out MSE results.')
    p.add_argument('--cohort', required=True,
                   help='a synthetic cohort (sc-make-synthetic-cohort) or a cohort name from config.yaml')
    p.add_argument('--run-id', default=None, help='existing run id to write into (required with --task-id)')
    p.add_argument('--fit-target', default='update_matrix', choices=FIT_TARGETS)
    p.add_argument('--rep', default='all', choices=(*REPRESENTATIONS, 'all'),
                   help=f"representation, or 'all' = the trained ones {SBI_TRAIN_REPS}")
    p.add_argument('--model', default='all', choices=(*MODEL_TYPES, 'all'))
    p.add_argument('--distribution', default=None, choices=DISTRIBUTIONS,
                   help='Phase to condition. Selects the matching networks '
                        '(snpe_{rep}_{model}_{distribution}.pkl) and, for real '
                        'data unless --preset is given, the matching sessions '
                        "(model_id_<distribution>). Condition one phase per launch.")
    p.add_argument('--print-array', action='store_true', help='print the SLURM --array range and exit')
    p.add_argument('--task-id', type=int, default=None,
                   help=f'SLURM array index 0-{N_TASKS - 1}; '
                        'overrides --rep/--model.')
    p.add_argument('--config', default=None, help='config.yaml path (real).')
    p.add_argument('--preset', default=None,
                   help='Session-selection preset (real). '
                        'Default: model_id_<distribution>.')
    p.add_argument('--n-repeats', type=int, default=None,
                   help='Override repeats (multi-session path).')
    p.add_argument('--seed', type=int, default=BASE_SEED,
                   help='of the posterior draws and the simulations (default %(default)s)')
    p.add_argument('--split', default='session', choices=list(SPLITS),
                   help="the sessions' split into training and test (pooled network): 'session' (two folds) or "
                        "'last' (the last session held out); one per run, as the grid search's")
    p.add_argument('--fast', action='store_true',
                   help=f'Use {FAST_N_REPEATS} repeats to check the pipeline; run id gets _fast.')
    p.add_argument('--count', action='store_true',
                   help='Print the number of array tasks and exit.')
    args = p.parse_args(argv)
    if args.print_array:
        print(CONDITION_GRID.slurm_range())
        return

    if args.count:
        print(N_TASKS)
        return

    if not args.distribution:
        p.error('--distribution is required (uniform / hard_a / hard_b) — '
                'condition one phase per launch.')


    if args.task_id is not None and not args.run_id:
        p.error('--task-id needs --run-id (every array task must write into the same run)')
    if args.fast:
        n_repeats = FAST_N_REPEATS
    else:
        n_repeats = args.n_repeats or SBI_N_CV_REPEATS

    if args.task_id is not None:
        jobs = [decode_task(args.task_id)]
    else:
        reps = tuple(SBI_TRAIN_REPS) if args.rep == 'all' else (args.rep,)
        models = MODEL_TYPES if args.model == 'all' else (args.model,)
        jobs = [(r, m) for r in reps for m in models]

    # Real sessions default to the phase-matched preset; synthetic uses --cohort
    # (whose name should encode the phase). --preset overrides for real.
    preset = args.preset or f'model_id_{args.distribution}'
    cohort_label = args.cohort
    records, sessions_table = select_animals(args.cohort, config_path=args.config, preset=preset)
    print(f'[sbi] {len(records)} animals | cohort={cohort_label} phase={args.distribution} preset={preset} '
          f'| jobs={jobs} | n_repeats={n_repeats}')

    for rep, model in jobs:                             # before a run is made
        trained_net_path(rep, model, args.distribution)
    run = start_run('model_identification', cohort_label, args.run_id, fast=args.fast)
    record_split(run, args.split)
    write_sessions_table(run, args.distribution, sessions_table)
    meta = build_metadata('sbi_condition', vars(args), run_id=run.name)
    t0 = time.time()
    for rep, model in jobs:
        out_dir = model_id_dir(run, 'sbi', args.fit_target, args.distribution, rep)
        condition_cohort(records, rep, model, args.distribution, out_dir,
                         args.fit_target, n_repeats=n_repeats, seed=args.seed,
                         metadata=meta, split=args.split)
    print(f'[sbi] done in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
