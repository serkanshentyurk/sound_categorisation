"""
sc-disrnn-score: the trained disRNNs and GRUs (round 2 of the sweep) scored on the test sessions, beside BE and SC
(thesis analysis 5, step 5; ``disrnn/score.py`` says how).

    sc-disrnn-score --cohort all-mice --split session --run-id ID --floor-run ID --fits-run ID --jobs 8

``--floor-run``: a noise-floor run of the cohort, for the floor and no history's update-matrix error, and on a
synthetic cohort the true model's, all on the networks' split (its rows of ``--split``). ``--fits-run``: a
model-identification run, its grid search gathered and its SBI conditioned on the networks' split (``--split last``
needs one made with ``--split last``), for BE and SC: a run id of the cohort, or ``<cohort>/<run id>`` of another
cohort holding these animals (a synthetic subset's source, e.g. ``synthetic_uniform_learning_k100/2026-11-17_2358_
195866b``). Both optional: without them the summary has the networks and no history's likelihood. Writes ``<split>/scores.csv`` (every network, copy, fold and mouse), ``<split>/summary.csv``
(one row per mouse, model and stat: ``um_error``, ``over_floor``, ``likelihood``), ``<split>/matrices.csv`` (the
update matrices for the figures: the mouse's held-out one, the networks', and with ``--fits-run`` BE's and SC's) and
``<split>/meta_summary.json``. The after-errors check (``disrnn/score.py``), from the same plays and simulations:
``<split>/after_errors.csv`` (per mouse, fold and model, the shift towards the previous choice after errors and after
correct trials) and ``<split>/matrices_post_error.csv`` (the update matrices after errors, with each column's pairs);
the files above are unchanged by it.
``--preset`` must be the one the networks were trained with (the default for all three disRNN commands). Laptop, in
the sound_cat_disrnn environment; ``--jobs`` networks (then BE/SC fits) at a time, one thread each.
"""

from __future__ import annotations

import argparse
import json
import os
import time

from sound_categorisation.errors import one_line_errors


@one_line_errors
def main(argv=None):
    from sound_categorisation.disrnn.data import SPLITS
    from sound_categorisation.settings import DISRNN_PLAYS

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True)
    p.add_argument('--split', required=True, choices=list(SPLITS))
    p.add_argument('--run-id', required=True, help='the disrnn run')
    p.add_argument('--floor-run', default=None, help='a noise_floor run id of the cohort')
    p.add_argument('--fits-run', default=None,
                   help='a model_identification run: its id (of this cohort), or <cohort>/<run id> for another '
                        "cohort's whose animals include these (a synthetic subset's source)")
    p.add_argument('--distribution', default='uniform', help="the BE/SC fits' distribution (with --fits-run)")
    p.add_argument('--preset', default='model_id_uniform', help="sessions, as the BE/SC fits' and the training's")
    p.add_argument('--plays', type=int, default=DISRNN_PLAYS, help='plays of the test sessions per network')
    p.add_argument('--jobs', type=int, default=1)
    a = p.parse_args(argv)
    from sound_categorisation.cli.disrnn_train import THREADS
    for name, value in THREADS.items():
        os.environ.setdefault(name, value)
    run(a)


def run(a):
    import pandas as pd

    from sound_categorisation.data.cohort import select_animals
    from sound_categorisation.data.paths import build_metadata, model_id_dir, read_split, resolve_run
    from sound_categorisation.disrnn import score, sweep
    from sound_categorisation.disrnn.data import cohort_folds
    from sound_categorisation.inference.cv_utils import load_cv_results
    from sound_categorisation.inference.noise_floor import model_errors

    run_path = resolve_run('disrnn', a.cohort, a.run_id)
    directory = sweep.split_dir(run_path, a.split)
    plan = sweep.read_plan(directory)
    chosen = sweep.read_chosen(directory)
    grid = sweep.score_grid(sweep.score_rows(chosen), plan)
    absent = sweep.missing(directory, 'score', grid)
    if absent:
        raise SystemExit(f'{len(absent)} of {grid.n} round-2 networks are missing (first: {absent[:10]}); '
                         f'train them first (sc-disrnn-train --round score)')
    floor, errors, used = None, {}, {'floor_run_id': None, 'fits_run_id': None}       # read first: a bad id fails now
    if a.floor_run:
        floor_path = resolve_run('noise_floor', a.cohort, a.floor_run)
        floor = pd.read_csv(floor_path / 'noise_floor.csv')
        if not (floor['split'] == a.split).any():
            raise SystemExit(f'noise_floor/{a.cohort}/{floor_path.name} has no {a.split!r} split: make one with '
                             f'sc-noise-floor --splits {a.split}')
        used['floor_run_id'] = floor_path.name
        print(f'floor: noise_floor/{a.cohort}/{floor_path.name}, split {a.split}')
    if a.fits_run:
        fits_cohort, fits_id = a.fits_run.split('/', 1) if '/' in a.fits_run else (a.cohort, a.fits_run)
        fits = resolve_run('model_identification', fits_cohort, fits_id)
        if read_split(fits) != a.split:
            raise SystemExit(f'model_identification/{fits_cohort}/{fits.name} holds the {read_split(fits)!r} '
                             f'split; scoring split {a.split!r} needs BE and SC fitted on it (--split {a.split})')
        for name, folder in (('grid search', model_id_dir(fits, 'grid_search', 'update_matrix', a.distribution)),
                             ('SBI pooled', model_id_dir(fits, 'sbi', 'update_matrix', a.distribution, 'pooled'))):
            comparison = load_cv_results(folder).comparison
            if not len(comparison):
                raise SystemExit(f'no BE and SC results in {folder}: grid search gathered, SBI conditioned?')
            errors[name] = model_errors(comparison)
        used['fits_run_id'] = f'{fits_cohort}/{fits.name}'
        print(f'BE and SC: model_identification/{fits_cohort}/{fits.name}')
    records, _ = select_animals(a.cohort, preset=a.preset)
    ids = {r.animal_id for r in records}
    errors = {name: e[e['animal'].isin(ids)] for name, e in errors.items()}       # another cohort's fits: these mice
    folds = cohort_folds(records, a.split)
    parts = score.test_parts(records, folds, a.split)
    print(f'disrnn/{a.cohort}/{run_path.name}/{a.split}: scoring {grid.n} networks, {a.plays} plays each, '
          f'{a.jobs} at a time')
    t0 = time.time()
    jobs = []
    for task_id in range(grid.n):
        params, labels = sweep.load_scored(directory, task_id)
        jobs.append((task_id, params, labels, {labels['fold']: parts[labels['fold']]}, a.plays))
    if a.jobs == 1:
        results = [score.score_network(*job) for job in jobs]
    else:
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=a.jobs)(delayed(score.score_network)(*job) for job in jobs)
    scores = pd.DataFrame([r for rows, _, _ in results for r in rows], columns=list(score.SCORE_COLUMNS))
    scores.to_csv(directory / 'scores.csv', index=False)
    fits_matrices, fits_after = (score.fit_readouts(parts, fits, distribution=a.distribution, n_sims=a.plays,
                                                    jobs=a.jobs) if a.fits_run else (None, None))
    matrices = score.matrix_table({task_id: m for task_id, (_, m, _) in enumerate(results)}, scores, chosen, parts,
                                  fits_matrices)
    matrices.to_csv(directory / 'matrices.csv', index=False)
    towards, after_matrices = score.after_errors_tables({task_id: e for task_id, (_, _, e) in enumerate(results)},
                                                        scores, chosen, parts, fits_after)
    towards.to_csv(directory / 'after_errors.csv', index=False)
    after_matrices.to_csv(directory / 'matrices_post_error.csv', index=False)

    table = score.summary(scores, chosen, score.no_history(parts), floor, errors, split=a.split)
    table.to_csv(directory / 'summary.csv', index=False)
    meta = build_metadata('disrnn_score', {**vars(a), **used}, run_id=run_path.name)
    (directory / 'meta_summary.json').write_text(json.dumps(meta, indent=2, default=str))   # meta_score.json: round 2

    stats = [s for s in ('over_floor', 'um_error', 'likelihood') if (table['stat'] == s).any()]
    medians = table[table['stat'].isin([stats[0], 'likelihood'])].pivot_table(
        index='model', columns='stat', values='value', aggfunc='median')
    print('medians over the mice:')
    print(medians.round(3).to_string())
    print('after errors, the shift towards the previous choice (> 0) or the previous category (< 0), medians over '
          'the mice:')
    print(score.towards_by_mouse(towards).median().round(3).to_string())
    again = sweep.retried(directory, 'score')
    print(f'round-2 networks trained again after diverging: {len(again)}'
          + (f' (tasks {", ".join(map(str, again))})' if again else ''))
    print(f'done in {time.time() - t0:.0f} s -> {directory / "summary.csv"}')
    return directory


if __name__ == '__main__':
    main()
