"""
Build synthetic runs for the notebooks and CI — no data, no cluster, a few minutes.

    sc-make-synthetic-run --results /tmp/sc_results --data /tmp/sc_data [--no-model-id]
    SC_NB_SYNTHETIC=1 SC_RESULTS_ROOT=/tmp/sc_results SC_DATA_ROOT=/tmp/sc_data jupyter lab notebooks/

Writes ``opto_contrasts/synthetic`` (with its summary), ``switch_adaptation/synthetic`` (blocked and daily
animals), ``light_artefact/synthetic``, ``blocked_update/synthetic`` and ``hard_predictions/synthetic`` (prior draws
in place of fits) and (unless --no-model-id) ``model_identification/synthetic_uniform`` and
``noise_floor/synthetic_uniform`` under --results, in exactly the layout real runs use.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from sound_categorisation.data.synthetic import synthetic_experiment
from sound_categorisation.errors import one_line_errors

__all__ = ['write_synthetic_runs']


def _blocked_update_run(exp, ids, opto_run: Path, results_root: Path) -> Path:
    """A ``blocked_update`` run on the synthetic animals. They have no model fits, so two draws from each model's
    prior stand in for the posterior: it checks the pipeline, it says nothing about the animals."""
    from sound_categorisation.cli.blocked_update import write_run
    from sound_categorisation.data.paths import start_run
    from sound_categorisation.inference.blocked_update import MODELS
    from sound_categorisation.models.priors import sample_prior

    rng = np.random.default_rng(0)
    draws = {}
    for aid in ids:
        for model in MODELS:
            names, thetas = sample_prior(model, None, 2, rng)
            draws[(aid, model)] = [dict(zip(names, map(float, t))) for t in thetas]
    brun = start_run('blocked_update', 'synthetic', fast=True, root=results_root)
    write_run(brun, exp, ids, draws, opto_run, burn_in=200, args={'fits': 'two prior draws per model (synthetic)'})
    return brun


def _hard_predictions_run(exp, results_root: Path, ids=('ST00', 'ST01', 'SB00')) -> Path:
    """A ``hard_predictions`` run on two daily animals and one blocked animal. They have no model fits, so two draws
    from each model's prior stand in for the posterior and the regular Uniform sessions for the fitted ones; blocks
    are shorter than real ones, so the switch report's synthetic settings apply. It checks the pipeline, it says
    nothing about the animals."""
    from sound_categorisation.cli.hard_predictions import write_run
    from sound_categorisation.data.paths import start_run
    from sound_categorisation.inference.hard_predictions import MODELS
    from sound_categorisation.models.priors import sample_prior

    rng = np.random.default_rng(1)
    draws = {}
    for aid in ids:
        for model in MODELS:
            names, thetas = sample_prior(model, None, 2, rng)
            draws[(aid, model)] = [dict(zip(names, map(float, t))) for t in thetas]
    fitted = {aid: [s for s in exp.animals[aid].sessions if s.session_type == 'regular' and s.distribution == 'Uniform']
              for aid in ids}
    hrun = start_run('hard_predictions', 'synthetic', fast=True, root=results_root)
    write_run(hrun, exp, list(ids), draws, fitted, burn_in=200,
              switch_kw={'min_block_trials': 300, 'max_trials': 800},
              args={'fits': 'two prior draws per model (synthetic)'})
    return hrun


def write_synthetic_runs(results_root, data_root, *, with_model_id: bool = True) -> dict:
    """Build the runs the notebooks and CI read, from synthetic data only: an ``opto_contrasts`` run
    (fast on every animal, one full condition, the post-laser condition on Uniform with intervals) and its summary,
    a ``switch_adaptation`` run (the blocked and the daily animals together), a ``light_artefact`` run, a
    ``blocked_update`` run and a ``hard_predictions`` run (prior draws in place of fits), and — with
    ``with_model_id`` — a
    synthetic cohort, a fast grid search and its consensus under ``model_identification/synthetic_uniform``, and its
    noise floor (``noise_floor/synthetic_uniform``).
    Returns the run directories. ``sc-make-synthetic-run`` is the CLI; ``SC_NB_SYNTHETIC=1`` makes the
    notebooks read these instead of the real cohorts.
    """
    import os
    from types import SimpleNamespace

    results_root, data_root = Path(results_root), Path(data_root)
    os.environ['SC_RESULTS_ROOT'] = str(results_root)
    os.environ['SC_DATA_ROOT'] = str(data_root)
    results_root.mkdir(parents=True, exist_ok=True)
    data_root.mkdir(parents=True, exist_ok=True)

    from sound_categorisation.data.paths import latest_run, start_run
    from sound_categorisation.reports.cli import run_animal, run_group
    from sound_categorisation.reports.compute import Settings
    from sound_categorisation.reports.summary import write_summary
    from sound_categorisation.reports.switches import run_switches

    exp = synthetic_experiment()
    ids = list(exp.animals)
    run = start_run('opto_contrasts', 'synthetic', fast=True, root=results_root)
    a = SimpleNamespace(cohort='synthetic', snapshot=None, config=None, fast=True, run_path=run, run_id=run.name)
    fast = Settings.fast()
    for dist in ('Uniform', 'Hard-B'):
        per = run_animal(exp, ids, dist, 'opto', 'ppc', None, a, fast)
        run_group(exp, ids, dist, 'opto', 'ppc', None, a, fast, per)
    per = run_animal(exp, ids[:2], 'Uniform', 'opto', 'alm', 'uni', a, fast)
    run_group(exp, ids[:2], 'Uniform', 'opto', 'alm', 'uni', a, fast, per)
    full = Settings(n_boot=20, n_perm=20, curve_bootstrap=10)   # the slow pages once, on one animal
    per = run_animal(exp, ids[:1], 'Hard-A', 'opto', 'ppc', None, a, full)
    run_group(exp, ids, 'Hard-A', 'opto', 'ppc', None, a, full, per)
    post = Settings(n_boot=20, n_perm=20, readouts=False, trajectory=False, curve_bootstrap=0)
    per = run_animal(exp, ids, 'Uniform', 'post_opto', 'ppc', None, a, post)    # every stat, with intervals
    run_group(exp, ids, 'Uniform', 'post_opto', 'ppc', None, a, post, per)
    write_summary(run, 'synthetic')
    srun = start_run('switch_adaptation', 'synthetic', fast=True, root=results_root)
    run_switches(exp, ids, srun, 'synthetic', min_block_trials=300, max_trials=800)
    from sound_categorisation.reports.light_artefact import run_light_artefact
    lrun = start_run('light_artefact', 'synthetic', fast=True, root=results_root)
    run_light_artefact(exp, ids, lrun, 'synthetic', 'Uniform', fast=True)
    out = {'opto_contrasts': run, 'switch_adaptation': srun, 'light_artefact': lrun}
    out['blocked_update'] = _blocked_update_run(exp, ids, run, results_root)
    out['hard_predictions'] = _hard_predictions_run(exp, results_root)

    if with_model_id:
        from sound_categorisation.cli import consensus, grid_search, make_synthetic_cohort
        make_synthetic_cohort.main(['--distribution', 'uniform', '--n-per-model', '1', '--n-sessions', '4',
                                    '--trials', '200'])   # >= MODEL_ID_MIN_SESSIONS sessions
        mrun = start_run('model_identification', 'synthetic_uniform', fast=True, root=results_root)
        base = ['--cohort', 'synthetic_uniform', '--distribution', 'uniform',
                '--fit-target', 'update_matrix', '--fast', '--run-id', mrun.name]
        for t in range(8):
            grid_search.main(base + ['--task-id', str(t)])
        grid_search.main(base + ['--gather'])
        consensus.main(['--cohort', 'synthetic_uniform', '--distribution', 'uniform', '--run-id', mrun.name])
        out['model_identification'] = mrun
        from sound_categorisation.cli import noise_floor
        noise_floor.main(['--cohort', 'synthetic_uniform', '--repeats', '2'])
        out['noise_floor'] = latest_run('noise_floor', 'synthetic_uniform')
    print('synthetic runs ->', results_root)
    return out


@one_line_errors
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', type=Path, required=True, help='results root to write into')
    p.add_argument('--data', type=Path, required=True, help='data root (the synthetic cohort goes here)')
    p.add_argument('--no-model-id', action='store_true', help='skip the synthetic grid search + consensus')
    a = p.parse_args(argv)
    matplotlib.use('Agg')       # the report pages go to files
    write_synthetic_runs(a.results, a.data, with_model_id=not a.no_model_id)


if __name__ == '__main__':
    main()
