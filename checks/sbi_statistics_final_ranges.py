"""Repeat the choice of the SBI summary statistics on the mice that the thesis's networks learned from.

sc-feature-selection (October 2026) differs from the networks' training simulator (inference/simulator.py) in two
ways: it draws the parameters from the first, narrower ranges whatever settings.SBI_PRIOR says, and it starts BE and SC
from their default state, on an axis from -1 to 1 and without the 1,000 trials of burn-in. The fits, the networks and
the grid search all use the wider axis (models/perception.py) and the burn-in. BE is less accurate there.

Two cohorts of 2,000 BE and 2,000 SC mice:
    october     as sc-feature-selection: first ranges, default state, one session of 2,500 Uniform trials
    training    as the pooled networks' training set: final ranges, burn-in, 2 to 5 Uniform sessions of 250 to 600
                trials, and only mice with at least 70 % correct in every session. One change, for speed: the models'
                axis has 100 points per unit and not 1,000.
Scores: cross-validated AUC (BE against SC) and cross-validated R2 of each parameter, gradient boosting (hgb),
5 folds. R2 of BE's two rates is of their logarithm in `training`, where they are drawn log-uniformly.

    python checks/sbi_statistics_final_ranges.py OUT_FOLDER        # about half an hour on four cores

A cohort that is already in OUT_FOLDER is read and not simulated again.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sound_categorisation.cli.feature_selection import DEFAULT_POOL
from sound_categorisation.features import feature_diagnostics as fd
from sound_categorisation.inference.representation import to_stat_vector
from sound_categorisation.inference.simulator import accuracy_rule, simulate_sessions
from sound_categorisation.models import be_core, perception, priors, sc_core
from sound_categorisation.settings import SBI_BURN_IN, SBI_REPRESENTATIONS, SBI_STATS

N, T_OCTOBER, COARSER = 2000, 2500, 10
TRAINING = SBI_REPRESENTATIONS['pooled']
RULE = accuracy_rule('pooled', 'uniform')
POOL = list(DEFAULT_POOL)
COLS = fd.get_stat_names_expanded(POOL)
CHOSEN = ['accuracy', 'psychometric', 'stimulus_sensitivity', 'recency', 'win_stay', 'lose_shift', 'perseveration']
assert fd.get_stat_names_expanded(CHOSEN) == list(SBI_STATS)
GROUPS = {g: [COLS.index(c) for c in fd.get_stat_names_expanded([g])] for g in POOL}


def set_axis(coarser):
    """Give BE's and SC's axis `coarser` times fewer points (in this process)."""
    def bounds(*args, **kwargs):
        low, high, n = perception.stimulus_space_bounds(*args, **kwargs)
        return low, high, round(n / coarser) + 1
    new = bounds if coarser > 1 else perception.stimulus_space_bounds
    be_core._stimulus_space_bounds = new              # the names under which the two models import it
    sc_core.stimulus_space_bounds = new


def simulate_one(model, theta, seed, coarser=COARSER, rule=RULE):
    """One mouse of the training set: its statistics, or None if a session is below the rule."""
    set_axis(coarser)
    rng = np.random.default_rng(seed)
    n_sessions = int(rng.integers(TRAINING['N'][0], TRAINING['N'][1] + 1))
    params = dict(zip(priors.prior_bounds(model, 'learning'), map(float, theta)))
    sessions = simulate_sessions(model, params, ['uniform'] * n_sessions, TRAINING['T'], SBI_BURN_IN, rng,
                                 min_accuracy=rule)
    return None if sessions is None else to_stat_vector(sessions, mode='pooled', stat_names=COLS)


def training_cohort(model, chunk=1000):
    """(theta, statistics, number of draws) of the first N mice that pass the rule."""
    k, theta, X, n = {'be': 0, 'sc': 1}[model], [], [], 0
    while len(X) < N:
        _, th = priors.sample_prior(model, 'learning', chunk, np.random.default_rng([2026, k, n]))
        out = Parallel(n_jobs=-1, batch_size=8)(delayed(simulate_one)(model, t, [2026, k, n, i])
                                                for i, t in enumerate(th))
        for i, x in enumerate(out):
            n += 1
            if x is not None:
                theta.append(th[i])
                X.append(x)
                if len(X) == N:
                    break
        print(f'  {model}: {len(X)} of {n} draws pass', flush=True)
    return np.array(theta), np.array(X), n


def october_cohort(model):
    c = fd.simulate_selection_cohort('uniform', n_sims=N, n_trials=T_OCTOBER, stat_pool=POOL, seed=0)
    cols = [c.expanded.index(s) for s in COLS]
    return c.theta[model], c.X[model][:, cols], N


def cohort(name, out):
    f = out / f'cohort_{name}.npz'
    if not f.exists():
        make = {'october': october_cohort, 'training': training_cohort}[name]
        d = {}
        for m in ('be', 'sc'):
            d[f'theta_{m}'], d[f'X_{m}'], d[f'draws_{m}'] = make(m)
        np.savez_compressed(f, columns=np.array(COLS), **d)
    d = np.load(f)
    X, th, info = {}, {}, {}
    for m in ('be', 'sc'):
        ok = np.isfinite(d[f'X_{m}']).all(1)
        X[m] = d[f'X_{m}'][ok]
        th[m] = priors.to_flat(m, 'manuscript' if name == 'october' else 'learning', d[f'theta_{m}'][ok])
        q = np.quantile(X[m][:, COLS.index('accuracy')], [0.025, 0.5, 0.975]).round(3).tolist()
        info[m] = {'mice': int(ok.sum()), 'draws': int(d[f'draws_{m}']) if f'draws_{m}' in d else N, 'accuracy': q}
    print(name, json.dumps(info), flush=True)
    return X, th, info


def score(X, th, groups, seed=0):
    cols = sorted({c for g in groups for c in GROUPS[g]})
    y = np.r_[np.zeros(len(X['be'])), np.ones(len(X['sc']))]
    out = {'auc': fd._cv_auc('hgb', np.vstack([X['be'], X['sc']])[:, cols], y, 5, seed)}
    for m in ('be', 'sc'):
        for j, p in enumerate(priors.prior_bounds(m, 'learning')):
            out[f'{m}:{p}'] = fd._cv_r2('hgb', X[m][:, cols], th[m][:, j], 5, seed)
    return out


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0, rows, info = time.time(), [], {}
    # each statistic alone; the ten; the whole pool; the ten less one; the ten plus one
    jobs = [('alone', g, [g], 0) for g in POOL]
    jobs += [(k, '', s, r) for k, s in (('chosen', CHOSEN), ('pool', POOL)) for r in range(3)]
    jobs += [('chosen less', g, [c for c in CHOSEN if c != g], r) for g in CHOSEN for r in range(3)]
    jobs += [('chosen plus', g, CHOSEN + [g], r) for g in POOL if g not in CHOSEN for r in range(3)]
    for name in ('october', 'training'):
        X, th, info[name] = cohort(name, out)
        (out / 'info.json').write_text(json.dumps(info, indent=1))
        res = Parallel(n_jobs=-1)(delayed(score)(X, th, j[2], j[3]) for j in jobs)
        rows += [{'cohort': name, 'set': j[0], 'stat': j[1], 'seed': j[3], **r} for j, r in zip(jobs, res)]
        pd.DataFrame(rows).to_csv(out / 'scores.csv', index=False)
        print(name, 'scored', round(time.time() - t0), 's', flush=True)
        # forward selection over the pool, as sc-feature-selection
        c = fd.SelectionCohort('uniform', POOL, POOL, COLS, GROUPS, [], th, X,
                               {m: list(priors.prior_bounds(m, 'learning')) for m in X}, {m: len(X[m]) for m in X})
        f = fd.forward_selection(c, pool=POOL)
        f['curve'].to_csv(out / f'forward_{name}.csv', index=False)
        print(name, 'suggested', f['suggested'], round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
