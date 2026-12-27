"""Thesis tables for the SBI validation (``sc-validation-tables``).

Everything here reads finished runs and returns tidy DataFrames; nothing simulates or
conditions. Inputs:

    <run>/sbc/<D>/n<N>/<rep>/<model>.pkl     sc-sbi-sbc     -> calibration, coverage, recovery
    <run>/{grid_search,sbi}/...              the model-identification results of a synthetic
                                             cohort (truth known)    -> confusion, contested calls
    a real run's results                     -> real animals' sigma_percep, calls per run

Calibration (Talts et al. 2018): ranks of the truth among L posterior samples are uniform for a
calibrated posterior. They are shown as the ECDF of the fractional ranks minus the uniform CDF,
with a simultaneous 1 - alpha band (Säilynoja, Bürkner & Vehtari 2022, simulation method):
under uniformity the whole curve stays inside the band with probability 1 - alpha.

Recovery and identifiability per parameter (Schad, Betancourt & Vasishth 2021): error and bias
relative to the prior width, R^2 of posterior median against truth, posterior contraction
(1 - posterior variance / prior variance) and posterior z-scores ((mean - truth) / SD).

Model recovery reports every voter and the consensus under both rules (one significant vote,
two significant votes), with Clopper-Pearson intervals per true model.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from sound_categorisation.inference.consensus import DEFAULT_METHODS, REPORTED_METHODS, method_label

ALPHA = 0.05
RULES = (1, 2)                      # min_significant_votes of the two consensus rules reported
RETIRED_METHODS = [('sbi', 'moments', 'update_matrix')]      # voted until mid-November 2026; listed for the October runs
VOTERS = tuple(method_label(*m) for m in DEFAULT_METHODS)         # 'GS-UM', 'SBI-pooled-UM'
REPORTED = tuple(method_label(*m) for m in REPORTED_METHODS)      # 'SBI-single-UM': listed beside them, not counted
RETIRED = tuple(method_label(*m) for m in RETIRED_METHODS)        # 'SBI-moments-UM'
# What an October run is loaded with: today's two voters, the single and the moments network listed beside
# them without a vote, so old and new runs are scored with the same rule.
LISTED_METHODS = [*REPORTED_METHODS, *RETIRED_METHODS]
VOTE_COLUMNS = ['run', 'id', 'method', 'voting', 'lower', 'p_value', 'call', 'be_error', 'sc_error']


# =============================================================================
# INTERVALS AND BANDS
# =============================================================================

def clopper_pearson(k: int, n: int, alpha: float = ALPHA):
    """Exact (Clopper-Pearson) 1 - alpha interval for a binomial proportion k / n."""
    if n == 0:
        return np.nan, np.nan
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def binomial_band(n: int, p: float, alpha: float = ALPHA):
    """Central 1 - alpha range of an observed proportion out of n when the true rate is p:
    where a calibrated network's empirical coverage at nominal level p should fall."""
    if n == 0:
        return np.nan, np.nan
    return (float(stats.binom.ppf(alpha / 2, n, p)) / n,
            float(stats.binom.ppf(1 - alpha / 2, n, p)) / n)


def ecdf_band(n: int, z: np.ndarray, alpha: float = ALPHA, n_sim: int = 2000, seed: int = 0):
    """Simultaneous 1 - alpha band for the ECDF of n uniform draws, evaluated at ``z``.

    Simulation method of Säilynoja et al. (2022): for each of ``n_sim`` uniform samples take
    the smallest pointwise two-sided binomial tail probability over ``z``; the alpha-quantile of
    those minima is the pointwise level gamma that makes the band simultaneous.
    Returns (lower, upper) ECDF values at ``z``.
    """
    z = np.asarray(z, dtype=float)
    rng = np.random.default_rng(seed)
    min_p = np.empty(n_sim)
    for s in range(n_sim):
        counts = np.searchsorted(np.sort(rng.uniform(size=n)), z, side='right')
        lower = stats.binom.cdf(counts, n, z)
        upper = stats.binom.sf(counts - 1, n, z)
        min_p[s] = np.min(np.minimum(1.0, 2 * np.minimum(lower, upper)))
    gamma = float(np.quantile(min_p, alpha))
    return stats.binom.ppf(gamma / 2, n, z) / n, stats.binom.ppf(1 - gamma / 2, n, z) / n


# =============================================================================
# SBC: calibration, coverage, recovery
# =============================================================================

def load_sbc(run, distribution: str) -> List[Dict]:
    """Every SBC result under ``<run>/sbc/<distribution>/n<N>/<rep>/<model>.pkl``, each with
    'rep', 'model' and 'n_sessions' set from its path."""
    base = Path(run) / 'sbc' / distribution
    out = []
    for pkl in sorted(base.glob('n*/*/*.pkl')):
        with open(pkl, 'rb') as f:
            res = pickle.load(f)
        res['rep'] = pkl.parent.name
        res['model'] = pkl.stem
        res['n_sessions'] = int(pkl.parent.parent.name[1:])
        out.append(res)
    return out


def _keys(res) -> Dict:
    return {'rep': res['rep'], 'model': res['model'], 'n_sessions': res['n_sessions']}


def sbc_summary_table(results: Iterable[Dict]) -> pd.DataFrame:
    """Per network, session count and parameter: draws used, KS p-value, acceptance."""
    rows = []
    for res in results:
        acc = np.asarray(res.get('acceptance_rate', []), dtype=float)
        hit = np.asarray(res.get('budget_hit', []), dtype=bool)
        for j, p in enumerate(res['param_names']):
            rows.append({**_keys(res), 'param': p, 'n_draws': res['n_draws'],
                         'n_used': int(len(res['ranks'])), 'n_skipped': res['n_skipped'],
                         'ks_p': res['ks_pvalues'][j],
                         'acceptance_median': float(np.nanmedian(acc)) if np.isfinite(acc).any() else np.nan,
                         'budget_hit_frac': float(hit.mean()) if hit.size else np.nan})
    return pd.DataFrame(rows)


def coverage_table(results: Iterable[Dict], alpha: float = ALPHA) -> pd.DataFrame:
    """Empirical coverage per nominal level, with the range a calibrated network would give."""
    rows = []
    for res in results:
        cov = res['coverage']
        for _, r in cov.iterrows():
            lo, hi = binomial_band(int(r['n']), float(r['nominal']), alpha)
            rows.append({**_keys(res), 'param': r['param'], 'nominal': r['nominal'],
                         'empirical': r['empirical'], 'n': int(r['n']),
                         'band_lo': lo, 'band_hi': hi})
    return pd.DataFrame(rows)


def ecdf_table(results: Iterable[Dict], n_points: int = 50, alpha: float = ALPHA,
               n_sim: int = 2000) -> pd.DataFrame:
    """ECDF of the fractional ranks minus the uniform CDF at ``n_points`` points, with the
    simultaneous band (also as differences)."""
    z = np.arange(1, n_points + 1) / (n_points + 1)
    bands = {}
    rows = []
    for res in results:
        ranks = np.asarray(res['ranks'], dtype=float)
        n = len(ranks)
        if n == 0:
            continue
        if n not in bands:
            bands[n] = ecdf_band(n, z, alpha=alpha, n_sim=n_sim)
        lo, hi = bands[n]
        u = (ranks + 0.5) / (res['n_posterior_samples'] + 1)       # fractional rank in (0, 1)
        for j, p in enumerate(res['param_names']):
            ecdf = np.searchsorted(np.sort(u[:, j]), z, side='right') / n
            for i in range(n_points):
                rows.append({**_keys(res), 'param': p, 'z': z[i], 'ecdf_diff': ecdf[i] - z[i],
                             'band_lo': lo[i] - z[i], 'band_hi': hi[i] - z[i]})
    return pd.DataFrame(rows)


def recovery_draws(results: Iterable[Dict]) -> pd.DataFrame:
    """One row per SBC draw and parameter: truth, posterior median, mean, SD, 5-95 % interval,
    contraction and z-score. ``scale`` is 'log' for a parameter whose prior is uniform in the
    logarithm: its values here are natural logarithms (``inference.calibration``)."""
    frames = []
    for res in results:
        if not len(res['ranks']):
            continue
        q = list(res.get('quantile_levels', []))
        tq = np.asarray(res.get('theta_quantiles'))
        for j, p in enumerate(res['param_names']):
            lo, hi = res['prior_bounds'][p]
            prior_var = (hi - lo) ** 2 / 12
            sd = res['theta_sd'][:, j]
            df = pd.DataFrame({
                'truth': res['theta_true'][:, j], 'median': res['theta_median'][:, j],
                'mean': res['theta_mean'][:, j], 'sd': sd,
                'q05': tq[:, q.index(0.05), j] if 0.05 in q else np.nan,
                'q95': tq[:, q.index(0.95), j] if 0.95 in q else np.nan,
                'contraction': 1 - sd ** 2 / prior_var,
                'zscore': (res['theta_mean'][:, j] - res['theta_true'][:, j]) / sd,
                'prior_lo': lo, 'prior_hi': hi,
                'scale': 'log' if p in (res.get('log_uniform') or ()) else 'linear',
            })
            for k, v in {**_keys(res), 'param': p}.items():
                df.insert(0, k, v)
            frames.append(df)
    cols = ['rep', 'model', 'n_sessions', 'param']
    return pd.concat(frames, ignore_index=True)[cols + [c for c in frames[0] if c not in cols]] \
        if frames else pd.DataFrame()


def _recovery_metrics(truth, est, lo, hi) -> Dict[str, float]:
    truth, est = np.asarray(truth, dtype=float), np.asarray(est, dtype=float)
    width = hi - lo
    sst = np.sum((truth - truth.mean()) ** 2)
    return {'n': int(len(truth)),
            'rmse_rel': float(np.sqrt(np.mean((est - truth) ** 2)) / width),
            'bias_rel': float(np.mean(est - truth) / width),
            'r2': float(1 - np.sum((est - truth) ** 2) / sst) if sst > 0 else np.nan}


def recovery_table(draws: pd.DataFrame) -> pd.DataFrame:
    """Per network, session count and parameter: error and bias relative to the prior width,
    R^2 of the posterior median against truth, median contraction, median |z| (about 0.67 for
    a calibrated Gaussian posterior) and the fraction of draws with |z| > 2. All on the scale the
    prior is uniform in (``scale``: 'log' or 'linear')."""
    rows = []
    for key, g in draws.groupby(['rep', 'model', 'n_sessions', 'param'], sort=False):
        m = _recovery_metrics(g['truth'], g['median'], g['prior_lo'].iloc[0], g['prior_hi'].iloc[0])
        z = g['zscore'].abs()
        rows.append({**dict(zip(['rep', 'model', 'n_sessions', 'param'], key)),
                     'scale': g['scale'].iloc[0] if 'scale' in g else 'linear', **m,
                     'contraction_median': float(g['contraction'].median()),
                     'abs_z_median': float(z.median()), 'frac_abs_z_gt_2': float((z > 2).mean())})
    return pd.DataFrame(rows)


# =============================================================================
# MODEL RECOVERY (synthetic cohort, truth known)
# =============================================================================

def _result_files(run, distribution: str, reps: Sequence[str]):
    run = Path(run)
    yield from sorted((run / 'grid_search' / 'update_matrix' / distribution).glob('*.pkl'))
    for rep in reps:
        yield from sorted((run / 'sbi' / 'update_matrix' / distribution / rep).glob('*.pkl'))


def synthetic_truths(run, distribution: str, reps: Sequence[str] = ('pooled', 'single')) -> pd.DataFrame:
    """Per synthetic animal: true model and parameters, read from the run's own result files."""
    rows = {}
    for pkl in _result_files(run, distribution, reps):
        with open(pkl, 'rb') as f:
            d = pickle.load(f)
        aid = d.get('animal_id')
        if aid in rows or d.get('true_model') not in ('BE', 'SC'):
            continue
        rows[aid] = {'id': aid, 'true_model': d['true_model'], **(d.get('true_params') or {})}
    return pd.DataFrame(list(rows.values()))


def voter_calls(assign: pd.DataFrame, voters: Sequence[str] = (*VOTERS, *REPORTED, *RETIRED),
                alpha: float = ALPHA) -> pd.DataFrame:
    """Long table, one row per animal and voter: the call (BE / SC when p < alpha, else 'no call').
    A reported method is listed with the call it would have made (its ``_lower`` columns); a voter the
    table has no columns for is skipped."""
    rows = []
    for _, r in assign.iterrows():
        for v in voters:
            if v in assign:
                w, p = r.get(v), r.get(f'{v}_p')
            elif f'{v}_lower' in assign:
                w, p = r.get(f'{v}_lower'), r.get(f'{v}_lower_pvalue')
            else:
                continue
            called = w if (w in ('BE', 'SC') and pd.notna(p) and p < alpha) else 'no call'
            rows.append({'id': r['id'], 'true_model': r.get('true_model'), 'voter': v, 'called': called})
    return pd.DataFrame(rows)


def confusion_table(assign_by_rule: Dict[int, pd.DataFrame], alpha: float = ALPHA) -> pd.DataFrame:
    """Per rule, voter (or 'Consensus'), true model and call: count, fraction of that true
    model's animals, and its Clopper-Pearson interval. Voters do not depend on the rule; they
    are listed under each rule so one table holds everything a figure needs."""
    rows = []
    for rule, assign in assign_by_rule.items():
        calls = voter_calls(assign, alpha=alpha)
        cons = assign[['id', 'true_model', 'Consensus']].rename(columns={'Consensus': 'called'})
        cons['voter'] = 'Consensus'
        both = pd.concat([calls, cons[['id', 'true_model', 'voter', 'called']]], ignore_index=True)
        for (voter, tm), g in both.groupby(['voter', 'true_model'], sort=False):
            n = len(g)
            for called, k in g['called'].value_counts().items():
                lo, hi = clopper_pearson(int(k), n, alpha)
                rows.append({'rule': rule, 'voter': voter, 'true_model': tm, 'called': called,
                             'n': int(k), 'n_true': n, 'frac': k / n, 'ci_lo': lo, 'ci_hi': hi})
    return pd.DataFrame(rows)


def call_summary(confusion: pd.DataFrame) -> pd.DataFrame:
    """Per rule, voter and true model: correct, wrong and no-call rates with intervals."""
    rows = []
    for (rule, voter, tm), g in confusion.groupby(['rule', 'voter', 'true_model'], sort=False):
        n = int(g['n_true'].iloc[0])
        k_right = int(g.loc[g['called'] == tm, 'n'].sum())
        k_wrong = int(g.loc[g['called'].isin(['BE', 'SC']) & (g['called'] != tm), 'n'].sum())
        k_none = n - k_right - k_wrong
        row = {'rule': rule, 'voter': voter, 'true_model': tm, 'n': n}
        for name, k in (('correct', k_right), ('wrong', k_wrong), ('no_call', k_none)):
            lo, hi = clopper_pearson(k, n)
            row.update({name: k, f'{name}_frac': k / n, f'{name}_lo': lo, f'{name}_hi': hi})
        rows.append(row)
    return pd.DataFrame(rows)


def contested_table(assign_by_rule: Dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Per rule and true model: calls made, how many were contested (a significant vote for the
    other model), and how many of each kind were correct."""
    rows = []
    for rule, a in assign_by_rule.items():
        called = a[a['Consensus'].isin(['BE', 'SC'])]
        for tm, g in called.groupby('true_model'):
            right = g['Consensus'] == tm
            cont = g['contested'].astype(bool)
            rows.append({'rule': rule, 'true_model': tm, 'n_called': len(g),
                         'n_contested': int(cont.sum()), 'contested_correct': int((cont & right).sum()),
                         'uncontested_correct': int((~cont & right).sum())})
    return pd.DataFrame(rows)


def gs_sigma_table(assign: pd.DataFrame, truths: pd.DataFrame, sigma_max: float,
                   alpha: float = ALPHA) -> pd.DataFrame:
    """Grid-search calls split by whether the true sigma_percep lies inside the grid
    (<= sigma_max) or above it, per true model."""
    calls = voter_calls(assign, voters=('GS-UM',), alpha=alpha)
    calls = calls.merge(truths[['id', 'sigma_percep']], on='id', how='left')
    calls['sigma_band'] = np.where(calls['sigma_percep'] <= sigma_max, f'<= {sigma_max:g}',
                                   f'> {sigma_max:g}')
    rows = []
    for (tm, band), g in calls.groupby(['true_model', 'sigma_band']):
        n = len(g)
        k_right = int((g['called'] == tm).sum())
        k_wrong = int(g['called'].isin(['BE', 'SC']).sum()) - k_right
        lo, hi = clopper_pearson(k_right, n, alpha)
        rows.append({'true_model': tm, 'sigma_band': band, 'n': n, 'correct': k_right,
                     'wrong': k_wrong, 'no_call': n - k_right - k_wrong,
                     'correct_frac': k_right / n, 'correct_lo': lo, 'correct_hi': hi})
    return pd.DataFrame(rows)


def synthetic_recovery_table(run, distribution: str, reps: Sequence[str] = ('pooled', 'single')) -> pd.DataFrame:
    """Parameter recovery on the synthetic cohort itself: each animal's saved all-session
    posterior median from the network of its true model, against its true parameters, on the scale
    the network's prior is uniform in (``scale``)."""
    rows = []
    for rep in reps:
        d = Path(run) / 'sbi' / 'update_matrix' / distribution / rep
        per = {}
        for pkl in sorted(d.glob('*.pkl')):
            with open(pkl, 'rb') as f:
                r = pickle.load(f)
            if r.get('model') != r.get('true_model') or not r.get('posterior'):
                continue
            post = r['posterior']
            logs = post.get('log_uniform') or ()
            for p, est in post['point_estimate'].items():
                values = (r['true_params'][p], est, *post['prior_bounds'][p])
                if p in logs:                       # the scale this parameter's prior is uniform in
                    values = tuple(float(np.log(v)) for v in values)
                per.setdefault((r['true_model'], p, 'log' if p in logs else 'linear'), []).append(values)
        for (tm, p, scale), vals in per.items():
            t, e, lo, hi = (np.array(x) for x in zip(*vals))
            rows.append({'rep': rep, 'true_model': tm, 'param': p, 'scale': scale,
                         **_recovery_metrics(t, e, float(lo[0]), float(hi[0]))})
    return pd.DataFrame(rows)


# =============================================================================
# REAL ANIMALS
# =============================================================================

def real_sigma_table(run, distribution: str, sigma_max: float,
                     reps: Sequence[str] = ('pooled', 'single')) -> pd.DataFrame:
    """Per real animal, representation and fitted model: the posterior median of
    sigma_percep and whether it lies above the grid search's largest value."""
    rows = []
    for rep in reps:
        d = Path(run) / 'sbi' / 'update_matrix' / distribution / rep
        for pkl in sorted(d.glob('*.pkl')):
            with open(pkl, 'rb') as f:
                r = pickle.load(f)
            post = r.get('posterior') or {}
            sigma = (post.get('point_estimate') or {}).get('sigma_percep')
            if sigma is None:
                continue
            rows.append({'id': r['animal_id'], 'rep': rep, 'model': r['model'],
                         'sigma_percep_median': float(sigma), 'above_grid': bool(sigma > sigma_max)})
    return pd.DataFrame(rows)


def call_summary_by_run(assign_by_run: Dict[str, Dict[int, pd.DataFrame]],
                        alpha: float = ALPHA) -> pd.DataFrame:
    """``call_summary`` of several validation runs, stacked, a ``run`` column first (e.g. the October
    networks' validation run beside the current one). ``assign_by_run[run]`` is that run's assignments
    under each rule, as ``confusion_table`` takes them."""
    parts = [call_summary(confusion_table(by_rule, alpha=alpha)).assign(run=run)
             for run, by_rule in assign_by_run.items()]
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    return out[['run'] + [c for c in out.columns if c != 'run']]


def real_votes_table(assign_by_run: Dict[str, pd.DataFrame], alpha: float = ALPHA) -> pd.DataFrame:
    """One row per run, animal and method (``VOTE_COLUMNS``): the model with the lower mean held-out
    error (``lower``), its p-value, the call it makes (BE / SC when p < alpha, else 'no call'), each
    model's mean held-out error, and whether the method votes in the consensus (a listed method, such as
    the single or the moments network, does not). Every method with held-out errors in a run's table
    gets rows; an animal a method has no result for gets an empty row."""
    rows = []
    for run, a in assign_by_run.items():
        methods = [c[:-3] for c in a.columns if c.endswith('_be') and f'{c[:-3]}_sc' in a.columns]
        for _, r in a.iterrows():
            for m in methods:
                voting = m in a.columns and f'{m}_p' in a.columns
                lower, p = ((r.get(m), r.get(f'{m}_p')) if voting
                            else (r.get(f'{m}_lower'), r.get(f'{m}_lower_pvalue')))
                lower = lower if lower in ('BE', 'SC') else None
                call = lower if (lower is not None and pd.notna(p) and p < alpha) else 'no call'
                rows.append({'run': run, 'id': r['id'], 'method': m, 'voting': voting, 'lower': lower,
                             'p_value': p, 'call': call, 'be_error': r.get(f'{m}_be'),
                             'sc_error': r.get(f'{m}_sc')})
    return pd.DataFrame(rows, columns=VOTE_COLUMNS)


def real_calls_table(assign_by_label: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per animal: the consensus, its contested flag and the significant-vote counts
    in each labelled assignment table (e.g. the October run and the new run under each rule)."""
    out = None
    for label, a in assign_by_label.items():
        cols = {'Consensus': f'{label}', 'contested': f'{label}_contested',
                'n_sig_BE': f'{label}_n_sig_BE', 'n_sig_SC': f'{label}_n_sig_SC'}
        keep = a[['id'] + [c for c in cols if c in a]].rename(columns=cols)
        out = keep if out is None else out.merge(keep, on='id', how='outer')
    return out if out is not None else pd.DataFrame()


CALLS = ('BE', 'SC', 'Unclear', 'Split')       # the consensus calls (consensus._compute_consensus)
SHARE_COLUMNS = ['label', 'call', 'k', 'n', 'share', 'lo', 'hi']
METHOD_NAMES = {'GS-UM': 'Grid search', 'SBI-pooled-UM': 'Pooled SBI', 'SBI-single-UM': 'Single-session SBI'}


def call_shares(assign_by_label: Dict[str, pd.DataFrame], calls: Sequence[str] = CALLS,
                alpha: float = ALPHA) -> pd.DataFrame:
    """The share of animals given each consensus call in each labelled assignment table (e.g. the two splits),
    with its exact 1 - alpha interval (``clopper_pearson``), as the manuscript's Fig 4E gives the share of subjects
    each model fits best: one row per label and call (``SHARE_COLUMNS``), every call of ``calls`` listed (0 where no
    animal has it).

    Raises:
        ValueError: a table holds a call outside ``calls``.
    """
    rows = []
    for label, a in assign_by_label.items():
        counts = a['Consensus'].value_counts()
        unknown = sorted(set(counts.index) - set(calls))
        if unknown:
            raise ValueError(f'{label}: calls {unknown} are not among {list(calls)}')
        n = int(counts.sum())
        for call in calls:
            k = int(counts.get(call, 0))
            lo, hi = clopper_pearson(k, n, alpha)
            rows.append({'label': label, 'call': call, 'k': k, 'n': n, 'share': k / n if n else np.nan,
                         'lo': lo, 'hi': hi})
    return pd.DataFrame(rows, columns=SHARE_COLUMNS)


def _tex(text) -> str:
    """``text`` with LaTeX's special characters escaped."""
    out = str(text).replace('\\', r'\textbackslash{}')
    for c in '&%$#_{}':
        out = out.replace(c, '\\' + c)
    return out


def _p_tex(p) -> str:
    if not pd.notna(p):
        return '--'
    return '$<$0.001' if p < 0.001 else f'{p:.3f}'


def calls_latex(assign_by_label: Dict[str, pd.DataFrame], *, methods: Sequence[str] = VOTERS,
                alpha: float = ALPHA, scale: float = 1e3, label_header: str | None = 'Split', caption: str = '',
                label: str = '', call_names: Dict[str, str] | None = None) -> str:
    """The animals' model identification as a LaTeX table (booktabs; ``table`` environment, the caption above the
    table), one row per animal and labelled assignment table (e.g. ``{'1': split 1's, '2': split 2's}``; the
    labels' column headed ``label_header``; ``None`` leaves that column out, for one table only): each voting
    method's mean held-out error of BE and of SC (times ``scale``), the p-value of the method's paired test, and the
    consensus call. The lower error is bold where its vote is significant (p < ``alpha``); a call with a significant
    vote against it (``contested``) carries a dagger. With more than one table, a little space between animals.
    ``call_names`` renames calls in the table (e.g. plotting._style's CALL_NAMES: 'Split' as 'Tied', beside a
    column of splits). The numbers are ``real_votes_table``'s."""
    if label_header is None and len(assign_by_label) > 1:
        raise ValueError('label_header=None leaves out the labels column: give one assignment table')
    labelled = label_header is not None
    first = 3 if labelled else 2                                  # the first method's column
    votes = real_votes_table(assign_by_label, alpha)
    votes = votes[votes['method'].isin(methods)].set_index(['id', 'run', 'method'])
    shown = [m for m in methods if m in set(votes.index.get_level_values('method'))]
    tables = {lab: a.set_index('id') for lab, a in assign_by_label.items()}
    animals = sorted({aid for a in tables.values() for aid in a.index})
    lines = [r'\begin{table}[htbp]', r'\centering', r'\small']
    if caption:
        lines.append(rf'\caption{{{caption}}}')
    if label:
        lines.append(rf'\label{{{label}}}')
    lines += [r'\begin{tabular}{' + 'l' * (first - 1) + 'rrr' * len(shown) + 'l}', r'\toprule',
              ' ' + '& ' * (first - 1)
              + ' & '.join(rf'\multicolumn{{3}}{{c}}{{{_tex(METHOD_NAMES.get(m, m))}}}' for m in shown) + r' & \\',
              ''.join(rf'\cmidrule(lr){{{first + 3 * k}-{first + 2 + 3 * k}}}' for k in range(len(shown))),
              'Mouse & ' + (f'{_tex(label_header)} & ' if labelled else '')
              + ' & '.join('BE & SC & $p$' for _ in shown) + r' & Call \\',
              r'\midrule']
    for i, aid in enumerate(animals):
        if i and len(tables) > 1:
            lines.append(r'\addlinespace')
        for j, (lab, table) in enumerate(tables.items()):
            cells = [_tex(aid) if j == 0 else ''] + ([_tex(lab)] if labelled else [])
            for m in shown:
                key = (aid, lab, m)
                if key not in votes.index:
                    cells += ['--'] * 3
                    continue
                v = votes.loc[key]
                errors = []
                for model, column in (('BE', 'be_error'), ('SC', 'sc_error')):
                    e = v[column]
                    text = f'{e * scale:.2f}' if pd.notna(e) else '--'
                    errors.append(rf'\textbf{{{text}}}' if v['call'] == model else text)
                cells += errors + [_p_tex(v['p_value'])]
            call = table.at[aid, 'Consensus'] if aid in table.index else '--'
            flag = table.at[aid, 'contested'] if aid in table.index and 'contested' in table else False
            contested = bool(flag) if pd.notna(flag) else False
            name = call_names.get(call, call) if call_names else call
            cells.append(_tex(name) + (r'$^\dagger$' if contested else ''))
            lines.append(' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines) + '\n'
