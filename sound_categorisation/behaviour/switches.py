"""
Switches into a Hard distribution, per animal and per cohort: the computation behind the switch report
(``reports.switches``, ``sc-reports switch-adaptation``) and the Hard-block predictions (``inference.hard_predictions``).

Per animal, ``adaptation.compute_switches``: every switch into a Hard distribution, which is the start of a
block of at least 1000 trials or, in the daily alternation, each day (``adaptation.hard_design`` decides per
animal), measured one way: the criterion with slope and lapses fixed at the fit of its phase (the block, or
the days of one distribution and session type), in running 50-trial windows, 0 = the criterion before the
switch, 1 = the normative criterion, not clipped. In the daily design a laser day is measured on laser-off
trials. The manuscript's Fig. 5C recipe stays beside it for comparison. ``bias`` is
``adaptation.bias_sessions``, the one bias check every report uses.

One number per mouse and kind of switch (``switch_tables(...)['animals']``), by design:
    daily    ``convergence_100_300``: the curve averaged over trials 100-300 of the day, a mouse's five or six
             days of one kind combined weighted by span.
    blocked  ``block_convergence``: the whole block's 4-parameter fit against the previous phase's, as a share
             of the normative shift (``adaptation.block_convergence``); empty when either PSE lies outside the
             stimulus range (the mouse chose mostly one side). A mouse has one switch of each kind, the
             distance to go can be small and a 50-trial window moves by many times more, so the curve's numbers do
             not hold for one block; the curve stays as a description. A slow drift of the criterion across days
             adds to Hard-B → Hard-A and works against Hard-A → Hard-B, so the latter is the check that drift
             cannot fake.

The group statistics (``t_interval``, ``pooled_curve``, ``block_table``, ``distribution_fits``,
``distribution_curves``, ``distribution_tests``) read the tables only; ``distribution_points`` goes back to the
trials for the binned choices that the run does not keep. ``distribution_tests`` is the manuscript's group test across
distributions (Fig. 1D: Friedman, here exact for small groups) and its paired Hard-A against Hard-B criterion
(Fig. 5B: paired t-test), on one pooled fit per mouse and distribution, with paired differences and t intervals
in place of the manuscript's unpaired Mann-Whitney between pairs (the same mice give every value).
``hard_days``, ``day_differences`` and ``difference_tests`` ask the same of the daily alternation (Fig 3.6): each
mouse's Hard-A days less its Hard-B days, laser and masking days apart. Unlike ``convergence_100_300`` this does not
depend on where the criterion was the day before, so a side bias or a wandering criterion does not raise it.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from sound_categorisation.behaviour.adaptation import (
    BIAS_COLUMNS,
    DAY_MIN_TRIALS,
    HARD,
    SWITCH_MIN_BLOCK,
    SwitchResult,
    bias_sessions,
    block_convergence,
    compute_phase_curves,
    compute_switches,
    design_switches,
    hard_design,
    phase_sessions,
    pool_convergence,
)

__all__ = ['SwitchesResult', 'animal_switch_result', 'compute_switches_cohort', 'switch_tables', 'wide_switches',
           'pooled_curve', 't_interval', 'block_table', 'distribution_fits', 'distribution_curves',
           'distribution_points', 'normative_by_distribution',
           'friedman', 'distribution_tests', 'LEVEL', 'DAY_KINDS', 'BLOCK_KINDS', 'DIRECTIONS', 'SWITCH_LABELS',
           'GROUP_PHASES', 'GROUP_STATS', 'GROUP_PAIRS', 'GROUP_TEST_COLUMNS', 'MOVE_TOL', 'MOVES', 'switch_moves',
           'move_counts', 'hard_days', 'day_differences', 'difference_tests']

LEVEL = 0.95
BLOCK_KINDS = ('first', 'novel', 'return')          # blocked design: switch_kind = the transition
DAY_KINDS = ('masking day', 'laser day')            # daily design: the two kinds the summary compares
DIRECTIONS = ('Uniform → Hard-B', 'Hard-B → Hard-A', 'Hard-A → Hard-B')   # blocked switches, in schedule order
# the group tests across distributions: the pooled phases of psychometrics.csv, one per distribution
GROUP_PHASES = {'Uniform': 'Uniform', 'Hard-A all': 'Hard-A', 'Hard-B all': 'Hard-B'}
GROUP_STATS = ('pse', 'sigma', 'lapse_low', 'lapse_high')
GROUP_PAIRS = (('Hard-A', 'Uniform'), ('Hard-B', 'Uniform'), ('Hard-A', 'Hard-B'))
GROUP_TEST_COLUMNS = ['stat', 'test', 'contrast', 'n', 'mean', 'low', 'high', 'statistic', 'p', 'normative', 'animals']
MOVE_TOL = 0.05                    # |change in PSE| below this: the criterion did not move at the switch
MOVES = ('towards', 'none', 'away', 'no fit')
EXACT_FRIEDMAN_MAX = 2_000_000   # enumerate the within-mouse rank permutations up to this many arrangements
SWITCH_LABELS = ['animal', 'switch_idx', 'from_distribution', 'to_distribution', 'transition', 'design',
                 'switch_kind', 'trials', 'session_type', 'prev_session_type']


@dataclass(frozen=True)
class SwitchesResult:
    cohort: str
    results: Dict[str, List[SwitchResult]] = field(default_factory=dict)    # animal → switches
    phase_params: pd.DataFrame = field(default_factory=pd.DataFrame)        # per animal × phase psychometric fit
    phase_curves: pd.DataFrame = field(default_factory=pd.DataFrame)        # per animal × phase curve (x, y)
    bias: pd.DataFrame = field(default_factory=pd.DataFrame)                # adaptation.bias_sessions, every animal
    designs: Dict[str, str] = field(default_factory=dict)                   # animal → 'blocked' | 'daily'

    @property
    def animals(self) -> List[str]:
        return list(self.results)

    def __repr__(self) -> str:
        n = sum(len(v) for v in self.results.values())
        designs = {d: list(self.designs.values()).count(d) for d in sorted(set(self.designs.values()))}
        return f'SwitchesResult({self.cohort!r}, n_animals={len(self.results)}, designs={designs}, n_switches={n})'


def _cat(frames) -> pd.DataFrame:
    """Concatenate a list of frames; an empty list gives an empty frame."""
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def animal_switch_result(animal, design: str | None = None, *, bias_rule=None, bias: bool = True, **kw) -> tuple:
    """One animal's part of ``compute_switches_cohort``: ``(design, switches, phase psychometrics, phase curves,
    bias check)``. ``design`` defaults to ``hard_design``; ``bias=False`` leaves the bias check out (an empty table);
    ``kw`` goes to ``compute_switches``. An animal without switches into a Hard distribution gives an empty list and
    empty tables."""
    design = design or hard_design(animal)
    res = compute_switches(animal, design=design, **kw)
    if not res:
        return design, [], pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    sessions, switches = design_switches(animal, design,
                                         min_block_trials=kw.get('min_block_trials', SWITCH_MIN_BLOCK),
                                         min_day_trials=kw.get('min_day_trials', DAY_MIN_TRIALS))
    switches = [s for s in switches if s['to_distribution'] in HARD]
    p, c = compute_phase_curves(animal, sessions, switches, per_block=(design == 'blocked'),
                                trials='all' if design == 'blocked' else 'non_opto')
    b = bias_sessions(animal, bias_rule) if bias else pd.DataFrame()
    return design, res, p, c, b


def compute_switches_cohort(experiment, animals: Sequence[str], *, cohort: str = '', bias_rule=None,
                            **kw) -> SwitchesResult:
    """Every animal's switches, phase psychometrics and bias check (``animal_switch_result``). ``kw`` goes to
    ``compute_switches`` (``min_block_trials``, ``min_day_trials``, ``max_trials``, …). An animal that fails is
    left out with a warning; one without switches into a Hard distribution is skipped."""
    out, params, curves, bias, designs = {}, [], [], [], {}
    for aid in animals:
        if aid not in experiment.animals:
            continue
        try:
            design, res, p, c, b = animal_switch_result(experiment.animals[aid], bias_rule=bias_rule, **kw)
        except Exception as exc:                          # one animal must not kill the batch
            warnings.warn(f'{aid}: switches failed: {exc!r}', stacklevel=2)
            continue
        if not res:
            continue
        out[aid] = res
        params.append(p)
        curves.append(c)
        bias.append(b)
        designs[aid] = design
    return SwitchesResult(cohort, out, _cat(params), _cat(curves), _cat(bias), designs)


def _with_flags(sessions: pd.DataFrame, bias: pd.DataFrame) -> pd.DataFrame:
    """The bias check's ``flagged`` (by animal and session) and ``biased_animal`` on another sessions table."""
    if not len(sessions):
        return sessions
    if not len(bias):
        return sessions.assign(flagged=False, biased_animal=False)
    flags = bias.set_index(['animal', 'session_idx'])['flagged'].astype(bool)
    biased = bias.groupby('animal')['biased_animal'].first().astype(bool)
    key = list(zip(sessions['animal'], sessions['session_idx']))
    return sessions.assign(flagged=[bool(flags.get(k, False)) for k in key],
                           biased_animal=sessions['animal'].isin(biased.index[biased.to_numpy()]))


def wide_switches(sw: pd.DataFrame) -> pd.DataFrame:
    """switches.csv one row per switch (its stats as columns)."""
    if not len(sw):
        return pd.DataFrame(columns=SWITCH_LABELS)
    return sw.groupby(SWITCH_LABELS + ['stat'], dropna=False)['value'].first().unstack('stat').reset_index()


def _animal_summary(sw: pd.DataFrame, bias: pd.DataFrame, pre_post: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per animal × design × kind of switch, the result for its design (module notes): daily, the curve's
    ``convergence_100_300`` and ``convergence_final``, the days combined by ``pool_convergence``; blocked, the
    mean ``block_convergence`` of the kind's switches (from ``pre_post``), the curve's numbers left empty."""
    cols = ['animal', 'design', 'switch_kind', 'n_switches', 'convergence_100_300', 'convergence_final',
            'block_convergence', 'biased_animal']
    w = wide_switches(sw)
    if not len(w):
        return pd.DataFrame(columns=cols)
    for c in ('convergence_100_300', 'convergence_final', 'span'):
        if c not in w:
            w[c] = np.nan
    pp = pre_post if pre_post is not None and len(pre_post) else pd.DataFrame(columns=['animal', 'switch_idx', 'block_convergence'])
    rows = []
    for (a, d, k), g in w.groupby(['animal', 'design', 'switch_kind']):
        row = {'animal': a, 'design': d, 'switch_kind': k, 'n_switches': len(g), 'convergence_100_300': np.nan,
               'convergence_final': np.nan, 'block_convergence': np.nan}
        if d == 'blocked':
            b = pd.to_numeric(pp.loc[(pp['animal'] == a) & pp['switch_idx'].isin(g['switch_idx']), 'block_convergence'],
                              errors='coerce').dropna()
            row['block_convergence'] = float(b.mean()) if len(b) else np.nan
        else:
            row['convergence_100_300'] = pool_convergence(g['convergence_100_300'], g['span'])
            row['convergence_final'] = pool_convergence(g['convergence_final'], g['span'])
        rows.append(row)
    out = pd.DataFrame(rows)
    biased = bias.groupby('animal')['biased_animal'].first().astype(bool) if len(bias) else pd.Series(dtype=bool)
    out['biased_animal'] = out['animal'].isin(biased.index[biased.to_numpy()])
    return out[cols]


def switch_tables(g: SwitchesResult) -> Dict[str, pd.DataFrame]:
    """The switch report's tables (see the module notes)."""
    lab = {'cohort': g.cohort}
    rows, conv, sess, over = [], [], [], []
    for results in g.results.values():
        for r in results:
            key = {**r.labels, **lab}
            rows.append(r.to_rows().assign(**lab))
            conv.append(r.convergence.assign(**key))
            sess.append(r.sessions.assign(**key))
            over.append(r.overnight.assign(**key))
    bias = g.bias.assign(**lab) if len(g.bias) else pd.DataFrame(columns=BIAS_COLUMNS + ['cohort'])
    sw = _cat(rows)
    # pre/post per blocked switch: the block-pooled 4-parameter fits (all four parameters free: the result for
    # blocks) and the criterion over the last 250 trials on each side (each phase's shape)
    pre_post = pd.DataFrame()
    blocked = sw[sw['design'] == 'blocked'] if len(sw) else sw
    if len(blocked) and len(g.phase_params):
        keys = ['animal', 'switch_idx', 'transition', 'from_distribution', 'to_distribution']
        pv = blocked.groupby(keys + ['stat'])['value'].first().unstack('stat').reset_index()
        pp = pv[keys].copy()
        pp['pse_pre_last250'] = pv.get('pre_pse_pinned')
        pp['pse_post_last250'] = pv.get('pse_post')
        pp['normative_from'] = pv.get('normative_from', np.nan)
        pp['normative_pse'] = pv.get('normative_pse')
        P = g.phase_params
        pooled = {(r.animal, int(r.order)): r.pse for r in P.itertuples()}   # order 0 = Uniform ref, k = switch k-1's block
        pp['pse_pre'] = [pooled.get((a, int(k)), np.nan) for a, k in zip(pp['animal'], pp['switch_idx'])]
        pp['pse_post'] = [pooled.get((a, int(k) + 1), np.nan) for a, k in zip(pp['animal'], pp['switch_idx'])]
        pp['delta'] = pp['pse_post'] - pp['pse_pre']
        pp['normative_shift'] = pp['normative_pse'] - pp['normative_from']
        # a PSE outside the stimulus range (the mouse chose mostly one side) is not a measurement, as for the windows
        inside = (pp['pse_pre'].abs() <= 1) & (pp['pse_post'].abs() <= 1)
        pp['block_convergence'] = np.where(inside, block_convergence(pp['delta'], pp['normative_from'], pp['normative_pse']),
                                           np.nan)
        pre_post = pp.assign(**lab)
    return {'switches': sw, 'pre_post': pre_post, 'convergence': _cat(conv),
            'sessions': _with_flags(_cat(sess), bias), 'overnight': _cat(over),
            'psychometrics': g.phase_params.assign(**lab) if len(g.phase_params) else pd.DataFrame(),
            'psychometric_curves': g.phase_curves.assign(**lab) if len(g.phase_curves) else pd.DataFrame(),
            'bias': bias, 'animals': _animal_summary(sw, bias, pre_post).assign(**lab)}


# ── group statistics (read tables only) ─────────────────────────────────────

def t_interval(values, level: float = LEVEL) -> tuple:
    """(mean, low, high, n) over the finite ``values``: the t interval, the unit being whatever the values are
    (here: mice). Fewer than two values: no interval."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not v.size:
        return np.nan, np.nan, np.nan, 0
    m = float(v.mean())
    if v.size < 2:
        return m, np.nan, np.nan, 1
    h = float(stats.t.ppf(0.5 + level / 2, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size))
    return m, m - h, m + h, int(v.size)


def pooled_curve(conv: pd.DataFrame) -> pd.DataFrame:
    """A convergence table (one method) → per mouse and window, its switches combined like
    ``adaptation.pool_convergence`` (weighted by span); columns animal, trial, convergence."""
    d = conv.dropna(subset=['convergence', 'span'])
    d = d[d['span'] > 0]
    if not len(d):
        return pd.DataFrame(columns=['animal', 'trial', 'convergence'])
    d = d.assign(num=d['convergence'] * d['span'])
    g = d.groupby(['animal', 'trial']).agg(num=('num', 'sum'), den=('span', 'sum')).reset_index()
    return g.assign(convergence=g['num'] / g['den'])[['animal', 'trial', 'convergence']]


def block_table(pre_post: pd.DataFrame) -> pd.DataFrame:
    """The result for blocks: per mouse and direction of switch ('Uniform → Hard-B', …), the mean
    ``block_convergence`` of its switches in that direction; columns animal, direction, n_switches,
    block_convergence, directions in ``DIRECTIONS`` order (any other after them)."""
    cols = ['animal', 'direction', 'n_switches', 'block_convergence']
    if not len(pre_post) or 'block_convergence' not in pre_post:
        return pd.DataFrame(columns=cols)
    d = pre_post.assign(direction=pre_post['from_distribution'] + ' → ' + pre_post['to_distribution'],
                        block_convergence=pd.to_numeric(pre_post['block_convergence'], errors='coerce'))
    out = d.groupby(['animal', 'direction'])['block_convergence'].agg(n_switches='size', block_convergence='mean').reset_index()
    rank = out['direction'].map({k: i for i, k in enumerate(DIRECTIONS)}).fillna(len(DIRECTIONS))
    return out.assign(_rank=rank).sort_values(['_rank', 'animal']).reset_index(drop=True)[cols]


def distribution_fits(psychometrics: pd.DataFrame, animals: Sequence[str] | None = None) -> pd.DataFrame:
    """One pooled fit per mouse and distribution, read from the switch run's ``psychometrics.csv``: the Uniform
    reference (the last sessions before the first switch) and the Hard-A and Hard-B fits on all their blocks
    (``GROUP_PHASES``). Columns animal, distribution, n_trials and ``GROUP_STATS``, distributions in
    ``GROUP_PHASES`` order. ``animals`` keeps those mice only (the table holds every design and the biased mice:
    the caller chooses). A PSE outside the stimulus range (the mouse chose mostly one side) is not a measurement
    and is left empty, as for ``block_convergence``."""
    cols = ['animal', 'distribution', 'n_trials', *GROUP_STATS]
    if not len(psychometrics) or 'phase' not in psychometrics:
        return pd.DataFrame(columns=cols)
    P = psychometrics[psychometrics['phase'].isin(list(GROUP_PHASES))]
    if animals is not None:
        P = P[P['animal'].isin(list(animals))]
    out = P.assign(distribution=P['phase'].map(GROUP_PHASES))[cols].copy()
    for c in ('n_trials', *GROUP_STATS):
        out[c] = pd.to_numeric(out[c], errors='coerce')
    out.loc[out['pse'].abs() > 1, 'pse'] = np.nan
    rank = out['distribution'].map({d: i for i, d in enumerate(GROUP_PHASES.values())})
    return out.assign(_rank=rank).sort_values(['animal', '_rank']).drop(columns='_rank').reset_index(drop=True)


def distribution_curves(psychometric_curves: pd.DataFrame, animals: Sequence[str] | None = None) -> pd.DataFrame:
    """The fitted curves of ``distribution_fits``, read from the switch run's ``psychometric_curves.csv``: columns
    animal, distribution, x, y (P(choice B))."""
    cols = ['animal', 'distribution', 'x', 'y']
    if not len(psychometric_curves) or 'phase' not in psychometric_curves:
        return pd.DataFrame(columns=cols)
    C = psychometric_curves[psychometric_curves['phase'].isin(list(GROUP_PHASES))]
    if animals is not None:
        C = C[C['animal'].isin(list(animals))]
    return C.assign(distribution=C['phase'].map(GROUP_PHASES))[cols].reset_index(drop=True)


def distribution_points(animal, *, n_bins: int = 8, min_block_trials: int = SWITCH_MIN_BLOCK,
                        min_day_trials: int = DAY_MIN_TRIALS) -> pd.DataFrame:
    """The choices behind one mouse's ``distribution_fits``: the share of B choices per stimulus bin, on the
    sessions and trials those fits pool (``phase_sessions``; the daily design on laser-off trials), with the exact
    95 % binomial interval over the bin's trials. The run does not keep them, so they come from the animal's trials;
    their number per distribution is ``distribution_fits``' ``n_trials`` when the data are the run's. Columns
    animal, distribution, centre, n, p_b, lo, hi (NaN in a bin without trials)."""
    from behav_utils import TrialArrays, compute_psychometric_curve, filter_trials
    cols = ['animal', 'distribution', 'centre', 'n', 'p_b', 'lo', 'hi']
    design = hard_design(animal)
    if design == 'none':
        return pd.DataFrame(columns=cols)
    sessions, switches = design_switches(animal, design, min_block_trials=min_block_trials,
                                         min_day_trials=min_day_trials)
    switches = [s for s in switches if s['to_distribution'] in HARD]
    out = []
    for _, distribution, _, phase in phase_sessions(sessions, switches, per_block=False):
        clean = filter_trials(phase, trial_type='all' if design == 'blocked' else 'non_opto')
        if not clean:
            continue
        c = compute_psychometric_curve(TrialArrays.from_sessions(clean), n_bins=n_bins, n_bootstrap=0)
        for centre, share, n in zip(c.bin_centres, c.bin_means, c.bin_counts):
            ci = stats.binomtest(int(round(share * n)), int(n)).proportion_ci(LEVEL, 'exact') if n > 0 else None
            out.append((animal.animal_id, distribution, float(centre), int(n), float(share),
                        ci.low if ci else np.nan, ci.high if ci else np.nan))
    return pd.DataFrame(out, columns=cols)


def normative_by_distribution(pre_post: pd.DataFrame) -> pd.DataFrame:
    """Per mouse and distribution, the normative PSE the switch run measured against (at the mouse's expert
    Uniform sigma), from ``pre_post.csv``: the switch's ``normative_pse`` for the distribution it went to and
    ``normative_from`` for the one it left. Columns animal, distribution, normative."""
    cols = ['animal', 'distribution', 'normative']
    if not len(pre_post):
        return pd.DataFrame(columns=cols)
    to = pre_post[['animal', 'to_distribution', 'normative_pse']].set_axis(cols, axis=1)
    frm = (pre_post[['animal', 'from_distribution', 'normative_from']].set_axis(cols, axis=1)
           if 'normative_from' in pre_post else pd.DataFrame(columns=cols))
    both = pd.concat([to, frm], ignore_index=True)
    both['normative'] = pd.to_numeric(both['normative'], errors='coerce')
    return both.dropna(subset=['normative']).groupby(['animal', 'distribution'], as_index=False)['normative'].mean()


def friedman(values: np.ndarray) -> tuple:
    """Friedman's test on an (n mice × k conditions) array without missing values: ``(statistic, p, exact)``.
    The statistic is scipy's (ties corrected). p is exact when the within-mouse rank permutations number at most
    ``EXACT_FRIEDMAN_MAX`` (k = 3: up to 8 mice), from the share of those arrangements whose rank sums spread at
    least as far as the observed ones; otherwise the chi-squared approximation, which is unreliable for small n.
    Fewer than 2 mice or 3 conditions: no test."""
    X = np.asarray(values, float)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 3:
        return np.nan, np.nan, False
    n, k = X.shape
    ranks = np.apply_along_axis(stats.rankdata, 1, X)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        statistic, p_chi2 = stats.friedmanchisquare(*X.T)
    perms = [ranks[:, list(q)] for q in itertools.permutations(range(k))]     # each mouse's ranks reordered
    if len(perms) ** n > EXACT_FRIEDMAN_MAX:
        return float(statistic), float(p_chi2), False
    # Within a mouse the ranks only move between conditions, so the tie correction is the same for every
    # arrangement and the sum of squared rank sums orders them as the statistic does.
    observed = float((ranks.sum(0) ** 2).sum())
    sums = np.zeros((1, k))
    for i in range(n):                                       # every arrangement's rank sums, built mouse by mouse
        options = np.stack([q[i] for q in perms])            # (k!, k)
        sums = (sums[:, None, :] + options[None, :, :]).reshape(-1, k)
    spread = (sums ** 2).sum(1)
    p = float(np.mean(spread >= observed - 1e-9))
    return float(statistic), p, True


def _paired_row(stat: str, test: str, contrast: str, d: pd.Series, normative=np.nan, level: float = LEVEL) -> dict:
    m, lo, hi, n = t_interval(d, level)
    if n >= 2 and np.isfinite(d).sum() >= 2 and np.nanstd(d, ddof=1) > 0:
        t, p = stats.ttest_1samp(d[np.isfinite(d)], 0.0)
    else:
        t, p = np.nan, np.nan
    return {'stat': stat, 'test': test, 'contrast': contrast, 'n': n, 'mean': m, 'low': lo, 'high': hi,
            'statistic': float(t), 'p': float(p), 'normative': normative,
            'animals': ','.join(map(str, d[np.isfinite(d)].index))}


def distribution_tests(fits: pd.DataFrame, normative: pd.DataFrame | None = None,
                       level: float = LEVEL) -> pd.DataFrame:
    """The group tests across distributions on ``distribution_fits`` (one row per mouse and distribution).

    Per stat in ``GROUP_STATS``:
        Friedman        across Uniform, Hard-A and Hard-B, on the mice with all three (manuscript Fig. 1D);
                        ``test`` says whether p is exact or the chi-squared approximation (``friedman``).
        paired t        per pair in ``GROUP_PAIRS`` (first − second), on the mice with both: the mean
                        difference, its t interval at ``level`` and the paired t-test against 0. Hard-A − Hard-B
                        on the PSE is the manuscript's Fig. 5B test.
    For the PSE, with ``normative`` (``normative_by_distribution``), ``normative`` is the mean normative
    difference over the same mice, and a row ``paired t vs normative`` tests the mice's difference minus each
    mouse's normative difference (0 = shifted as far as the ideal observer). The unit is the mouse, so with five
    mice a Friedman p above 0.05 is no evidence that a stat is unchanged: read the paired intervals for that.
    Columns ``GROUP_TEST_COLUMNS``; ``animals`` lists the mice each row used."""
    rows = []
    dists = list(GROUP_PHASES.values())
    norm = None
    if normative is not None and len(normative):
        norm = normative.pivot_table(index='animal', columns='distribution', values='normative')
    for stat in GROUP_STATS:
        if not len(fits):
            break
        wide = fits.pivot_table(index='animal', columns='distribution', values=stat).reindex(columns=dists)
        full = wide.dropna()
        chi, p, exact = friedman(full.to_numpy()) if len(full) >= 2 else (np.nan, np.nan, False)
        rows.append({'stat': stat, 'test': 'Friedman (exact)' if exact else 'Friedman (chi-squared)',
                     'contrast': ' / '.join(dists), 'n': len(full), 'mean': np.nan, 'low': np.nan, 'high': np.nan,
                     'statistic': chi, 'p': p, 'normative': np.nan, 'animals': ','.join(map(str, full.index))})
        for a, b in GROUP_PAIRS:
            d = (wide[a] - wide[b]).dropna()
            nd = np.nan
            if stat == 'pse' and norm is not None and {a, b} <= set(norm.columns):
                nd_mouse = (norm[a] - norm[b]).reindex(d.index)
                nd = float(nd_mouse.mean()) if nd_mouse.notna().any() else np.nan
            rows.append(_paired_row(stat, 'paired t', f'{a} − {b}', d, nd, level))
            if stat == 'pse' and norm is not None and {a, b} <= set(norm.columns):
                gap = (d - (norm[a] - norm[b]).reindex(d.index)).dropna()
                rows.append(_paired_row(stat, 'paired t vs normative', f'{a} − {b}', gap,
                                        float((norm[a] - norm[b]).reindex(gap.index).mean()) if len(gap) else np.nan,
                                        level))
    return pd.DataFrame(rows, columns=GROUP_TEST_COLUMNS)


def switch_moves(pre_post: pd.DataFrame, tol: float = MOVE_TOL) -> pd.DataFrame:
    """Which way each blocked switch moved the criterion: ``pre_post`` with a column ``moved``.

    The switch moves the ideal observer's criterion from the normative PSE of the distribution it leaves
    (``normative_from``; in a run without it, the previous switch's ``normative_pse``, 0 before the first) to that
    of the new one (``normative_pse``). The mouse's change of PSE over the switch (``delta``, whole-block fits) is
    then ``towards`` (the same sign), ``away`` (the other sign) or ``none`` (``|delta| < tol``); ``no fit`` when a
    PSE is missing or lies beyond the stimulus range (the mouse chose mostly one side), so the switch says nothing.
    Rows are sorted by animal and switch."""
    d = pre_post.sort_values(['animal', 'switch_idx']).reset_index(drop=True)
    pse = d[['pse_pre', 'pse_post']].apply(pd.to_numeric, errors='coerce')
    no_fit = pse.isna().any(axis=1) | (pse.abs() > 1).any(axis=1)
    if 'normative_from' in d and d['normative_from'].notna().all():
        before = pd.to_numeric(d['normative_from'], errors='coerce')
    else:
        before = d.groupby('animal')['normative_pse'].shift(1).fillna(0.0)
    expected = np.sign(pd.to_numeric(d['normative_pse'], errors='coerce') - before)
    delta = pd.to_numeric(d['delta'], errors='coerce')
    moved = np.where(no_fit, 'no fit', np.where(delta.abs() < tol, 'none',
                                                 np.where(np.sign(delta) == expected, 'towards', 'away')))
    return d.assign(moved=moved)


def move_counts(moves: pd.DataFrame, animals: Sequence[str] | None = None) -> pd.DataFrame:
    """Per mouse, its switches counted by ``switch_moves``'s ``moved``: one column per ``MOVES``, ``n_switches``
    (those with a fit) and ``towards_share``. ``animals`` keeps those mice, in that order."""
    d = moves if animals is None else moves[moves['animal'].isin(list(animals))]
    out = d.pivot_table(index='animal', columns='moved', values='switch_idx', aggfunc='count', fill_value=0)
    out = out.reindex(columns=list(MOVES), fill_value=0)
    if animals is not None:
        out = out.reindex([a for a in animals if a in out.index])
    out['n_switches'] = out[['towards', 'none', 'away']].sum(axis=1)
    out['towards_share'] = out['towards'] / out['n_switches'].replace(0, np.nan)
    out.columns.name = None
    return out.reset_index()


def hard_days(bias: pd.DataFrame, animals: Sequence[str] | None = None) -> pd.DataFrame:
    """The Hard days of the daily alternation, from the switch run's ``bias.csv``: one row per mouse and day, with
    ``day`` (1, 2, … in order), ``kind`` ('laser day' or 'masking day', from the session type), ``distribution`` and
    ``pse``, the day's criterion (``pse_fixed``: the shape fixed at the mouse's expert-Uniform fit; a laser day on its
    laser-off trials). ``animals`` keeps those mice only (the table holds both designs and the biased mice: the caller
    chooses)."""
    from sound_categorisation.data.cohort import LASER_TYPES
    cols = ['animal', 'day', 'kind', 'distribution', 'pse']
    d = bias if animals is None else bias[bias['animal'].isin(list(animals))]
    if not len(d):
        return pd.DataFrame(columns=cols)
    d = d.sort_values(['animal', 'order']).reset_index(drop=True)
    return d.assign(day=d.groupby('animal').cumcount() + 1,
                    kind=['laser day' if s in LASER_TYPES else f'{s} day' for s in d['session_type']],
                    distribution=d['to_distribution'], pse=pd.to_numeric(d['pse_fixed'], errors='coerce'))[cols]


def day_differences(days: pd.DataFrame, a: str = 'Hard-A', b: str = 'Hard-B') -> pd.DataFrame:
    """Per mouse and kind of day, the mean ``pse`` of its ``a`` days less that of its ``b`` days (``hard_days``);
    columns animal, kind, difference. A mouse without both distributions on a kind of day has no row for it."""
    wide = days.pivot_table(index=['kind', 'animal'], columns='distribution', values='pse').reindex(columns=[a, b])
    return (wide[a] - wide[b]).dropna().rename('difference').reset_index()[['animal', 'kind', 'difference']]


def difference_tests(differences: pd.DataFrame, normative: pd.DataFrame, a: str = 'Hard-A', b: str = 'Hard-B',
                     level: float = LEVEL) -> pd.DataFrame:
    """Per kind of ``differences`` (``day_differences``; any label in ``kind``), over its mice: the mean difference
    with its t interval (``half_width`` = the ± beside the mean), the t test against 0 (``p_zero``) and against each
    mouse's normative difference (``p_normative``; ``normative``: ``normative_by_distribution``). Kinds in the
    table's order."""
    norm = normative.pivot_table(index='animal', columns='distribution', values='normative')
    ideal = norm[a] - norm[b]
    rows = []
    for kind, g in differences.groupby('kind', sort=False):
        d = g.set_index('animal')['difference']
        zero = _paired_row('pse', 'paired t', f'{a} − {b}', d, level=level)
        gap = _paired_row('pse', 'paired t vs normative', f'{a} − {b}', (d - ideal.reindex(d.index)).dropna(), level=level)
        rows.append({'kind': kind, 'n': zero['n'], 'mean': zero['mean'], 'half_width': zero['high'] - zero['mean'],
                     'p_zero': zero['p'], 'normative': float(ideal.reindex(d.index).mean()), 'p_normative': gap['p']})
    return pd.DataFrame(rows, columns=['kind', 'n', 'mean', 'half_width', 'p_zero', 'normative', 'p_normative'])
