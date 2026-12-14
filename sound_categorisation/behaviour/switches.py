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
             distance to go can be 0.01-0.06 and a 50-trial window moves by 0.3-0.6, so the curve's numbers do not
             hold for one block; the curve stays as a description. A slow drift of the criterion across days
             adds to Hard-B → Hard-A and works against Hard-A → Hard-B, so the latter is the check that drift
             cannot fake.

The group statistics (``t_interval``, ``pooled_curve``, ``block_table``) read the tables only.
"""

from __future__ import annotations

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
    pool_convergence,
)

__all__ = ['SwitchesResult', 'animal_switch_result', 'compute_switches_cohort', 'switch_tables', 'wide_switches',
           'pooled_curve', 't_interval', 'block_table', 'LEVEL', 'DAY_KINDS', 'BLOCK_KINDS', 'DIRECTIONS',
           'SWITCH_LABELS']

LEVEL = 0.95
BLOCK_KINDS = ('first', 'novel', 'return')          # blocked design: switch_kind = the transition
DAY_KINDS = ('masking day', 'laser day')            # daily design: the two kinds the summary compares
DIRECTIONS = ('Uniform → Hard-B', 'Hard-B → Hard-A', 'Hard-A → Hard-B')   # blocked switches, in schedule order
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
