"""plotting/switches.py — the Hard phases: the bias check, the blocks of days and the daily alternation (thesis
chapter 3), from the switch run's tables (``sc-reports switch-adaptation``, ``behaviour.switches``).

Draw-only, single-panel, ``plot_x(table, ax=None)``:

    plot_bias_grid(bias)                 one row per mouse, one cell per Hard session: the criterion; flagged sessions
                                         ← bias.csv
    plot_distribution_curves(points, curves, fits)   one mouse's choices and psychometric fit under each distribution
                                         ← behaviour.switches.distribution_points, distribution_curves,
                                           distribution_fits
    plot_phase_pse(pre_post)             each mouse's PSE across its phases, the normative PSE beside it
                                         ← pre_post.csv
    plot_paired_difference(fits, norm)   Hard-A − Hard-B PSE per mouse beside its normative difference
                                         ← behaviour.switches.distribution_fits, normative_by_distribution
    plot_move_counts(counts)             each mouse's switches: towards, none, away, no fit
                                         ← behaviour.switches.move_counts
    plot_within_block(sessions)          the criterion session by session within a block
                                         ← sessions.csv
    plot_block_convergence(conv)         convergence after a block switch, measured as in the lab manuscript's Fig 5C
                                         ← convergence.csv
    plot_hard_days(days, norm)           the criterion on each Hard day of the daily alternation, beside the normative
                                         ← behaviour.switches.hard_days, normative_by_distribution
The mean over mice and its 95 % t interval are ``behaviour.switches.t_interval``'s, the unit being the mouse.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

from sound_categorisation.behaviour.switches import DIRECTIONS, MOVES, t_interval
from sound_categorisation.plotting._style import MANUSCRIPT_COLOURS
from sound_categorisation.plotting.behaviour import plot_mouse_curve

BIAS_LIMIT = 1.0                  # the criterion's colour scale, ±; the stimulus range
BIAS_CMAP = 'PuOr_r'
BIAS_NORM = TwoSlopeNorm(vmin=-BIAS_LIMIT, vcenter=0.0, vmax=BIAS_LIMIT)
# a switch takes the colour of the distribution it goes into, in the manuscript's palette (Fig 1.1: Hard-A red, Hard-B
# blue); the two switches into Hard-B differ by the line, dashed for the first one, from Uniform
DIRECTION_COLOURS = {d: MANUSCRIPT_COLOURS[d.split(' → ')[1]] for d in DIRECTIONS}
DIRECTION_LINES = {d: '--' if d.startswith('Uniform') else '-' for d in DIRECTIONS}
# the three distributions of one mouse, told apart by marker and line as well as colour
DISTRIBUTION_MARKERS = {'Uniform': ('^', ':'), 'Hard-A': ('o', '-'), 'Hard-B': ('s', '-')}
DAY_COLOURS = {'masking day': '#2ca02c', 'laser day': '#9467bd'}
MOVE_COLOURS = {'towards': '#4d4d4d', 'none': '#bdbdbd', 'away': '#d6604d', 'no fit': 'white'}
CONVERGENCE_COLOUR = '#5db9bb'


def _flag(values) -> np.ndarray:
    return pd.Series(values).astype(str).str.lower().isin(['true', '1', '1.0']).to_numpy()


def _direction(d: pd.DataFrame) -> pd.Series:
    return d['from_distribution'] + ' → ' + d['to_distribution']


def _band(ax, curve: pd.DataFrame, colour, label):
    """The mean over mice of a per-mouse curve (columns animal, trial, convergence) and its t interval."""
    g = pd.DataFrame([(t, *t_interval(d['convergence'])) for t, d in curve.groupby('trial')],
                     columns=['trial', 'mean', 'lo', 'hi', 'n'])
    if not len(g):
        return
    ax.plot(g['trial'], g['mean'], color=colour, lw=1.4, label=f'{label} (n = {int(g["n"].max())} mice)')
    ax.fill_between(g['trial'], g['lo'], g['hi'], color=colour, alpha=0.2, lw=0)


def plot_bias_grid(bias, ax: plt.Axes | None = None) -> plt.Axes:
    """The bias check: one row per mouse, one cell per Hard session in order (``order``), coloured by the
    criterion at the mouse's expert shape (``pse_fixed``, ±``BIAS_LIMIT``); a dot marks a flagged session; a mouse
    the check calls biased is named so. Where a mouse has at most eight changes of distribution (blocks), a short
    line marks each change."""
    animals = list(dict.fromkeys(bias.sort_values(['animal', 'order'])['animal']))
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 0.16 * len(animals) + 0.8))
    width = int(bias.groupby('animal')['order'].count().max()) if len(bias) else 1
    grid = np.full((len(animals), width), np.nan)
    labels = []
    for i, aid in enumerate(animals):
        d = bias[bias['animal'] == aid].sort_values('order').reset_index(drop=True)
        grid[i, :len(d)] = pd.to_numeric(d['pse_fixed'], errors='coerce').clip(-BIAS_LIMIT, BIAS_LIMIT)
        flagged = np.flatnonzero(_flag(d['flagged']))
        ax.plot(flagged, np.full(len(flagged), i), 'o', color='black', ms=1.8)
        dist = d['to_distribution'].to_numpy()
        changes = np.flatnonzero(dist[1:] != dist[:-1]) + 1
        if len(changes) <= 8:
            for b in changes:
                ax.plot([b - 0.5, b - 0.5], [i - 0.5, i + 0.5], color='black', lw=0.6)
        labels.append(f'{aid} (biased)' if _flag(d['biased_animal'][:1]).any() else aid)
    ax.imshow(np.ma.masked_invalid(grid), cmap=BIAS_CMAP, norm=BIAS_NORM, aspect='auto', interpolation='nearest')
    ax.set_yticks(range(len(animals)), labels)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{int(v) + 1}'))      # sessions counted from 1
    ax.set_xlabel('Hard session, in order')
    ax.tick_params(axis='y', length=0)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    return ax


def plot_distribution_curves(points, curves, fits, ax: plt.Axes | None = None) -> plt.Axes:
    """One mouse's psychometric curve under each distribution, in the manuscript's colours: the share of B choices
    per stimulus bin with its 95 % interval and the fitted curve, one pooled fit per distribution. The thin vertical
    lines drop from the 50 % point of the Hard-A and Hard-B curves (``pse``, the midpoint) to the axis: the distance
    between them is the mouse's value in ``plot_paired_difference``."""
    if ax is None:
        _, ax = plt.subplots(figsize=(2.6, 2.2))
    for name, (marker, line) in DISTRIBUTION_MARKERS.items():
        p, c = points[points['distribution'] == name], curves[curves['distribution'] == name]
        if not len(c):
            continue
        plot_mouse_curve(p, c, ax=ax, colour=MANUSCRIPT_COLOURS[name], marker=marker, line=line, label=name)
        pse = fits.loc[fits['distribution'] == name, 'pse'].to_numpy(float)
        if name != 'Uniform' and len(pse) and np.isfinite(pse[0]):
            ax.plot([pse[0], pse[0]], [ax.get_ylim()[0], 0.5], color=MANUSCRIPT_COLOURS[name], lw=0.6, zorder=1)
    ax.set(xlabel='distance from boundary', ylabel='P(choice B)')
    return ax


def plot_phase_pse(pre_post, ax: plt.Axes | None = None, biased=(), colours: dict | None = None) -> plt.Axes:
    """Each mouse's PSE across its phases: the Uniform sessions before the first switch, then each block (whole-
    block fits, ``pse_pre`` and ``pse_post``). The mouse's normative PSE at each phase is the dashed line of its
    colour. ``biased`` mice are drawn thin and grey; a PSE beyond the stimulus range (the mouse chose mostly one
    side) is left out."""
    if ax is None:
        _, ax = plt.subplots(figsize=(2.6, 2.2))
    colours = colours or {}
    names = {}
    clean = [a for a in dict.fromkeys(pre_post['animal']) if a not in set(biased)]
    palette = plt.get_cmap('tab10')
    for aid, d in pre_post.sort_values(['animal', 'switch_idx']).groupby('animal', sort=False):
        pse = np.r_[d['pse_pre'].iloc[0], d['pse_post'].to_numpy(float)].astype(float)
        pse[np.abs(pse) > 1] = np.nan
        normative = np.r_[d['normative_from'].iloc[0] if 'normative_from' in d else 0.0,
                          d['normative_pse'].to_numpy(float)].astype(float)
        x = np.arange(len(pse))
        for i, n in enumerate([d['from_distribution'].iloc[0], *d['to_distribution']]):
            names.setdefault(i, []).append(n)
        if aid in set(biased):
            ax.plot(x, pse, '-', color='0.75', lw=0.6, marker='o', ms=2, label=f'{aid} (biased)')
            continue
        c = colours.get(aid, palette(clean.index(aid) % 10))
        ax.plot(x, pse, '-', color=c, lw=0.9, marker='o', ms=2.5, label=aid)
        ax.plot(x, normative, '--', color=c, lw=0.6)
    ax.axhline(0, color='0.85', lw=0.5, zorder=0)
    ticks = sorted(names)
    ax.set_xticks(ticks, [pd.Series(names[t]).mode().iloc[0] for t in ticks], rotation=30, ha='right')
    ax.set_ylabel('PSE (dashed: normative)')
    return ax


def plot_paired_difference(fits, normative, ax: plt.Axes | None = None, a: str = 'Hard-A',
                           b: str = 'Hard-B') -> plt.Axes:
    """Per mouse, its ``a`` − ``b`` PSE (``distribution_fits``, one pooled fit per distribution) beside its
    normative difference (``normative_by_distribution``), joined by a line; over each column, the mean over the
    mice and its 95 % t interval."""
    if ax is None:
        _, ax = plt.subplots(figsize=(1.6, 2.2))
    wide = fits.pivot_table(index='animal', columns='distribution', values='pse')
    norm = normative.pivot_table(index='animal', columns='distribution', values='normative')
    d = (wide[a] - wide[b]).dropna() if {a, b} <= set(wide.columns) else pd.Series(dtype=float)
    nd = (norm[a] - norm[b]).reindex(d.index) if {a, b} <= set(norm.columns) else pd.Series(np.nan, index=d.index)
    spread = np.linspace(-0.12, 0.12, len(d)) if len(d) > 1 else np.zeros(len(d))
    for s, v, n in zip(spread, d.to_numpy(), nd.to_numpy()):
        ax.plot([s, 1 + s], [v, n], color='0.8', lw=0.6, zorder=1)
    ax.plot(spread, d.to_numpy(), 'o', color='0.35', ms=3, zorder=2)
    ax.plot(1 + spread, nd.to_numpy(), 'o', color='0.35', mfc='white', ms=3, zorder=2)
    for x, v in ((0, d), (1, nd)):
        m, lo, hi, _ = t_interval(v)
        if np.isfinite(m):
            ax.plot([x - 0.25, x + 0.25], [m, m], color='black', lw=1.4, zorder=3)
        if np.isfinite(lo):
            ax.plot([x, x], [lo, hi], color='black', lw=1.0, zorder=3)
    ax.axhline(0, color='0.85', lw=0.5, zorder=0)
    ax.set_xticks([0, 1], ['mice', 'normative'])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel(f'{a} \u2212 {b} PSE')
    return ax


def plot_move_counts(counts, ax: plt.Axes | None = None) -> plt.Axes:
    """Each mouse's switches as a stacked bar: moved towards the new distribution's normative PSE, no move,
    moved away, no fit (``behaviour.switches.move_counts``)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(2.2, 0.18 * len(counts) + 0.8))
    d = counts.reset_index(drop=True)
    left = np.zeros(len(d))
    for move in MOVES:
        v = d[move].to_numpy(float) if move in d else np.zeros(len(d))
        ax.barh(range(len(d)), v, left=left, color=MOVE_COLOURS[move], edgecolor='0.4', lw=0.4, height=0.7,
                hatch='////' if move == 'no fit' else None, label=move)
        left += v
    ax.set_yticks(range(len(d)), d['animal'])
    ax.invert_yaxis()
    ax.set_xlabel('switches')
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.legend(frameon=False, ncol=2, loc='lower left', bbox_to_anchor=(0, 1.0),
              handles=[Patch(facecolor=MOVE_COLOURS[m], edgecolor='0.4', lw=0.4, hatch='////' if m == 'no fit' else None,
                             label=m) for m in MOVES])
    return ax


def plot_within_block(sessions, ax: plt.Axes | None = None) -> plt.Axes:
    """The criterion session by session within each block (``pse_pinned``, the block's shape), less the block's
    first session: one thin line per mouse and block, the mean per direction of switch thick, in the colour of the
    distribution it goes into (``DIRECTION_COLOURS``; dashed: the switch from Uniform, ``DIRECTION_LINES``)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(2.4, 2.2))
    d = sessions.assign(direction=_direction(sessions), pse_pinned=pd.to_numeric(sessions['pse_pinned'], errors='coerce'))
    for direction in [x for x in DIRECTIONS if x in set(d['direction'])]:
        sub = d[d['direction'] == direction]
        colour, line = DIRECTION_COLOURS[direction], DIRECTION_LINES[direction]
        rel = []
        for _, s in sub.groupby(['animal', 'switch_idx']):
            s = s.sort_values('order_in_block')
            r = s.assign(change=s['pse_pinned'] - s['pse_pinned'].iloc[0])
            ax.plot(r['order_in_block'], r['change'], color=colour, ls=line, lw=0.4, alpha=0.35)
            rel.append(r)
        m = pd.concat(rel).groupby('order_in_block')['change'].mean()
        ax.plot(m.index, m.to_numpy(), color=colour, ls=line, lw=1.6, label=direction)
    ax.axhline(0, color='0.6', lw=0.6)
    ax.set(xlabel='session within the block', ylabel="criterion \u2212 the block's\nfirst session")
    ax.xaxis.get_major_locator().set_params(integer=True)
    return ax


def plot_block_convergence(conv, ax: plt.Axes | None = None) -> plt.Axes:
    """Convergence after a block switch (0 = the criterion before it, 1 = the normative criterion), measured as in the
    lab manuscript's Fig 5C: a four-parameter fit per 50-trial bin, each value limited to 0 to 1, a mouse's switches
    averaged, and a point at trial 1 fixed at 0. Mean over mice and its 95 % t interval. Limiting pushes noise
    towards the middle: a mouse that does not adapt lies above 0 and one that has adapted fully below 1, so the
    height is no share of the distance covered, and the rise from trial 1 to the first bin says nothing about speed."""
    if ax is None:
        _, ax = plt.subplots(figsize=(2.6, 2.2))
    d = conv[conv['method'] == 'manuscript'].dropna(subset=['convergence_clipped'])
    per = d.groupby(['animal', 'trial'])['convergence_clipped'].mean().rename('convergence').reset_index()
    if len(per):                      # trial 1, before any learning, is 0 by definition
        anchor = pd.DataFrame({'animal': per['animal'].unique(), 'trial': 1.0, 'convergence': 0.0})
        per = pd.concat([anchor, per], ignore_index=True)
    _band(ax, per, CONVERGENCE_COLOUR, '50-trial bins, values limited to 0 to 1')
    ax.axhline(1, ls='--', color='black', lw=0.7)
    ax.axhline(0, color='0.6', lw=0.6)
    ax.set_xscale('log')
    ax.set_xticks([1, 10, 100, 1000], ['1', '10', '100', '1000'])
    ax.set(xlabel='trials after the switch (log)', ylabel='convergence\n(0 = before, 1 = normative)')
    return ax


def plot_hard_days(days, normative, ax: plt.Axes | None = None) -> plt.Axes:
    """The criterion on each Hard day of the daily alternation (``behaviour.switches.hard_days``): a grey line per
    mouse, a marker per day for its distribution (Hard-A circles, Hard-B squares, the manuscript's colours). Dashed:
    the normative criterion (``normative_by_distribution``, the mean over these mice) of the distribution most mice had
    that day. A vertical line parts the laser days from the masking days, each named at the top."""
    if ax is None:
        _, ax = plt.subplots(figsize=(3.2, 2.2))
    for _, d in days.groupby('animal'):
        ax.plot(d['day'], d['pse'], color='0.75', lw=0.6, zorder=1)
    for distribution, marker in (('Hard-A', 'o'), ('Hard-B', 's')):
        d = days[days['distribution'] == distribution]
        ax.plot(d['day'], d['pse'], marker, color=MANUSCRIPT_COLOURS[distribution], ms=2.8, alpha=0.85, zorder=2,
                label=f'{distribution} day')
    ideal = normative[normative['animal'].isin(set(days['animal']))].groupby('distribution')['normative'].mean()
    usual = days.groupby('day')[['distribution', 'kind']].agg(lambda s: s.mode().iloc[0])
    ax.plot(usual.index, usual['distribution'].map(ideal), 'k--', lw=0.9, zorder=3, label='ideal')
    stretch = (usual['kind'] != usual['kind'].shift()).cumsum()
    for _, s in usual.groupby(stretch):
        if s.index[0] > usual.index[0]:
            ax.axvline(s.index[0] - 0.5, color='0.6', lw=0.6, zorder=0)
        ax.text((s.index[0] + s.index[-1]) / 2, 1.0, f'{s["kind"].iloc[0]}s', transform=ax.get_xaxis_transform(),
                ha='center', va='bottom', fontsize=7)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set(xlim=(usual.index[0] - 0.6, usual.index[-1] + 0.6), xlabel='Hard day, in order', ylabel='midpoint of the day')
    return ax
