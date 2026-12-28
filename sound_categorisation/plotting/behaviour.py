"""plotting/behaviour.py — the mice's behaviour, one value or curve per mouse (thesis chapter 3).

Draw-only, single-panel, ``plot_x(table, ax=None)``:

    plot_curves(curves)        each mouse's fitted psychometric curve, thin and pale, and their mean
                               ← columns animal, x, y (``PsychometricCurve.x`` and ``.y`` per mouse)
    plot_midpoints(table)      each mouse's midpoint with its 95 % interval, sorted
                               ← columns animal, mu, mu_lo, mu_hi
    plot_dots(groups)          one dot per mouse in each group, the mean and its 95 % t interval
                               ← {group label: values}
    plot_mouse_curve(points, curve)   one mouse's binned choices with their intervals and its fitted curve
                               ← columns centre, p_b, lo, hi; columns x, y
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from sound_categorisation.behaviour.switches import t_interval

MOUSE_COLOUR = '0.6'
MEAN_COLOUR = 'black'


def plot_curves(curves, ax: plt.Axes | None = None, colour: str = MEAN_COLOUR) -> plt.Axes:
    """Each mouse's fitted psychometric curve (thin, pale) and the mean of the curves (thick), both in ``colour``,
    as the manuscript's Fig 1D draws them, with the chance level and the category boundary."""
    if ax is None:
        _, ax = plt.subplots(figsize=(2.4, 2.2))
    for _, c in curves.groupby('animal'):
        ax.plot(c['x'], c['y'], color=colour, lw=0.5, alpha=0.35)
    mean = curves.groupby('x')['y'].mean()
    ax.plot(mean.index, mean.to_numpy(), color=colour, lw=1.4, label=f'mean of {curves["animal"].nunique()} mice')
    ax.axhline(0.5, color='0.85', lw=0.5, zorder=0)
    ax.axvline(0, color='0.85', lw=0.5, zorder=0)
    ax.set(xlabel='distance from boundary', ylabel='P(choice B)', ylim=(0, 1))
    return ax


def plot_midpoints(table, ax: plt.Axes | None = None) -> plt.Axes:
    """Each mouse's midpoint (``mu``) with its 95 % interval (``mu_lo``, ``mu_hi``), sorted by the midpoint.
    Filled: the interval is clear of 0; open: it spans 0 (or there is none)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(2.2, 0.12 * len(table) + 0.8))
    d = table.sort_values('mu').reset_index(drop=True)
    for i, r in d.iterrows():
        clear = np.isfinite(r['mu_lo']) and (r['mu_lo'] > 0 or r['mu_hi'] < 0)
        if np.isfinite(r['mu_lo']):
            ax.plot([r['mu_lo'], r['mu_hi']], [i, i], color='black', lw=0.8)
        ax.plot(r['mu'], i, 'o', color='black', mfc='black' if clear else 'white', ms=3, zorder=3)
    ax.axvline(0, color='0.6', lw=0.6, zorder=0)
    ax.set_yticks(range(len(d)), d['animal'])
    ax.set_ylim(-0.7, len(d) - 0.3)
    ax.set_xlabel('midpoint (95 % interval)')
    return ax


def plot_dots(groups: dict, ax: plt.Axes | None = None, colours: dict | None = None) -> plt.Axes:
    """One dot per value (a mouse) in each group, side by side; over each, the mean (bar) and its 95 % t interval
    (line), over the mice (``behaviour.switches.t_interval``). ``groups`` maps a label to its values, in order."""
    if ax is None:
        _, ax = plt.subplots(figsize=(0.6 * len(groups) + 0.8, 2.2))
    colours = colours or {}
    for i, (label, values) in enumerate(groups.items()):
        v = np.asarray(values, float)
        v = v[np.isfinite(v)]
        spread = np.linspace(-0.15, 0.15, len(v)) if len(v) > 1 else np.zeros(len(v))
        ax.plot(i + spread, v, 'o', color=colours.get(label, MOUSE_COLOUR), alpha=0.8, ms=3)
        m, lo, hi, _ = t_interval(v)
        if np.isfinite(m):
            ax.plot([i - 0.25, i + 0.25], [m, m], color=MEAN_COLOUR, lw=1.4)
        if np.isfinite(lo):
            ax.plot([i, i], [lo, hi], color=MEAN_COLOUR, lw=1.0)
    ax.set_xticks(range(len(groups)), list(groups))
    ax.set_xlim(-0.6, len(groups) - 0.4)
    return ax


def plot_mouse_curve(points, curve, ax: plt.Axes | None = None, colour: str = MOUSE_COLOUR, marker: str = 'o',
                     line: str = '-', label: str | None = None) -> plt.Axes:
    """One mouse's psychometric data and fit, as the manuscript draws a choice curve (dotted guides at P = 0.5 and at
    the boundary): the share of B choices in each stimulus bin with its 95 % interval, and the fitted curve.

    Args:
        points: Columns centre, p_b, lo, hi (one row per bin; a bin without trials, p_b NaN, is left out).
        curve: Columns x, y (``PsychometricCurve.x`` and ``.y``); NaN where the fit failed, so nothing is drawn.
        ax: Axes to draw on; None makes a new figure.
        colour: The points and the curve.
        marker: The points' marker.
        line: The curve's line style.
        label: The pair's name in a legend, which shows the marker on its line.

    Returns:
        The axes drawn on.
    """
    ax = ax if ax is not None else plt.subplots(figsize=(2.0, 1.8))[1]
    p = points[np.isfinite(points['p_b'].to_numpy(float))]
    ax.errorbar(p['centre'], p['p_b'], yerr=[p['p_b'] - p['lo'], p['hi'] - p['p_b']], fmt=marker, color=colour, ms=2,
                lw=0.6, capsize=0, zorder=3)
    ax.plot(curve['x'], curve['y'], color=colour, lw=0.9, ls=line, zorder=2)
    if label is not None:
        ax.plot([], [], color=colour, lw=0.9, ls=line, marker=marker, ms=2, label=label)
    ax.axhline(0.5, color='0.6', ls=':', lw=0.6, zorder=0)
    ax.axvline(0, color='0.6', ls=':', lw=0.6, zorder=0)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([0, 0.5, 1])
    return ax
