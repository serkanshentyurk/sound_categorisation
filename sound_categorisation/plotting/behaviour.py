"""plotting/behaviour.py — the mice's behaviour, one value or curve per mouse (thesis chapter 3).

Draw-only, single-panel, ``plot_x(table, ax=None)``:

    plot_curves(curves)        each mouse's fitted psychometric curve, thin, and their mean
                               ← columns animal, x, y (``PsychometricCurve.x`` and ``.y`` per mouse)
    plot_midpoints(table)      each mouse's midpoint with its 95 % interval, sorted
                               ← columns animal, mu, mu_lo, mu_hi
    plot_dots(groups)          one dot per mouse in each group, the mean and its 95 % t interval
                               ← {group label: values}
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from sound_categorisation.behaviour.switches import t_interval

MOUSE_COLOUR = '0.6'
MEAN_COLOUR = 'black'


def plot_curves(curves, ax: plt.Axes | None = None, colour: str = MEAN_COLOUR) -> plt.Axes:
    """Each mouse's fitted psychometric curve (thin grey) and the mean of the curves (``colour``), with the
    chance level and the category boundary."""
    if ax is None:
        _, ax = plt.subplots(figsize=(2.4, 2.2))
    for _, c in curves.groupby('animal'):
        ax.plot(c['x'], c['y'], color=MOUSE_COLOUR, lw=0.5, alpha=0.8)
    mean = curves.groupby('x')['y'].mean()
    ax.plot(mean.index, mean.to_numpy(), color=colour, lw=1.4, label=f'mean of {curves["animal"].nunique()} mice')
    ax.axhline(0.5, color='0.85', lw=0.5, zorder=0)
    ax.axvline(0, color='0.85', lw=0.5, zorder=0)
    ax.set(xlabel='stimulus', ylabel='P(choose B)', ylim=(0, 1))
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
