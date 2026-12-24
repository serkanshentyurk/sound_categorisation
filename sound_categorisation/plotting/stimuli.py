"""plotting/stimuli.py — the stimulus distributions and the ideal observer (thesis Figs 1.1 and 2.1), drawn as the
lab manuscript draws them (its Fig 1 B-C): each distribution filled, the boundary dotted, the categories named on
either side, the distributions in the manuscript's colours (``MANUSCRIPT_COLOURS``).

Draw-only, single-panel, ``plot_x(table, ax=None)``; the tables come from ``data.stimuli``:

    plot_distribution(s, frequency)   one distribution, filled down to zero
                                      ← stimuli and the frequency at each (``compute_distribution_density``)
    plot_choice_curves(curves)        the ideal observer's P(choice B), one line per distribution
                                      ← columns distribution, s, p_b and optionally pse (``compute_normative_choice``)
    plot_pse_by_noise(table)          the normative midpoint against the perceptual noise, one line per distribution
                                      ← columns distribution, sigma, pse (``compute_normative_pse``)
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.transforms import blended_transform_factory

from sound_categorisation.plotting._style import MANUSCRIPT_COLOURS

GUIDE = dict(color='0.6', ls=':', lw=0.6, zorder=0)    # the manuscript's dotted guides: P = 0.5, the boundary
OTHER_COLOUR = '0.4'                                    # a distribution the palette does not name


def _axes(ax: plt.Axes | None) -> plt.Axes:
    return ax if ax is not None else plt.subplots(figsize=(2.2, 1.8))[1]


def _signed(value: float) -> str:
    """+0.08, −0.08 (a true minus) or 0, at two decimals."""
    text = f'{value:+.2f}'
    return '0' if text in ('+0.00', '-0.00') else text.replace('-', '\u2212')


def text_shade(colour) -> tuple:
    """A darker shade of ``colour`` for text in it on white (at least 4.5:1 for the manuscript's colours)."""
    return tuple(0.75 * c for c in to_rgb(colour))


def plot_distribution(s, frequency, ax: plt.Axes | None = None, colour=OTHER_COLOUR, boundary: float = 0.0,
                      categories: tuple = ('A', 'B')) -> plt.Axes:
    """
    One stimulus distribution as the manuscript's Fig 1 B draws it.

    Args:
        s: Stimuli, in order; repeat the boundary on both sides of a jump so that the edge is drawn upright.
        frequency: The frequency at each stimulus, filled down to zero.
        ax: Axes to draw on; None makes a new figure.
        colour: The fill.
        boundary: Where the dotted line goes; the categories are named above the middle of either side.
        categories: The names left and right of the boundary.

    Returns:
        The axes drawn on.
    """
    ax = _axes(ax)
    s, frequency = np.asarray(s, dtype=float), np.asarray(frequency, dtype=float)
    ax.fill_between(s, frequency, color=colour, lw=0)
    ax.axvline(boundary, color='black', ls=':', lw=0.6)
    above = blended_transform_factory(ax.transData, ax.transAxes)
    for x, name in zip(((s.min() + boundary) / 2, (boundary + s.max()) / 2), categories):
        ax.text(x, 0.97, name, transform=above, ha='center', va='top')
    ax.set_xlim(s.min() - 0.08 * np.ptp(s), s.max() + 0.08 * np.ptp(s))
    ax.set_ylim(bottom=0)
    return ax


def plot_choice_curves(curves: pd.DataFrame, ax: plt.Axes | None = None, colours: dict | None = None) -> plt.Axes:
    """
    The ideal observer's choice curves as the manuscript's Fig 1 C draws them: P(choice B) against the distance from
    the boundary, one line per distribution, dotted guides at 0.5 and at the boundary.

    Args:
        curves: Columns distribution, s, p_b, drawn in the order the distributions first appear. With a ``pse``
            column each curve's midpoint gets a dot at P = 0.5 and its value in the legend label.
        ax: Axes to draw on; None makes a new figure.
        colours: {distribution: colour} over ``MANUSCRIPT_COLOURS``.

    Returns:
        The axes drawn on; the lines carry legend labels, the figure places the legend.
    """
    ax = _axes(ax)
    colours = {**MANUSCRIPT_COLOURS, **(colours or {})}
    for name, c in curves.groupby('distribution', sort=False):
        colour, label = colours.get(name, OTHER_COLOUR), str(name)
        if 'pse' in c:
            pse = float(c['pse'].iloc[0])
            label = f'{name}, midpoint {_signed(pse)}'
            ax.plot(pse, 0.5, 'o', color=colour, ms=2.5, zorder=3)
        ax.plot(c['s'], c['p_b'], color=colour, lw=1.0, label=label, zorder=2)
    ax.axhline(0.5, **GUIDE)
    ax.axvline(0, **GUIDE)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel('distance from boundary')
    ax.set_ylabel('P(choice B)')
    return ax


def plot_pse_by_noise(table: pd.DataFrame, ax: plt.Axes | None = None, colours: dict | None = None,
                      mark: float | None = None) -> plt.Axes:
    """
    The normative midpoint (the ideal observer's PSE) against its perceptual noise, one line per distribution, each
    named at its right end.

    Args:
        table: Columns distribution, sigma, pse.
        ax: Axes to draw on; None makes a new figure.
        colours: {distribution: colour} over ``MANUSCRIPT_COLOURS``.
        mark: A noise level to mark: a dotted line, and a dot on each line there.

    Returns:
        The axes drawn on.
    """
    ax = _axes(ax)
    colours = {**MANUSCRIPT_COLOURS, **(colours or {})}
    right = table['sigma'].max()
    for name, t in table.groupby('distribution', sort=False):
        t = t.sort_values('sigma')
        colour = colours.get(name, OTHER_COLOUR)
        ax.plot(t['sigma'], t['pse'], color=colour, lw=1.0, zorder=2)
        ax.text(right * 1.03, t['pse'].iloc[-1], str(name), color=text_shade(colour), ha='left', va='center')
        if mark is not None:
            ax.plot(mark, np.interp(mark, t['sigma'], t['pse']), 'o', color=colour, ms=2.5, zorder=3)
    if mark is not None:
        ax.axvline(mark, **GUIDE)
    ax.set_xlim(0, right)
    ax.set_xlabel('perceptual noise σ')
    ax.set_ylabel('normative midpoint')
    return ax
