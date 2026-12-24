"""
What BE and SC do with one trial (``models.illustrate.trial_updates``), as the lab's manuscript draws it (its Fig
4A-B): the model's state over the sound axis after the trial (solid) and before it (dashed), and the percept. Draw-only.

    updates = trial_updates('sc', params)
    plot_trial_update(updates[updates['trial'] == 'easy'], ax=ax)
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

__all__ = ['plot_trial_update', 'CURVE_STYLE']

# The manuscript's colours: the percept orange, the belief over the boundary lilac, category A blue and B red.
CURVE_STYLE = {'percept': dict(color='#f5a623', label='percept'),
               'boundary': dict(color='#7b7fc4', label='P(boundary)'),
               'A': dict(color='#5aa9d6', label='P(s | A)'),
               'B': dict(color='#e8665d', label='P(s | B)')}
SHOWN = (-1.25, 1.25)                  # the sound axis drawn (the models' grids reach further)


def plot_trial_update(updates: pd.DataFrame, *, legend: bool = True, ax=None):
    """One trial of ``trial_updates`` (its rows of one ``trial``): each curve of the model after the trial, solid, and
    before it, dashed; the category boundary dotted. The model's curves share the y axis (density, its units left
    off as in the manuscript); the percept is filled and drawn as a marker of where the sound was, scaled to the
    height of the model's curves. Returns the axes."""
    ax = ax if ax is not None else plt.gca()
    if updates['trial'].nunique() != 1:
        raise ValueError(f"one trial at a time; these rows hold {sorted(updates['trial'].unique())}")
    shown = updates[updates['x'].between(*SHOWN)]
    model = shown[shown['curve'] != 'percept']
    height = float(model[['before', 'after']].max().max()) if len(model) else 1.0
    for curve, d in shown.groupby('curve', sort=False):
        style = dict(CURVE_STYLE.get(curve, dict(color='0.4', label=curve)))
        if curve == 'percept':
            peak = float(d['after'].max())
            ax.fill_between(d['x'], 0, d['after'] * (height / peak if peak > 0 else 1.0), color=style['color'],
                            alpha=0.4, lw=0, label=style['label'])
            continue
        ax.plot(d['x'], d['before'], ls='--', lw=1, color=style['color'])
        ax.plot(d['x'], d['after'], ls='-', lw=1.6, **style)
    ax.plot([], [], ls='--', lw=1, color='0.4', label='before the trial')
    ax.axvline(0, color='0.5', ls=':', lw=0.8)
    stimulus = float(updates['stimulus'].iloc[0])
    ax.set_title(f"{updates['trial'].iloc[0]} trial\nA sound at {stimulus:.1f}, correct".replace('-', '\u2212'),
                 fontsize=9)
    ax.set_xlim(*SHOWN)
    ax.set_ylim(bottom=0)
    ax.set_yticks([])
    ax.set_xlabel('stimulus')                                    # as the manuscript's Fig 4A-B
    ax.set_ylabel('density')
    ax.spines[['top', 'right']].set_visible(False)
    if legend:
        ax.legend(frameon=False, fontsize=6, loc='best')
    return ax
