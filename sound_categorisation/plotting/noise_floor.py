"""
How close each model's held-out error gets to the noise floor, per animal (``inference.noise_floor``). Draw-only.

    from sound_categorisation.inference.noise_floor import floor_ratios, model_errors
    from sound_categorisation.plotting.noise_floor import plot_noise_floor

    ratios = floor_ratios(table, model_errors(load_cv_results(d).comparison), split='session')
    plot_noise_floor(ratios)
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from sound_categorisation.plotting._style import MODEL_COLOURS

__all__ = ['plot_noise_floor']


def _tick(v, _):
    """Plain numbers on the log axis, at 1, 2, 3 and 5 times a power of ten."""
    if not (np.isfinite(v) and v > 0):
        return ''
    lead = round(v / 10 ** np.floor(np.log10(v)), 6)
    return f'{v:g}' if lead in (1, 2, 3, 5) else ''

STYLE = {'no_history': dict(marker='x', color='0.45', ms=6, label='no history'),
         'true_model': dict(marker='+', color='k', ms=8, label='true model'),
         'BE': dict(marker='o', color=MODEL_COLOURS['BE'], ms=5, label='BE'),
         'SC': dict(marker='s', color=MODEL_COLOURS['SC'], ms=5, label='SC'),
         # disRNN and the GRU (analysis 5; disrnn.score.floor_view)
         'BE (grid search)': dict(marker='o', color=MODEL_COLOURS['BE'], mfc='none', ms=5, label='BE, grid search'),
         'SC (grid search)': dict(marker='s', color=MODEL_COLOURS['SC'], mfc='none', ms=5, label='SC, grid search'),
         'disrnn own': dict(marker='^', color='#2a9d8f', ms=5, label='disRNN, own'),
         'disrnn common': dict(marker='v', color='#2a9d8f', ms=5, label='disRNN, common'),
         'disrnn all': dict(marker='D', color='#2a9d8f', ms=4, label='disRNN, all mice'),
         'gru own': dict(marker='^', color='#7b5ea7', ms=5, label='GRU, own'),
         'gru common': dict(marker='v', color='#7b5ea7', ms=5, label='GRU, common'),
         'gru all': dict(marker='D', color='#7b5ea7', ms=4, label='GRU, all mice')}
DEFAULT_MODELS = ('no_history', 'true_model', 'BE', 'SC')


def plot_noise_floor(ratios: pd.DataFrame, *, models=None, band: tuple | None = None, order=None,
                     legend: bool = True, ax=None):
    """One column per animal (ordered by its floor): each error in ``ratios`` (``floor_ratios``, or the disRNN
    summary's ``disrnn.score.floor_view``) over the floor, on a log scale; the line at 1 is the floor. ``models``:
    the columns to draw, in order (keys of ``STYLE``; default the four of ``floor_ratios``, at their usual places).
    ``band`` = (low, high) shades where a correct model's error falls (e.g. the 10-90 % range of ``true_model`` on a
    synthetic cohort). ``order``: the animals in this order instead (e.g. another split's, to compare the two; any
    others after them, by floor). ``legend=False`` leaves the legend out. Returns the axes."""
    ax = ax if ax is not None else plt.gca()
    d = ratios.sort_values('floor').reset_index(drop=True)
    if order is not None:
        rank = {animal: k for k, animal in enumerate(order)}
        d = d.assign(_rank=d['animal'].map(rank).fillna(len(rank)))
        d = d.sort_values(['_rank', 'floor'], kind='stable').drop(columns='_rank').reset_index(drop=True)
    x = np.arange(len(d))
    if band is not None:
        ax.axhspan(*band, color='0.92', zorder=0, lw=0)
    ax.axhline(1.0, color='k', lw=1, label='floor')
    if models is None:
        models = DEFAULT_MODELS
        shift = dict(zip(DEFAULT_MODELS, (-0.18, -0.06, 0.06, 0.18)))
    else:
        unknown = [m for m in models if m not in STYLE]
        if unknown:
            raise ValueError(f'no style for {unknown}; models: {list(STYLE)}')
        shift = dict(zip(models, np.linspace(-0.3, 0.3, len(models)) if len(models) > 1 else [0.0]))
    for col in models:
        if col in d and d[col].notna().any():
            ax.plot(x + shift[col], d[col], ls='', **STYLE[col])
    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(FuncFormatter(_tick))
    ax.yaxis.set_minor_formatter(FuncFormatter(_tick))
    ax.set_xticks(x)
    ax.set_xticklabels(d['animal'], rotation=90, fontsize=7)
    ax.set_xlim(-0.6, len(d) - 0.4)
    ax.set_ylabel('held-out error / noise floor')
    ax.spines[['top', 'right']].set_visible(False)
    if legend:
        ax.legend(frameon=False, fontsize=7, loc='upper left', bbox_to_anchor=(1.0, 1.0))    # clear of the mice
    return ax
