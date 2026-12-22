"""plotting/prior_range.py — where the animals fall in what BE and SC simulate (``inference.prior_range``).

Draw-only, single-panel, ``plot_x(table, ax=None)``; the tables are those ``sc-sbi-range`` writes, or are made
from them:

    plot_range_cover(cover)          ← prior_range.cover_table      each animal against each prior and model
    plot_outside_counts(counts)      ← prior_range.outside_counts   each statistic: the animals outside
    plot_recognised(comparison)      ← <run>/range/<D>/comparison.csv
                                                                    how often each model's draws are told apart
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

from sound_categorisation.models.priors import PRIOR_VARIANTS

MODELS = ('BE', 'SC')
PRIOR_COLOURS = {'manuscript': '#bdbdbd', 'learning': '#525252'}
FAR = '*'                         # beside a count: no simulation near the animal, all statistics together


def _priors(table) -> list:
    """The priors of ``table`` in the order of ``PRIOR_VARIANTS``, any other after them."""
    present = list(dict.fromkeys(table['prior']))
    return [p for p in PRIOR_VARIANTS if p in present] + [p for p in present if p not in PRIOR_VARIANTS]


def _columns(table) -> list:
    """(prior, model) pairs: each prior's models side by side."""
    models = [m for m in MODELS if m in set(table['model'])] + sorted(set(table['model']) - set(MODELS))
    return [(p, m) for p in _priors(table) for m in models]


def _grid(ax, values, texts, rows, columns):
    """A count per cell (blank at 0) and its text, the priors named above their models' columns."""
    vmax = max(1.0, float(np.nanmax(values)) if np.isfinite(values).any() else 1.0)
    ax.imshow(np.ma.masked_where(~(values > 0), values), cmap='Oranges', vmin=0, vmax=vmax, aspect='auto')
    ax.set_xlim(-0.5, len(columns) - 0.5)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    for i in range(len(rows)):
        for j in range(len(columns)):
            if texts[i][j]:
                dark = np.isfinite(values[i, j]) and values[i, j] > 0.6 * vmax
                ax.text(j, i, texts[i][j], ha='center', va='center', color='white' if dark else 'black')
    ax.set_xticks(range(len(columns)), [m for _, m in columns])
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    top = blended_transform_factory(ax.transData, ax.transAxes)
    priors = list(dict.fromkeys(p for p, _ in columns))
    for prior in priors:
        where = [j for j, (p, _) in enumerate(columns) if p == prior]
        ax.text(np.mean(where), 1.01, prior, transform=top, ha='center', va='bottom', fontsize=6)
        if where[0]:
            ax.axvline(where[0] - 0.5, color='0.6', lw=0.6)
    return ax


def plot_range_cover(cover, ax: plt.Axes | None = None) -> plt.Axes:
    """Each animal (rows) against each prior and model (columns): how many statistics fall outside the central
    99 % of the model's simulations (written when above 0; ``*`` when no simulation lies near the animal, all
    statistics together). A blank cell is an animal the model covers."""
    if ax is None:
        _, ax = plt.subplots(figsize=(2.4, 0.22 * cover['animal_id'].nunique() + 1.0))
    columns = _columns(cover)
    rows = sorted(cover['animal_id'].unique())
    table = cover.set_index(['animal_id', 'prior', 'model'])
    values = np.full((len(rows), len(columns)), np.nan)
    texts = [[''] * len(columns) for _ in rows]
    for i, animal in enumerate(rows):
        for j, (prior, model) in enumerate(columns):
            if (animal, prior, model) not in table.index:
                continue
            r = table.loc[(animal, prior, model)]
            n = float(r['n_outside'])
            values[i, j] = n
            texts[i][j] = (f'{n:g}' if np.isfinite(n) and n > 0 else '') + ('' if bool(r['near']) else FAR)
    return _grid(ax, values, texts, rows, columns)


def plot_outside_counts(counts, ax: plt.Axes | None = None) -> plt.Axes:
    """Each statistic (rows) against each prior and model (columns): how many animals have it outside the central
    99 % of the model's simulations (written when above 0)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(2.6, 0.22 * counts['feature'].nunique() + 1.0))
    columns = _columns(counts)
    rows = list(dict.fromkeys(counts['feature']))
    table = counts.set_index(['feature', 'prior', 'model'])
    values = np.full((len(rows), len(columns)), np.nan)
    texts = [[''] * len(columns) for _ in rows]
    for i, feature in enumerate(rows):
        for j, (prior, model) in enumerate(columns):
            if (feature, prior, model) in table.index:
                n = float(table.loc[(feature, prior, model), 'n_outside'])
                values[i, j] = n
                texts[i][j] = f'{n:g}' if n > 0 else ''
    return _grid(ax, values, texts, rows, columns)


def plot_recognised(comparison, ax: plt.Axes | None = None) -> plt.Axes:
    """Per model and prior, the share of the model's simulations that a classifier trained on other simulations of
    both models calls that model: over every draw (filled) and over the draws that pass the session accuracy rule
    (hatched; their number above). 0.5 is chance."""
    if ax is None:
        _, ax = plt.subplots(figsize=(2.8, 2.4))
    priors = _priors(comparison)
    models = [m for m in MODELS if m in set(comparison['model'])]
    table = comparison.set_index(['prior', 'model'])
    width = 0.8 / (2 * len(priors))
    for k, model in enumerate(models):
        for i, prior in enumerate(priors):
            if (prior, model) not in table.index:
                continue
            r = table.loc[(prior, model)]
            x = k + (2 * i - len(priors)) * width + width / 2
            colour = PRIOR_COLOURS.get(prior, '#969696')
            ax.bar(x, r['recognised'], width, color=colour, edgecolor=colour)
            ax.bar(x + width, r['recognised_passing'], width, color='white', edgecolor=colour, hatch='////')
            if np.isfinite(r['recognised_passing']):
                ax.text(x + width, r['recognised_passing'] + 0.01, f"{int(r['n_passing'])}", ha='center',
                        va='bottom', fontsize=5)
    ax.axhline(0.5, color='grey', lw=0.6, ls='--')
    low = np.nanmin(comparison[['recognised', 'recognised_passing']].to_numpy(dtype=float))
    ax.set_ylim(min(0.4, np.floor(low * 10) / 10) if np.isfinite(low) else 0.4, 1.05)
    ax.set_xticks(range(len(models)), [f'{m} draws' for m in models])
    ax.set_ylabel('called their own model')
    handles = [Patch(color=PRIOR_COLOURS.get(p, '#969696'), label=f'{p} prior') for p in priors]
    handles.append(Patch(facecolor='white', edgecolor='black', hatch='////', label='passing draws'))
    ax.legend(handles=handles, frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))     # beside: no bar under it
    return ax
