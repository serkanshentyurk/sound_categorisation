"""
The calls' shares: ``plot_call_shares`` draws the share of animals given each consensus call
(``validation.call_shares``), as the lab manuscript's Fig 4E.

Usage:
    from sound_categorisation.plotting.assignment import plot_call_shares

    # The share of each call, split 1 beside split 2
    plot_call_shares(call_shares({'split 1': calls_1, 'split 2': calls_2}), ax=ax)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from sound_categorisation.plotting._style import CALL_COLOURS, CALL_NAMES

# =============================================================================
# CALL SHARES (the manuscript's Fig 4E)
# =============================================================================

LABEL_HATCHES = ('', '///', '...', 'xx')


def plot_call_shares(shares: pd.DataFrame, ax: plt.Axes | None = None) -> plt.Axes:
    """The share of animals given each call, with its interval, as the manuscript's Fig 4E draws the share of
    subjects each model fits best (``validation.call_shares``: one row per label and call). One group of bars per
    call, one bar per label (e.g. split 1, split 2; the first plain, the others hatched), each with its 95 % interval
    and its count; the calls named by ``CALL_NAMES`` ('Split' as 'Tied'). Returns the axes."""
    ax = ax if ax is not None else plt.gca()
    labels = list(dict.fromkeys(shares['label']))
    calls = list(dict.fromkeys(shares['call']))
    width = 0.8 / max(len(labels), 1)
    for j, label in enumerate(labels):
        d = shares[shares['label'] == label].set_index('call').reindex(calls)
        x = np.arange(len(calls)) + (j - (len(labels) - 1) / 2) * width
        ax.bar(x, d['share'], width=width * 0.92, color=[CALL_COLOURS.get(c, '0.5') for c in calls],
               edgecolor='k', linewidth=0.6, hatch=LABEL_HATCHES[j % len(LABEL_HATCHES)])
        ax.errorbar(x, d['share'], yerr=[d['share'] - d['lo'], d['hi'] - d['share']], fmt='none', ecolor='k',
                    elinewidth=0.9, capsize=2)
        for xi, (k, hi) in zip(x, zip(d['k'], d['hi'])):
            ax.text(xi, hi + 0.02, f'{int(k)}', ha='center', va='bottom', fontsize=7)
    n = shares.groupby('label', sort=False)['n'].first()
    ax.legend(handles=[Patch(facecolor='white', edgecolor='k', hatch=LABEL_HATCHES[j % len(LABEL_HATCHES)],
                             label=f'{label} (n = {int(n[label])})') for j, label in enumerate(labels)],
              frameon=False, fontsize=7, loc='upper right')
    ax.set_xticks(np.arange(len(calls)))
    ax.set_xticklabels([CALL_NAMES.get(c, c) for c in calls])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel('fraction of mice')
    ax.spines[['top', 'right']].set_visible(False)
    return ax
