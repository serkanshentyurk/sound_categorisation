"""
plotting/opto.py — draw-only single-panel plotters for the opto analysis (notebooks 20-21, thesis chapter 6).

Contract: every plot_x(data, …, ax=None) draws on a single Axes and does no analysis (no pooling, fitting or
tests: those live in ``reports.compute``, ``behaviour.light_artefact`` and ``inference.blocked_update``). Inputs
are the reports' tidy tables:

    plot_delta_swarm(delta, stat)     per-animal Δ for one stat, split by genotype    ← paired_diff
    plot_forest(rows)                 one row per animal: Δ with its interval, the equivalence margin shaded
                                      ← contrasts.csv or equivalence.csv, one stat
    plot_verdict_counts(counts)       per statistic, how many animals are within margin, unclear or an effect
                                      ← behaviour.contrasts.verdict_counts
    plot_verdict_grid(table)          animal × statistic: the verdict as colour, Δ as text   ← equivalence.csv
    plot_genotype_dots(rows)          WT beside HET: one dot per animal with its interval, and the median
                                      ← contrasts.csv, one kind, unit and stat
    plot_set_dots(rows, sets)         light-on − light-off per animal on each light-carrying session set, WT beside
                                      HET   ← light_contrasts.csv, one stat and unit
    plot_bin_shift(bins)              P(choice B) light-on − light-off per stimulus bin, one line per animal and their
                                      mean   ← choice_by_bin.csv, one set

Genotype palette: HET warm, WT cool (``GENOTYPE_COLOURS``). Rows list HET animals first (``animal_order``), each
labelled with its genotype, so a figure reads the same in grey.
"""

from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from sound_categorisation.behaviour.contrasts import VERDICTS

__all__ = ['GENOTYPE_COLOURS', 'GENOTYPE_LABELS', 'VERDICT_COLOURS', 'STAT_LABELS', 'SET_LABELS', 'animal_order',
           'genotype_handles', 'plot_delta_swarm', 'plot_forest', 'plot_verdict_counts', 'plot_verdict_grid',
           'plot_genotype_dots', 'plot_set_dots', 'plot_bin_shift']

GENOTYPE_COLOURS = {'het': '#d1495b', 'wt': '#30638e'}
GENOTYPE_LABELS = {'het': 'HET (PPC silenced)', 'wt': 'WT (light only)'}
_GENO_COLOUR = GENOTYPE_COLOURS
_GENO_ORDER = ['wt', 'het']
VERDICT_COLOURS = {'within margin': '#7fbf7b', 'effect': '#f1a340', 'unclear': '#e0e0e0', 'no interval': 'white'}
STAT_LABELS = {'mu': 'midpoint μ', 'sigma': 'slope σ', 'accuracy': 'accuracy', 'hard_accuracy': 'hard accuracy',
               'easy_accuracy': 'easy accuracy', 'side_bias': 'side bias', 'lapse_low': 'lapse (low)',
               'lapse_high': 'lapse (high)', 'recency': 'recency', 'win_stay': 'win-stay', 'lose_shift': 'lose-shift',
               'criterion': 'criterion c', 'dprime': 'd′'}
SET_LABELS = {'ppc_opto': 'PPC\nlaser', 'ppc_sham': 'PPC\nmasking', 'alm_uni': 'ALM\nunilateral',
              'alm_bi': 'ALM\nbilateral'}
_MINUS = '\u2212'


def _geno_colour(g) -> str:
    return _GENO_COLOUR.get(str(g).lower(), '#888888')


def _genotypes(table: pd.DataFrame) -> dict:
    return table.drop_duplicates('animal').set_index('animal')['genotype'].astype(str).str.lower().to_dict()


def animal_order(table: pd.DataFrame) -> list:
    """The animals of ``table`` (columns animal, genotype): HET first, then WT, then any other genotype; by name
    within each."""
    pairs = table[['animal', 'genotype']].drop_duplicates('animal')
    rank = pairs['genotype'].astype(str).str.lower().map({'het': 0, 'wt': 1}).fillna(2)
    return pairs.assign(rank=rank.to_numpy()).sort_values(['rank', 'animal'])['animal'].tolist()


def _row_labels(order: Sequence[str], genotypes: dict) -> list:
    return [f'{a} ({genotypes[a].upper()})' if a in genotypes else str(a) for a in order]


def _group_lines(ax, order: Sequence[str], genotypes: dict, horizontal: bool = True, **kw) -> None:
    """A thin line between the HET rows and the WT rows."""
    for i in range(1, len(order)):
        if genotypes.get(order[i]) != genotypes.get(order[i - 1]):
            (ax.axhline if horizontal else ax.axvline)(i - 0.5, **{'color': '0.6', 'lw': 0.5, 'ls': ':', **kw})


def genotype_handles(genotypes: Sequence[str] = ('het', 'wt')) -> list:
    """Legend handles for the genotype colours (a figure's shared legend)."""
    return [Line2D([], [], marker='o', ls='', ms=4, color=GENOTYPE_COLOURS[g], label=GENOTYPE_LABELS[g])
            for g in genotypes]


def plot_delta_swarm(delta_df, stat: str, ax: plt.Axes | None = None,
                     p_value: float | None = None,
                     genotype_order: Sequence[str] | None = None,
                     group_col: str = 'genotype', value_col: str = 'delta',
                     seed: int = 0) -> plt.Axes:
    """Per-animal Δ (opto − nonopto) for one stat, split by genotype.

    delta_df: a per-animal Δ frame (e.g. paired_diff output, opto − nonopto). Draws
    jittered per-animal points, a zero reference line, and a per-group median
    bar. `p_value`, if given, is annotated as text — it is NOT computed here
    (run the test in the notebook).
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(3.2, 3.6))
    sub = delta_df[delta_df['stat'] == stat]
    present = set(sub[group_col])
    order = list(genotype_order) if genotype_order else \
        [g for g in _GENO_ORDER if g in present] + \
        [g for g in sorted(present) if g not in _GENO_ORDER]
    rng = np.random.default_rng(seed)

    ax.axhline(0.0, color='0.6', lw=1, ls='--', zorder=0)
    for i, g in enumerate(order):
        vals = sub[sub[group_col] == g][value_col].to_numpy(dtype=float)
        vals = vals[~np.isnan(vals)]
        if not len(vals):
            continue
        jit = (rng.random(len(vals)) - 0.5) * 0.18
        ax.scatter(np.full(len(vals), i) + jit, vals,
                   color=_geno_colour(g), s=42, alpha=0.85,
                   edgecolor='white', linewidth=0.6, zorder=3)
        med = np.median(vals)
        ax.plot([i - 0.22, i + 0.22], [med, med],
                color=_geno_colour(g), lw=2.4, zorder=4)

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{g}\n(n={int((sub[group_col] == g).sum())})" for g in order])
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylabel(f"Δ {stat}  (opto − nonopto)")
    ax.set_title(stat)
    if p_value is not None:
        ax.annotate(f"p = {p_value:.3g}", xy=(0.5, 0.98), xycoords='axes fraction',
                    ha='center', va='top', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    return ax


def plot_forest(rows: pd.DataFrame, order: Sequence[str] | None = None, *, margin: float | None = None,
                labels: bool = True, genotypes: dict | None = None, ax=None):
    """One row per animal (``order``, default ``animal_order``), top to bottom: Δ (``diff``) with its interval
    (``ci_lo``, ``ci_hi``), coloured by genotype; ``margin`` shades ±margin (the equivalence margin). ``rows`` holds
    one statistic; an animal of ``order`` without a row stays empty, so panels side by side line up.
    ``labels=False`` leaves the animal names to the panel on the left; ``genotypes`` ({animal: genotype}, default
    from ``rows``) names each row's genotype. Returns the axes."""
    ax = ax if ax is not None else plt.gca()
    order = list(order) if order is not None else animal_order(rows)
    genotypes = {**_genotypes(rows), **{a: str(g).lower() for a, g in (genotypes or {}).items()}}
    y = {a: i for i, a in enumerate(order)}
    if margin is not None and np.isfinite(margin):
        ax.axvspan(-margin, margin, color='0.9', lw=0, zorder=0)
    ax.axvline(0, color='0.45', lw=0.6, zorder=1)
    _group_lines(ax, order, genotypes)
    for r in rows.itertuples():
        if r.animal not in y or not np.isfinite(r.diff):
            continue
        colour = _geno_colour(r.genotype)
        if np.isfinite(r.ci_lo) and np.isfinite(r.ci_hi):
            ax.plot([r.ci_lo, r.ci_hi], [y[r.animal]] * 2, color=colour, lw=1, zorder=2)
        ax.plot(r.diff, y[r.animal], 'o', color=colour, ms=3, zorder=3)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(_row_labels(order, genotypes) if labels else [])
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'.replace('-', _MINUS)))
    ax.spines[['top', 'right']].set_visible(False)
    return ax


def plot_verdict_counts(counts: pd.DataFrame, *, labels: dict | None = None, legend: bool = True, ax=None):
    """One bar per statistic (``counts``' rows, top to bottom): how many animals are within margin, unclear or an
    effect (``behaviour.contrasts.verdict_counts``; 'no interval' only where some animal has it). Returns the
    axes."""
    ax = ax if ax is not None else plt.gca()
    labels = {**STAT_LABELS, **(labels or {})}
    shown = [v for v in ('within margin', 'unclear', 'effect', 'no interval')
             if v in counts and (v != 'no interval' or counts[v].sum() > 0)]
    y = np.arange(len(counts))
    left = np.zeros(len(counts))
    for v in shown:
        width = counts[v].to_numpy(float)
        ax.barh(y, width, left=left, height=0.7, color=VERDICT_COLOURS[v], edgecolor='0.45', lw=0.4, label=v)
        left += width
    ax.set_yticks(y)
    ax.set_yticklabels([labels.get(s, s) for s in counts['stat']])
    ax.set_ylim(len(counts) - 0.5, -0.5)
    n = int(counts['n'].max()) if 'n' in counts and len(counts) else int(left.max(initial=1))
    ax.set_xlim(0, max(n, 1))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel('animals')
    ax.spines[['top', 'right']].set_visible(False)
    if legend:
        ax.legend(frameon=False, fontsize=6, loc='upper left', bbox_to_anchor=(1.02, 1.0))
    return ax


def plot_verdict_grid(table: pd.DataFrame, order: Sequence[str] | None = None, stats: Sequence[str] | None = None,
                      *, labels: dict | None = None, values: bool = True, xlabels: bool = True, ax=None):
    """Animals (rows, ``order``) × statistics (columns, ``stats``): each cell coloured by its verdict
    (``VERDICT_COLOURS``) and, with ``values``, Δ written in it. ``table`` is ``equivalence.csv`` rows for one
    condition (animal, genotype, stat, diff, verdict); a missing cell is left white. Returns the axes."""
    ax = ax if ax is not None else plt.gca()
    labels = {**STAT_LABELS, **(labels or {})}
    order = list(order) if order is not None else animal_order(table)
    stats = list(stats) if stats is not None else list(dict.fromkeys(table['stat']))
    genotypes = _genotypes(table)
    code = {v: i for i, v in enumerate(VERDICTS)}
    verdict = table.pivot_table(index='animal', columns='stat', values='verdict', aggfunc='first')
    verdict = verdict.reindex(index=order, columns=stats)
    grid = np.array([[code.get(v, np.nan) if isinstance(v, str) else np.nan for v in row]
                     for row in verdict.to_numpy()], dtype=float).reshape(len(order), len(stats))
    cmap = ListedColormap([VERDICT_COLOURS[v] for v in VERDICTS]).with_extremes(bad='white')
    ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=-0.5, vmax=len(VERDICTS) - 0.5, aspect='auto',
              interpolation='nearest')
    if values:
        diff = table.pivot_table(index='animal', columns='stat', values='diff', aggfunc='first')
        diff = diff.reindex(index=order, columns=stats).to_numpy(float)
        for i, j in np.ndindex(diff.shape):
            if np.isfinite(diff[i, j]):
                text = '0.00' if round(diff[i, j], 2) == 0 else f'{diff[i, j]:+.2f}'.replace('-', _MINUS)
                ax.text(j, i, text, ha='center', va='center', fontsize=5)
    ax.set_xticks(range(len(stats)))
    ax.set_xticklabels([labels.get(s, s) for s in stats] if xlabels else [], rotation=40, ha='right',
                       rotation_mode='anchor')
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(_row_labels(order, genotypes))
    ax.set_xticks(np.arange(-0.5, len(stats)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order)), minor=True)
    ax.grid(which='minor', color='white', lw=1.2)
    ax.tick_params(which='both', length=0)
    _group_lines(ax, order, genotypes, color='0.2', lw=0.8, ls='-')
    for side in ax.spines.values():
        side.set_visible(False)
    return ax


def plot_genotype_dots(rows: pd.DataFrame, *, ax=None):
    """WT (left) beside HET (right): one dot per animal (``diff``) with its interval (``ci_lo``, ``ci_hi``), spread
    sideways, and each genotype's median as a bar. ``rows`` holds one kind, unit and statistic. Returns the axes."""
    ax = ax if ax is not None else plt.gca()
    ax.axhline(0, color='0.6', lw=0.6, ls='--', zorder=0)
    for x, g in enumerate(_GENO_ORDER):
        d = rows[rows['genotype'].astype(str).str.lower() == g].sort_values('animal')
        d = d[np.isfinite(d['diff'].to_numpy(float))]
        if not len(d):
            continue
        colour = _geno_colour(g)
        xs = x + (np.linspace(-0.2, 0.2, len(d)) if len(d) > 1 else np.zeros(1))
        for xi, r in zip(xs, d.itertuples()):
            if np.isfinite(r.ci_lo) and np.isfinite(r.ci_hi):
                ax.plot([xi, xi], [r.ci_lo, r.ci_hi], color=colour, lw=0.9, alpha=0.8, zorder=2)
            ax.plot(xi, r.diff, 'o', color=colour, ms=3.5, zorder=3)
        median = float(np.median(d['diff']))
        ax.plot([x - 0.3, x + 0.3], [median, median], color='black', lw=1.4, zorder=4)
    counts = rows['genotype'].astype(str).str.lower().value_counts()
    ax.set_xticks(range(len(_GENO_ORDER)))
    ax.set_xticklabels([f'{g.upper()}\n(n = {int(counts.get(g, 0))})' for g in _GENO_ORDER])
    ax.set_xlim(-0.6, len(_GENO_ORDER) - 0.4)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'.replace('-', _MINUS)))
    ax.spines[['top', 'right']].set_visible(False)
    return ax


def plot_set_dots(rows: pd.DataFrame, sets: Sequence[str], *, labels: dict | None = None, ax=None):
    """For each light-carrying session set (``sets``, along x; ``rows['kind']``): WT animals on the left, HET on the
    right, one dot each (``diff``) with its interval, and each genotype's median as a short bar. ``rows`` holds
    one statistic and unit. Returns the axes."""
    ax = ax if ax is not None else plt.gca()
    labels = {**SET_LABELS, **(labels or {})}
    ax.axhline(0, color='0.6', lw=0.6, ls='--', zorder=0)
    for k, name in enumerate(sets):
        for g, offset in (('wt', -0.22), ('het', 0.22)):
            d = rows[(rows['kind'] == name) & (rows['genotype'].astype(str).str.lower() == g)].sort_values('animal')
            d = d[np.isfinite(d['diff'].to_numpy(float))]
            if not len(d):
                continue
            colour = _geno_colour(g)
            xs = k + offset + (np.linspace(-0.14, 0.14, len(d)) if len(d) > 1 else np.zeros(1))
            for xi, r in zip(xs, d.itertuples()):
                if np.isfinite(r.ci_lo) and np.isfinite(r.ci_hi):
                    ax.plot([xi, xi], [r.ci_lo, r.ci_hi], color=colour, lw=0.8, alpha=0.8, zorder=2)
                ax.plot(xi, r.diff, 'o', color=colour, ms=3, zorder=3)
            median = float(np.median(d['diff']))
            ax.plot([k + offset - 0.17, k + offset + 0.17], [median, median], color='black', lw=1.2, zorder=4)
    for k in range(1, len(sets)):
        ax.axvline(k - 0.5, color='0.85', lw=0.5, zorder=0)
    ax.set_xticks(range(len(sets)))
    ax.set_xticklabels([labels.get(s, s) for s in sets])
    ax.set_xlim(-0.5, len(sets) - 0.5)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'.replace('-', _MINUS)))
    ax.spines[['top', 'right']].set_visible(False)
    return ax


def plot_bin_shift(bins: pd.DataFrame, *, colour: str = '0.25', label: str | None = None, ax=None):
    """P(choice B) light-on − light-off per stimulus bin (``diff`` at ``centre``): one thin line per animal and,
    thick, their mean per bin (at the bins' mean centre). ``bins`` holds one set. A criterion shift moves every bin
    by a similar amount; a change of sensitivity moves the middle bins most. Returns the axes."""
    ax = ax if ax is not None else plt.gca()
    ax.axhline(0, color='0.6', lw=0.6, ls='--', zorder=0)
    for _, b in bins.groupby('animal'):
        b = b.sort_values('bin')
        ax.plot(b['centre'], b['diff'], color=colour, lw=0.7, alpha=0.45, zorder=2)
    mean = bins.groupby('bin')[['centre', 'diff']].mean().sort_index()
    n = bins['animal'].nunique()
    ax.plot(mean['centre'], mean['diff'], 'o-', color=colour, lw=1.6, ms=3, zorder=3,
            label=label or f'mean of {n} animals')
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'.replace('-', _MINUS)))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'.replace('-', _MINUS)))
    ax.set_xlabel('distance from boundary')
    ax.set_ylabel('Δ P(choice B)\nlight-on − off')               # as Fig 6.3's other panels, in two lines to fit
    ax.spines[['top', 'right']].set_visible(False)
    return ax
