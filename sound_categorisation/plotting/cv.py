"""
Grid-Search CV Plotting

Pure plotting functions for BE/SC model comparison visualisation.
All computation (seed error extraction, dataframe building, statistical
tests) has been moved to utils/cv_utils.py.

Usage:
    from sound_categorisation.inference.cv_utils import compare_models, errors_by_rep
    from sound_categorisation.plotting.cv import plot_cv_comparison, plot_winner_summary

    long_df, comp_df = compare_models(animal_id, errors_by_rep(be_pickle), errors_by_rep(sc_pickle))
    fig = plot_cv_comparison(long_df, comp_df, animal_id)

    (or load_cv_results(directory), which does the same for every animal)

The fits as the lab manuscript's Fig S4 draws them: ``plot_parameter`` (a fitted parameter across the animals, its
S4E, from ``cv_utils.posterior_medians``) and ``plot_conditional_curves`` (the conditional psychometric curves of an
update matrix, its S4C-D, e.g. from ``selection.update_matrices``).
"""

from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from behav_utils.plotting import COLOURS
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize

# Convenience aliases
BE_COLOUR = COLOURS['BE']
SC_COLOUR = COLOURS['SC']
MODEL_COLOURS = {
    'BE': BE_COLOUR,
    'SC': SC_COLOUR,
    'Inconclusive': COLOURS.get('unknown', '#95A5A6'),
}


# =============================================================================
# HELPERS
# =============================================================================


# =============================================================================
# PER-ANIMAL: VIOLIN + PAIRED SCATTER
# =============================================================================

def plot_cv_comparison(
    long_df,
    comparison_df,
    animal_id: str,
    fit_target: str = 'UM',
    suptitle: str | None = None,
    figsize: Tuple[float, float] = (12, 5),
) -> plt.Figure:
    """
    Per-animal split violin + paired scatter plot (manuscript style).

    Left: half-violins for BE and SC with paired seed lines + box-plot stats.
    Right: BE vs SC test error scatter with identity line.

    Args:
        long_df: DataFrame with columns animal_id, model, seed, avg_test_error.
                 From compute_cv_dataframes().
        comparison_df: DataFrame with animal_id, winner, p_value, be_mean, sc_mean.
                       From compute_cv_dataframes().
        animal_id: Which animal to plot.
        fit_target: Label for y-axis (e.g. 'UM', 'CP').
        suptitle: Override figure title. Default: '{animal_id} — CV — {fit_target}'.
        figsize: Figure size.

    Returns:
        Figure.
    """
    from scipy.stats import wilcoxon

    sub = long_df[long_df['animal_id'] == animal_id]
    be_sub = sub[sub['model'] == 'BE'].sort_values('seed').reset_index(drop=True)
    sc_sub = sub[sub['model'] == 'SC'].sort_values('seed').reset_index(drop=True)

    be_vals = be_sub['avg_test_error'].dropna().values
    sc_vals = sc_sub['avg_test_error'].dropna().values

    if len(be_vals) == 0 or len(sc_vals) == 0:
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.text(0.5, 0.5, f'{animal_id}: insufficient data',
                ha='center', va='center', transform=ax.transAxes)
        return fig

    # Match seeds for paired lines
    paired_seeds = sorted(
        set(be_sub['seed'].values) & set(sc_sub['seed'].values)
    )
    be_paired = be_sub.set_index('seed')['avg_test_error']
    sc_paired = sc_sub.set_index('seed')['avg_test_error']
    be_p = np.array([be_paired[s] for s in paired_seeds])
    sc_p = np.array([sc_paired[s] for s in paired_seeds])

    # Get stats from comparison_df
    row = comparison_df[comparison_df['animal_id'] == animal_id]
    if len(row) > 0:
        p_val = row.iloc[0]['p_value']
        winner = row.iloc[0]['winner']
    else:
        n_paired = min(len(be_vals), len(sc_vals))
        try:
            _, p_val = wilcoxon(be_vals[:n_paired], sc_vals[:n_paired])
        except ValueError:
            p_val = np.nan
        winner = 'BE' if np.mean(be_vals) < np.mean(sc_vals) else 'SC'

    p_str = f'p={p_val:.2e}' if p_val < 0.001 else f'p={p_val:.3f}'

    # ── Figure ────────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    _draw_split_violins(ax1, be_vals, sc_vals, be_p, sc_p)
    ax1.set_ylabel(f'Test {fit_target} MSE', fontsize=11)
    if p_val < 0.05:
        verdict = f'{p_str}, winner={winner}'
    elif p_val < 0.1:
        verdict = f'{p_str}, marginal {winner}'
    else:
        verdict = f'{p_str}, inconclusive'
    ax1.set_title(verdict, fontsize=11)

    _draw_paired_scatter(ax2, be_p, sc_p)

    fig.suptitle(
        suptitle or f'{animal_id} — CV — {fit_target}',
        fontsize=14, fontweight='bold',
    )
    plt.tight_layout()

    return fig


def _draw_split_violins(ax, be_vals, sc_vals, be_p, sc_p):
    """Half-violin plots with paired lines and box-plot summaries."""
    vp_be = ax.violinplot(
        be_vals, positions=[0], showextrema=False,
        showmedians=False, widths=0.8,
    )
    vp_sc = ax.violinplot(
        sc_vals, positions=[1], showextrema=False,
        showmedians=False, widths=0.8,
    )

    for body in vp_be['bodies']:
        m = np.mean(body.get_paths()[0].vertices[:, 0])
        body.get_paths()[0].vertices[:, 0] = np.clip(
            body.get_paths()[0].vertices[:, 0], -np.inf, m)
        body.set_facecolor(BE_COLOUR)
        body.set_alpha(0.5)
        body.set_edgecolor(BE_COLOUR)

    for body in vp_sc['bodies']:
        m = np.mean(body.get_paths()[0].vertices[:, 0])
        body.get_paths()[0].vertices[:, 0] = np.clip(
            body.get_paths()[0].vertices[:, 0], m, np.inf)
        body.set_facecolor(SC_COLOUR)
        body.set_alpha(0.5)
        body.set_edgecolor(SC_COLOUR)

    # Paired lines
    for b, s in zip(be_p, sc_p):
        ax.plot([0, 1], [b, s], color='grey', alpha=0.25, linewidth=0.7)

    # Summary stats (median + IQR + whiskers)
    for pos, vals, colour in [
        (0, be_vals, BE_COLOUR),
        (1, sc_vals, SC_COLOUR),
    ]:
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        lo, hi = np.min(vals), np.max(vals)
        ax.hlines(med, pos - 0.15, pos + 0.15, color=colour, linewidth=2.5)
        ax.vlines(pos, q25, q75, color=colour, linewidth=2)
        ax.hlines([q25, q75], pos - 0.08, pos + 0.08,
                  color=colour, linewidth=1.5)
        ax.vlines(pos, lo, q25, color=colour, linewidth=1)
        ax.vlines(pos, q75, hi, color=colour, linewidth=1)
        ax.hlines([lo, hi], pos - 0.08, pos + 0.08,
                  color=colour, linewidth=1.5)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(['BE', 'SC'], fontsize=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def _draw_paired_scatter(ax, be_p, sc_p):
    """BE vs SC scatter with identity line."""
    ax.scatter(be_p, sc_p, c='grey', alpha=0.6, s=30, edgecolors='none')

    all_v = np.concatenate([be_p, sc_p])
    hi = np.max(all_v) * 1.1
    ax.plot([0, hi], [0, hi], '--', color='grey', alpha=0.5, linewidth=1)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel('BE test error', fontsize=11)
    ax.set_ylabel('SC test error', fontsize=11)
    ax.set_title(
        f'BE={np.mean(be_p):.5f}, SC={np.mean(sc_p):.5f}', fontsize=11,
    )
    ax.set_aspect('equal')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


# =============================================================================
# WINNER SUMMARY
# =============================================================================

def plot_winner_summary(
    comparison_df,
    figsize: Tuple[float, float] = (4, 3),
) -> plt.Figure:
    """Bar chart of winning model counts across animals."""
    if len(comparison_df) == 0:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                transform=ax.transAxes)
        return fig

    winner_counts = comparison_df['winner'].value_counts()

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar(
        winner_counts.index, winner_counts.values,
        color=[MODEL_COLOURS.get(w, 'grey') for w in winner_counts.index],
        edgecolor='black', linewidth=0.5,
    )
    ax.set_ylabel('Number of animals')
    ax.set_title('Best-fit model per animal')
    for bar, val in zip(bars, winner_counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.1,
            str(val), ha='center', va='bottom', fontweight='bold',
        )
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()

    return fig


# =============================================================================
# UPDATE MATRIX HEATMAP
# =============================================================================

def plot_update_matrix(
    um: np.ndarray,
    title: str = '',
    ax: plt.Axes | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap=None,
    show_colourbar: bool = True,
) -> plt.Axes:
    """Heatmap of a raw (n_bins × n_bins) update matrix (model output or empirical).

    Wraps the library plotter (single source of UM styling) for the raw-array
    call sites in the CV figures.
    """
    from behav_utils.plotting import plot_update_matrix as _plot
    from behav_utils.readouts import UpdateMatrix
    _, ax = _plot(UpdateMatrix.from_matrix(np.asarray(um, float)), ax=ax, vmin=vmin, vmax=vmax,
                  cmap=cmap, colorbar=show_colourbar, title=title)
    return ax


def plot_um_comparison(
    emp_um: np.ndarray,
    model_ums: Dict[str, np.ndarray],
    model_errors: Dict[str, float],
    animal_id: str,
    figsize: Tuple[float, float] | None = None,
) -> plt.Figure:
    """Side-by-side empirical vs model update matrices."""
    n_panels = 1 + len(model_ums)
    if figsize is None:
        figsize = (5 * n_panels, 4)

    fig, axes = plt.subplots(1, n_panels, figsize=figsize)
    if n_panels == 1:
        axes = [axes]

    # Shared colour scale
    all_ums = [emp_um] + list(model_ums.values())
    vmax = max(np.nanmax(np.abs(v)) for v in all_ums)
    vmin = -vmax

    plot_update_matrix(
        emp_um, title=f'{animal_id} — Empirical',
        ax=axes[0], vmin=vmin, vmax=vmax, show_colourbar=False,
    )

    for idx, (name, um) in enumerate(model_ums.items(), start=1):
        err = model_errors.get(name, np.nan)
        plot_update_matrix(
            um, title=f'{name} (MSE={err:.4f})',
            ax=axes[idx], vmin=vmin, vmax=vmax,
            show_colourbar=(idx == n_panels - 1),
        )

    plt.suptitle(f'{animal_id}: Empirical vs Best-Fit Models', fontsize=13)
    plt.tight_layout()

    return fig


# =============================================================================
# PARAMETER DISTRIBUTIONS
# =============================================================================

def plot_param_distributions(
    param_df,
    animal_id: str,
    figsize: Tuple[float, float] = (16, 6),
) -> plt.Figure:
    """
    Parameter histograms across seeds for one animal.

    Top row: BE params. Bottom row: SC params.
    """
    sub = param_df[param_df['animal_id'] == animal_id]

    fig, axes = plt.subplots(2, 4, figsize=figsize)

    be_cols = ['sigma_noise', 'A_repulsion', 'eta_learning', 'eta_relax']
    sc_cols = ['sigma_noise', 'A_repulsion', 'gamma', 'sigma_update']

    be_sub = sub[sub['model'] == 'BE']
    for ax, col in zip(axes[0], be_cols):
        vals = be_sub[col].dropna()
        if len(vals) > 0:
            ax.hist(vals, bins=15, color=BE_COLOUR, alpha=0.7,
                    edgecolor='black', linewidth=0.5)
        ax.set_title(f'BE: {col}', fontsize=9)
        ax.set_xlabel(col, fontsize=8)

    sc_sub = sub[sub['model'] == 'SC']
    for ax, col in zip(axes[1], sc_cols):
        vals = sc_sub[col].dropna()
        if len(vals) > 0:
            ax.hist(vals, bins=15, color=SC_COLOUR, alpha=0.7,
                    edgecolor='black', linewidth=0.5)
        ax.set_title(f'SC: {col}', fontsize=9)
        ax.set_xlabel(col, fontsize=8)

    plt.suptitle(
        f'{animal_id}: Parameter distributions across seeds', fontsize=12,
    )
    plt.tight_layout()

    return fig


# =============================================================================
# VALIDATION: MODEL-ID CONFUSION + PARAMETER RECOVERY
# =============================================================================
# Draw-only, single-panel, ax-driven — for synthetic cohorts where ground truth
# is known. Shared by the GS and SBI validation notebooks; both operate on the
# comparison / recovery frames returned by utils.cv_utils.load_cv_results.

def plot_confusion(comparison_df, ax: plt.Axes | None = None,
                   labels: Tuple[str, str] = ('BE', 'SC'), call_col: str = 'winner') -> plt.Axes:
    """Confusion matrix of identified vs true model (rows true, cols identified).

    ``call_col`` is the column holding each animal's call ('winner' of a comparison table, or
    'Consensus' / a voter column of an assignments table). Calls that are neither label
    (Unclear, Split, 'no call') are counted in a last 'no call' column, drawn only if any occur.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4))

    rows = [(r.get('true_model'), r.get(call_col)) for _, r in comparison_df.iterrows()
            if r.get('true_model') in labels]
    no_call = any(c not in labels for _, c in rows)
    cols = list(labels) + (['no call'] if no_call else [])
    mat = np.zeros((len(labels), len(cols)), dtype=int)
    for tm, c in rows:
        mat[labels.index(tm), labels.index(c) if c in labels else len(labels)] += 1

    total = mat.sum()
    correct = int(sum(mat[i, i] for i in range(len(labels))))
    ax.imshow(mat, cmap='Blues', vmin=0)
    thresh = mat.max() / 2 if mat.max() else 0
    for i in range(len(labels)):
        for j in range(len(cols)):
            ax.text(j, i, mat[i, j], ha='center', va='center',
                    color='white' if mat[i, j] > thresh else 'black',
                    fontweight='bold')

    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f'{c} fit' if c in labels else c for c in cols])
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([f'true {lab}' for lab in labels])
    ax.set_xlabel('Identified')
    ax.set_ylabel('True')
    n_none = int(mat[:, len(labels):].sum())
    acc = correct / total if total else np.nan
    ax.set_title(f'Model ID: {acc:.0%} ({correct}/{int(total)})'
                 + (f', {n_none} no call' if n_none else ''))
    return ax


def plot_recovery(recovery_df, param: str, ax: plt.Axes | None = None) -> plt.Axes:
    """True vs recovered scatter for one parameter (true-model fit), identity line."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4))

    sub = recovery_df[recovery_df['param'] == param]
    if sub.empty:
        ax.text(0.5, 0.5, f'{param}: no data', ha='center', va='center',
                transform=ax.transAxes)
        return ax

    for model in ('BE', 'SC'):
        m = sub['true_model'] == model
        if m.any():
            ax.scatter(sub.loc[m, 'true_value'], sub.loc[m, 'recovered_value'],
                       c=COLOURS.get(model, 'grey'), s=30, alpha=0.8,
                       edgecolors='none', label=f'true {model}')

    t = sub['true_value'].to_numpy()
    rec = sub['recovered_value'].to_numpy()
    lo, hi = float(min(t.min(), rec.min())), float(max(t.max(), rec.max()))
    pad = 0.05 * (hi - lo + 1e-9)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], '--',
            color='grey', alpha=0.5, linewidth=1)

    rr = np.corrcoef(t, rec)[0, 1] if len(t) > 1 else np.nan
    ax.set_xlabel(f'true {param}', fontsize=9)
    ax.set_ylabel(f'recovered {param}', fontsize=9)
    ax.set_title(f'{param}  (r={rr:.2f})', fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    return ax


# =============================================================================
# FITTED PARAMETERS AND CONDITIONAL PSYCHOMETRICS (the manuscript's Fig S4)
# =============================================================================


def plot_parameter(medians, param: str, groups=None, ax: plt.Axes | None = None) -> plt.Axes:
    """One fitted parameter across the animals, as the manuscript's Fig S4E draws its best-fit parameters: a box per
    group with each animal a point (spread a little). ``medians``: ``cv_utils.posterior_medians`` rows of one model;
    ``groups``: each animal's group (e.g. its call), a Series indexed by animal (None: one group). Returns the axes.

    Raises:
        ValueError: the rows hold no ``param``, or more than one model.
    """
    from sound_categorisation.plotting._style import CALL_COLOURS, PARAM_LABELS
    ax = ax if ax is not None else plt.gca()
    d = medians[medians['param'] == param]
    if d.empty:
        raise ValueError(f'no {param!r} in the table')
    if d['model'].nunique() != 1:
        raise ValueError(f"one model at a time; the rows hold {sorted(d['model'].unique())}")
    values = d.set_index('animal')['value']
    labels = (groups.reindex(values.index).fillna('none') if groups is not None
              else values.index.to_series().map(lambda _: 'all'))
    order = [g for g in CALL_COLOURS if g in set(labels)] + sorted(set(labels) - set(CALL_COLOURS))
    rng = np.random.default_rng(0)
    for k, g in enumerate(order):
        v = values[labels == g].to_numpy(float)
        ax.boxplot(v, positions=[k], widths=0.5, showfliers=False, medianprops=dict(color='k'),
                   boxprops=dict(color='0.4'), whiskerprops=dict(color='0.4'), capprops=dict(color='0.4'))
        ax.plot(k + rng.uniform(-0.12, 0.12, len(v)), v, 'o', ms=3.5, alpha=0.8,
                color=CALL_COLOURS.get(g, '0.3'), zorder=3)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f'{g}\n(n={int((labels == g).sum())})' for g in order], fontsize=7)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_title(f"{d['model'].iloc[0]}: {PARAM_LABELS.get(param, param)}", fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    return ax


# The manuscript's Fig S4C-D colours the conditional curves by the previous stimulus: pink (-1), black (0), green (+1).
PREVIOUS_CMAP = LinearSegmentedColormap.from_list('previous_stimulus', ['#e7298a', '#000000', '#4dac26'])


def plot_conditional_curves(um, ax: plt.Axes | None = None, *, colourbar: bool = True, title: str = '') -> plt.Axes:
    """The conditional psychometric curves of an update matrix (behav_utils' ``UpdateMatrix``: its ``conditional``,
    P(B) per current bin for each previous bin), as the manuscript's Fig S4C-D draws them: one curve per previous
    bin coloured by the previous stimulus (pink for -1, black for 0, green for +1), and the grand average (the curve
    over all the pairs, its ``unconditional``) thick and dashed. Previous bins without a curve (too few pairs) are left
    out. Returns the axes."""
    ax = ax if ax is not None else plt.gca()
    cmap, norm = PREVIOUS_CMAP, Normalize(-1, 1)
    centres = um.centres
    cond = np.asarray(um.conditional, dtype=float)
    for j, previous in enumerate(centres):
        if np.isfinite(cond[:, j]).any():
            ax.plot(centres, cond[:, j], '-', color=cmap(norm(previous)), lw=1.1, alpha=0.9)
    if np.isfinite(um.unconditional).any():
        ax.plot(centres, um.unconditional, '--', color='k', lw=2.2, label='grand average')
        ax.legend(frameon=False, fontsize=7, loc='upper left')
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(0, 1)
    ax.set_xlabel('current stimulus')
    ax.set_ylabel('P(B)')
    ax.spines[['top', 'right']].set_visible(False)
    if title:
        ax.set_title(title, fontsize=9)
    if colourbar:
        plt.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.05, label='previous stimulus')
    return ax
