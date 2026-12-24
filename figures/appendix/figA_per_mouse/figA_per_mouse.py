# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Appendix F · Each expert mouse's psychometric curve and update matrix
#
# **Shows.** Two one-page figures for Fig 3.1's mice and sessions (preset `model_id_uniform`, at least four
# sessions; aborted trials dropped). `figA_per_mouse_psychometrics`: each mouse's share of B choices in eight
# stimulus bins with exact 95 % binomial intervals, and its psychometric fit (four parameters, on single trials),
# with its midpoint μ, width σ and trial count n printed, in the manuscript's Uniform colour.
# `figA_per_mouse_matrices`: each mouse's update matrix after correct trials (the shift in P(choose B) by previous
# and current stimulus, eight bins) at Fig 3.2 B's ±0.15 scale; grey: a previous-stimulus bin with fewer than 10
# trial pairs.
#
# **Reads.** The snapshot and the register's cohort, as Figs 3.1 and 3.2.
#
# **Caption notes.** The fits are Fig 3.1's without its bootstrap (the checks compare them with Fig 3.1's table
# when that is built). The matrices are the ones Fig 3.2 B averages.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *

from matplotlib.lines import Line2D

from sound_categorisation.plotting._style import MANUSCRIPT_COLOURS
from sound_categorisation.plotting.behaviour import plot_mouse_curve
from sound_categorisation.plotting.cv import plot_update_matrix

style()
banner()
REBUILD = False                       # True: build data/ again from the snapshot
DATA = data_dir()
N_BINS = 8                            # the manuscript's bins, for the points and the matrices
COLUMNS = 5                           # panels per row; the last row keeps a slot for the key or the colour bar
COLOUR = MANUSCRIPT_COLOURS['Uniform']

# %% [markdown]
# ## Build: each mouse's binned choices, fit and update matrix after correct trials

# %%
if needs_build(DATA, REBUILD):
    from behav_utils import TrialArrays, compute_psychometric_curve, compute_update_matrix, filter_trials
    from scipy.stats import binomtest

    from behaviour_runs import EXPERT_PRESET, expert_animals, load_experiment

    experiment = load_experiment()
    used = expert_animals(experiment)
    mice, points, curves, matrices = [], [], [], []
    for aid, sessions in used.items():
        arrays = TrialArrays.from_sessions(filter_trials(sessions))
        curve = compute_psychometric_curve(arrays, n_bins=N_BINS, n_bootstrap=0)
        mice.append({'animal': aid, 'sessions': len(sessions), 'trials': arrays.n_trials, 'success': curve.success,
                     'mu': curve.mu, 'sigma': curve.sigma, 'lapse_low': curve.lapse_low,
                     'lapse_high': curve.lapse_high})
        intervals = [binomtest(int(round(p * n)), int(n)).proportion_ci(method='exact') if n > 0 else None
                     for p, n in zip(curve.bin_means, curve.bin_counts)]
        points.append(pd.DataFrame({'animal': aid, 'centre': curve.bin_centres, 'n': curve.bin_counts,
                                    'p_b': curve.bin_means,
                                    'lo': [ci.low if ci else np.nan for ci in intervals],
                                    'hi': [ci.high if ci else np.nan for ci in intervals]}))
        curves.append(pd.DataFrame({'animal': aid, 'x': curve.x, 'y': curve.y}))
        matrices.append(um_rows(compute_update_matrix(arrays, n_bins=N_BINS, trial_filter='post_correct'),
                                animal=aid))
    write_tables(DATA, mice=pd.DataFrame(mice), points=pd.concat(points, ignore_index=True),
                 curves=pd.concat(curves, ignore_index=True), matrices=pd.concat(matrices, ignore_index=True))
    write_meta(DATA, {}, snapshot='synthetic_experiment()' if SYNTHETIC else 'load_experiment_any()',
               cohort=RUNS['cohort'], preset=EXPERT_PRESET, n_bins=N_BINS, trial_filter='post_correct')

# %% [markdown]
# ## Checks: the fits (against Fig 3.1's where it is built) and the matrices' empty cells

# %%
MICE, POINTS, CURVES = read_table(DATA, 'mice'), read_table(DATA, 'points'), read_table(DATA, 'curves')
MATRICES = read_table(DATA, 'matrices')
ANIMALS = list(MICE['animal'])
display(MICE.round(3))
print(f'{len(MICE)} mice; failed fits: {list(MICE.loc[~MICE["success"].astype(bool), "animal"]) or "none"}; '
      f'fewest trials in a bin with any: {int(POINTS.loc[POINTS.n > 0, "n"].min())}')
fig3_1 = FIGURES / 'chapter3' / 'fig3_1' / DATA.name / 'mice.csv'
both = MICE.merge(pd.read_csv(fig3_1), on='animal', suffixes=('', '_fig3_1')) if fig3_1.exists() else MICE.iloc[:0]
if len(both):
    print(f'Fig 3.1 has {len(both)} of these {len(MICE)} mice; largest difference in mu',
          f'{(both.mu - both.mu_fig3_1).abs().max():.2g}, in sigma {(both.sigma - both.sigma_fig3_1).abs().max():.2g}')
else:
    print("Fig 3.1's table is not built here, or holds none of these mice: nothing to compare")
empty = {a: int(np.isnan(read_um(MATRICES, animal=a).matrix).any(axis=0).sum()) for a in ANIMALS}
print(f'grey previous-stimulus bins (fewer than 10 pairs) per mouse, of {N_BINS}:',
      {a: k for a, k in empty.items() if k} or 'none')


# %% [markdown]
# ## Figures: one page each

# %%
def page(height_per_row: float):
    """A grid of panels, one per mouse with a free slot after the last; the slots after that are removed."""
    rows = int(np.ceil((len(ANIMALS) + 1) / COLUMNS))
    fig, axes = plt.subplots(rows, COLUMNS, figsize=(WIDTH, height_per_row * rows), squeeze=False)
    for ax in axes.flat[len(ANIMALS) + 1:]:
        ax.remove()
    return fig, axes.flat[:len(ANIMALS)], axes.flat[len(ANIMALS)]


def outer(k: int) -> tuple:
    """Whether panel ``k`` is in the first column, and whether no mouse's panel sits below it."""
    return k % COLUMNS == 0, k + COLUMNS >= len(ANIMALS)


def signed(value: float) -> str:
    """+0.08, −0.08 (a true minus), or 0.00 where it rounds to nothing."""
    text = f'{value:+.2f}'
    return '0.00' if text in ('+0.00', '-0.00') else text.replace('-', '\u2212')


fig, axes, key = page(1.13)
fig.subplots_adjust(left=0.085, right=0.975, bottom=0.085, top=0.97, wspace=0.12, hspace=0.42)
for k, (ax, aid) in enumerate(zip(axes, ANIMALS)):
    m = MICE.iloc[k]
    plot_mouse_curve(POINTS[POINTS.animal == aid], CURVES[CURVES.animal == aid], ax=ax, colour=COLOUR)
    ax.set_title(aid, pad=2)
    ax.text(0.04, 0.97, f'μ {signed(m.mu)}\nσ {m.sigma:.2f}', transform=ax.transAxes, ha='left', va='top',
            fontsize=6)
    ax.text(0.97, 0.04, f'n = {int(m.trials):,}', transform=ax.transAxes, ha='right', va='bottom', fontsize=6)
    first_column, bottom = outer(k)
    ax.tick_params(labelleft=first_column, labelbottom=bottom)
key.axis('off')
key.legend([Line2D([], [], color=COLOUR, marker='o', ms=2, lw=0.6), Line2D([], [], color=COLOUR, lw=0.9)],
           ['B choices per bin\n(95 % interval)', 'psychometric fit'], loc='upper left', frameon=False,
           handlelength=1.4, borderaxespad=0)
key.text(0.02, 0.08, 'μ midpoint, σ width,\nn trials', transform=key.transAxes, ha='left', va='bottom', fontsize=6)
fig.supxlabel('distance from boundary', y=0.005)
fig.supylabel('P(choice B)', x=0.02)
shrink(fig)
save(fig, 'figA_per_mouse_psychometrics')
plt.show()

# %%
fig, axes, key = page(1.2)
fig.subplots_adjust(left=0.085, right=0.975, bottom=0.085, top=0.97, wspace=0.05, hspace=0.32)
for k, (ax, aid) in enumerate(zip(axes, ANIMALS)):
    plot_update_matrix(read_um(MATRICES, animal=aid).matrix, title=aid, ax=ax, vmin=-SCALE, vmax=SCALE,
                       cmap=MATRIX_CMAP, show_colourbar=False)
    first_column, bottom = outer(k)
    matrix_ticks(ax, left=first_column, bottom=bottom)
    ax.set_xlabel('')
    ax.set_ylabel('')
key.axis('off')
matrix_colourbar(fig, cax=key.inset_axes([0.12, 0.08, 0.1, 0.84]))
fig.supxlabel('previous stimulus', y=0.005)
fig.supylabel('current stimulus', x=0.02)
shrink(fig)

# %%
save(fig, 'figA_per_mouse_matrices')
plt.show()
