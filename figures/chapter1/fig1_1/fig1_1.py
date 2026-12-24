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
# # Fig 1.1 · The task's logic: the three distributions and the ideal observer (coded panels)
#
# **Shows.** The coded panels of Fig 1.1, drawn as the lab manuscript's Fig 1 B-C; the task drawing and the four
# questions are drawn by hand and set beside them (`LETTERS` below follows that layout). B: the three stimulus
# distributions as the rig draws them, as the share of trials per eighth of the stimulus range (the manuscript's
# "frequency"); category A lies left of the boundary, B right of it. C: the ideal observer's choice curves at
# perceptual noise σ = 0.2, each with its normative midpoint (a dot at P = 0.5; the values in the legend).
#
# **Reads.** Nothing: `data/stimuli.py` (the rig's hard-side rate, 2.15329) and the ideal observer of
# `compute_normative_pse`.
#
# **Caption notes.** The hard side is drawn at the rig's rate, 2.4 times the density of the other side at the
# boundary; the manuscript's Fig 1 B draws about 2 times, so the hard side is steeper here. The ideal observer
# answers B when its noisy percept lies above the normative midpoint, so its curve is a cumulative Gaussian there
# with no lapses. The midpoints barely change over the mice's own σ (Fig 2.1).

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *

from sound_categorisation.plotting._style import MANUSCRIPT_COLOURS
from sound_categorisation.plotting.stimuli import plot_choice_curves, plot_distribution

style()
banner()
REBUILD = False                       # True: compute data/ again
DATA = data_dir()
DISTRIBUTIONS = {'Uniform': 'uniform', 'Hard-A': 'hard_a', 'Hard-B': 'hard_b'}
SIGMA = 0.2                           # the ideal observer's perceptual noise in C (the value the text quotes)
BIN = 0.25                            # "frequency": the share of trials in a bin this wide (the manuscript's eighths)
LETTERS = ('B', 'C')                  # the hand-drawn task is A; change these if the layout changes

# %% [markdown]
# ## Build: each distribution's density and the ideal observer's curves

# %%
if needs_build(DATA, REBUILD):
    from sound_categorisation.data.stimuli import (
        HARD_EXP_RATE,
        compute_distribution_density,
        compute_normative_choice,
        compute_normative_pse,
    )

    s = np.r_[np.linspace(-1, -1e-9, 400), np.linspace(0, 1, 401)]   # the boundary on both sides: an upright edge
    x = np.linspace(-1.1, 1.1, 441)
    density, curves = [], []
    for name, key in DISTRIBUTIONS.items():
        d = compute_distribution_density(key, s)
        mix = 0.5 * (d['density_a'] + d['density_b'])                 # both categories equally likely
        density.append(pd.DataFrame({'distribution': name, 's': s, 'density': mix, 'frequency': mix * BIN}))
        curves.append(pd.DataFrame({'distribution': name, 's': x, 'p_b': compute_normative_choice(key, x, SIGMA),
                                    'pse': compute_normative_pse(key, SIGMA)}))
    write_tables(DATA, density=pd.concat(density, ignore_index=True), curves=pd.concat(curves, ignore_index=True))
    write_meta(DATA, {}, source='sound_categorisation.data.stimuli', hard_exp_rate=HARD_EXP_RATE, sigma=SIGMA,
               bin=BIN)

# %% [markdown]
# ## Checks: each distribution's mass, how much of it sits near the boundary, the normative midpoints

# %%
from scipy.integrate import trapezoid

DENSITY, CURVES = read_table(DATA, 'density'), read_table(DATA, 'curves')
rows = []
for name, d in DENSITY.groupby('distribution', sort=False):
    near = d[d['s'].abs() <= BIN]
    left, right = d.loc[d['s'] < 0, 'density'].iloc[-1], d.loc[d['s'] >= 0, 'density'].iloc[0]
    rows.append({'distribution': name, 'mass': trapezoid(d['density'], d['s']),
                 f'share within {BIN} of the boundary': trapezoid(near['density'], near['s']),
                 'peak frequency': d['frequency'].max(), 'lowest frequency': d['frequency'].min(),
                 'denser side / other at the boundary': max(left, right) / min(left, right)})
display(pd.DataFrame(rows).round(3))
print(f'normative midpoints at sigma {SIGMA}:',
      ', '.join(f'{k} {v:+.3f}' for k, v in CURVES.groupby('distribution', sort=False)['pse'].first().items()))

# %% [markdown]
# ## Figure

# %%
fig = plt.figure(figsize=(WIDTH, 1.65))
grid = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 0.42, 1.3], wspace=0.14, left=0.075, right=0.97,
                        bottom=0.25, top=0.7)
top = DENSITY['frequency'].max() * 1.25
dist_axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
for k, (ax, (name, d)) in enumerate(zip(dist_axes, DENSITY.groupby('distribution', sort=False))):
    plot_distribution(d['s'], d['frequency'], ax=ax, colour=MANUSCRIPT_COLOURS[name])
    ax.set_title(name)
    ax.set_ylim(0, top)
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax.set_xticks([-1, 0, 1])
    if k:
        ax.tick_params(labelleft=False)
dist_axes[0].set_ylabel('frequency')
dist_axes[1].set_xlabel('distance from boundary')
letter(dist_axes[0], LETTERS[0], x=-0.26)
ax = fig.add_subplot(grid[0, 4])
plot_choice_curves(CURVES, ax=ax)
ax.set_xlim(-1.15, 1.15)
ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(-0.02, 1.0), handlelength=1.4, borderaxespad=0.2)
ax.text(0.04, 0.96, f'ideal observer\nσ = {SIGMA:g}', transform=ax.transAxes, ha='left', va='top', fontsize=6)
letter(ax, LETTERS[1], x=-0.25)
shrink(fig)

# %%
save(fig, 'fig1_1')
plt.show()
