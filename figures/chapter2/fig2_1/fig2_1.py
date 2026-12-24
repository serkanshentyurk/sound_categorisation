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
# # Fig 2.1 · The normative midpoint against perceptual noise (coded panel)
#
# **Shows.** The coded panel of Fig 2.1; the rig and the task are drawn by hand and set beside it (`LETTER` below
# follows that layout). The ideal observer's midpoint (its normative PSE) on each distribution against its
# perceptual noise σ, in the lab manuscript's colours. Uniform's is 0 at any noise. Hard-A's and Hard-B's move away
# from the boundary, onto the side whose stimuli crowd it, as the noise grows, and level off near ±0.10 from about
# σ = 0.4. The dotted line marks σ = 0.2, the noise of Fig 1.1 C.
#
# **Reads.** Nothing: `compute_normative_pse` (data/stimuli.py, the rig's hard-side rate) on a grid of noise levels.
#
# **Caption notes.** The thesis takes each mouse's normative midpoint at its psychometric σ (section 2.5; the mice's
# σ are in Fig 3.1's table), so it depends little on σ above 0.2: the checks print the midpoint at each tenth.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *

from sound_categorisation.plotting.stimuli import plot_pse_by_noise

style()
banner()
REBUILD = False                       # True: compute data/ again
DATA = data_dir()
DISTRIBUTIONS = {'Hard-A': 'hard_a', 'Uniform': 'uniform', 'Hard-B': 'hard_b'}    # top to bottom, as drawn
SIGMAS = np.round(np.arange(0.02, 0.801, 0.01), 2)    # the observer's perceptual noise
MARK = 0.2                            # Fig 1.1 C's noise
LETTER = 'B'                          # the hand-drawn rig and task are A; change this if the layout changes

# %% [markdown]
# ## Build: the normative midpoint at each noise level

# %%
if needs_build(DATA, REBUILD):
    from sound_categorisation.data.stimuli import HARD_EXP_RATE, compute_normative_pse

    table = pd.DataFrame([{'distribution': name, 'sigma': sigma, 'pse': compute_normative_pse(key, sigma)}
                          for name, key in DISTRIBUTIONS.items() for sigma in SIGMAS])
    write_tables(DATA, midpoints=table)
    write_meta(DATA, {}, source='sound_categorisation.data.stimuli', hard_exp_rate=HARD_EXP_RATE,
               sigmas=[float(SIGMAS[0]), float(SIGMAS[-1]), len(SIGMAS)])

# %% [markdown]
# ## Checks: the midpoint at each tenth of σ, its largest size and where

# %%
MIDPOINTS = read_table(DATA, 'midpoints')
wide = MIDPOINTS.pivot(index='sigma', columns='distribution', values='pse')[list(DISTRIBUTIONS)]
display(wide.loc[np.isclose(wide.index * 10, np.round(wide.index * 10))].round(3))
hard_a = wide['Hard-A']
print(f'Hard-A largest {hard_a.max():.3f} at sigma {hard_a.idxmax():.2f}; at sigma {MARK}: {hard_a.loc[MARK]:+.3f}, '
      f'Hard-B {wide["Hard-B"].loc[MARK]:+.3f}; largest gap between Hard-A and minus Hard-B: '
      f'{(wide["Hard-A"] + wide["Hard-B"]).abs().max():.1g}')
print('no midpoint found at:', MIDPOINTS.loc[MIDPOINTS['pse'].isna(), ['distribution', 'sigma']].to_dict('records')
      or 'none')

# %% [markdown]
# ## Figure

# %%
fig, ax = plt.subplots(figsize=(2.75, 1.9))
fig.subplots_adjust(left=0.2, right=0.8, bottom=0.22, top=0.92)
plot_pse_by_noise(MIDPOINTS, ax=ax, mark=MARK)
ax.set_ylim(-0.125, 0.125)
ax.set_yticks([-0.1, -0.05, 0, 0.05, 0.1])
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
ax.text(MARK, 1.0, f'σ = {MARK:g}', transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=6)
letter(ax, LETTER, x=-0.3)
shrink(fig)

# %%
save(fig, 'fig2_1')
plt.show()
