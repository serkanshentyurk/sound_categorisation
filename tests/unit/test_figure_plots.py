"""The chapter-4 figures' plotting functions (draw-only, one panel each): the calls' shares (plotting.assignment),
a fitted parameter and the conditional psychometric curves (plotting.cv), and the latents over a session
(plotting.disrnn); and the model-identification figures of notebooks 11 and 91 (plotting.cv)."""

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from behav_utils.readouts import UpdateMatrix  # noqa: E402
from sound_categorisation.inference.cv_utils import compare_models  # noqa: E402
from sound_categorisation.inference.validation import call_shares  # noqa: E402
from sound_categorisation.plotting import disrnn as plots  # noqa: E402
from sound_categorisation.plotting._style import CALL_COLOURS  # noqa: E402
from sound_categorisation.plotting.assignment import plot_call_shares  # noqa: E402
from sound_categorisation.plotting.cv import (  # noqa: E402
    plot_conditional_curves,
    plot_confusion,
    plot_cv_comparison,
    plot_parameter,
    plot_update_matrix,
    plot_winner_summary,
)
from sound_categorisation.plotting.prior_range import (  # noqa: E402
    plot_outside_counts,
    plot_range_cover,
    plot_recognised,
)


@pytest.fixture
def ax():
    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)


def test_plot_call_shares(ax):
    one = pd.DataFrame({'id': list('ABCD'), 'Consensus': ['BE', 'BE', 'BE', 'Unclear']})
    two = pd.DataFrame({'id': list('ABC'), 'Consensus': ['SC', 'BE', 'Split']})
    plot_call_shares(call_shares({'split 1': one, 'split 2': two}), ax=ax)
    bars = ax.patches
    assert len(bars) == 8                                                 # four calls, two labels
    assert [b.get_height() for b in bars[:4]] == pytest.approx([0.75, 0, 0.25, 0])
    assert bars[4].get_hatch() == '///' and not bars[0].get_hatch()
    assert matplotlib.colors.to_hex(bars[1].get_facecolor()) == matplotlib.colors.to_hex(CALL_COLOURS['SC'])
    assert [t.get_text() for t in ax.get_xticklabels()] == ['BE', 'SC', 'Unclear', 'Tied']        # CALL_NAMES
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ['split 1 (n = 4)', 'split 2 (n = 3)']
    assert sorted(t.get_text() for t in ax.texts) == sorted(['3', '0', '1', '0', '1', '1', '0', '1'])   # counts


def test_plot_parameter(ax):
    medians = pd.DataFrame({'animal': ['M1', 'M2', 'M3', 'M1'], 'model': 'BE',
                            'param': ['eta_learning'] * 3 + ['eta_relax'], 'value': [0.1, 0.3, 0.2, 0.05]})
    groups = pd.Series({'M1': 'SC', 'M2': 'BE', 'M3': 'BE'})
    plot_parameter(medians, 'eta_learning', groups=groups, ax=ax)
    assert ax.get_title() == 'BE: learning rate'
    assert [t.get_text() for t in ax.get_xticklabels()] == ['BE\n(n=2)', 'SC\n(n=1)']
    points = [line for line in ax.lines if line.get_marker() == 'o']
    assert [sorted(line.get_ydata()) for line in points] == [[0.2, 0.3], [0.1]]
    ax.clear()
    plot_parameter(medians, 'eta_relax', ax=ax)                           # no groups: one
    assert [t.get_text() for t in ax.get_xticklabels()] == ['all\n(n=1)']
    with pytest.raises(ValueError, match='no'):
        plot_parameter(medians, 'gamma', ax=ax)
    with pytest.raises(ValueError, match='one model'):
        plot_parameter(pd.concat([medians, medians.assign(model='SC')]), 'eta_relax', ax=ax)


def test_plot_conditional_curves(ax):
    centres = np.linspace(-0.875, 0.875, 8)
    conditional = np.tile(1 / (1 + np.exp(-centres / 0.2)), (8, 1)).T + np.linspace(-0.1, 0.1, 8)
    conditional[:, 2] = np.nan                                             # too few pairs: no curve
    uncond = 1 / (1 + np.exp(-centres / 0.2))
    um = UpdateMatrix(conditional - uncond[:, None], conditional, uncond, np.full(8, 50), 400, 'post_correct')
    plot_conditional_curves(um, ax=ax, title='BE-called')
    assert len(ax.lines) == 7 + 1                                         # seven previous bins and the average
    assert ax.lines[-1].get_linestyle() == '--' and ax.lines[-1].get_label() == 'grand average'
    first, last = ax.lines[0].get_color(), ax.lines[6].get_color()          # previous -0.875 pink, +0.875 green
    assert first[0] > first[1] and last[1] > last[0]
    assert ax.get_ylim() == (0, 1) and ax.get_title() == 'BE-called'
    assert len(ax.figure.axes) == 2                                        # its colour bar


def test_plot_latent_session(ax):
    trace = pd.DataFrame({'trial': range(6), 'stimulus': [-0.5, 0.4, 0.1, -0.2, 0.8, -0.9],
                          'choice': [0, 1, np.nan, 1, 1, 0], 'correct': [1, 1, np.nan, 0, 1, 1],
                          'latent 0': np.linspace(-1, 1, 6), 'latent 3': np.linspace(0.5, 0, 6)})
    plots.plot_latent_session(trace, ax=ax)
    assert [line.get_label() for line in ax.lines[:2]] == ['L0', 'L3']
    ticks = ax.collections                                                 # B correct, B error, A correct, A error
    assert [len(c.get_segments()) for c in ticks] == [2, 1, 2, 0]
    error = ticks[1].get_segments()[0]
    assert error[0][0] == 3 and error[0][1] == pytest.approx(0.92)          # trial 3, a B choice, at the top
    with pytest.raises(ValueError, match='no open latent'):
        plots.plot_latent_session(trace[['trial', 'stimulus', 'choice', 'correct']], ax=ax)


def test_the_model_identification_plots_draw(ax, draws):
    """From compare_models' tables (three animals, true model known): the per-animal comparison, the winners and the
    confusion matrix; and a raw update matrix."""
    errors = {'A': ([0.10, 0.12, 0.11], [0.30, 0.32, 0.29]),          # BE wins
              'B': ([0.40, 0.42, 0.41], [0.20, 0.21, 0.19]),          # SC wins
              'C': ([0.20, 0.21, 0.22], [0.25, 0.26, 0.24])}          # BE wins
    tables = [compare_models(a, be, sc) for a, (be, sc) in errors.items()]
    long_df = pd.concat([t[0] for t in tables], ignore_index=True)
    comparison = pd.concat([t[1] for t in tables], ignore_index=True).assign(true_model=['BE', 'BE', 'SC'])
    fig = plot_cv_comparison(long_df, comparison, 'A')
    assert len(fig.axes) == 2 and fig.axes[0].get_title().startswith('p=')
    plt.close(fig)
    fig = plot_winner_summary(comparison)
    assert sorted(b.get_height() for b in fig.axes[0].patches) == [1, 2]
    plt.close(fig)
    plot_confusion(comparison, ax=ax)
    assert ax.get_title() == 'Model ID: 33% (1/3)'                      # A right; B and C wrong
    draws(plot_update_matrix, np.linspace(-0.2, 0.2, 64).reshape(8, 8), title='update matrix')


def test_the_range_check_plots_draw(ax):
    """Fig 4.2: each count and '*' when nothing is near, blank where the model covers the animal; the priors in their
    own order; the recognised shares as bars."""
    cover = pd.DataFrame([('learning', 'BE', 'a', 0, True, True), ('learning', 'SC', 'a', 2, True, False),
                          ('manuscript', 'BE', 'a', 0, False, False), ('manuscript', 'SC', 'a', 1, False, False)],
                         columns=['prior', 'model', 'animal_id', 'n_outside', 'near', 'covered'])
    plot_range_cover(cover, ax=ax)
    assert [t.get_text() for t in ax.get_xticklabels()] == ['BE', 'SC', 'BE', 'SC']
    assert sorted(t.get_text() for t in ax.texts) == ['*', '1*', '2', 'learning', 'manuscript']
    assert ax.images[0].get_array().mask[0].tolist() == [True, False, True, False]  # blank at 0
    fig, other = plt.subplots()
    counts = pd.DataFrame([('manuscript', 'BE', 'recency', 4, 19), ('manuscript', 'BE', 'mu', 0, 19),
                           ('learning', 'BE', 'recency', 1, 19), ('learning', 'BE', 'mu', 0, 19)],
                          columns=['prior', 'model', 'feature', 'n_outside', 'n_judged'])
    plot_outside_counts(counts, ax=other)
    assert [t.get_text() for t in other.get_yticklabels()] == ['recency', 'mu']
    assert {'4', '1'} <= {t.get_text() for t in other.texts}
    other.clear()
    comparison = pd.DataFrame([('manuscript', 'BE', 0.99, 0.92, 36), ('manuscript', 'SC', 0.99, 1.0, 777),
                               ('learning', 'BE', 0.86, 0.59, 114), ('learning', 'SC', 0.89, 0.96, 571)],
                              columns=['prior', 'model', 'recognised', 'recognised_passing', 'n_passing'])
    plot_recognised(comparison, ax=other)
    heights = sorted(round(b.get_height(), 2) for b in other.patches if b.get_height() > 0)
    assert heights[:2] == [0.59, 0.86] and len(heights) == 8
    assert '114' in {t.get_text() for t in other.texts}
    plt.close(fig)


def test_the_behaviour_plots_draw(ax):
    """Chapter 3's per-mouse plotters: the mean curve over the mice, the midpoints sorted with filled dots where
    the interval is clear of 0, one column of dots per group."""
    from sound_categorisation.plotting.behaviour import plot_curves, plot_dots, plot_midpoints
    x = np.linspace(-1, 1, 5)
    curves = pd.DataFrame({'animal': ['a'] * 5 + ['b'] * 5, 'x': np.r_[x, x], 'y': np.r_[[0.1] * 5, [0.3] * 5]})
    plot_curves(curves, ax=ax)
    assert np.allclose(ax.lines[2].get_ydata(), 0.2)                      # two mice, then their mean
    ax.clear()
    mids = pd.DataFrame({'animal': ['a', 'b', 'c'], 'mu': [0.1, -0.2, 0.0], 'mu_lo': [0.05, -0.3, np.nan],
                         'mu_hi': [0.2, 0.1, np.nan]})
    plot_midpoints(mids, ax=ax)
    assert [t.get_text() for t in ax.get_yticklabels()] == ['b', 'c', 'a']
    dots = [ln for ln in ax.lines if ln.get_marker() == 'o']
    assert [ln.get_markerfacecolor() for ln in dots] == ['white', 'white', 'black']
    ax.clear()
    plot_dots({'one': [1.0, 2.0, 3.0], 'two': [np.nan, 4.0]}, ax=ax)
    assert [t.get_text() for t in ax.get_xticklabels()] == ['one', 'two']
    assert ax.lines[1].get_ydata().tolist() == [2.0, 2.0]                 # the mean of 'one'


def test_the_switch_plots_draw(ax):
    """Chapter 3's switch plotters on small tables: the bias grid's rows and flags, the phases, the paired
    difference, the counts, the drift, both convergence measures and the days."""
    from sound_categorisation.behaviour.switches import move_counts, switch_moves
    from sound_categorisation.plotting import switches as sp
    bias = pd.DataFrame({'animal': ['a'] * 4 + ['b'] * 3, 'order': [0, 1, 2, 3, 0, 1, 2],
                         'to_distribution': ['Hard-B', 'Hard-B', 'Hard-A', 'Hard-A', 'Hard-A', 'Hard-B', 'Hard-A'],
                         'pse_fixed': [0.1, 0.2, 1.5, -0.1, 0.0, 0.3, -0.3],
                         'flagged': [False, False, True, False, False, False, False],
                         'biased_animal': [False] * 4 + [True] * 3})
    sp.plot_bias_grid(bias, ax=ax)
    assert [t.get_text() for t in ax.get_yticklabels()] == ['a', 'b (biased)']
    grid = ax.images[0].get_array()
    assert grid[0, 2] == 1.0 and grid.mask[1, 3]                           # clipped to the range; b has 3 sessions
    ax.clear()
    pp = pd.DataFrame({'animal': ['a'] * 3, 'switch_idx': [0, 1, 2], 'from_distribution': ['Uniform', 'Hard-B', 'Hard-A'],
                       'to_distribution': ['Hard-B', 'Hard-A', 'Hard-B'], 'transition': ['first', 'novel', 'return'],
                       'normative_from': [0.0, -0.09, 0.09], 'normative_pse': [-0.09, 0.09, -0.09],
                       'pse_pre': [0.0, -0.1, 0.1], 'pse_post': [-0.1, 0.1, 0.05], 'delta': [-0.1, 0.2, -0.05],
                       'block_convergence': [np.nan, 1.1, 0.3]})
    sp.plot_phase_pse(pp, ax=ax)
    assert [t.get_text() for t in ax.get_xticklabels()] == ['Uniform', 'Hard-B', 'Hard-A', 'Hard-B']
    ax.clear()
    fits = pd.DataFrame({'animal': ['a', 'a', 'b', 'b'], 'distribution': ['Hard-A', 'Hard-B'] * 2,
                         'pse': [0.1, -0.1, 0.2, 0.0]})
    norm = pd.DataFrame({'animal': ['a', 'a', 'b', 'b'], 'distribution': ['Hard-A', 'Hard-B'] * 2,
                         'normative': [0.09, -0.09, 0.09, -0.09]})
    sp.plot_paired_difference(fits, norm, ax=ax)
    assert sorted(ax.lines[2].get_ydata().tolist()) == [0.2, 0.2]          # each mouse's Hard-A − Hard-B
    ax.clear()
    sp.plot_move_counts(move_counts(switch_moves(pp)), ax=ax)
    assert [round(b.get_width()) for b in ax.patches[:2]] == [3, 0]        # towards 3 (|-0.05| is not < 0.05)
    ax.clear()
    sessions = pd.DataFrame({'animal': ['a'] * 4, 'switch_idx': [1, 1, 2, 2], 'order_in_block': [0, 1, 0, 1],
                             'from_distribution': ['Hard-B', 'Hard-B', 'Hard-A', 'Hard-A'],
                             'to_distribution': ['Hard-A', 'Hard-A', 'Hard-B', 'Hard-B'], 'pse_pinned': [0, 0.1, 0, -0.1]})
    sp.plot_within_block(sessions, ax=ax)
    assert ax.get_legend_handles_labels()[1] == ['Hard-B → Hard-A', 'Hard-A → Hard-B']
    ax.clear()
    conv = pd.DataFrame({'animal': ['a', 'b'] * 4, 'trial': [25, 25, 50, 50] * 2,
                         'method': ['manuscript'] * 4 + ['pinned_running'] * 4,
                         'convergence': [0.2, 0.4, 0.6, 0.8] * 2, 'convergence_clipped': [0.2, 0.4, 0.6, 0.8] * 2,
                         'span': 0.1, 'switch_kind': 'masking day'})
    sp.plot_block_convergence(conv, ax=ax)
    first = ax.lines[0]
    assert first.get_xdata()[0] == 1 and first.get_ydata()[0] == 0           # trial 1 is fixed at 0
    assert first.get_ydata()[1:].round(6).tolist() == [0.3, 0.7]             # the mean over the mice
    assert ax.get_legend_handles_labels()[1] == ['50-trial bins, values limited to 0 to 1 (n = 2 mice)']
    ax.clear()
    days = pd.DataFrame({'animal': ['a'] * 4 + ['b'] * 4, 'day': [1, 2, 3, 4] * 2,
                         'kind': ['laser day', 'laser day', 'masking day', 'masking day'] * 2,
                         'distribution': ['Hard-A', 'Hard-B'] * 4, 'pse': [0.1, 0.0, 0.2, 0.1] * 2})
    sp.plot_hard_days(days, norm, ax=ax)
    assert ax.get_legend_handles_labels()[1] == ['Hard-A day', 'Hard-B day', 'ideal']
    ideal = next(ln for ln in ax.lines if ln.get_label() == 'ideal')
    assert np.allclose(ideal.get_ydata(), [0.09, -0.09, 0.09, -0.09])        # the normative criterion, day by day
    assert [t.get_text() for t in ax.texts] == ['laser days', 'masking days']


def test_the_opto_plots_draw(ax):
    """Chapter 6's opto plotters on small tables: HET rows first with their genotype, the margin, the verdict counts
    and grid, WT beside HET, the light sets, P(B) per bin."""
    from sound_categorisation.plotting import opto
    rows = pd.DataFrame({'animal': ['w1', 'h2', 'h1'], 'genotype': ['wt', 'het', 'het'], 'stat': 'mu',
                         'diff': [0.2, 0.0, np.nan], 'ci_lo': [0.1, -0.05, np.nan], 'ci_hi': [0.3, 0.05, np.nan]})
    assert opto.animal_order(rows) == ['h1', 'h2', 'w1']
    opto.plot_forest(rows, margin=0.1, ax=ax)
    assert [t.get_text() for t in ax.get_yticklabels()] == ['h1 (HET)', 'h2 (HET)', 'w1 (WT)']
    assert len([ln for ln in ax.lines if ln.get_marker() == 'o']) == 2       # h1 has no value
    assert ax.patches                                                         # the margin band
    ax.clear()
    opto.plot_forest(rows.iloc[:0], ['h1', 'w1'], labels=True, genotypes={'h1': 'het', 'w1': 'wt'}, ax=ax)
    assert [t.get_text() for t in ax.get_yticklabels()] == ['h1 (HET)', 'w1 (WT)']
    ax.clear()
    counts = pd.DataFrame({'stat': ['mu', 'sigma'], 'within margin': [2, 0], 'effect': [0, 1], 'unclear': [1, 2],
                           'no interval': [0, 0], 'n': [3, 3]})
    opto.plot_verdict_counts(counts, ax=ax)
    assert [t.get_text() for t in ax.get_yticklabels()] == ['midpoint μ', 'slope σ']
    assert len(ax.patches) == 6 and ax.get_xlim() == (0, 3)                 # three verdicts shown, no 'no interval'
    ax.clear()
    eq = rows.assign(verdict=['effect', 'within margin', 'unclear'], diff=[0.2, -0.001, np.nan])
    opto.plot_verdict_grid(eq, stats=['mu', 'sigma'], ax=ax)
    grid = ax.images[0].get_array()
    assert grid.shape == (3, 2) and grid.mask[:, 1].all()                    # no sigma rows: white
    assert sorted(t.get_text() for t in ax.texts) == ['+0.20', '0.00']
    ax.clear()
    opto.plot_genotype_dots(rows, ax=ax)
    assert [t.get_text() for t in ax.get_xticklabels()] == ['WT\n(n = 1)', 'HET\n(n = 2)']
    ax.clear()
    light = pd.concat([rows.assign(kind='ppc_opto'), rows.assign(kind='alm_bi')])
    opto.plot_set_dots(light, ['ppc_opto', 'alm_bi'], ax=ax)
    assert [t.get_text() for t in ax.get_xticklabels()] == ['PPC\nlaser', 'ALM\nbilateral']
    ax.clear()
    bins = pd.DataFrame({'animal': ['a'] * 2 + ['b'] * 2, 'bin': [0, 1] * 2, 'centre': [-0.5, 0.5] * 2,
                         'diff': [0.1, 0.0, 0.3, 0.2]})
    opto.plot_bin_shift(bins, ax=ax)
    assert np.allclose(ax.lines[-1].get_ydata(), [0.2, 0.1])                 # the mean of the two animals


def test_the_stimulus_plots_draw(ax):
    """Figs 1.1 and 2.1's plotters: a distribution filled with its boundary and categories, the observer's curves in
    the manuscript's colours with their midpoints in the legend, the midpoint against noise named at the line ends."""
    from matplotlib.colors import to_hex
    from sound_categorisation.plotting import stimuli
    from sound_categorisation.plotting._style import MANUSCRIPT_COLOURS
    s = np.r_[np.linspace(-1, 0, 5), np.linspace(0, 1, 5)]
    stimuli.plot_distribution(s, np.r_[np.full(5, 0.3), np.full(5, 0.125)], ax=ax, colour=MANUSCRIPT_COLOURS['Hard-A'])
    assert to_hex(ax.collections[0].get_facecolor()[0]) == MANUSCRIPT_COLOURS['Hard-A']
    assert [t.get_text() for t in ax.texts] == ['A', 'B'] and [t.get_position()[0] for t in ax.texts] == [-0.5, 0.5]
    assert ax.lines[0].get_xdata()[0] == 0 and ax.lines[0].get_linestyle() == ':'          # the boundary
    ax.clear()
    curves = pd.DataFrame({'distribution': ['Hard-B'] * 3 + ['Uniform'] * 3, 's': [-1, 0, 1] * 2,
                           'p_b': [0.1, 0.6, 0.9, 0.1, 0.5, 0.9], 'pse': [-0.078] * 3 + [0.0] * 3})
    stimuli.plot_choice_curves(curves, ax=ax)
    labelled = [ln for ln in ax.lines if not ln.get_label().startswith('_')]
    assert [ln.get_label() for ln in labelled] == ['Hard-B, midpoint \u22120.08', 'Uniform, midpoint 0']
    assert [to_hex(ln.get_color()) for ln in labelled] == [MANUSCRIPT_COLOURS['Hard-B'], MANUSCRIPT_COLOURS['Uniform']]
    assert ax.get_ylabel() == 'P(choice B)' and ax.get_xlabel() == 'distance from boundary'
    ax.clear()
    noise = pd.DataFrame({'distribution': ['Hard-A'] * 3 + ['Hard-B'] * 3, 'sigma': [0.1, 0.2, 0.4] * 2,
                          'pse': [0.05, 0.08, 0.1, -0.05, -0.08, -0.1]})
    stimuli.plot_pse_by_noise(noise, ax=ax, mark=0.2)
    assert [t.get_text() for t in ax.texts] == ['Hard-A', 'Hard-B']
    dots = [ln for ln in ax.lines if ln.get_marker() == 'o']
    assert [float(ln.get_ydata()[0]) for ln in dots] == pytest.approx([0.08, -0.08])


def test_plot_mouse_curve(ax):
    """Appendix F's panel: the bins with trials, their intervals and the fit."""
    from sound_categorisation.plotting.behaviour import plot_mouse_curve
    points = pd.DataFrame({'centre': [-0.5, 0.0, 0.5], 'p_b': [0.2, np.nan, 0.8], 'lo': [0.1, np.nan, 0.7],
                           'hi': [0.3, np.nan, 0.9]})
    plot_mouse_curve(points, pd.DataFrame({'x': [-1, 0, 1], 'y': [0.1, 0.5, 0.9]}), ax=ax, colour='#2f9a76')
    bars = ax.containers[0]
    assert bars.lines[0].get_xdata().tolist() == [-0.5, 0.5]                    # the empty bin is left out
    assert np.allclose(bars.lines[2][0].get_segments()[0][:, 1], [0.1, 0.3])     # its 95 % interval
    assert ax.get_xticks().tolist() == [-1, 0, 1]


def test_plot_distribution_curves(ax):
    """Fig 3.4 A: a mouse's points and curve per distribution, each with its own marker, and a line at the Hard-A and
    the Hard-B midpoint; a distribution without a fit is left out."""
    from sound_categorisation.plotting import switches as sp
    from sound_categorisation.plotting._style import MANUSCRIPT_COLOURS
    names = ['Uniform', 'Hard-A', 'Hard-B']
    points = pd.DataFrame({'distribution': names, 'centre': 0.0, 'p_b': 0.5, 'lo': 0.4, 'hi': 0.6})
    curves = pd.DataFrame({'distribution': np.repeat(names, 2), 'x': [-1, 1] * 3, 'y': [0.1, 0.9] * 3})
    fits = pd.DataFrame({'distribution': names, 'pse': [0.0, 0.1, -0.1]})
    sp.plot_distribution_curves(points, curves, fits, ax=ax)
    handles, labels = ax.get_legend_handles_labels()
    assert labels == names and len({h.get_marker() for h in handles}) == 3
    assert [h.get_color() for h in handles] == [MANUSCRIPT_COLOURS[n] for n in names]
    drops = [ln.get_xdata()[0] for ln in ax.lines if len(set(ln.get_xdata())) == 1 and ln.get_ydata()[-1] == 0.5
             and len(ln.get_xdata()) == 2]
    assert drops == [0.1, -0.1]
    ax.clear()
    sp.plot_distribution_curves(points, curves[curves['distribution'] != 'Hard-B'], fits, ax=ax)
    assert ax.get_legend_handles_labels()[1] == ['Uniform', 'Hard-A']


def test_the_figures_follow_the_manuscripts_labels_and_colours(ax):
    """As the manuscript: a choice curve's axes are the distance from boundary and P(choice B), Uniform is green, and
    a switch takes the colour of the distribution it goes into (Hard-A red, Hard-B blue), the two switches into
    Hard-B told apart by the line."""
    from matplotlib.colors import to_hex
    from sound_categorisation.plotting import opto
    from sound_categorisation.plotting import switches as sp
    from sound_categorisation.plotting._style import MANUSCRIPT_COLOURS
    from sound_categorisation.plotting.behaviour import plot_curves
    assert sp.DIRECTION_COLOURS == {'Uniform → Hard-B': MANUSCRIPT_COLOURS['Hard-B'],
                                    'Hard-B → Hard-A': MANUSCRIPT_COLOURS['Hard-A'],
                                    'Hard-A → Hard-B': MANUSCRIPT_COLOURS['Hard-B']}
    sessions = pd.DataFrame({'animal': ['a'] * 6, 'switch_idx': [0, 0, 1, 1, 2, 2], 'order_in_block': [0, 1] * 3,
                             'from_distribution': ['Uniform'] * 2 + ['Hard-B'] * 2 + ['Hard-A'] * 2,
                             'to_distribution': ['Hard-B'] * 2 + ['Hard-A'] * 2 + ['Hard-B'] * 2,
                             'pse_pinned': [0, 0.1, 0, 0.2, 0, -0.1]})
    sp.plot_within_block(sessions, ax=ax)
    means = {ln.get_label(): ln for ln in ax.lines if not ln.get_label().startswith('_')}
    assert {d: to_hex(ln.get_color()) for d, ln in means.items()} == sp.DIRECTION_COLOURS
    assert [means[d].get_linestyle() for d in sp.DIRECTION_COLOURS] == ['--', '-', '-']
    ax.clear()
    x = np.linspace(-1, 1, 5)
    plot_curves(pd.DataFrame({'animal': ['a'] * 5, 'x': x, 'y': np.full(5, 0.3)}), ax=ax,
                colour=MANUSCRIPT_COLOURS['Uniform'])
    assert {to_hex(ln.get_color()) for ln in ax.lines[:2]} == {MANUSCRIPT_COLOURS['Uniform']}    # the mouse, the mean
    assert (ax.get_xlabel(), ax.get_ylabel()) == ('distance from boundary', 'P(choice B)')
    ax.clear()
    opto.plot_bin_shift(pd.DataFrame({'animal': ['a'] * 2, 'bin': [0, 1], 'centre': [-0.5, 0.5], 'diff': [0.1, 0.0]}),
                        ax=ax)
    assert ax.get_xlabel() == 'distance from boundary' and 'P(choice B)' in ax.get_ylabel()
    ax.clear()
    curve = np.array([0.1, 0.4, 0.6, 0.9])
    um = UpdateMatrix(np.zeros((4, 4)), np.tile(curve, (4, 1)).T, curve, np.full(4, 50), 200, 'post_correct')
    plot_conditional_curves(um, ax=ax, colourbar=False)
    assert 'distance from boundary' in ax.get_xlabel() and ax.get_ylabel() == 'P(choice B)'
