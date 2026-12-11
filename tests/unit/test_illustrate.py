"""models.illustrate and plotting.models: what BE and SC do with one trial (Fig 4.1 C-D)."""

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy.integrate import trapezoid  # noqa: E402
from sound_categorisation.models.illustrate import TRIALS, UPDATE_COLUMNS, trial_updates  # noqa: E402
from sound_categorisation.plotting.models import plot_trial_update  # noqa: E402

BE = {'sigma_percep': 0.15, 'A_repulsion': 0.1, 'eta_learning': 0.3, 'eta_relax': 0.05}
SC = {'sigma_percep': 0.15, 'A_repulsion': 0.1, 'gamma': 0.8, 'sigma_update': 0.3}


def _integral(d, column):
    return trapezoid(d[column], d['x'])


@pytest.mark.parametrize('model, params, curves', [('be', BE, {'boundary', 'percept'}),
                                                   ('sc', SC, {'A', 'B', 'percept'})])
def test_each_curve_before_and_after_one_trial(model, params, curves):
    updates = trial_updates(model, params, burn_in=200)
    assert list(updates.columns) == list(UPDATE_COLUMNS)
    assert set(updates['trial']) == {name for name, _ in TRIALS} and set(updates['curve']) == curves
    for (trial, curve), d in updates.groupby(['trial', 'curve']):
        for column in ('before', 'after'):
            assert _integral(d, column) == pytest.approx(1, abs=0.02), (trial, curve, column)    # densities
    percept = updates[updates['curve'] == 'percept']
    np.testing.assert_array_equal(percept['before'], percept['after'])
    peak = percept.loc[percept.groupby('trial')['after'].idxmax()].set_index('trial')['x']
    assert peak['easy'] == pytest.approx(-0.8, abs=0.01) and peak['hard'] == pytest.approx(-0.1, abs=0.01)
    np.testing.assert_array_equal(*(updates[updates['trial'] == t].query("curve != 'percept'")['before']
                                    for t in ('easy', 'hard')))             # both from the same state
    assert (trial_updates(model, params, burn_in=200)['after'] == updates['after']).all()       # seeded


def test_be_moves_its_belief_and_sc_only_the_chosen_category():
    be = trial_updates('be', BE, burn_in=200)
    change = be.assign(d=be['after'] - be['before']).query("curve == 'boundary'")
    assert change['d'].abs().max() > 1e-3
    easy = change[change['trial'] == 'easy']
    # an A sound at -0.8 says the boundary is above it: belief below the sound falls
    assert easy.loc[easy['x'] < -1.0, 'd'].mean() < 0
    sc = trial_updates('sc', SC, burn_in=200)
    delta = (sc['after'] - sc['before']).abs().groupby(sc['curve']).max()
    assert delta['A'] > 1e-3 and delta['B'] == 0                             # only the chosen category's


def test_trial_updates_refuses():
    with pytest.raises(ValueError, match="'be' or 'sc'"):
        trial_updates('ddm', BE)
    with pytest.raises(ValueError, match='below 0'):
        trial_updates('be', BE, trials=(('B', 0.4),))


def test_plot_trial_update():
    updates = trial_updates('sc', SC, burn_in=200)
    fig, ax = plt.subplots()
    plot_trial_update(updates[updates['trial'] == 'hard'], ax=ax)
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ['P(s | A)', 'P(s | B)', 'percept', 'before the trial']
    assert ax.get_title() == 'hard trial\nA sound at \u22120.1, correct' and ax.get_xlim() == (-1.25, 1.25)
    with pytest.raises(ValueError, match='one trial'):
        plot_trial_update(updates, ax=ax)
    plt.close(fig)
