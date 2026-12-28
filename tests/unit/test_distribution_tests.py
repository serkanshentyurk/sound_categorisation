"""The group tests across distributions (``behaviour.switches``): one pooled fit per mouse and distribution read
from ``psychometrics.csv``, Friedman across Uniform / Hard-A / Hard-B (exact for small groups), paired
differences with t intervals, and the Hard-A − Hard-B criterion against the normative difference."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sound_categorisation.behaviour.switches import (
    GROUP_TEST_COLUMNS,
    day_differences,
    difference_tests,
    distribution_curves,
    distribution_fits,
    distribution_points,
    distribution_tests,
    friedman,
    hard_days,
    normative_by_distribution,
)

SHIFT = {'Uniform': 0.0, 'Hard-A': 0.10, 'Hard-B': -0.10}


def _psychometrics(n_mice=5, seed=0, sigma_change=0.0):
    """A switch run's psychometrics table: per mouse the Uniform reference, two blocks of each Hard
    distribution and the pooled 'all' fits; PSE follows the distribution, sigma and lapses do not."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_mice):
        aid = f'M{m}'
        base = rng.normal(0.05, 0.03)
        for order, (phase, dist) in enumerate([('Uniform', 'Uniform'), ('Hard-B #1', 'Hard-B'), ('Hard-A #1', 'Hard-A'),
                                               ('Hard-B #2', 'Hard-B'), ('Hard-A #2', 'Hard-A')]):
            rows.append({'animal': aid, 'phase': phase, 'distribution': dist, 'order': order, 'n_sessions': 4,
                         'n_trials': 1500, 'mu': 0.0, 'sigma': 0.2, 'lapse_low': 0.05, 'lapse_high': 0.05,
                         'pse': base + SHIFT[dist] + rng.normal(0, 0.02)})
        for dist, order in (('Hard-A', 90), ('Hard-B', 91)):
            rows.append({'animal': aid, 'phase': f'{dist} all', 'distribution': dist, 'order': order,
                         'n_sessions': 8, 'n_trials': 3000, 'mu': 0.0,
                         'sigma': 0.2 + sigma_change * (dist == 'Hard-A') + rng.normal(0, 0.01),
                         'lapse_low': 0.05 + rng.normal(0, 0.005), 'lapse_high': 0.05 + rng.normal(0, 0.005),
                         'pse': base + SHIFT[dist] + rng.normal(0, 0.02)})
    P = pd.DataFrame(rows)
    u = P['phase'] == 'Uniform'
    P.loc[u, 'sigma'] = 0.2 + rng.normal(0, 0.01, u.sum())
    return P


def _pre_post(animals, normative=0.09):
    rows = []
    for a in animals:
        for k, (frm, to) in enumerate([('Uniform', 'Hard-B'), ('Hard-B', 'Hard-A'), ('Hard-A', 'Hard-B'), ('Hard-B', 'Hard-A')]):
            rows.append({'animal': a, 'switch_idx': k, 'from_distribution': frm, 'to_distribution': to,
                         'normative_from': {'Uniform': 0.0, 'Hard-A': normative, 'Hard-B': -normative}[frm],
                         'normative_pse': {'Hard-A': normative, 'Hard-B': -normative}[to]})
    return pd.DataFrame(rows)


@pytest.mark.parametrize('ranks, p', [([[1, 2, 3]] * 5, 0.00077),                         # published exact values,
                                      ([[1, 2, 3]] * 4 + [[2, 1, 3]], 0.0085),              # k = 3, n = 5
                                      ([[1, 2, 3]] * 3 + [[2, 1, 3], [1, 3, 2]], 0.039)])
def test_friedman_is_exact_for_five_mice(ranks, p):
    statistic, got, exact = friedman(np.array(ranks, float))
    assert exact and got == pytest.approx(p, abs=5e-4)
    assert statistic == pytest.approx(stats.friedmanchisquare(*np.array(ranks, float).T).statistic)


def test_friedman_falls_back_to_chi_squared_for_large_groups():
    X = np.random.default_rng(1).normal(size=(12, 3))
    statistic, p, exact = friedman(X)
    assert not exact and p == pytest.approx(stats.friedmanchisquare(*X.T).pvalue)


def test_fits_are_the_pooled_phases_one_per_distribution():
    P = _psychometrics()
    P.loc[(P['animal'] == 'M1') & (P['phase'] == 'Hard-A all'), 'pse'] = 1.4      # chose mostly one side
    F = distribution_fits(P, animals=['M0', 'M1', 'M2'])
    assert sorted(F['animal'].unique()) == ['M0', 'M1', 'M2']
    assert F.groupby('animal')['distribution'].apply(list).tolist() == [['Uniform', 'Hard-A', 'Hard-B']] * 3
    assert F['n_trials'].tolist() == [1500, 3000, 3000] * 3                        # the 'all' fits, not one block
    assert np.isnan(F.loc[(F['animal'] == 'M1') & (F['distribution'] == 'Hard-A'), 'pse']).all()


def test_the_criterion_follows_the_distribution_and_the_slope_does_not():
    P = _psychometrics()
    T = distribution_tests(distribution_fits(P))
    assert list(T.columns) == GROUP_TEST_COLUMNS

    def row(stat, test, contrast=None):
        keep = (T['stat'] == stat) & (T['test'] == test)
        return T[keep & (T['contrast'] == contrast) if contrast else keep].iloc[0]

    fr = row('pse', 'Friedman (exact)')
    assert fr['n'] == 5 and fr['p'] < 0.01
    ab = row('pse', 'paired t', 'Hard-A − Hard-B')
    assert ab['mean'] == pytest.approx(0.20, abs=0.04) and ab['low'] > 0 and ab['p'] < 0.001
    assert ab['animals'] == 'M0,M1,M2,M3,M4'
    expected = (P[P['phase'] == 'Hard-A all'].set_index('animal')['pse']
                - P[P['phase'] == 'Hard-B all'].set_index('animal')['pse'])
    assert ab['mean'] == pytest.approx(expected.mean())
    s = row('sigma', 'paired t', 'Hard-A − Uniform')
    assert s['low'] < 0 < s['high'] and abs(s['mean']) < 0.02
    assert np.isnan(ab['normative'])                                               # no pre_post given


def test_a_slope_change_shows_in_the_intervals():
    T = distribution_tests(distribution_fits(_psychometrics(sigma_change=0.1)))
    s = T[(T['stat'] == 'sigma') & (T['contrast'] == 'Hard-A − Uniform')].iloc[0]
    assert s['low'] > 0.05


def test_the_hard_difference_is_set_against_the_normative_one():
    P = _psychometrics()
    N = normative_by_distribution(_pre_post(P['animal'].unique(), normative=0.09))
    assert set(N['distribution']) == {'Uniform', 'Hard-A', 'Hard-B'}
    T = distribution_tests(distribution_fits(P), N)
    ab = T[(T['stat'] == 'pse') & (T['test'] == 'paired t') & (T['contrast'] == 'Hard-A − Hard-B')].iloc[0]
    assert ab['normative'] == pytest.approx(0.18)
    gap = T[(T['test'] == 'paired t vs normative') & (T['contrast'] == 'Hard-A − Hard-B')].iloc[0]
    assert gap['mean'] == pytest.approx(ab['mean'] - 0.18)
    assert gap['normative'] == pytest.approx(0.18)
    assert not ((T['stat'] != 'pse') & (T['test'] == 'paired t vs normative')).any()


def test_a_mouse_without_a_distribution_drops_only_from_the_tests_that_need_it():
    P = _psychometrics()
    P = P[~((P['animal'] == 'M4') & (P['phase'] == 'Hard-B all'))]
    T = distribution_tests(distribution_fits(P))
    pse = T[T['stat'] == 'pse'].set_index('contrast')
    assert pse.loc['Uniform / Hard-A / Hard-B', 'n'] == 4
    assert pse.loc['Hard-A − Uniform', 'n'] == 5 and pse.loc['Hard-A − Hard-B', 'n'] == 4


def test_empty_tables_give_an_empty_result():
    assert distribution_fits(pd.DataFrame()).empty
    assert distribution_tests(distribution_fits(pd.DataFrame())).empty
    assert normative_by_distribution(pd.DataFrame()).empty


def test_the_daily_alternation_compares_hard_a_with_hard_b_days():
    """``hard_days`` numbers each mouse's days and names their kind; ``day_differences`` is the mean of the Hard-A
    days less that of the Hard-B days, a side bias cancelling; ``difference_tests`` sets it against 0 and the ideal."""
    rows = []
    for m, (side, follows) in enumerate([(0.3, 0.02), (-0.1, 0.00), (0.0, 0.04)]):
        for k in range(8):                                            # A B A B with laser, then A B A B masking
            a = k % 2 == 0
            shift = (1 if a else -1) * (follows / 2 if k >= 4 else 0.0)
            rows.append({'animal': f'M{m}', 'order': 10 + k, 'session_type': 'opto' if k < 4 else 'masking',
                         'to_distribution': 'Hard-A' if a else 'Hard-B', 'pse_fixed': side + shift})
    bias = pd.DataFrame(rows).sample(frac=1, random_state=0)
    days = hard_days(bias, animals=['M0', 'M1', 'M2'])
    one = days[days['animal'] == 'M0']
    assert one['day'].tolist() == list(range(1, 9))
    assert one['kind'].tolist() == ['laser day'] * 4 + ['masking day'] * 4
    d = day_differences(days)
    assert d.loc[d['kind'] == 'masking day', 'difference'].round(6).tolist() == [0.02, 0.0, 0.04]
    assert np.allclose(d.loc[d['kind'] == 'laser day', 'difference'], 0)
    ideal = normative_by_distribution(_pre_post(['M0', 'M1', 'M2']))
    row = difference_tests(d[d['kind'] == 'masking day'], ideal).iloc[0]
    assert row['n'] == 3 and row['mean'] == pytest.approx(0.02) and row['normative'] == pytest.approx(0.18)
    assert row['half_width'] == pytest.approx(stats.t.ppf(0.975, 2) * 0.02 / np.sqrt(3))
    assert row['p_zero'] == pytest.approx(stats.ttest_1samp([0.02, 0.0, 0.04], 0).pvalue)
    assert row['p_normative'] == pytest.approx(stats.ttest_1samp([0.02, 0.0, 0.04], 0.18).pvalue)
    assert hard_days(bias.iloc[:0]).empty


def test_the_binned_choices_are_the_trials_of_the_pooled_fits():
    """Fig 3.4 A: the choices per stimulus bin come from the sessions that the pooled fits use, in blocks and in the
    daily alternation (laser-off trials), so their numbers agree; the curves are the run's pooled ones."""
    from sound_categorisation.behaviour.adaptation import compute_phase_curves, design_switches, hard_design
    from sound_categorisation.data.synthetic import synthetic_experiment
    experiment = synthetic_experiment()
    for aid in ('SB00', 'ST00'):
        animal = experiment.animals[aid]
        design = hard_design(animal)
        sessions, switches = design_switches(animal, design, min_block_trials=300)
        params, curves = compute_phase_curves(animal, sessions, [s for s in switches if s['to_distribution'] != 'Uniform'],
                                              per_block=design == 'blocked',
                                              trials='all' if design == 'blocked' else 'non_opto')
        points = distribution_points(animal, n_bins=8, min_block_trials=300)
        assert points.groupby('distribution').size().to_dict() == {'Uniform': 8, 'Hard-A': 8, 'Hard-B': 8}
        fits = distribution_fits(params).set_index('distribution')
        assert points.groupby('distribution')['n'].sum().to_dict() == fits['n_trials'].astype(int).to_dict()
        assert ((points['lo'] <= points['p_b']) & (points['p_b'] <= points['hi'])).all()
        kept = distribution_curves(curves, animals=[aid])
        assert kept.groupby('distribution').size().to_dict() == {'Uniform': 200, 'Hard-A': 200, 'Hard-B': 200}
    assert distribution_curves(pd.DataFrame()).empty and distribution_curves(curves, animals=['none']).empty
