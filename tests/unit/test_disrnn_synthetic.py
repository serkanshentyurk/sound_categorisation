"""The synthetic check's tables and figures without JAX (``sound_categorisation.disrnn.synthetic``,
``plotting.disrnn``): each strength's fit against the best GRU, the true model's log-odds at the boundary on a
mouse's sessions, how far the previous trial alone gives it, and the figures by true model. The networks' side (``tracking_table``, ``session_trace``) runs in
``tests/disrnn/test_sweep.py``."""

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from sound_categorisation.cli.make_synthetic_cohort import make_cohort  # noqa: E402
from sound_categorisation.data.cohort import select_animals  # noqa: E402
from sound_categorisation.disrnn import synthetic  # noqa: E402
from sound_categorisation.disrnn.data import Sequences, cohort_folds  # noqa: E402
from sound_categorisation.models.simulate import boundary_log_odds  # noqa: E402
from sound_categorisation.plotting import disrnn as plots  # noqa: E402


@pytest.fixture
def _close():
    yield
    plt.close('all')


def _ax():
    return plt.figure().add_subplot()


def _curves():
    rows = []
    for network in ('M1', 'M2', 'all'):
        for kind, values in (('disrnn', (1e-3, 1e-2, 1e-1)), ('gru', (2, 4))):
            for v in values:
                for c in (0, 1):
                    for step in (10, 20):
                        h = -0.60 + 0.01 * step / 10 - (0.05 * np.log10(v) + 0.2 if kind == 'disrnn' else 0.0)
                        rows.append({'fold': 0, 'network': network, 'kind': kind, 'value': v, 'copy': c,
                                     'step': step, 'held_back': h - 0.01 * c, 'n_trials': 50})
    return pd.DataFrame(rows)


def test_fit_gaps():
    gaps = synthetic.fit_gaps(_curves())
    assert list(gaps.columns) == list(synthetic.GAP_COLUMNS) and len(gaps) == 3 * 3
    m1 = gaps[gaps['network'] == 'M1'].set_index('value')['gap']
    gru = np.mean([np.exp(-0.58), np.exp(-0.59)])                         # step 20, the copies' mean
    assert m1[1e-2] == pytest.approx(np.mean([np.exp(-0.58 + 0.1 - 0.2), np.exp(-0.59 + 0.1 - 0.2)]) - gru)
    assert m1[1e-3] > m1[1e-2] > m1[1e-1]                                 # weaker bottlenecks fit better here
    only_disrnn = _curves()[lambda d: d['kind'] == 'disrnn']
    assert synthetic.fit_gaps(only_disrnn).empty


@pytest.fixture
def cohort(tmp_path, monkeypatch):
    monkeypatch.setenv('SC_DATA_ROOT', str(tmp_path / 'data'))
    make_cohort('synthetic_check', n_per_model=1, n_sessions=4, trials=80, burn_in=20, seed=3)
    records, _ = select_animals('synthetic_check')
    return records


def test_true_log_odds(cohort):
    folds = cohort_folds(cohort, 'last')
    test = folds[0].test
    odds = synthetic.true_log_odds(cohort, test, plays=2, burn_in=20, seed=5)
    assert set(odds) == {(a, int(i)) for a, i in zip(test.animals, test.session_index)}
    j = 0
    animal, index = test.animals[j], int(test.session_index[j])
    record = next(r for r in cohort if r.animal_id == animal)
    choices = np.asarray(test.targets[j], dtype=float)
    by_hand = np.mean([boundary_log_odds(record.true_model.lower(), record.true_params, test.features[j][:, 0],
                                         test.categories[j], choices, 20, 5 + 1000 * index + k) for k in (0, 1)],
                      axis=0)
    np.testing.assert_allclose(odds[(animal, index)], by_hand)
    assert odds[(animal, index)].shape == (len(test.targets[j]),)
    parallel = synthetic.true_log_odds(cohort, test, plays=2, burn_in=20, seed=5, jobs=2)
    np.testing.assert_allclose(parallel[(animal, index)], by_hand)
    real = [r for r in cohort]
    real[0] = type(real[0])(real[0].animal_id, real[0].sessions, None, None)
    with pytest.raises(ValueError, match='no true model'):
        synthetic.true_log_odds(real, test, plays=1)


def test_last_trial_r():
    rng = np.random.default_rng(0)
    features, odds = [], {}
    for k in range(3):
        f = np.column_stack([rng.uniform(-1, 1, 200), rng.uniform(-1, 1, 200), rng.choice([-1.0, 1.0], 200),
                             rng.choice([-1.0, 1.0], 200)])
        features.append(f.astype(np.float32))
        odds[('M1', k)] = 0.5 + 2 * f[:, 1] * f[:, 2] * f[:, 3] - f[:, 3]            # the previous trial alone
    sessions = Sequences(('M1',) * 3, (0, 1, 2), tuple(features), tuple(np.zeros(200) for _ in range(3)), ('M1',),
                         ())
    assert synthetic.last_trial_r(sessions, odds) == pytest.approx(1.0, abs=1e-6)
    noise = {key: rng.normal(size=200) for key in odds}
    assert abs(synthetic.last_trial_r(sessions, noise)) < 0.25                  # about sqrt(7 / 600) by chance


def test_figures_by_true_model(_close):
    truth = pd.Series({'M1': 'BE', 'M2': 'SC'})
    gaps = synthetic.fit_gaps(_curves())
    ax = plots.plot_by_strength(gaps, truth, 'gap', ax=_ax())
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ['BE (n=1)', 'SC (n=1)'] and ax.get_xscale() == 'log'
    counts = pd.DataFrame([{'round': r, 'fold': 0, 'network': n, 'value': v, 'copy': c, 'latents': k + c,
                            'updates': 2 * k} for r in ('choose', 'score') for n in ('M1', 'M2', 'all')
                           for k, v in enumerate((1e-3, 1e-2)) for c in (0, 1)])
    ax = plots.plot_by_strength(counts, truth, 'latents', ax=_ax())
    np.testing.assert_allclose(ax.lines[-1].get_ydata(), [0.5, 1.5])          # SC's mean over its copies
    with pytest.raises(ValueError, match='no one-mouse networks'):
        plots.plot_by_strength(counts, truth, 'latents', fold=1, ax=_ax())
    ax = plots.plot_by_model(pd.Series({'M1': 0.8, 'M2': 0.3, 'M3': 0.5}), truth, label='r', ax=_ax())
    assert [t.get_text() for t in ax.get_xticklabels()] == ['BE\n(n=1)', 'SC\n(n=1)']    # M3: no true model
    trace = pd.DataFrame({'trial': np.arange(50), 'true': np.sin(np.arange(50) / 5)})
    trace['latent 0'] = -2 * trace['true'] + 0.1
    trace['latent 3'] = np.cos(np.arange(50) / 7)
    ax = plots.plot_tracking(trace, ax=_ax())
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels[0] == 'true model' and labels[1] == 'latent 0 (-), r = 1.00'
    np.testing.assert_allclose(ax.lines[1].get_ydata(), ax.lines[0].get_ydata())     # turned and z-scored
    with pytest.raises(ValueError, match="'true' column"):
        plots.plot_tracking(trace[['trial', 'true']], ax=_ax())
