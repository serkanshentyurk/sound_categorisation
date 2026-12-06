"""Reading the disRNNs' latents (``sound_categorisation.disrnn.latents``), the tables from the parameters: the
bottlenecks, each latent's signature, the graph, which signatures hold across copies and strengths, which latents
count, and the timescale of an update rule; and the figures drawn from such tables (``plotting.disrnn``, the noise-floor
plot with the networks), each one panel. No JAX: the networks run in ``tests/disrnn/test_latents.py``."""

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from sound_categorisation.disrnn import latents, score  # noqa: E402
from sound_categorisation.plotting import disrnn as plots  # noqa: E402
from sound_categorisation.plotting.noise_floor import plot_noise_floor  # noqa: E402
from sound_categorisation.settings import DISRNN_RULE_STIMULI  # noqa: E402

OPEN, SHUT = 0.05, 0.9


def _params(own, obs, between, choice, all_mice=False):
    """Parameters with the given sigmas (latent, update input (inputs x latents), latent into latent, choice)."""
    log = lambda a: np.log(np.asarray(a, dtype=float))                         # noqa: E731
    n = len(own)
    p = {'latent_log_sigmas': log(own), 'update_net_obs_log_sigmas': log(obs),
         'update_net_latent_log_sigmas': log(between)}
    if not all_mice:
        return {latents.ONE: {**p, 'choice_net_log_sigmas': log(choice)}}
    p.update({'choice_net_latent_log_sigmas': log(choice), 'subj_emb_global_log_sigmas': log([OPEN, SHUT]),
              'update_net_subj_log_sigmas': log(np.full((2, n), SHUT)), 'choice_net_subj_log_sigmas': log([OPEN, OPEN])})
    p['update_net_subj_log_sigmas'][0, 0] = np.log(OPEN)                       # dimension 0 into latent 0
    return {latents.ALL_MICE: p, f'{latents.ALL_MICE}/subject_embedding_weights': {'w': np.zeros((3, 2)),
                                                                                  'b': np.zeros(2)}}


def _three():
    """Latent 0 reads the previous choice and outcome and drives the choice; latent 1 reads the previous sound and
    latent 0, nothing reads it; latent 2 is shut."""
    obs = np.full((3, 3), SHUT)
    obs[1, 0] = obs[2, 0] = OPEN                                               # prev_choice, prev_outcome -> 0
    obs[0, 1] = OPEN                                                           # prev_stimulus -> 1
    between = np.full((3, 3), SHUT)
    between[0, 1] = OPEN                                                       # latent 0 -> latent 1
    between[2, 0] = OPEN                                                       # from the shut latent: ignored
    return [OPEN, 0.2, SHUT], obs, between, [OPEN, SHUT, OPEN]


def test_bottleneck_table():
    b = latents.bottleneck_table(_params(*_three()))
    assert list(b.columns) == list(latents.BOTTLENECK_COLUMNS)
    assert b['bottleneck'].value_counts().to_dict() == {'update_input': 9, 'update_latent': 6, 'latent': 3,
                                                         'choice': 3}
    row = b[(b['bottleneck'] == 'update_input') & (b['latent'] == 1) & (b['source'] == 'prev_stimulus')]
    assert row['sigma'].item() == pytest.approx(OPEN)
    every = latents.bottleneck_table(_params(*_three(), all_mice=True))
    assert set(every['bottleneck']) == set(latents.BOTTLENECKS)
    with pytest.raises(ValueError, match='3 inputs'):
        latents.bottleneck_table(_params(*_three()), inputs=('a', 'b'))
    with pytest.raises(KeyError, match="not a disRNN"):
        latents.bottleneck_table({'gru': {}})


def test_signatures_and_graph():
    b = latents.bottleneck_table(_params(*_three()))
    t = latents.latent_table(b).set_index('latent')
    assert t['open'].tolist() == [True, True, False]
    assert t.loc[0, 'signature'] == 'prev_choice+prev_outcome|-|choice'
    assert t.loc[1, 'signature'] == 'prev_stimulus|latents|-'
    assert t.loc[2, 'signature'] == ''
    edges = set(map(tuple, latents.graph_edges(b).to_numpy()))
    assert edges == {('prev_choice', 'latent 0'), ('prev_outcome', 'latent 0'), ('latent 0', 'latent 0'),
                     ('latent 0', 'choice'), ('prev_stimulus', 'latent 1'), ('latent 0', 'latent 1'),
                     ('latent 1', 'latent 1'), ('stimulus', 'choice')}
    every = latents.bottleneck_table(_params(*_three(), all_mice=True))
    assert latents.latent_table(every).set_index('latent').loc[0, 'signature'] == \
        'prev_choice+prev_outcome+subject|-|choice'
    assert {('subject', 'latent 0'), ('subject', 'choice')} <= set(map(tuple, latents.graph_edges(every).to_numpy()))


def _round_one(signatures_by_value_copy):
    rows = []
    for (value, copy), signatures in signatures_by_value_copy.items():
        for j, s in enumerate(signatures + [''] * (3 - len(signatures))):
            rows.append({'fold': 0, 'network': 'M1', 'value': value, 'copy': copy, 'latent': j, 'sigma': 0.1 * j,
                         'open': bool(s), 'signature': s})
    return pd.DataFrame(rows)


def test_which_latents_hold_and_count():
    a, b = 'prev_choice|-|choice', 'prev_stimulus|-|-'
    one = _round_one({(1e-3, 0): [a, a, b], (1e-3, 1): [a, a], (1e-2, 0): [a, a, b], (1e-2, 1): [a, b],
                      (1e-1, 0): [a, a, b], (1e-1, 1): [a, a, b]})
    chosen = pd.DataFrame([{'fold': 0, 'network': 'M1', 'kind': 'disrnn', 'rule': 'own', 'value': 1e-2},
                           {'fold': 0, 'network': 'M1', 'kind': 'gru', 'rule': 'own', 'value': 4}])
    held = latents.held_signatures(one, chosen, (1e-3, 1e-2, 1e-1)).set_index('signature')
    assert list(held.columns[:3]) == ['fold', 'network', 'value']
    assert held.loc[a, ['lower', 'chosen', 'higher', 'held']].tolist() == [2, 1, 2, 1]
    assert held.loc[b, ['lower', 'chosen', 'higher', 'held']].tolist() == [0, 1, 1, 1]   # neighbours not required
    edge = latents.held_signatures(one, chosen.assign(value=1e-1), (1e-3, 1e-2, 1e-1)).set_index('signature')
    assert np.isnan(edge.loc[a, 'higher']) and edge.loc[a, 'held'] == 2
    with pytest.raises(ValueError, match='not one of'):
        latents.held_signatures(one, chosen.assign(value=5e-2), (1e-3, 1e-2, 1e-1))

    two = pd.DataFrame([{'task': 7, 'fold': 0, 'network': 'M1', 'value': 1e-2, 'latent': j, 'sigma': s,
                         'open': True, 'signature': sig}
                        for j, (s, sig) in enumerate(((0.2, a), (0.05, a), (0.1, b)))])
    counted = latents.count_latents(two, held.reset_index())
    assert counted.tolist() == [False, True, True]                            # a once, the most open; b once


def test_timescale_and_previous_trials():
    values = np.linspace(-1, 1, 25)
    for r in (0.2, 0.5, 0.9):
        retention, scale = latents.timescale(values, (r - 1) * values + 0.3, -0.5, 0.5)
        assert retention == pytest.approx(r) and scale == pytest.approx(-1 / np.log(r))
    assert latents.timescale(values, 0.1 * values, -1, 1)[1] == np.inf
    assert latents.timescale(values, -1.5 * values, -1, 1)[1] == 0.0
    before = latents.previous_trials()
    assert before.shape == (2 * len(DISRNN_RULE_STIMULI), 3)
    assert all((o > 0) == ((c > 0) == (s > 0)) for s, c, o in before)


# ── the figures ──────────────────────────────────────────────────────────────

@pytest.fixture
def _close():
    yield
    plt.close('all')


def _ax():
    return plt.subplots()[1]


def _curves():
    rows = []
    for kind, values in (('disrnn', (1e-3, 1e-2, 1e-1)), ('gru', (2, 4))):
        for v in values:
            for c in (0, 1):
                for s in (10, 20):
                    rows.append({'fold': 0, 'network': 'M1', 'kind': kind, 'value': v, 'copy': c, 'step': s,
                                 'held_back': -0.6 + 0.01 * s / 10 - 0.02 * c, 'n_trials': 50})
    return pd.DataFrame(rows)


def test_sweep_and_open_counts(_close):
    chosen = pd.DataFrame([{'fold': 0, 'network': 'M1', 'kind': 'disrnn', 'rule': r, 'value': v}
                           for r, v in (('own', 1e-2), ('common', 1e-1))])
    ax = plots.plot_sweep(_curves(), chosen, 'M1', ax=_ax())
    assert ax.get_xscale() == 'log' and len(ax.lines) >= 2 + 2 + 2               # mean, copies, GRU sizes, chosen
    assert ax.get_xlim()[1] > 1e-1                                               # room beyond the last strength
    with pytest.raises(ValueError, match='no round-1 curves'):
        plots.plot_sweep(_curves(), chosen, 'M2', ax=_ax())
    b = latents.bottleneck_table(_params(*_three()))
    table = pd.concat([b.assign(round='choose', fold=0, network='M1', value=v, copy=c)
                       for v in (1e-3, 1e-2) for c in (0, 1)], ignore_index=True)
    counts = latents.open_counts(table)
    assert list(counts.columns) == ['round', 'fold', 'network', 'value', 'copy', 'latents', 'updates']
    assert (counts['latents'] == 2).all() and (counts['updates'] == 4).all()     # L0: choice, outcome; L1: sound, L0
    ax = plots.plot_open_counts(counts, 'M1', chosen=chosen, ax=_ax())
    np.testing.assert_allclose(ax.lines[1].get_ydata(), [2, 2])                  # the mean: two open latents
    ax = plots.plot_open_counts(counts, 'M1', what='updates', ax=_ax())
    np.testing.assert_allclose(ax.lines[1].get_ydata(), [4, 4])
    with pytest.raises(ValueError, match="'latents' or 'updates'"):
        plots.plot_open_counts(counts, 'M1', what='sigma', ax=_ax())
    one = latents.open_counts(b)                                                 # no id columns: one network
    assert one[['latents', 'updates']].values.tolist() == [[2, 4]]


def test_one_network(_close):
    b = latents.bottleneck_table(_params(*_three(), all_mice=True))
    ax = plots.plot_bottlenecks(b, ax=_ax())
    assert [t.get_text() for t in ax.get_yticklabels()] == ['L0', 'L1', 'L2']     # most open first
    assert 'mouse' in [t.get_text() for t in ax.get_xticklabels()]
    ax = plots.plot_graph(latents.graph_edges(b), ax=_ax())
    labels = {t.get_text() for t in ax.texts}
    assert {'sound', 'prev. choice', 'mouse', 'L0', 'L1', 'choice'} <= labels and 'L2' not in labels


def test_rules(_close):
    grid = np.linspace(-1, 1, 5)
    rules = pd.DataFrame([{'animal': 'M1', 'latent': 0, 'prev_stimulus': s, 'prev_choice': c, 'prev_outcome': 1.0,
                           'state': v, 'delta': -0.5 * v + 0.1 * c} for s in (-0.5, 0.5) for c in (-1, 1)
                          for v in grid])
    ax = plots.plot_update_rule(rules, 0, 'M1', ax=_ax())
    assert len(ax.lines) == 4 + 1 and {line.get_linestyle() for line in ax.lines[:4]} == {'-', '--'}
    choice = pd.DataFrame([{'animal': 'M1', 'latent': 0, 'sound': s, 'state': v, 'logit': 2 * v + 3 * s}
                           for s in (-0.5, 0.0, 0.5) for v in grid])
    ax = plots.plot_choice_rule(choice, 0, 'M1', ax=_ax())
    assert len(ax.lines) == 3 and all(0 <= y <= 1 for line in ax.lines for y in line.get_ydata())
    with pytest.raises(ValueError, match='no update rule'):
        plots.plot_update_rule(rules, 1, 'M1', ax=_ax())


def test_scores_by_mouse(_close):
    rows = []
    for animal, f in (('M1', 0.02), ('M2', 0.01)):
        rows += [(animal, 'floor', 'um_error', f), (animal, 'no history', 'likelihood', 0.6),
                 (animal, 'disrnn own', 'likelihood', 0.62), (animal, 'gru all', 'likelihood', 0.63),
                 (animal, 'no history', 'over_floor', 1.2), (animal, 'BE (SBI pooled)', 'over_floor', 1.0),
                 (animal, 'disrnn own', 'over_floor', 1.05)]
    summary = pd.DataFrame(rows, columns=list(score.SUMMARY_COLUMNS))
    ax = plots.plot_likelihoods(summary, ax=_ax())
    assert len(ax.lines) == 3
    ax = plot_noise_floor(score.floor_view(summary), models=['no_history', 'BE', 'disrnn own'], ax=_ax())
    assert len(ax.lines) == 1 + 3                                                # the floor, three models
    with pytest.raises(ValueError, match='no style'):
        plot_noise_floor(score.floor_view(summary), models=['LSTM'], ax=_ax())
