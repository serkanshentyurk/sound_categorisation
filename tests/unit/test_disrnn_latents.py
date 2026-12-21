"""Reading the disRNNs' latents (``sound_categorisation.disrnn.latents``), the tables from the parameters: the
bottlenecks, each latent's signature, the sigmas of what feeds it, the graph, the strengths read, the timescale of an
update rule, the orientation of a latent and its update-rule split; and the figures drawn from such tables
(``plotting.disrnn``, the noise-floor plot with the networks), each one panel. No JAX: the networks run in
``tests/disrnn/test_latents.py``."""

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


def test_graph_partly_open_links(_close):
    own, obs, between, choice = _three()
    obs[0, 0] = 0.39                                                          # prev_stimulus -> 0: partly open
    b = latents.bottleneck_table(_params(own, obs, between, choice))
    strict = latents.graph_edges(b)
    assert 'open' not in strict
    edges = latents.graph_edges(b, partly=plots.SHOWN_SIGMA)
    marked = dict(zip(zip(edges['source'], edges['target']), edges['open']))
    assert marked.pop(('prev_stimulus', 'latent 0')) is False                  # drawn, as partly open
    assert set(marked) == set(map(tuple, strict.to_numpy())) and all(marked.values())
    assert ('latent 2', 'latent 0') not in marked                              # the shut latent stays out
    every = latents.bottleneck_table(_params(own, obs, between, choice, all_mice=True))
    into_1 = (every['bottleneck'] == 'update_subject') & (every['latent'] == 1) & (every['source'] == 'subject 0')
    every.loc[into_1, 'sigma'] = 0.5
    e = latents.graph_edges(every, partly=plots.SHOWN_SIGMA)
    assert not e.loc[(e['source'] == 'subject') & (e['target'] == 'latent 1'), 'open'].item()
    assert e.loc[(e['source'] == 'subject') & (e['target'] == 'latent 0'), 'open'].item()
    with pytest.raises(ValueError, match='above the threshold'):
        latents.graph_edges(b, partly=0.2)
    ax = plots.plot_graph(edges, ax=_ax())
    styles = [a.arrow_patch.get_linestyle() for a in ax.texts if getattr(a, 'arrow_patch', None) is not None]
    assert styles.count(':') == 1 and styles.count('--') == 1                  # the partly open link, the sound


def test_graph_links_between_their_boxes(_close):
    """Fig. 4.8 E draws three graphs across the page with small box text: every link must still run from the edge of
    its source's box to the edge of its target's (no point of it under either), under the boxes. The network is the
    real one at the chosen strength: one latent, the previous choice partly open into it (a level link from the
    widest box)."""
    obs = np.full((3, 3), SHUT)
    obs[1, 0] = 0.45                                                          # prev_choice -> 0: partly open
    b = latents.bottleneck_table(_params([OPEN, SHUT, SHUT], obs, np.full((3, 3), SHUT), [0.25, SHUT, SHUT],
                                         all_mice=True))
    edges = latents.graph_edges(b, partly=plots.SHOWN_SIGMA)
    assert {('prev_choice', 'latent 0'), ('latent 0', 'choice')} <= set(zip(edges['source'], edges['target']))
    fig, ax = plt.subplots(figsize=(1.6, 1.1))
    plots.plot_graph(edges, ax=ax)
    labels = {t.get_position(): t for t in ax.texts if t.get_bbox_patch() is not None}
    for label in labels.values():
        label.set_fontsize(5.5)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    links = [a for a in ax.texts if getattr(a, 'arrow_patch', None) is not None and a.xyann in labels
             and a.xy in labels]                                              # the loops start and end elsewhere
    assert len(links) == (edges['source'] != edges['target']).sum()
    hidden = []
    for link in links:
        points = link.arrow_patch.get_transform().transform_path(link.arrow_patch.get_path()).vertices
        assert np.hypot(*np.ptp(points, axis=0)) > 2 * fig.dpi / 72              # at least 2 pt long
        for end in (link.xyann, link.xy):
            box = labels[end].get_bbox_patch().get_window_extent(renderer)
            if ((points[:, 0] > box.x0 + 1) & (points[:, 0] < box.x1 - 1) & (points[:, 1] > box.y0 + 1)
                    & (points[:, 1] < box.y1 - 1)).any():
                hidden.append(f'{labels[link.xyann].get_text()} -> {labels[link.xy].get_text()}')
    assert not hidden
    assert max(link.get_zorder() for link in links) < min(label.get_zorder() for label in labels.values())


def test_sweep_marks_and_titles(_close):
    curves = pd.concat([_curves(), _curves().assign(network='all')], ignore_index=True)
    chosen = pd.DataFrame([{'network': 'all', 'fold': 0, 'kind': 'disrnn', 'rule': 'own', 'value': 1e-3},
                           {'network': 'M1', 'fold': 0, 'kind': 'disrnn', 'rule': 'own', 'value': 1e-3},
                           {'network': 'M1', 'fold': 0, 'kind': 'disrnn', 'rule': 'common', 'value': 1e-2}])
    ax = plots.plot_sweep(curves, chosen, 'all', ax=_ax())
    labels = ax.get_legend_handles_labels()[1]
    assert 'chosen' in labels and 'chosen, own' not in labels and ax.get_title() == 'all mice, fold 0'
    ax = plots.plot_sweep(curves, chosen, 'M1', ax=_ax())
    assert {'chosen, own', 'chosen, common'} <= set(ax.get_legend_handles_labels()[1])


def test_noise_floor_in_a_given_order(_close):
    ratios = pd.DataFrame({'animal': ['a', 'b', 'c'], 'floor': [3.0, 1.0, 2.0], 'BE': [1.0, 1.1, 1.2],
                           'SC': [1.0, 1.1, 1.2], 'no_history': [1.2, 1.3, 1.4], 'true_model': np.nan})
    labels = lambda ax: [t.get_text() for t in ax.get_xticklabels()]          # noqa: E731
    assert labels(plot_noise_floor(ratios, models=['BE', 'SC'], ax=_ax())) == ['b', 'c', 'a']   # by floor
    ax = plot_noise_floor(ratios, models=['BE', 'SC'], order=['a', 'b'], legend=False, ax=_ax())
    assert labels(ax) == ['a', 'b', 'c'] and ax.get_legend() is None          # c after them


def test_input_table():
    b = latents.bottleneck_table(_params(*_three()))
    t = latents.input_table(b).set_index('latent')
    assert list(latents.input_table(b).columns) == list(latents.INPUT_COLUMNS)
    assert t.index.tolist() == [0, 1]                                          # the open latents only
    assert t.loc[0, ['own', 'prev_stimulus', 'prev_choice', 'prev_outcome', 'to_choice']].tolist() == \
        pytest.approx([OPEN, SHUT, OPEN, OPEN, OPEN])
    assert t.loc[0, 'latents'] == pytest.approx(SHUT)                          # from latent 1 (open), shut
    assert t.loc[1, 'latents'] == pytest.approx(OPEN) and np.isnan(t.loc[0, 'mouse'])   # one mouse: no subject
    every = latents.bottleneck_table(_params(*_three(), all_mice=True)).assign(task=7, copy=2)
    t = latents.input_table(every)
    assert list(t.columns[:2]) == ['task', 'copy'] and set(t['task']) == {7}  # the networks' id columns kept
    assert t.set_index('latent')['mouse'].tolist() == pytest.approx([OPEN, SHUT])


def test_strengths_below():
    chosen = pd.DataFrame([{'fold': 0, 'network': 'all', 'kind': 'disrnn', 'rule': 'own', 'value': 1e-2},
                           {'fold': 1, 'network': 'all', 'kind': 'disrnn', 'rule': 'own', 'value': 1e-3},
                           {'fold': 0, 'network': 'all', 'kind': 'gru', 'rule': 'own', 'value': 4},
                           {'fold': 0, 'network': 'M1', 'kind': 'disrnn', 'rule': 'own', 'value': 1e-1}])
    grid = (1e-1, 1e-3, 1e-2, 1e-4)
    assert latents.strengths_below(chosen, grid, 'all') == {0: [1e-2, 1e-3, 1e-4], 1: [1e-3, 1e-4]}
    assert latents.strengths_below(chosen, grid, 'all', below=0) == {0: [1e-2], 1: [1e-3]}
    with pytest.raises(ValueError, match='not one of'):
        latents.strengths_below(chosen.assign(value=5e-2), grid, 'all')


def _rules(change, weight):
    """A latent's update rule from ``change(value, sound, choice)`` at each previous trial, and its readouts (10-90 %
    range -1 to 1, the given choice weight), for one network (task 3) and mouse."""
    values = np.linspace(-1, 1, 5)
    rules = pd.DataFrame([{'animal': 'M1', 'latent': 0, 'prev_stimulus': s, 'prev_choice': c, 'prev_outcome': o,
                           'state': v, 'delta': change(v, s, c), 'round': 'score', 'task': 3}
                          for s, c, o in latents.previous_trials() for v in values])
    readouts = pd.DataFrame([{'animal': 'M1', 'latent': 0, 'p10': -1.0, 'p50': 0.0, 'p90': 1.0, 'retention': 0.5,
                              'timescale': 1.4, 'choice_weight': weight, 'round': 'score', 'task': 3}])
    return rules, readouts


def test_orient_and_split():
    rules, readouts = _rules(lambda v, s, c: -0.5 * v - 0.1 * c, weight=-2.0)    # down after B, and down = more B
    assert latents.orientation(readouts)['sign'].tolist() == [-1.0]
    up = latents.orient(rules, readouts)
    assert list(up.columns) == list(rules.columns)
    assert up['state'].tolist() == pytest.approx((-rules['state']).tolist())
    assert up['delta'].tolist() == pytest.approx((-rules['delta']).tolist())
    signed = latents.orient(readouts, readouts).iloc[0]
    assert (signed['choice_weight'], signed['p10'], signed['p90']) == (2.0, -1.0, 1.0)
    split = latents.rule_split(up, latents.orient(readouts, readouts))
    assert list(split.columns) == ['round', 'task', *latents.SPLIT_COLUMNS]
    row = split.iloc[0]                                                          # a trace of the choices, up after B
    assert (row['choice'], row['category'], row['outcome'], row['category_share']) == \
        pytest.approx((0.05, 0.0, 0.0, 0.0))
    rules, readouts = _rules(lambda v, s, c: 0.2 * np.sign(s) - 0.5 * v, weight=1.0)  # a trace of the category
    row = latents.rule_split(latents.orient(rules, readouts), readouts).iloc[0]
    assert (row['choice'], row['category'], row['category_share']) == pytest.approx((0.0, 0.1, 1.0))
    with pytest.raises(ValueError, match='no readouts'):
        latents.orient(rules.assign(latent=1), readouts)
    with pytest.raises(ValueError, match='no readouts'):
        latents.rule_split(rules, readouts.assign(animal='M2'))
    flat = readouts.assign(p10=0.0, p90=0.0)                      # a latent with no range on the mouse's trials
    row = latents.rule_split(rules, flat).iloc[0]
    assert np.isnan([row['choice'], row['category'], row['outcome'], row['category_share']]).all()


def test_slow_and_the_median_of_no_values():
    assert latents.slow([0.5, 0.94, 0.95, 1.2, np.nan]).tolist() == [False, False, True, True, False]
    assert latents._nanmedian([np.nan, np.nan]) != latents._nanmedian([np.nan, np.nan])    # NaN, no warning
    assert latents._nanmedian([1.0, np.nan, np.inf]) == np.inf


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


def test_n_open_and_orient_trace():
    b = latents.bottleneck_table(_params(*_three()))
    assert latents.n_open(b) == 2                                                 # latents 0 and 1; 2 is shut
    assert latents.n_open(b, threshold=0.1) == 1
    _, readouts = _rules(lambda v, s, c: -0.5 * v, weight=-2.0)                    # latent 0 of task 3: flipped
    trace = pd.DataFrame({'trial': [0, 1], 'stimulus': [-0.5, 0.5], 'latent 0': [0.3, -0.2], 'latent 1': [1.0, 2.0]})
    up = latents.orient_trace(trace, readouts, 'score', 3)
    assert list(up.columns) == list(trace.columns)
    assert up['latent 0'].tolist() == [-0.3, 0.2] and up['latent 1'].tolist() == [1.0, 2.0]   # no readouts: kept
    assert latents.orient_trace(trace, readouts, 'score', 4).equals(trace)        # another network: kept
    assert trace['latent 0'].tolist() == [0.3, -0.2]                              # the input is left alone


def test_bottlenecks_open_only(_close):
    _, obs, between, choice = _three()
    b = latents.bottleneck_table(_params([0.2, OPEN, SHUT], obs, between, choice, all_mice=True))
    ax = plots.plot_bottlenecks(b, open_only=True, colourbar=False, ax=_ax())
    assert [t.get_text() for t in ax.get_yticklabels()] == ['L1', 'L0']          # open only, most open first
    columns = [t.get_text() for t in ax.get_xticklabels()]
    assert columns[-4:] == ['L0', 'L1', 'L2', 'choice']                           # every latent, in index order
    assert ax.images[0].get_array().shape == (2, len(columns)) and len(ax.figure.axes) == 1   # no colour bar
    every = plots.plot_bottlenecks(b, ax=_ax())
    assert [t.get_text() for t in every.get_yticklabels()] == ['L1', 'L0', 'L2']  # the default: every latent
    shut = latents.bottleneck_table(_params([SHUT] * 3, obs, between, choice))
    with pytest.raises(ValueError, match='no open latent'):
        plots.plot_bottlenecks(shut, open_only=True, ax=_ax())


def test_rules(_close):
    rules, readouts = _rules(lambda v, s, c: -0.5 * v + 0.1 * c, weight=1.0)
    copies = pd.concat([rules, rules.assign(task=4, delta=rules['delta'] * 0.9)], ignore_index=True)
    ax = plots.plot_update_rule(copies, 'M1', choice=1, outcome=1, ax=_ax())
    sounds = [s for s in DISRNN_RULE_STIMULI if s > 0]                           # B, correct: the B sounds
    assert len(ax.lines) == 2 * len(sounds) + 1                                  # each sound in each copy, identity
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [f'{s:+.2f}' for s in sounds]
    curve = ax.lines[0]
    assert curve.get_ydata() == pytest.approx(curve.get_xdata() - 0.5 * curve.get_xdata() + 0.1)   # after = before + change
    assert ax.get_title() == 'M1: after B, correct'
    ax = plots.plot_update_rule(rules, 'M1', choice=-1, outcome=-1, ax=_ax())    # A, error: the B sounds again
    assert len(ax.lines) == len(sounds) + 1
    choice = pd.DataFrame([{'animal': 'M1', 'latent': 0, 'sound': s, 'state': v, 'logit': 2 * v + 3 * s}
                           for s in (-0.5, 0.0, 0.5) for v in np.linspace(-1, 1, 5)])
    ax = plots.plot_choice_rule(choice, 0, 'M1', ax=_ax())
    assert len(ax.lines) == 3 and all(0 <= y <= 1 for line in ax.lines for y in line.get_ydata())
    with pytest.raises(ValueError, match='no update rule'):
        plots.plot_update_rule(rules, 'M2', choice=1, outcome=1, ax=_ax())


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
