"""
disRNN and the GRU (thesis analysis 5): the sweep, the bottlenecks and graph of a network, and its latents' update
and choice rules; for the synthetic check, the same by true model and the latents against the true model. Draw-only,
one panel each, from the run's tables (no JAX):

    <split>/curves.csv       sc-disrnn-choose      plot_sweep; plot_by_strength on disrnn.synthetic.fit_gaps
    <split>/chosen.csv       sc-disrnn-choose      plot_sweep, plot_open_counts
    <split>/summary.csv      sc-disrnn-score       plot_likelihoods (the error over the floor: noise_floor's
                                                   plot_noise_floor on disrnn.score.floor_view)
    <split>/matrices.csv     sc-disrnn-score       cv.plot_update_matrix on disrnn.score.matrix
    <split>/after_errors.csv sc-disrnn-score       plot_towards_choice on disrnn.score.towards_by_mouse
    <split>/matrices_post_error.csv                plot_after_error_matrix on disrnn.score.cohort_matrix
    <split>/latents/*.csv    sc-disrnn-latents     plot_open_counts and plot_by_strength on latents.open_counts,
                                                   plot_bottlenecks, plot_graph, plot_update_rule, plot_choice_rule
    disrnn.synthetic         notebook 15           plot_tracking (session_trace), plot_by_model (tracking_table)
    disrnn.latents           figures/ (Fig 5.3)    plot_latent_session (latent_trace: a network's latents over one of
                                                   a mouse's sessions)

    plot_sweep(curves, chosen, 'SS02')
    oriented = latents.orient(rules, readouts)                     # disrnn.latents: copies signed alike
    plot_update_rule(oriented[(oriented['task'] == 7) & (oriented['latent'] == 2)], 'SS02', choice=1, outcome=-1)
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cm
from matplotlib.artist import Artist
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from sound_categorisation.disrnn.choose import likelihood_at_step
from sound_categorisation.disrnn.sweep import ALL
from sound_categorisation.plotting.noise_floor import STYLE
from sound_categorisation.settings import DISRNN_OPEN_SIGMA as OPEN_SIGMA
from sound_categorisation.settings import DISRNN_RULE_STIMULI

__all__ = ['plot_sweep', 'plot_open_counts', 'plot_bottlenecks', 'plot_graph', 'plot_update_rule',
           'plot_choice_rule', 'plot_likelihoods', 'plot_by_strength', 'plot_by_model', 'plot_tracking',
           'plot_towards_choice', 'plot_after_error_matrix', 'plot_latent_session', 'sound_handles']

DISRNN_COLOUR, GRU_COLOUR = STYLE['disrnn own']['color'], STYLE['gru own']['color']
NODE_NAMES = {'stimulus': 'sound', 'prev_stimulus': 'prev. sound', 'prev_choice': 'prev. choice',
              'prev_outcome': 'prev. outcome', 'subject': 'mouse', 'choice': 'choice'}
INPUT_ORDER = ('stimulus', 'prev_stimulus', 'prev_choice', 'prev_outcome', 'subject')
SOUNDS = cm.coolwarm
SHOWN_SIGMA = 0.9                       # plot_bottlenecks writes the value of every cell below this
BOTTLENECK_CMAP = plt.get_cmap('Greys_r').with_extremes(bad='w')        # bad (no bottleneck): white, hatched
COUNT_LABELS = {'latents': f'open latents (sigma < {OPEN_SIGMA})',
                'updates': f'open update bottlenecks (sigma < {OPEN_SIGMA})',
                'gap': 'likelihood per trial, disRNN - best GRU'}


def _strength_margins(ax, values):
    """Room on the log axis beyond the grid's ends, so a mark at the first or last strength is not on the frame."""
    values = np.asarray([v for v in values if v > 0], dtype=float)
    if values.size:
        ax.set_xlim(values.min() / 2, values.max() * 2)


def _network_title(network: str) -> str:
    return 'all mice' if network == ALL else network


def _mark_chosen(ax, picks: pd.DataFrame, network: str):
    """The chosen strengths (``chosen.csv`` rows of one network and fold) as vertical lines: a mouse's ``own``
    (solid) and ``common`` (dotted) picks, labelled so; the all-mice network's one pick, labelled 'chosen'."""
    for rule, ls in (('own', '-'), ('common', ':')):
        for value in picks.loc[picks['rule'] == rule, 'value']:
            ax.axvline(value, color='k', ls=ls, lw=0.8, label='chosen' if network == ALL else f'chosen, {rule}')


def plot_sweep(curves: pd.DataFrame, chosen: pd.DataFrame, network: str, *, fold: int = 0, ax=None):
    """Round 1 for one network and fold: the held-back likelihood per trial against the bottleneck strength, each
    copy a point at the end of training and their mean a line, the chosen strengths marked (``own``, and for a
    mouse ``common``); each GRU size a dashed line (its copies' mean at its best step), as ``choose`` takes them.
    Returns the axes."""
    ax = ax if ax is not None else plt.gca()
    d = curves[(curves['network'] == network) & (curves['fold'] == fold)]
    if d.empty:
        raise ValueError(f'no round-1 curves for {network}, fold {fold}')
    taken = likelihood_at_step(d)
    dis = taken[taken['kind'] == 'disrnn']
    if not dis.empty:
        mean = dis.groupby('value')['likelihood'].mean()
        ax.plot(mean.index, mean.values, '-', color=DISRNN_COLOUR, lw=1.2, label='disRNN')
        ax.plot(dis['value'], dis['likelihood'], 'o', color=DISRNN_COLOUR, ms=3, alpha=0.6)
        ax.set_xscale('log')
        _strength_margins(ax, dis['value'])
    gru = taken[taken['kind'] == 'gru'].groupby('value')['likelihood'].mean()
    for k, (size, value) in enumerate(gru.items()):
        ax.axhline(value, color=GRU_COLOUR, ls='--', lw=0.8, alpha=0.4 + 0.6 * (k + 1) / len(gru),
                   label=f'GRU {int(size)}')
    picks = chosen[(chosen['network'] == network) & (chosen['fold'] == fold) & (chosen['kind'] == 'disrnn')]
    _mark_chosen(ax, picks, network)
    ax.set_xlabel('bottleneck strength')
    ax.set_ylabel('held-back likelihood per trial')
    ax.set_title(f'{_network_title(network)}, fold {fold}', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=7)
    return ax


def plot_open_counts(counts: pd.DataFrame, network: str, *, what: str = 'latents', fold: int = 0,
                     chosen: pd.DataFrame | None = None, ax=None):
    """Round 1 for one network and fold (each strength at the end of training): the number of open latents (``what``
    = 'latents') or open update bottlenecks ('updates') against the bottleneck strength, each copy a point (spread a
    little), their mean a line; the chosen strengths marked when ``chosen`` is given. ``counts``:
    ``latents.open_counts`` of ``bottlenecks.csv``. Returns the axes."""
    if what not in ('latents', 'updates'):
        raise ValueError(f"what is 'latents' or 'updates', not {what!r}")
    ax = ax if ax is not None else plt.gca()
    d = counts[(counts['round'] == 'choose') & (counts['network'] == network) & (counts['fold'] == fold)]
    if d.empty:
        raise ValueError(f'no round-1 counts for {network}, fold {fold}')
    copies = sorted(d['copy'].unique())
    spread = {c: 1.0 + 0.06 * (i - (len(copies) - 1) / 2) for i, c in enumerate(copies)}
    ax.plot(d['value'] * d['copy'].map(spread), d[what], 'o', color=DISRNN_COLOUR, ms=3, alpha=0.6)
    mean = d.groupby('value')[what].mean()
    ax.plot(mean.index, mean.values, '-', color=DISRNN_COLOUR, lw=1.2)
    if chosen is not None:
        picks = chosen[(chosen['network'] == network) & (chosen['fold'] == fold) & (chosen['kind'] == 'disrnn')]
        _mark_chosen(ax, picks, network)
        if not picks.empty:
            ax.legend(frameon=False, fontsize=7)
    ax.set_xscale('log')
    _strength_margins(ax, d['value'])
    ax.set_xlabel('bottleneck strength')
    ax.set_ylabel(COUNT_LABELS[what])
    ax.set_title(f'{_network_title(network)}, fold {fold}', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    return ax


def _latent_order(rows: pd.DataFrame) -> list:
    own = rows[rows['bottleneck'] == 'latent'].sort_values('sigma')
    return [int(j) for j in own['latent']]


def plot_bottlenecks(bottlenecks: pd.DataFrame, *, open_only: bool = False, colourbar: bool = True, ax=None):
    """One network's bottlenecks (``bottlenecks.csv`` rows of one task): a row per latent, most open first; columns
    the latent's own, each input into its update network, the mouse (all-mice network), each other latent into it,
    and the choice network reading it. Colour: sigma (dark = open; hatched where there is no bottleneck, a latent into
    itself); every cell below 0.9 carries its value (without the leading 0), so a bottleneck partly open (0.3 to
    0.9, closed by the 0.3 threshold) shows as such. ``open_only=True`` keeps only the open latents' rows (own sigma
    below 0.3) and gives every latent a column in index order, so that networks of one size share their columns
    (draw them one under another); it raises ValueError where no latent is open. ``colourbar=False`` leaves the
    colour bar to the caller (the image is ``ax.images[0]``). Returns the axes."""
    ax = ax if ax is not None else plt.gca()
    b = bottlenecks
    order = _latent_order(b)
    rows, others = order, order
    if open_only:
        own = b[b['bottleneck'] == 'latent'].set_index('latent')['sigma']
        rows, others = [j for j in order if own[j] < OPEN_SIGMA], sorted(order)
        if not rows:
            raise ValueError(f'no open latent (sigma < {OPEN_SIGMA}): nothing to draw with open_only')
    inputs = [s for s in INPUT_ORDER if s in set(b.loc[b['bottleneck'] == 'update_input', 'source'])]
    columns = (['own'] + [NODE_NAMES.get(s, s) for s in inputs]
               + (['mouse'] if (b['bottleneck'] == 'update_subject').any() else [])
               + [f'L{j}' for j in others] + ['choice'])
    grid = np.full((len(rows), len(columns)), np.nan)
    for r, j in enumerate(rows):
        here = b[b['latent'] == j]
        grid[r, 0] = here.loc[here['bottleneck'] == 'latent', 'sigma'].iloc[0]
        for c, s in enumerate(inputs, start=1):
            grid[r, c] = here.loc[(here['bottleneck'] == 'update_input') & (here['source'] == s), 'sigma'].iloc[0]
        c = 1 + len(inputs)
        if 'mouse' in columns:
            grid[r, c] = here.loc[here['bottleneck'] == 'update_subject', 'sigma'].min()
            c += 1
        for k, i in enumerate(others):
            if i != j:
                grid[r, c + k] = here.loc[(here['bottleneck'] == 'update_latent')
                                          & (here['source'] == f'latent {i}'), 'sigma'].iloc[0]
        grid[r, -1] = here.loc[here['bottleneck'] == 'choice', 'sigma'].iloc[0]
    image = ax.imshow(np.clip(grid, 0, 1), cmap=BOTTLENECK_CMAP, vmin=0, vmax=1, aspect='auto',
                      interpolation='nearest')
    for (r, c), v in np.ndenumerate(grid):
        if not np.isfinite(v):
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, hatch='////', edgecolor='0.7', lw=0))
        elif v < SHOWN_SIGMA:
            ax.text(c, r, f'{v:.2f}'.lstrip('0'), ha='center', va='center', fontsize=6, color='w' if v < 0.5 else 'k')
    ax.set_xticks(range(len(columns)))
    ax.set_xticklabels(columns, rotation=60, ha='right', fontsize=7)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f'L{j}' for j in rows], fontsize=7)
    ax.set_xlabel('bottleneck into (columns) the latent (rows)', fontsize=7)
    if colourbar:
        plt.colorbar(image, ax=ax, fraction=0.04, label='sigma (clipped at 1)')
    return ax


def _node_name(node: str) -> str:
    return f'L{node.split()[-1]}' if node.startswith('latent ') else NODE_NAMES.get(node, node)


class _PlaceBoxes(Artist):
    """Drawn first (zorder 1): places a graph's label boxes for this draw (``Text.update_bbox_position_size``, as each
    label's own draw does later), so that the links, drawn next and under the boxes, are cut at the boxes' edges."""

    def __init__(self, labels):
        super().__init__()
        self._labels = labels
        self.set_zorder(1)
        self.set_in_layout(False)

    def draw(self, renderer):
        if self.get_visible():
            for label in self._labels:
                label.update_bbox_position_size(renderer)


def plot_graph(edges: pd.DataFrame, *, ax=None):
    """One network's bottleneck graph (``edges.csv`` rows of one task, or ``latents.graph_edges``): the inputs on the
    left, the open latents in the middle (a loop marks a latent that keeps its own value), the choice on the right.
    The sound reaches the choice directly, without a bottleneck (dashed, over the top). Where ``edges`` has ``open``
    (``graph_edges(..., partly=...)``), a bottleneck only partly open is dotted. A link runs from the edge of its
    source's box to the edge of its target's, under any other box it crosses: a narrow panel or larger box text
    shortens it but does not hide it. Returns the axes."""
    ax = ax if ax is not None else plt.gca()
    nodes = set(edges['source']) | set(edges['target'])
    inputs = [n for n in INPUT_ORDER if n in nodes]
    latents = sorted((n for n in nodes if n.startswith('latent ')), key=lambda n: int(n.split()[-1]))
    place = {n: (0.0, y) for n, y in zip(inputs, np.linspace(1, 0, len(inputs)) if len(inputs) > 1 else [0.5])}
    place.update({n: (1.0, y) for n, y in zip(latents, np.linspace(1, 0, len(latents))
                                                if len(latents) > 1 else [0.5])})
    place['choice'] = (2.0, 0.5)
    labels = {}
    for node, (x, y) in place.items():
        if node in nodes:
            colour = DISRNN_COLOUR if node.startswith('latent ') else ('0.85' if node != 'choice' else '0.6')
            labels[node] = ax.text(x, y, _node_name(node), ha='center', va='center', fontsize=8, zorder=3,
                                   bbox=dict(boxstyle='round,pad=0.3', fc=colour, ec='none'))
    ax.add_artist(_PlaceBoxes(list(labels.values())))
    is_open = edges['open'] if 'open' in edges else pd.Series(True, index=edges.index)
    for source, target, full in zip(edges['source'], edges['target'], is_open):
        if source == target:
            x, y = place[source]
            ax.annotate('', xy=(x + 0.07, y + 0.07), xytext=(x - 0.07, y + 0.07), zorder=2,
                        arrowprops=dict(arrowstyle='->', color='0.4', lw=0.8, shrinkA=0, shrinkB=0,
                                        connectionstyle='arc3,rad=-1.6'))
            continue
        direct = source == 'stimulus'                       # the sound's own path, no bottleneck: over the top
        rad = -0.45 if direct else (0.35 if source.startswith('latent ') and target.startswith('latent ') else 0.0)
        style = '--' if direct else ('-' if full else ':')
        ax.annotate('', xy=place[target], xytext=place[source], zorder=2,
                    arrowprops=dict(arrowstyle='->', color=DISRNN_COLOUR if direct else ('0.3' if full else '0.5'),
                                    lw=0.9 if full else 0.8, ls=style, connectionstyle=f'arc3,rad={rad}',
                                    patchA=labels[source].get_bbox_patch(), patchB=labels[target].get_bbox_patch(),
                                    shrinkA=1.5, shrinkB=1.5))
    ax.set_xlim(-0.4, 2.4)
    ax.set_ylim(-0.2, 1.45)
    ax.axis('off')
    return ax


def plot_update_rule(rules: pd.DataFrame, animal: str, *, choice: int, outcome: int, cmap=None, legend: bool = True,
                     ax=None):
    """One panel of the update rules as Miller et al. (2023) draw them: a latent's value after the trial against its
    value before, after one previous choice (``choice``: -1 A, +1 B) with one outcome (``outcome``: +1 correct, -1
    error), a line per previous sound (its colour) and the identity line (dashed; a curve above it moves the latent
    up). ``rules``: ``rules.csv`` rows of one latent per network; several networks (the copies) are drawn over each
    other, thinner. Orient them first (``disrnn.latents.orient``) so that copies read alike. ``cmap`` colours the
    sounds (default ``SOUNDS``); ``legend=False`` leaves the legend to the caller (``sound_handles``, every sound in
    one legend). Returns the axes."""
    ax = ax if ax is not None else plt.gca()
    colours = cmap if cmap is not None else SOUNDS
    d = rules[(rules['animal'] == animal) & (np.sign(rules['prev_choice']) == np.sign(choice))
              & (np.sign(rules['prev_outcome']) == np.sign(outcome))]
    what = f'after {"B" if choice > 0 else "A"}, {"correct" if outcome > 0 else "error"}'
    if d.empty:
        raise ValueError(f'no update rule for {animal} {what}')
    keys = [c for c in ('round', 'task') if c in d.columns] + ['latent']
    several = d.groupby(keys).ngroups > 1
    norm = Normalize(-1, 1)
    drawn = set()
    for key, curve in d.groupby(['prev_stimulus'] + keys):
        s = key[0]
        ax.plot(curve['state'], curve['state'] + curve['delta'], color=colours(norm(s)), lw=0.8 if several else 1.3,
                alpha=0.7 if several else 1.0, label=None if s in drawn else f'{s:+.2f}')
        drawn.add(s)
    low, high = d['state'].min(), d['state'].max()
    ax.plot([low, high], [low, high], color='k', lw=0.6, ls='--')
    ax.set_xlabel('value before the trial')
    ax.set_ylabel('value after')
    ax.set_title(f'{animal}: {what}', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    if legend:
        ax.legend(frameon=False, fontsize=6, title='prev. sound', title_fontsize=6)
    return ax


def sound_handles(cmap=None) -> list:
    """Legend handles for the previous sounds the update rules are drawn at (``DISRNN_RULE_STIMULI``), in
    ``plot_update_rule``'s colours (``cmap``, default ``SOUNDS``): one legend for several panels, each of which draws
    only the sounds its choice and outcome allow."""
    colours, norm = (cmap if cmap is not None else SOUNDS), Normalize(-1, 1)
    return [Line2D([], [], color=colours(norm(s)), lw=1.3, label=f'{s:+.2f}') for s in DISRNN_RULE_STIMULI]


def plot_choice_rule(choice_rules: pd.DataFrame, latent: int, animal: str, *, ax=None):
    """One latent's choice rule for one mouse (``choice_rules.csv`` rows of one task): P(choice B) against its
    value, the other latents at their medians, one curve per current sound. Returns the axes."""
    ax = ax if ax is not None else plt.gca()
    d = choice_rules[(choice_rules['latent'] == latent) & (choice_rules['animal'] == animal)]
    if d.empty:
        raise ValueError(f'no choice rule for latent {latent} of {animal}')
    norm = Normalize(-1, 1)
    for sound, curve in d.groupby('sound'):
        ax.plot(curve['state'], 1 / (1 + np.exp(-curve['logit'])), color=SOUNDS(norm(sound)), lw=1.2,
                label=f'{sound:+.2f}')
    ax.set_ylim(0, 1)
    ax.set_xlabel(f'L{latent}')
    ax.set_ylabel('P(choice B)')
    ax.set_title(f'{animal}: L{latent}, choice', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=6, title='sound', title_fontsize=6)
    return ax


LIKELIHOOD_MODELS = ('no history', 'disrnn own', 'disrnn common', 'disrnn all', 'gru own', 'gru common', 'gru all')


def plot_likelihoods(summary: pd.DataFrame, *, models=LIKELIHOOD_MODELS, ax=None):
    """The held-out likelihood per trial of each model in ``summary.csv`` (``sc-disrnn-score``), one column per mouse
    ordered by no history's. BE and SC have none. Returns the axes."""
    ax = ax if ax is not None else plt.gca()
    d = summary[summary['stat'] == 'likelihood'].pivot_table(index='animal', columns='model', values='value',
                                                              aggfunc='first')
    if 'no history' in d:
        d = d.sort_values('no history')
    x = np.arange(len(d))
    present = [m for m in models if m in d]
    shift = dict(zip(present, np.linspace(-0.3, 0.3, len(present)) if len(present) > 1 else [0.0]))
    for model in present:
        style = STYLE['no_history' if model == 'no history' else model]
        ax.plot(x + shift[model], d[model], ls='', **style)
    ax.set_xticks(x)
    ax.set_xticklabels(d.index, rotation=90, fontsize=7)
    ax.set_xlim(-0.6, len(d) - 0.4)
    ax.set_ylabel('held-out likelihood per trial')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc='upper left', bbox_to_anchor=(1.0, 1.0))    # clear of the mice
    return ax


def _model_colour(model: str):
    return STYLE[model]['color'] if model in STYLE else '0.4'


def plot_by_strength(table: pd.DataFrame, truth: pd.Series, column: str, *, fold: int = 0, ax=None):
    """Round 1's one-mouse networks against the bottleneck strength, by true model (a synthetic cohort): each
    mouse's ``column`` (its mean over the copies) a thin line in its model's colour, each model's mean over its mice
    a thick one. ``table``: rows with ``network``, ``fold``, ``value`` and ``column``, e.g. ``latents.open_counts``
    ('latents', 'updates'; round 1 only is taken) or ``disrnn.synthetic.fit_gaps`` ('gap'). ``truth``: each mouse's
    true model (BE, SC), indexed by mouse; networks it does not name (the all-mice one) are left out. Returns the
    axes."""
    ax = ax if ax is not None else plt.gca()
    d = table[(table['fold'] == fold) & table['network'].isin(truth.index)]
    if 'round' in d:
        d = d[d['round'] == 'choose']
    if d.empty:
        raise ValueError(f'no one-mouse networks of fold {fold} in the table')
    per_mouse = d.groupby(['network', 'value'])[column].mean().reset_index()
    for mouse, m in per_mouse.groupby('network'):
        ax.plot(m['value'], m[column], '-', color=_model_colour(truth[mouse]), lw=0.6, alpha=0.35)
    for model, m in per_mouse.assign(model=per_mouse['network'].map(truth)).groupby('model'):
        mean = m.groupby('value')[column].mean()
        ax.plot(mean.index, mean.values, '-o', color=_model_colour(model), lw=2, ms=3,
                label=f"{model} (n={m['network'].nunique()})")
    if column == 'gap':
        ax.axhline(0, color='k', lw=0.8)
    ax.set_xscale('log')
    _strength_margins(ax, per_mouse['value'])
    ax.set_xlabel('bottleneck strength')
    ax.set_ylabel(COUNT_LABELS.get(column, column))
    ax.set_title(f'one-mouse networks, fold {fold}', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=7)
    return ax


def plot_by_model(values: pd.Series, truth: pd.Series, *, label: str = '', ax=None):
    """One number per mouse (``values``, indexed by mouse) by true model: the mice as points, spread a little, and
    each model's median a bar. ``truth``: each mouse's true model, indexed by mouse. Returns the axes."""
    ax = ax if ax is not None else plt.gca()
    d = pd.DataFrame({'value': values, 'model': truth.reindex(values.index)}).dropna()
    if d.empty:
        raise ValueError('no mouse has both a value and a true model')
    models = sorted(d['model'].unique())
    rng = np.random.default_rng(0)
    for k, model in enumerate(models):
        v = d.loc[d['model'] == model, 'value']
        ax.plot(k + rng.uniform(-0.15, 0.15, len(v)), v, 'o', color=_model_colour(model), ms=4, alpha=0.7)
        ax.plot([k - 0.25, k + 0.25], [v.median()] * 2, '-', color='k', lw=1.5)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([f'{m}\n(n={(d["model"] == m).sum()})' for m in models])
    ax.set_xlim(-0.6, len(models) - 0.4)
    ax.set_ylabel(label)
    ax.spines[['top', 'right']].set_visible(False)
    return ax


def plot_tracking(trace: pd.DataFrame, *, ax=None):
    """One session, trial by trial (``disrnn.synthetic.session_trace``): the true model's log-odds of B at the
    category boundary (black) and each open latent of the network, all z-scored, each latent's sign turned to agree
    with the model (marked '-' when turned). Returns the axes."""
    ax = ax if ax is not None else plt.gca()
    latent_columns = [c for c in trace.columns if c.startswith('latent ')]
    if 'true' not in trace or not latent_columns:
        raise ValueError("the trace needs a 'true' column and at least one 'latent ...' column")
    z = lambda v: (v - v.mean()) / v.std() if v.std() > 0 else v * 0                  # noqa: E731
    ax.plot(trace['trial'], z(trace['true']), '-', color='k', lw=1.6, label='true model')
    for k, column in enumerate(latent_columns):
        r = np.corrcoef(trace[column], trace['true'])[0, 1] if trace[column].std() > 0 else 0.0
        sign = -1.0 if r < 0 else 1.0
        ax.plot(trace['trial'], sign * z(trace[column]), '-', lw=1, color=cm.tab10(k % 10),
                label=f"{_node_name(column)}{' (-)' if sign < 0 else ''}, r = {abs(r):.2f}")
    ax.set_xlabel('trial')
    ax.set_ylabel('z-scored')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    return ax


TOWARDS_STYLE = {'mouse': dict(marker='o', color='k', ms=4, label='mice'),
                 'BE (SBI pooled)': STYLE['BE'], 'SC (SBI pooled)': STYLE['SC']}


def plot_towards_choice(by_mouse: pd.DataFrame, *, models=('mouse', 'BE (SBI pooled)', 'SC (SBI pooled)',
                                                          'disrnn all'), ax=None):
    """The after-errors check's number, one column per model (``disrnn.score.towards_by_mouse``: one row per mouse):
    each mouse a point, its points joined by a thin grey line, each model's median a bar; 0 dashed. Above 0 the next
    choice leans towards the previous choice, below 0 (after errors) towards the previous category. Models the table
    lacks are skipped; each column is named by its style's label ('disrnn all': 'disRNN, all mice'). Returns the
    axes."""
    ax = ax if ax is not None else plt.gca()
    present = [m for m in models if m in by_mouse and by_mouse[m].notna().any()]
    if not present:
        raise ValueError(f'none of {list(models)} in the table; it has {list(by_mouse.columns)}')
    d = by_mouse[present]
    x = np.arange(len(present))
    for _, row in d.iterrows():
        ok = row.notna().to_numpy()
        ax.plot(x[ok], row.to_numpy(float)[ok], '-', color='0.75', lw=0.6, zorder=1)
    for k, model in enumerate(present):
        style = dict(TOWARDS_STYLE.get(model, STYLE.get(model, {'marker': 'o', 'color': '0.4'})))
        style.pop('label', None)
        v = d[model].dropna()
        ax.plot(np.full(len(v), k), v, ls='', zorder=2, **style)
        ax.plot([k - 0.25, k + 0.25], [v.median()] * 2, '-', color=style.get('color', 'k'), lw=2, zorder=3)
    ax.axhline(0, color='k', lw=0.8, ls='--')
    names = {m: TOWARDS_STYLE.get(m, STYLE.get(m, {})).get('label', m) for m in present}
    ax.set_xticks(x)
    ax.set_xticklabels([f'{names[m]}\n(n={d[m].notna().sum()})' for m in present], fontsize=7)
    ax.set_xlim(-0.6, len(present) - 0.4)
    ax.set_ylabel('P(choice B | prev. B)\n\u2212 P(choice B | prev. A)')
    ax.spines[['top', 'right']].set_visible(False)
    return ax


def plot_after_error_matrix(matrix, n_pairs, *, title: str = '', vmin: float | None = None,
                            vmax: float | None = None, colourbar: bool = True, ax=None):
    """One update matrix after errors (``disrnn.score.cohort_matrix``: an ``UpdateMatrix`` averaged over the mice),
    drawn by behav_utils' ``plot_update_matrix``, each column labelled with its pairs (``n_pairs``) and, for an
    average, the mice that have it. Returns the axes."""
    from behav_utils.plotting import plot_update_matrix
    ax = ax if ax is not None else plt.gca()
    plot_update_matrix(matrix, ax=ax, vmin=vmin, vmax=vmax, colorbar=colourbar, title=title)
    mice = matrix.coverage.max(axis=0) if matrix.coverage is not None else None
    labels = [f'{c:.2f}\nn={n:.0f}' + (f'\n{int(m)} mice' if mice is not None else '')
              for c, n, m in zip(matrix.centres, np.asarray(n_pairs, float),
                                 mice if mice is not None else [None] * matrix.n_bins)]
    ax.set_xticklabels(labels, fontsize=6, rotation=0)
    if title:
        ax.set_title(title, fontsize=9)
    return ax


def plot_latent_session(trace: pd.DataFrame, *, ax=None):
    """One session as the network reads it, as Miller et al. (2023) draw their latents over a session (their Fig.
    3d): each open latent's value trial by trial (``disrnn.latents.latent_trace``; orient the columns first, so that up
    means more B choices), and the mouse's choices as ticks, B along the top and A along the bottom, errors red.
    Returns the axes."""
    from matplotlib.transforms import blended_transform_factory
    ax = ax if ax is not None else plt.gca()
    columns = [c for c in trace.columns if c.startswith('latent ')]
    if not columns:
        raise ValueError("the trace has no 'latent ...' column: the network has no open latent")
    for k, column in enumerate(columns):
        ax.plot(trace['trial'], trace[column], '-', lw=1.2, color=cm.tab10(k % 10), label=f'L{column.split()[-1]}')
    ax.margins(y=0.3)
    edge = blended_transform_factory(ax.transData, ax.transAxes)
    for choice, (low, high) in ((1, (0.92, 0.99)), (0, (0.01, 0.08))):
        for correct, colour in ((1, 'k'), (0, '#d62728')):
            trials = trace.loc[(trace['choice'] == choice) & (trace['correct'] == correct), 'trial']
            ax.vlines(trials, low, high, transform=edge, color=colour, lw=0.6)
    ax.plot([], [], '|', color='k', label='choice (B top, A bottom)')
    ax.plot([], [], '|', color='#d62728', label='error')
    ax.set_xlim(trace['trial'].min() - 0.5, trace['trial'].max() + 0.5)
    ax.set_xlabel('trial')
    ax.set_ylabel('latent value')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    return ax
