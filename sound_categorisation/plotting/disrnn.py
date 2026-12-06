"""
disRNN and the GRU (thesis analysis 5): the sweep, the bottlenecks and graph of a network, and its latents' update
and choice rules; for the synthetic check, the same by true model and the latents against the true model. Draw-only,
one panel each, from the run's tables (no JAX):

    <split>/curves.csv       sc-disrnn-choose      plot_sweep; plot_by_strength on disrnn.synthetic.fit_gaps
    <split>/chosen.csv       sc-disrnn-choose      plot_sweep, plot_open_counts
    <split>/summary.csv      sc-disrnn-score       plot_likelihoods (the error over the floor: noise_floor's
                                                   plot_noise_floor on disrnn.score.floor_view)
    <split>/matrices.csv     sc-disrnn-score       cv.plot_update_matrix on disrnn.score.matrix
    <split>/latents/*.csv    sc-disrnn-latents     plot_open_counts and plot_by_strength on latents.open_counts,
                                                   plot_bottlenecks, plot_graph, plot_update_rule, plot_choice_rule
    disrnn.synthetic         notebook 15           plot_tracking (session_trace), plot_by_model (tracking_table)

    plot_sweep(curves, chosen, 'SS02')
    plot_update_rule(rules[rules['task'] == 7], latent=2, animal='SS02')
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cm
from matplotlib.colors import Normalize

from sound_categorisation.disrnn.choose import likelihood_at_step
from sound_categorisation.plotting.noise_floor import STYLE
from sound_categorisation.settings import DISRNN_OPEN_SIGMA as OPEN_SIGMA

__all__ = ['plot_sweep', 'plot_open_counts', 'plot_bottlenecks', 'plot_graph', 'plot_update_rule',
           'plot_choice_rule', 'plot_likelihoods', 'plot_by_strength', 'plot_by_model', 'plot_tracking']

DISRNN_COLOUR, GRU_COLOUR = STYLE['disrnn own']['color'], STYLE['gru own']['color']
NODE_NAMES = {'stimulus': 'sound', 'prev_stimulus': 'prev. sound', 'prev_choice': 'prev. choice',
              'prev_outcome': 'prev. outcome', 'subject': 'mouse', 'choice': 'choice'}
INPUT_ORDER = ('stimulus', 'prev_stimulus', 'prev_choice', 'prev_outcome', 'subject')
SOUNDS = cm.coolwarm
COUNT_LABELS = {'latents': f'open latents (sigma < {OPEN_SIGMA})',
                'updates': f'open update bottlenecks (sigma < {OPEN_SIGMA})',
                'gap': 'likelihood per trial, disRNN - best GRU'}


def _strength_margins(ax, values):
    """Room on the log axis beyond the grid's ends, so a mark at the first or last strength is not on the frame."""
    values = np.asarray([v for v in values if v > 0], dtype=float)
    if values.size:
        ax.set_xlim(values.min() / 2, values.max() * 2)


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
    for rule, ls in (('own', '-'), ('common', ':')):
        for value in picks.loc[picks['rule'] == rule, 'value']:
            ax.axvline(value, color='k', ls=ls, lw=0.8, label=f'chosen, {rule}')
    ax.set_xlabel('bottleneck strength')
    ax.set_ylabel('held-back likelihood per trial')
    ax.set_title(f'{network}, fold {fold}', fontsize=9)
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
        for rule, ls in (('own', '-'), ('common', ':')):
            for value in picks.loc[picks['rule'] == rule, 'value']:
                ax.axvline(value, color='k', ls=ls, lw=0.8, label=f'chosen, {rule}')
        if not picks.empty:
            ax.legend(frameon=False, fontsize=7)
    ax.set_xscale('log')
    _strength_margins(ax, d['value'])
    ax.set_xlabel('bottleneck strength')
    ax.set_ylabel(COUNT_LABELS[what])
    ax.set_title(f'{network}, fold {fold}', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    return ax


def _latent_order(rows: pd.DataFrame) -> list:
    own = rows[rows['bottleneck'] == 'latent'].sort_values('sigma')
    return [int(j) for j in own['latent']]


def plot_bottlenecks(bottlenecks: pd.DataFrame, *, ax=None):
    """One network's bottlenecks (``bottlenecks.csv`` rows of one task): a row per latent, most open first; columns
    the latent's own, each input into its update network, the mouse (all-mice network), each other latent into it,
    and the choice network reading it. Colour: sigma (dark = open); open cells (sigma < 0.3) carry their value.
    Returns the axes."""
    ax = ax if ax is not None else plt.gca()
    b = bottlenecks
    order = _latent_order(b)
    inputs = [s for s in INPUT_ORDER if s in set(b.loc[b['bottleneck'] == 'update_input', 'source'])]
    columns = (['own'] + [NODE_NAMES.get(s, s) for s in inputs]
               + (['mouse'] if (b['bottleneck'] == 'update_subject').any() else [])
               + [f'L{j}' for j in order] + ['choice'])
    grid = np.full((len(order), len(columns)), np.nan)
    for r, j in enumerate(order):
        here = b[b['latent'] == j]
        grid[r, 0] = here.loc[here['bottleneck'] == 'latent', 'sigma'].iloc[0]
        for c, s in enumerate(inputs, start=1):
            grid[r, c] = here.loc[(here['bottleneck'] == 'update_input') & (here['source'] == s), 'sigma'].iloc[0]
        c = 1 + len(inputs)
        if 'mouse' in columns:
            grid[r, c] = here.loc[here['bottleneck'] == 'update_subject', 'sigma'].min()
            c += 1
        for k, i in enumerate(order):
            if i != j:
                grid[r, c + k] = here.loc[(here['bottleneck'] == 'update_latent')
                                          & (here['source'] == f'latent {i}'), 'sigma'].iloc[0]
        grid[r, -1] = here.loc[here['bottleneck'] == 'choice', 'sigma'].iloc[0]
    image = ax.imshow(np.clip(grid, 0, 1), cmap='Greys_r', vmin=0, vmax=1, aspect='auto')
    for (r, c), v in np.ndenumerate(grid):
        if np.isfinite(v) and v < OPEN_SIGMA:
            ax.text(c, r, f'{v:.2f}', ha='center', va='center', fontsize=6, color='w')
    ax.set_xticks(range(len(columns)))
    ax.set_xticklabels(columns, rotation=60, ha='right', fontsize=7)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f'L{j}' for j in order], fontsize=7)
    ax.set_xlabel('bottleneck into (columns) the latent (rows)', fontsize=7)
    plt.colorbar(image, ax=ax, fraction=0.04, label='sigma (clipped at 1)')
    return ax


def _node_name(node: str) -> str:
    return f'L{node.split()[-1]}' if node.startswith('latent ') else NODE_NAMES.get(node, node)


def plot_graph(edges: pd.DataFrame, *, ax=None):
    """One network's bottleneck graph (``edges.csv`` rows of one task): the inputs on the left, the open latents in
    the middle (a loop marks a latent that keeps its own value), the choice on the right. The sound reaches the
    choice directly, without a bottleneck (dashed, over the top). Returns the axes."""
    ax = ax if ax is not None else plt.gca()
    nodes = set(edges['source']) | set(edges['target'])
    inputs = [n for n in INPUT_ORDER if n in nodes]
    latents = sorted((n for n in nodes if n.startswith('latent ')), key=lambda n: int(n.split()[-1]))
    place = {n: (0.0, y) for n, y in zip(inputs, np.linspace(1, 0, len(inputs)) if len(inputs) > 1 else [0.5])}
    place.update({n: (1.0, y) for n, y in zip(latents, np.linspace(1, 0, len(latents))
                                                if len(latents) > 1 else [0.5])})
    place['choice'] = (2.0, 0.5)
    for source, target in zip(edges['source'], edges['target']):
        if source == target:
            x, y = place[source]
            ax.annotate('', xy=(x + 0.02, y + 0.05), xytext=(x - 0.02, y + 0.05),
                        arrowprops=dict(arrowstyle='->', color='0.4', lw=0.8, connectionstyle='arc3,rad=-2.5'))
            continue
        direct = source == 'stimulus'                       # the sound's own path, no bottleneck: over the top
        rad = -0.45 if direct else (0.35 if source.startswith('latent ') and target.startswith('latent ') else 0.0)
        ax.annotate('', xy=place[target], xytext=place[source],
                    arrowprops=dict(arrowstyle='->', color=DISRNN_COLOUR if direct else '0.3', lw=0.9, shrinkA=14,
                                    shrinkB=14, ls='--' if direct else '-', connectionstyle=f'arc3,rad={rad}'))
    for node, (x, y) in place.items():
        if node in nodes:
            colour = DISRNN_COLOUR if node.startswith('latent ') else ('0.85' if node != 'choice' else '0.6')
            ax.text(x, y, _node_name(node), ha='center', va='center', fontsize=8,
                    bbox=dict(boxstyle='round,pad=0.3', fc=colour, ec='none'))
    ax.set_xlim(-0.4, 2.4)
    ax.set_ylim(-0.2, 1.45)
    ax.axis('off')
    return ax


def plot_update_rule(rules: pd.DataFrame, latent: int, animal: str, *, ax=None):
    """One latent's update rule for one mouse (``rules.csv`` rows of one task): its change in one trial against its
    value, one curve per previous trial: colour the previous sound, solid after a B choice, dashed after A (each with
    the outcome it earned). Returns the axes."""
    ax = ax if ax is not None else plt.gca()
    d = rules[(rules['latent'] == latent) & (rules['animal'] == animal)]
    if d.empty:
        raise ValueError(f'no update rule for latent {latent} of {animal}')
    norm = Normalize(-1, 1)
    for (s, c), curve in d.groupby(['prev_stimulus', 'prev_choice']):
        ax.plot(curve['state'], curve['delta'], color=SOUNDS(norm(s)), ls='-' if c > 0 else '--', lw=1.2,
                label=f'{s:+.2f}, {"B" if c > 0 else "A"}')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xlabel(f'L{latent} before the trial')
    ax.set_ylabel(f'change in L{latent}')
    ax.set_title(f'{animal}: L{latent}, update', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=6, ncol=2, title='prev. sound, choice', title_fontsize=6)
    return ax


def plot_choice_rule(choice_rules: pd.DataFrame, latent: int, animal: str, *, ax=None):
    """One latent's choice rule for one mouse (``choice_rules.csv`` rows of one task): P(B) against its value, the
    other latents at their medians, one curve per current sound. Returns the axes."""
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
    ax.set_ylabel('P(B)')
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
                label=f"{column}{' (-)' if sign < 0 else ''}, r = {abs(r):.2f}")
    ax.set_xlabel('trial')
    ax.set_ylabel('z-scored')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    return ax
