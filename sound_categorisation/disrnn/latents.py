"""Reading the trained disRNNs of thesis analysis 5 (step 6) as Miller et al. (2023, NeurIPS) read theirs: which
latents are open and what feeds them (the bottlenecks' sigmas), and for the open latents how they update, how fast and
how they move the choice, mouse by mouse.

Tables from the parameters (numpy and pandas, no JAX):

    bottleneck_table(params)        every bottleneck's sigma, one row each: ``latent`` (the latent itself),
                                    ``update_input`` (an input into a latent's update network), ``update_latent`` (a
                                    latent into another's), ``choice`` (a latent into the choice network), and for the
                                    all-mice network ``subject`` (the embedding's own), ``update_subject``,
                                    ``choice_subject``
    latent_table(bottlenecks)       one row per latent: its sigma, open or not, and its signature
    input_table(bottlenecks)        one row per open latent: its own sigma and the sigmas of what can feed it
    graph_edges(bottlenecks)        the bottleneck graph: the library's rule (``bottleneck_graph``) at this threshold,
                                    with the subject and the sound's own path to the choice; ``partly`` adds the
                                    bottlenecks partly open into and out of the open latents, marked
    open_counts(bottlenecks)        per network, its open latents and open update bottlenecks (the paper's Fig. A3)
    strengths_below(chosen, ...)    per fold, the chosen strength and the next weaker ones (the paper's Fig. 6)

``read_network`` runs one network (JAX, imported there; the noiseless network, ``sweep.constructors``'s
``make_quiet``): its latents fed the mouse's own history, and for each open latent and mouse its 10/50/90 % values,
update rule, timescale, choice rule and choice weight. ``latent_trace`` runs one over one of a mouse's sessions: the
open latents trial by trial beside the mouse's choices (the paper's Fig. 3d; JAX). In the rules, ``state`` is the latent's value (``value`` names
a network's strength in the run's tables). From its tables (no JAX):

    orientation(readouts)           per latent of a network, the sign that makes a higher value mean more B choices
    orient(table, readouts)         a rules, choice-rules or readouts table with each latent so signed
    rule_split(rules, readouts)     per latent and mouse, its change in one trial with the previous choice, the
                                    previous category and the outcome, over its 10-90 % range

A latent is open when its bottleneck's sigma is below ``settings.DISRNN_OPEN_SIGMA`` (0.3, the paper's Appendix B).
Its signature names what passes that threshold into it: the inputs open into its update network (``subject`` for the
all-mice network's subject embedding), ``latents`` if another open latent feeds it, and ``choice`` if it reaches the
choice, e.g. ``prev_choice+prev_outcome|-|choice``. The paper reads its networks by eye (bottleneck heatmaps, graphs,
update rules) and mentions the consistency of its three copies only in passing, and so does this module. The
signature is reported, not used to count latents across copies: an input at sigma 0.3-0.4, partly open, flips
it between copies of one latent (the synthetic check's latent, in every copy), so the sigmas are given as numbers
(``input_table``). The thesis reads the all-mice network: round 2 at the chosen strength, and round 1 at that strength
and the next weaker ones, as the paper reads its rats across strengths; the one-mouse disRNNs overfit at these data
sizes and are reported for fit only.

The rules are drawn at the mouse's own latent values: each latent over its 5-95 % range on the fold's training
sessions, the others at their medians. Update rule: for each previous trial (a sound in
``settings.DISRNN_RULE_STIMULI``, either choice, the outcome that choice earned), the latent's change in one step.
Timescale: the update rule's slope over the latent's 10-90 % range gives its retention r = 1 + slope, and -1/ln(r)
trials (inf for r >= 1, 0 for r <= 0); the median over the previous trials. Near r = 1 the timescale rests on a slope
near 0 and swings with it, so ``slow`` flags r >= ``settings.DISRNN_SLOW_RETENTION`` (0.95: 19.5 trials and up). Choice rule: the log-odds of B at each
sound in ``settings.DISRNN_RULE_SOUNDS``; choice weight: its change from the latent's 10 % value to its 90 % value at
sound 0. A latent's sign is arbitrary, so copies of one latent can come out mirrored; ``orient`` signs each so that
its choice weight (the median over the mice) is positive. Update-rule split: the rule's mean change times the previous
choice (+1 B, -1 A), times the previous category (+1 for a sound above 0) and times the outcome (+1 correct, their
product), over the previous trials and the latent's values, each over the latent's 10-90 % range. A trace of the
previous choices has only the first, a trace of the previous category only the second; oriented, a positive value
moves the latent towards B.
"""

from __future__ import annotations

from functools import cache
from typing import Sequence

import numpy as np
import pandas as pd

from sound_categorisation.disrnn.data import FEATURES
from sound_categorisation.disrnn.sweep import MEMORY_FEATURES
from sound_categorisation.settings import (
    DISRNN_OPEN_SIGMA,
    DISRNN_RULE_POINTS,
    DISRNN_RULE_SOUNDS,
    DISRNN_RULE_STIMULI,
    DISRNN_SLOW_RETENTION,
)

ONE, ALL_MICE = 'hk_disentangled_rnn', 'multisubject_dis_rnn'    # the parameters' modules (networks.DisRnnOne/All)
BOTTLENECKS = ('latent', 'update_input', 'update_latent', 'choice', 'subject', 'update_subject', 'choice_subject')
BOTTLENECK_COLUMNS = ('bottleneck', 'latent', 'source', 'sigma')
LATENT_COLUMNS = ('latent', 'sigma', 'open', 'inputs', 'from_latents', 'to_choice', 'signature')
INPUT_COLUMNS = ('latent', 'own', *MEMORY_FEATURES, 'mouse', 'latents', 'to_choice')
SPLIT_COLUMNS = ('animal', 'latent', 'choice', 'category', 'outcome', 'category_share')
BELOW = 2                                   # the strengths read below the chosen one (round 1, the all-mice network)
READOUT_COLUMNS = ('animal', 'latent', 'p10', 'p50', 'p90', 'retention', 'timescale', 'choice_weight')
RULE_COLUMNS = ('animal', 'latent', 'prev_stimulus', 'prev_choice', 'prev_outcome', 'state', 'delta')
CHOICE_RULE_COLUMNS = ('animal', 'latent', 'sound', 'state', 'logit')
COUNT_COLUMNS = ('latents', 'updates')
REAL, SUBJECT = 0, 1                     # the networks' input layout (networks.network_inputs): two leading columns
N_LEADING = 2
NONE = '-'


def _module(params) -> str:
    for name in (ONE, ALL_MICE):
        if name in params:
            return name
    raise KeyError(f"not a disRNN's parameters: no module {ONE!r} or {ALL_MICE!r}")


def is_all_mice(params) -> bool:
    return _module(params) == ALL_MICE


def latent_name(j: int) -> str:
    return f'latent {int(j)}'


# ── tables from the parameters ───────────────────────────────────────────────

def bottleneck_table(params, inputs: Sequence[str] = MEMORY_FEATURES) -> pd.DataFrame:
    """Every bottleneck's sigma (``BOTTLENECK_COLUMNS``). ``latent`` is the latent the row is about (the one updated,
    or the one read by the choice network; -1 for the subject's own), ``source`` what goes through the bottleneck.
    The sigmas are the library's reparameterisation of the saved log-sigmas (``disrnn.reparameterize_sigma``).

    Args:
        params: A disRNN's parameters (one mouse or all mice).
        inputs: The names of the update networks' inputs, in order (the sweep's memory features).
    """
    module = _module(params)
    p = params[module]

    def sigma(key):
        return np.exp(np.asarray(p[key], dtype=float))

    rows = []
    own = sigma('latent_log_sigmas')
    n = own.size
    rows += [('latent', j, latent_name(j), own[j]) for j in range(n)]
    obs = sigma('update_net_obs_log_sigmas')
    if obs.shape != (len(inputs), n):
        raise ValueError(f'the update networks read {obs.shape[0]} inputs; {len(inputs)} names given: {list(inputs)}')
    rows += [('update_input', j, name, obs[i, j]) for i, name in enumerate(inputs) for j in range(n)]
    between = sigma('update_net_latent_log_sigmas')
    rows += [('update_latent', j, latent_name(i), between[i, j]) for i in range(n) for j in range(n) if i != j]
    choice = sigma('choice_net_log_sigmas' if module == ONE else 'choice_net_latent_log_sigmas')
    rows += [('choice', j, latent_name(j), choice[j]) for j in range(n)]
    if module == ALL_MICE:
        rows += [('subject', -1, f'subject {e}', s) for e, s in enumerate(sigma('subj_emb_global_log_sigmas'))]
        update = sigma('update_net_subj_log_sigmas')
        rows += [('update_subject', j, f'subject {e}', update[e, j]) for e in range(update.shape[0]) for j in range(n)]
        rows += [('choice_subject', -1, f'subject {e}', s) for e, s in enumerate(sigma('choice_net_subj_log_sigmas'))]
    return pd.DataFrame(rows, columns=list(BOTTLENECK_COLUMNS))


def _open(b: pd.DataFrame, bottleneck: str, threshold: float) -> pd.DataFrame:
    return b[(b['bottleneck'] == bottleneck) & (b['sigma'] < threshold)]


def _open_subjects(b: pd.DataFrame, threshold: float) -> set:
    """The subject embedding's dimensions that pass its own bottleneck."""
    return set(_open(b, 'subject', threshold)['source'])


def latent_table(bottlenecks: pd.DataFrame, threshold: float = DISRNN_OPEN_SIGMA) -> pd.DataFrame:
    """One row per latent (``LATENT_COLUMNS``): its sigma, ``open``, the inputs open into its update network
    (``inputs``, '+'-joined, ``subject`` for the subject embedding; '-' for none), whether another open latent feeds
    it (``from_latents``) and whether it reaches the choice (``to_choice``), and its ``signature`` ('' when closed).
    """
    b = bottlenecks
    own = b[b['bottleneck'] == 'latent'].set_index('latent')['sigma']
    is_open = own < threshold
    subjects = _open_subjects(b, threshold)
    rows = []
    for j, s in own.items():
        names = sorted(_open(b[b['latent'] == j], 'update_input', threshold)['source'])
        if subjects & set(_open(b[b['latent'] == j], 'update_subject', threshold)['source']):
            names.append('subject')
        feeders = _open(b[b['latent'] == j], 'update_latent', threshold)['source']
        fed = any(is_open.get(int(name.split()[-1]), False) for name in feeders)
        to_choice = bool((_open(b[b['latent'] == j], 'choice', threshold)).shape[0])
        inputs = '+'.join(names) or NONE
        signature = f"{inputs}|{'latents' if fed else NONE}|{'choice' if to_choice else NONE}" if is_open[j] else ''
        rows.append({'latent': int(j), 'sigma': float(s), 'open': bool(is_open[j]), 'inputs': inputs,
                     'from_latents': bool(fed), 'to_choice': to_choice, 'signature': signature})
    return pd.DataFrame(rows, columns=list(LATENT_COLUMNS))


def _networks(table: pd.DataFrame, own: Sequence[str]):
    """``(id columns, groups)``: ``table``'s columns besides ``own`` name its networks; one group per network (the
    whole table, with no id columns)."""
    ids = [c for c in table.columns if c not in own]
    if not ids:
        return ids, [((), table)]
    return ids, [(k if isinstance(k, tuple) else (k,), g) for k, g in table.groupby(ids, sort=False)]


def input_table(bottlenecks: pd.DataFrame, threshold: float = DISRNN_OPEN_SIGMA) -> pd.DataFrame:
    """One row per open latent (``INPUT_COLUMNS``): its own sigma, and the sigma of each thing that can feed its update
    as a number, open or not: each input of the update network; ``mouse``, the smallest over the subject embedding's
    open dimensions (NaN for a one-mouse network, or with none open); ``latents``, the smallest from another open
    latent (NaN with none); and ``to_choice``, its path to the choice. ``bottlenecks`` may hold several networks: one
    row per open latent of each, with the networks' id columns (as ``open_counts``)."""
    ids, groups = _networks(bottlenecks, BOTTLENECK_COLUMNS)
    rows = []
    for key, b in groups:
        own = b[b['bottleneck'] == 'latent'].set_index('latent')['sigma']
        open_ids = {int(j) for j, s in own.items() if s < threshold}
        subjects = _open_subjects(b, threshold)
        open_names = {latent_name(i) for i in open_ids}
        for j in sorted(open_ids):
            here = b[b['latent'] == j]
            given = here[here['bottleneck'] == 'update_input'].set_index('source')['sigma']
            mouse = here[(here['bottleneck'] == 'update_subject') & here['source'].isin(subjects)]['sigma']
            others = here[(here['bottleneck'] == 'update_latent') & here['source'].isin(open_names)]['sigma']
            choice = here[here['bottleneck'] == 'choice']['sigma']
            rows.append({**dict(zip(ids, key)), 'latent': j, 'own': float(own[j]),
                         **{name: float(given.get(name, np.nan)) for name in MEMORY_FEATURES},
                         'mouse': float(mouse.min()) if len(mouse) else np.nan,
                         'latents': float(others.min()) if len(others) else np.nan,
                         'to_choice': float(choice.iloc[0]) if len(choice) else np.nan})
    return pd.DataFrame(rows, columns=ids + list(INPUT_COLUMNS))


def graph_edges(bottlenecks: pd.DataFrame, threshold: float = DISRNN_OPEN_SIGMA,
                partly: float | None = None) -> pd.DataFrame:
    """The bottleneck graph as edges (``source``, ``target``), by the library's rule (``bottleneck_graph.
    get_bottleneck_graph``: only open latents, each with its own loop) at ``threshold``, plus what the library's
    graph does not know: the sound's path to the choice (always open, no bottleneck) and, for the all-mice network,
    the subject embedding (its dimensions that pass its own bottleneck and then the next one).

    With ``partly`` (a sigma above ``threshold``), the bottlenecks partly open (``threshold`` to ``partly``) into and
    out of the open latents are edges too, and the table gains ``open`` (False for them): a latent whose input sits
    just above the threshold is not drawn as fed by nothing. The latents drawn stay those open at ``threshold``."""
    edges = _edges(bottlenecks, threshold, threshold)
    if partly is None:
        return edges
    if partly <= threshold:
        raise ValueError(f'partly ({partly}) is a sigma above the threshold ({threshold})')
    strict = set(zip(edges['source'], edges['target']))
    wider = _edges(bottlenecks, threshold, partly)
    return wider.assign(open=[pair in strict for pair in zip(wider['source'], wider['target'])])


def _edges(b: pd.DataFrame, threshold: float, edge: float) -> pd.DataFrame:
    """``graph_edges``' edges: the latents open at ``threshold``, the bottlenecks into and out of them below
    ``edge``."""
    open_latents = set(b[(b['bottleneck'] == 'latent') & (b['sigma'] < threshold)]['latent'])
    subjects = _open_subjects(b, edge)
    edges = []
    for j in sorted(open_latents):
        target = latent_name(j)
        here = b[b['latent'] == j]
        edges += [(name, target) for name in _open(here, 'update_input', edge)['source']]
        if subjects & set(_open(here, 'update_subject', edge)['source']):
            edges.append(('subject', target))
        edges += [(name, target) for name in _open(here, 'update_latent', edge)['source']
                  if int(name.split()[-1]) in open_latents]
        edges.append((target, target))
        if _open(here, 'choice', edge).shape[0]:
            edges.append((target, 'choice'))
    if subjects & set(_open(b, 'choice_subject', edge)['source']):
        edges.append(('subject', 'choice'))
    edges.append((FEATURES[0], 'choice'))
    return pd.DataFrame(edges, columns=['source', 'target'])


def open_counts(bottlenecks: pd.DataFrame, threshold: float = DISRNN_OPEN_SIGMA) -> pd.DataFrame:
    """Per network: its open latents and its open update bottlenecks (``COUNT_COLUMNS``), as the paper's Fig. A3
    counts them; the update bottlenecks are the graph's edges into an open latent from an input, the mouse or another
    open latent (``graph_edges``, its own loop left out). A network is each distinct combination of the columns
    besides ``BOTTLENECK_COLUMNS`` (in ``bottlenecks.csv``: round, task, fold, network, value, step, copy), which the
    table keeps."""
    ids = [c for c in bottlenecks.columns if c not in BOTTLENECK_COLUMNS]
    groups = bottlenecks.groupby(ids, sort=False) if ids else [((), bottlenecks)]
    rows = []
    for key, b in groups:
        own = b[b['bottleneck'] == 'latent']
        edges = graph_edges(b, threshold)
        into = edges[(edges['target'] != 'choice') & (edges['source'] != edges['target'])]
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(ids, key)), 'latents': int((own['sigma'] < threshold).sum()), 'updates': len(into)})
    return pd.DataFrame(rows, columns=ids + list(COUNT_COLUMNS))


def strengths_below(chosen: pd.DataFrame, strengths: Sequence[float], network: str, *,
                    below: int = BELOW) -> dict:
    """Per fold, the disRNN strengths to read ``network`` at (its ``own`` rule in ``chosen.csv``): the chosen one and
    the ``below`` next weaker ones on the plan's grid (fewer at the grid's end), strongest first, as the paper reads
    its rats across strengths (its Fig. 6). Raises if a chosen strength is not on the grid."""
    grid = sorted(float(s) for s in strengths)
    picks = chosen[(chosen['kind'] == 'disrnn') & (chosen['network'] == network) & (chosen['rule'] == 'own')]
    out = {}
    for pick in picks.itertuples(index=False):
        at = [k for k, s in enumerate(grid) if np.isclose(s, pick.value)]
        if not at:
            raise ValueError(f"chosen strength {pick.value} is not one of the plan's {grid}")
        out[int(pick.fold)] = grid[max(0, at[0] - below):at[0] + 1][::-1]
    return out


def timescale(values: np.ndarray, deltas: np.ndarray, low: float, high: float) -> tuple:
    """``(retention, timescale)`` of an update rule: the least-squares slope of ``deltas`` against ``values`` over
    [``low``, ``high``] (all the points if fewer than two lie there), r = 1 + slope, and -1/ln(r) trials (inf for
    r >= 1, 0 for r <= 0)."""
    values, deltas = np.asarray(values, float), np.asarray(deltas, float)
    inside = (values >= low) & (values <= high)
    if inside.sum() < 2:
        inside = np.ones_like(values, dtype=bool)
    if np.ptp(values[inside]) == 0:
        return np.nan, np.nan
    slope = np.polyfit(values[inside], deltas[inside], 1)[0]
    r = 1.0 + slope
    if r >= 1:
        return float(r), float('inf')
    if r <= 0:
        return float(r), 0.0
    return float(r), float(-1.0 / np.log(r))


def slow(retention) -> np.ndarray:
    """Whether a retention r (``readouts.csv``) is at or above ``DISRNN_SLOW_RETENTION``: its timescale is then no
    measurement, only "slow" (a slope near 0, and inf at r >= 1). NaN r is not flagged."""
    return np.asarray(retention, dtype=float) >= DISRNN_SLOW_RETENTION


def previous_trials() -> np.ndarray:
    """The previous trials the update rules are drawn at: (n, 3) rows of (prev_stimulus, prev_choice, prev_outcome)
    as ``data`` codes them, each sound of ``DISRNN_RULE_STIMULI`` with each choice (-1 A, +1 B) and the outcome it
    earned (+1 correct: B for a sound above 0)."""
    rows = [(s, c, 1.0 if (c > 0) == (s > 0) else -1.0) for s in DISRNN_RULE_STIMULI for c in (-1.0, 1.0)]
    return np.asarray(rows, dtype=np.float32)


# ── running a network ────────────────────────────────────────────────────────

@cache
def _programs(n_subjects: int | None):
    """Jitted ``(unroll, step, choice)`` for the noiseless disRNN of one mouse (None) or of ``n_subjects`` mice;
    the strength does not change the network, only its training."""
    import haiku as hk
    import jax
    import jax.numpy as jnp

    from sound_categorisation.disrnn.sweep import constructors
    _, make, _, _ = constructors('disrnn', 0.0, n_subjects)

    def unroll(inputs):
        core = make()

        def body(state, x):
            _, new = core(x, state)
            return new, new

        return hk.scan(body, core.initial_state(inputs.shape[1]), inputs)[1]

    def step(inputs, latents):
        return make()(inputs, latents)[1]

    def choice(latents, sound, embedding):
        core = make()
        core._choice_features = sound[:, None]
        if n_subjects is None:
            x = latents * core._choice_net_multipliers
        else:
            x = jnp.concatenate([embedding * core._choice_net_subj_multipliers,
                                 latents * core._choice_net_latent_multipliers], axis=1)
        out, _ = core.predict_targets(x)
        return out[:, 1] - out[:, 0]

    def build(f):
        return jax.jit(hk.without_apply_rng(hk.transform(f)).apply)

    return build(unroll), build(step), build(choice)


def _n_subjects(params) -> int | None:
    if not is_all_mice(params):
        return None
    return int(np.asarray(params[f'{ALL_MICE}/subject_embedding_weights']['w']).shape[0])


def embedding(params, subject: int) -> np.ndarray | None:
    """The all-mice network's subject embedding of ``subject``, as its choice network reads it before the choice
    bottleneck (the embedding's own bottleneck adds no multiplier); None for a one-mouse network."""
    if not is_all_mice(params):
        return None
    weights = params[f'{ALL_MICE}/subject_embedding_weights']
    return (np.asarray(weights['w'])[int(subject)] + np.asarray(weights['b'])).astype(np.float32)


def latent_values(params, inputs) -> np.ndarray:
    """(trials, sequences, latents): the latents after each trial's update, the noiseless network fed ``inputs`` (the
    networks' layout, the mouse's own history)."""
    unroll, _, _ = _programs(_n_subjects(params))
    return np.asarray(unroll(params, np.asarray(inputs, dtype=np.float32)), dtype=float)


def step_latents(params, inputs, latents) -> np.ndarray:
    """(n, latents): one step of the noiseless network from ``latents`` (n, latents) on ``inputs`` (n, layout)."""
    _, step, _ = _programs(_n_subjects(params))
    return np.asarray(step(params, np.asarray(inputs, np.float32), np.asarray(latents, np.float32)), dtype=float)


def choice_logits(params, latents, sound, subject: int = 0) -> np.ndarray:
    """(n,): the log-odds of B the choice network gives ``latents`` (n, latents, the values after the trial's update)
    and the current ``sound`` (n,), for ``subject`` (the all-mice network)."""
    _, _, choice = _programs(_n_subjects(params))
    emb = embedding(params, subject)
    latents = np.asarray(latents, np.float32)
    emb = np.zeros((latents.shape[0], 0), np.float32) if emb is None else np.tile(emb, (latents.shape[0], 1))
    return np.asarray(choice(params, latents, np.asarray(sound, np.float32), emb), dtype=float)


TRACE_COLUMNS = ('trial', 'stimulus', 'choice', 'correct')


def latent_trace(params, network: str, sessions, animal: str, session_index: int | None = None) -> pd.DataFrame:
    """One session of ``animal`` (its first in ``sessions``, a ``data.Sequences``, by default), trial by trial, as
    the network reads it, for Miller et al.'s Fig. 3d: ``TRACE_COLUMNS`` (the trial, its sound, the mouse's choice, 0
    A or 1 B, and whether it was correct, 1 or 0; NaN where the mouse did not respond) and each open latent's value
    after the trial's update (``latent <j>``), the value that trial's choice reads. The noiseless network, fed the
    mouse's own history (JAX). A latent's sign is arbitrary: multiply by its ``orientation`` to read it as more B
    choices upwards.

    Raises:
        ValueError: the animal has no sessions in ``sessions``, or none with ``session_index``.
    """
    from sound_categorisation.disrnn.data import NO_TARGET
    from sound_categorisation.disrnn.sweep import network_data
    one = sessions.session(animal, session_index)
    inputs, _, _ = network_data(one, network)
    target = np.asarray(one.targets[0], dtype=float).ravel()
    n = len(target)
    choice = np.where(target == NO_TARGET, np.nan, target)
    out = pd.DataFrame({'trial': np.arange(n),
                        'stimulus': np.asarray(one.features[0], dtype=float)[:, FEATURES.index('stimulus')],
                        'choice': choice})
    if one.categories:
        category = np.asarray(one.categories[0], dtype=float)
        out['correct'] = np.where(np.isnan(choice), np.nan, (choice == category).astype(float))
    else:
        out['correct'] = np.nan
    values = latent_values(params, inputs)[:n, 0, :]
    table = latent_table(bottleneck_table(params))
    for k in table.loc[table['open'], 'latent']:
        out[latent_name(k)] = values[:, int(k)]
    return out


def read_network(params, inputs, animals: Sequence[str], latents: pd.DataFrame, *,
                 points: int = DISRNN_RULE_POINTS) -> tuple:
    """One disRNN on its training sessions: ``(readouts, rules, choice_rules)`` for each open latent of ``latents``
    (its ``latent_table``) and each mouse (``READOUT_COLUMNS``, ``RULE_COLUMNS``, ``CHOICE_RULE_COLUMNS``).

    Args:
        params: The network's parameters.
        inputs: (trials, sequences, layout): its sequences (``sweep.network_data``).
        animals: Each sequence's mouse.
        latents: ``latent_table(bottleneck_table(params))``.
        points: Values of a latent each rule is drawn at.
    """
    open_ids = [int(j) for j in latents.loc[latents['open'], 'latent']]
    tables = ([], [], [])
    if open_ids:
        inputs = np.asarray(inputs, dtype=np.float32)
        values = latent_values(params, inputs)
        real = inputs[..., REAL] == 1
        before = previous_trials()
        for animal in sorted(set(animals)):
            columns = [j for j, a in enumerate(animals) if a == animal]
            seen = values[:, columns][real[:, columns]]
            subject = int(inputs[0, columns[0], SUBJECT])
            q = np.percentile(seen, [5, 10, 50, 90, 95], axis=0)
            for j in open_ids:
                _read_latent(params, j, q, subject, animal, before, points, tables)
    return tuple(pd.DataFrame(rows, columns=list(c)) for rows, c in
                 zip(tables, (READOUT_COLUMNS, RULE_COLUMNS, CHOICE_RULE_COLUMNS)))


def _read_latent(params, j: int, q: np.ndarray, subject: int, animal: str, before: np.ndarray, points: int, tables):
    readouts, rules, choice_rules = tables
    grid = np.linspace(q[0, j], q[4, j], points)
    n_before = len(before)
    states = np.tile(q[2], (n_before * points, 1))
    states[:, j] = np.tile(grid, n_before)
    step_inputs = np.zeros((n_before * points, N_LEADING + len(FEATURES)), dtype=np.float32)
    step_inputs[:, REAL] = 1.0
    step_inputs[:, SUBJECT] = subject
    step_inputs[:, N_LEADING + 1:] = np.repeat(before, points, axis=0)        # the sound itself stays 0
    deltas = step_latents(params, step_inputs, states)[:, j] - states[:, j]
    kept = []
    for k, (s, c, o) in enumerate(before):
        d = deltas[k * points:(k + 1) * points]
        kept.append(timescale(grid, d, q[1, j], q[3, j]))
        rules += [(animal, j, float(s), float(c), float(o), float(v), float(dv)) for v, dv in zip(grid, d)]
    retention = _nanmedian([r for r, _ in kept])
    scale = _nanmedian([t for _, t in kept])
    sounds = np.asarray(DISRNN_RULE_SOUNDS, dtype=float)
    choice_states = np.tile(q[2], (len(sounds) * points + 2, 1))
    choice_states[:len(sounds) * points, j] = np.tile(grid, len(sounds))
    choice_states[-2:, j] = (q[1, j], q[3, j])
    sound = np.concatenate([np.repeat(sounds, points), [0.0, 0.0]])
    logits = choice_logits(params, choice_states, sound, subject)
    choice_rules += [(animal, j, float(s), float(v), float(lg))
                     for s, v, lg in zip(sound[:-2], choice_states[:-2, j], logits[:-2])]
    readouts.append((animal, j, float(q[1, j]), float(q[2, j]), float(q[3, j]), retention, scale,
                     float(logits[-1] - logits[-2])))


def _nanmedian(values) -> float:
    """The median of the values that are not NaN (inf counts); NaN, without numpy's All-NaN warning, when none is:
    a latent whose values have no spread on the mouse's trials gives no timescale."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    return float(np.median(v)) if v.size else np.nan


# ── from the rules ───────────────────────────────────────────────────────────

def _network_keys(table: pd.DataFrame, own: Sequence[str]) -> list:
    """The columns that name a table's networks: ``round`` and ``task`` where it has them (a run's tables), else every
    column besides ``own``."""
    if {'round', 'task'} <= set(table.columns):
        return ['round', 'task']
    return [c for c in table.columns if c not in own]


def orientation(readouts: pd.DataFrame) -> pd.DataFrame:
    """+1 or -1 for each latent of each network in ``readouts``: the sign of its choice weight, the median over the
    mice (+1 at 0), so that once oriented a higher value means more B choices. Columns: the networks' keys,
    ``latent``, ``sign``."""
    keys = _network_keys(readouts, READOUT_COLUMNS) + ['latent']
    weight = readouts.groupby(keys)['choice_weight'].median()
    return weight.apply(lambda w: -1.0 if w < 0 else 1.0).rename('sign').reset_index()


def orient_trace(trace: pd.DataFrame, readouts: pd.DataFrame, round_name: str, task: int) -> pd.DataFrame:
    """``latent_trace``'s table with each ``latent <j>`` column signed by ``orientation`` (up: more B choices), for
    the network of round ``round_name`` ('choose' or 'score') and task ``task`` of ``readouts`` (a run's
    ``readouts.csv``). A latent the readouts do not have keeps its sign."""
    signs = orientation(readouts).set_index(['round', 'task', 'latent'])['sign']
    out = trace.copy()
    for column in [c for c in out if c.startswith('latent ')]:
        out[column] = out[column] * signs.get((round_name, int(task), int(column.split()[-1])), 1.0)
    return out


def n_open(bottlenecks: pd.DataFrame, threshold: float = DISRNN_OPEN_SIGMA) -> int:
    """How many latents of one network's ``bottleneck_table`` rows are open (their own sigma below ``threshold``):
    the rows ``plotting.disrnn.plot_bottlenecks(open_only=True)`` draws."""
    own = bottlenecks.loc[bottlenecks['bottleneck'] == 'latent', 'sigma']
    return int((own < threshold).sum())


def orient(table: pd.DataFrame, readouts: pd.DataFrame) -> pd.DataFrame:
    """``table`` (the rules, choice rules or readouts of networks in ``readouts``) with each latent signed by
    ``orientation``: ``state`` and ``delta`` times the sign; in readouts, ``choice_weight`` and the 10/50/90 % values
    too (the 10 % and 90 % values swapped where it flips). Raises for a latent ``readouts`` does not have."""
    signs = orientation(readouts)
    keys = [c for c in signs.columns if c != 'sign']
    absent = [k for k in keys if k not in table.columns]
    if absent:
        raise ValueError(f'the table lacks the columns that name its networks: {absent}')
    out = table.merge(signs, on=keys, how='left', validate='many_to_one')
    if out['sign'].isna().any():
        raise ValueError('a latent of the table has no readouts to orient it by')
    sign = out.pop('sign').to_numpy()
    for column in ('state', 'delta', 'choice_weight', 'p50'):
        if column in out:
            out[column] = out[column] * sign
    if {'p10', 'p90'} <= set(out.columns):
        low, high = out['p10'] * sign, out['p90'] * sign
        out['p10'], out['p90'] = np.where(sign > 0, low, high), np.where(sign > 0, high, low)
    return out[list(table.columns)]


def rule_split(rules: pd.DataFrame, readouts: pd.DataFrame) -> pd.DataFrame:
    """Per latent and mouse (``SPLIT_COLUMNS`` after the networks' keys): the update rule's mean change in one trial
    times the previous choice (+1 B), times the previous category (+1 for a sound above 0) and times the outcome (+1
    correct), over the rule's previous trials and values, each over the latent's 10-90 % range on that mouse's trials;
    ``category_share`` = |category| / (|category| + |choice|). Orient both tables first (``orient``) for signs that
    read alike across copies: then a positive ``choice`` moves the latent towards B after a B choice."""
    keys = _network_keys(rules, RULE_COLUMNS)
    by = keys + ['animal', 'latent']
    delta = rules['delta']
    terms = pd.DataFrame({'choice': np.sign(rules['prev_choice']) * delta,
                          'category': np.sign(rules['prev_stimulus']) * delta,
                          'outcome': np.sign(rules['prev_outcome']) * delta})
    out = pd.concat([rules[by], terms], axis=1).groupby(by)[list(terms.columns)].mean().reset_index()
    span = readouts[by].assign(span=(readouts['p90'] - readouts['p10']).abs())
    out = out.merge(span, on=by, how='left', validate='one_to_one')
    if out['span'].isna().any():
        raise ValueError('a latent of the rules has no readouts (its 10-90 % range)')
    for column in terms.columns:
        out[column] = out[column] / out['span'].where(out['span'] > 0)        # no range: NaN, not +-inf
    total = out['category'].abs() + out['choice'].abs()
    out['category_share'] = (out['category'].abs() / total).where(total > 0)
    return out[keys + list(SPLIT_COLUMNS)]
