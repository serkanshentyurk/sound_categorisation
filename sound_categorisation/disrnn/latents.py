"""Reading the trained disRNNs of thesis analysis 5 (step 6): which latents are open, what feeds them, which hold
across copies and strengths, and, for those, how they update, how fast, and how they move the choice.

Tables from the parameters (numpy and pandas, no JAX):

    bottleneck_table(params)        every bottleneck's sigma, one row each: ``latent`` (the latent itself),
                                    ``update_input`` (an input into a latent's update network), ``update_latent`` (a
                                    latent into another's), ``choice`` (a latent into the choice network), and for the
                                    all-mice network ``subject`` (the embedding's own), ``update_subject``,
                                    ``choice_subject``
    latent_table(bottlenecks)       one row per latent: its sigma, open or not, and its signature
    graph_edges(bottlenecks)        the bottleneck graph: the library's rule (``bottleneck_graph``) at this threshold,
                                    with the subject and the sound's own path to the choice
    open_counts(bottlenecks)        per network, its open latents and open update bottlenecks (the paper's Fig. A3)
    held_signatures(latents, ...)   which signatures hold across the copies at the chosen strength
    count_latents(latents, held)    which latents of the scored networks count

``read_network`` runs one network (JAX, imported there; the noiseless network, ``sweep.constructors``'s
``make_quiet``): its latents fed the mouse's own history, and for each open latent and mouse its 10/50/90 % values,
update rule, timescale, choice rule and choice weight. In the rules, ``state`` is the latent's value (``value`` names
a network's strength in the run's tables).

A latent is open when its bottleneck's sigma is below ``settings.DISRNN_OPEN_SIGMA`` (0.3, the paper's Appendix B).
Its signature names what it reads and what reads it: the inputs open into its update network (``subject`` for the
all-mice network's subject embedding), ``latents`` if another open latent feeds it, and ``choice`` if it reaches the
choice, e.g. ``prev_choice+prev_outcome|-|choice``. Latents have no order across trainings, so the plan's rule (a
latent counts if it is open in all three copies at the chosen strength; until 6 December 2026 also at the strengths
next to it) is read by signature: a signature holds ``n`` times if every copy at that strength has at least ``n``
open latents with it (round 1's networks, at the end of training). A scored network's latents then count up to that
number per signature, the most open first. The thesis reads them on the all-mice network, which on the synthetic
check closed its latents one by one as the strength rose; the one-mouse disRNNs there overfitted at the weak
strengths and closed every latent from 10^-2, so they are reported for fit only.

The rules are drawn at the mouse's own latent values: each latent over its 5-95 % range on the fold's training
sessions, the others at their medians. Update rule: for each previous trial (a sound in
``settings.DISRNN_RULE_STIMULI``, either choice, the outcome that choice earned), the latent's change in one step.
Timescale: the update rule's slope over the latent's 10-90 % range gives its retention r = 1 + slope, and -1/ln(r)
trials (inf for r >= 1, 0 for r <= 0); the median over the previous trials. Choice rule: the log-odds of B at each
sound in ``settings.DISRNN_RULE_SOUNDS``; choice weight: its change from the latent's 10 % value to its 90 % value at
sound 0.
"""

from __future__ import annotations

from collections import Counter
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
)

ONE, ALL_MICE = 'hk_disentangled_rnn', 'multisubject_dis_rnn'    # the parameters' modules (networks.DisRnnOne/All)
BOTTLENECKS = ('latent', 'update_input', 'update_latent', 'choice', 'subject', 'update_subject', 'choice_subject')
BOTTLENECK_COLUMNS = ('bottleneck', 'latent', 'source', 'sigma')
LATENT_COLUMNS = ('latent', 'sigma', 'open', 'inputs', 'from_latents', 'to_choice', 'signature')
HELD_COLUMNS = ('fold', 'network', 'value', 'signature', 'lower', 'chosen', 'higher', 'held')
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


def graph_edges(bottlenecks: pd.DataFrame, threshold: float = DISRNN_OPEN_SIGMA) -> pd.DataFrame:
    """The bottleneck graph as edges (``source``, ``target``), by the library's rule (``bottleneck_graph.
    get_bottleneck_graph``: only open latents, each with its own loop) at ``threshold``, plus what the library's
    graph does not know: the sound's path to the choice (always open, no bottleneck) and, for the all-mice network,
    the subject embedding (its dimensions that pass its own bottleneck and then the next one)."""
    b = bottlenecks
    open_latents = set(b[(b['bottleneck'] == 'latent') & (b['sigma'] < threshold)]['latent'])
    subjects = _open_subjects(b, threshold)
    edges = []
    for j in sorted(open_latents):
        target = latent_name(j)
        here = b[b['latent'] == j]
        edges += [(name, target) for name in _open(here, 'update_input', threshold)['source']]
        if subjects & set(_open(here, 'update_subject', threshold)['source']):
            edges.append(('subject', target))
        edges += [(name, target) for name in _open(here, 'update_latent', threshold)['source']
                  if int(name.split()[-1]) in open_latents]
        edges.append((target, target))
        if _open(here, 'choice', threshold).shape[0]:
            edges.append((target, 'choice'))
    if subjects & set(_open(b, 'choice_subject', threshold)['source']):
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


def held_signatures(latents: pd.DataFrame, chosen: pd.DataFrame, strengths: Sequence[float]) -> pd.DataFrame:
    """Per fold, network and chosen disRNN strength (``chosen.csv``, either rule): each signature open at any of the
    strengths read, the smallest count over the copies at the strength below the chosen one, the chosen one and the
    one above (``lower``, ``chosen``, ``higher``; NaN past the grid's ends), and ``held``, the count at the chosen
    strength: a latent counts when every copy there has it. The neighbours are reported, not required (6 December
    2026): on the synthetic mice the all-mice network's counts fall by about one latent per strength step, so
    requiring them would count only what the stronger neighbour keeps.

    Args:
        latents: ``latent_table`` rows of round 1 with ``fold``, ``network``, ``value`` and ``copy``: every copy at
            each strength (at the step ``choose`` takes it).
        chosen: ``chosen.csv``.
        strengths: The plan's strengths.

    Raises:
        ValueError: a chosen strength is not one of ``strengths``, or a strength to read has no networks.
    """
    grid = sorted(float(s) for s in strengths)
    rows = []
    picks = chosen[chosen['kind'] == 'disrnn'][['fold', 'network', 'value']].drop_duplicates()
    for pick in picks.sort_values(['fold', 'network', 'value']).itertuples(index=False):
        at = [k for k, s in enumerate(grid) if np.isclose(s, pick.value)]
        if not at:
            raise ValueError(f'chosen strength {pick.value} is not one of the plan\'s {grid}')
        k = at[0]
        where = {'lower': grid[k - 1] if k > 0 else None, 'chosen': grid[k],
                 'higher': grid[k + 1] if k + 1 < len(grid) else None}
        counts = {}
        for label, value in where.items():
            if value is None:
                continue
            here = latents[(latents['fold'] == pick.fold) & (latents['network'] == pick.network)
                           & np.isclose(latents['value'], value)]
            if here.empty:
                raise ValueError(f'no round-1 networks of fold {pick.fold}, {pick.network}, strength {value}')
            per_copy = [Counter(c.loc[c['open'], 'signature']) for _, c in here.groupby('copy')]
            counts[label] = {s: min(c.get(s, 0) for c in per_copy) for s in set().union(*per_copy)}
        for signature in sorted(set().union(*[set(c) for c in counts.values()])):
            found = {label: (counts[label].get(signature, 0) if label in counts else np.nan) for label in where}
            held = int(found['chosen'])
            rows.append({'fold': int(pick.fold), 'network': pick.network, 'value': float(pick.value),
                         'signature': signature, **found, 'held': held})
    return pd.DataFrame(rows, columns=list(HELD_COLUMNS))


def count_latents(latents: pd.DataFrame, held: pd.DataFrame) -> pd.Series:
    """For ``latent_table`` rows of round 2 (with ``fold``, ``network``, ``value``, ``task``): whether each latent
    counts. Per network and signature, the ``held`` most open latents with it count."""
    counted = pd.Series(False, index=latents.index)
    limits = {(int(r.fold), r.network, round(float(r.value), 12), r.signature): int(r.held)
              for r in held.itertuples(index=False)}
    for (_, fold, network, value), group in latents[latents['open']].groupby(['task', 'fold', 'network', 'value']):
        for signature, rows in group.groupby('signature'):
            n = limits.get((int(fold), network, round(float(value), 12), signature), 0)
            counted.loc[rows.sort_values('sigma').index[:n]] = True
    return counted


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
    retention = float(np.nanmedian([r for r, _ in kept]))
    scale = float(np.nanmedian([t for _, t in kept]))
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
