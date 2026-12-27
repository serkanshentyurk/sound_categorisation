"""
sc-disrnn-latents: the latents of the trained disRNNs (thesis analysis 5, step 6; ``disrnn/latents.py`` says how), read
as Miller et al. (2023) read theirs: which are open and what feeds them, and for the open ones their update rules,
timescales, choice rules and choice weights, mouse by mouse.

    sc-disrnn-latents --cohort all-mice --split session --run-id ID --jobs 4

Reads round 1 (every disRNN at the end of training, where ``sc-disrnn-choose`` takes it: the parameters round 1
keeps from 3 December 2026; without the tasks ``sc-disrnn-choose --skip`` left out) and round 2 (the scored
networks); the GRUs are not read. The rules are drawn for every open latent of round 2, and of round 1's all-mice
networks at the chosen strength and the ``--below`` next weaker ones (default 2), as the paper reads its rats across
strengths. Writes ``<split>/latents/``:

    bottlenecks.csv     every bottleneck's sigma, each round-1 and round-2 disRNN
    latents.csv         per latent of those networks: sigma, open, signature (reported, not used to count)
    edges.csv           each round-2 network's bottleneck graph
    readouts.csv        per open latent read and mouse: 10/50/90 % values, retention, timescale, choice weight
    rules.csv           the update rules of those latents
    choice_rules.csv    their choice rules
    meta_latents.json

Every table names its network by ``round`` and ``task`` (the task id of that round) with its fold, network, value
(the strength), step and copy. ``held.csv``, the signature count of runs read before 9 December 2026, is removed. Prints,
for the all-mice network, each open latent's sigma and update-rule split (``latents.rule_split``, oriented). Laptop
or cluster, in the sound_cat_disrnn environment; ``--jobs`` networks at a time, one thread each.
"""

from __future__ import annotations

import argparse
import json
import os
import time

from sound_categorisation.errors import one_line_errors


@one_line_errors
def main(argv=None):
    from sound_categorisation.disrnn.data import SPLITS
    from sound_categorisation.disrnn.latents import BELOW

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True)
    p.add_argument('--split', required=True, choices=list(SPLITS))
    p.add_argument('--run-id', required=True, help='the disrnn run')
    p.add_argument('--preset', default='model_id_uniform', help="sessions, as the BE/SC fits' and the training's")
    p.add_argument('--below', type=int, default=BELOW,
                   help='round 1: the all-mice network read at the chosen strength and this many weaker ones')
    p.add_argument('--jobs', type=int, default=1)
    a = p.parse_args(argv)
    if a.below < 0:
        p.error('--below must be 0 or more')
    from sound_categorisation.cli.disrnn_train import THREADS
    for name, value in THREADS.items():
        os.environ.setdefault(name, value)
    run(a)


def _ids(round_name: str, task: int, labels: dict, step: int) -> dict:
    return {'round': round_name, 'task': int(task), 'fold': int(labels['fold']), 'network': str(labels['network']),
            'value': float(labels['value']), 'step': int(step), 'copy': int(labels['copy'])}


def _tag(table, ids: dict):
    """``table`` with the network's ids as columns; a table column of the same name would be lost, so it fails."""
    clash = sorted(set(ids) & set(table.columns))
    if clash:
        raise ValueError(f'the table has columns named as the network ids: {clash}')
    return table.assign(**ids)


def _read(ids: dict, params, inputs, animals, table):
    from sound_categorisation.disrnn import latents
    return tuple(_tag(t, ids) for t in latents.read_network(params, inputs, animals, table))


def summary(open_latents, readouts, rules, network: str):
    """One row per open latent read of ``network`` (``open_latents``: rows of latents.csv): its round, strength, fold
    and copy, its sigma, its update-rule split (oriented; medians over the mice) and its timescale."""
    import pandas as pd

    from sound_categorisation.disrnn import latents
    readouts = readouts[readouts['network'] == network]
    if readouts.empty:
        return pd.DataFrame()
    rules = rules[rules['network'] == network]
    split = latents.rule_split(latents.orient(rules, readouts), latents.orient(readouts, readouts))
    keys = ['round', 'task', 'latent']
    per = split.groupby(keys)[['choice', 'category', 'outcome', 'category_share']].median()
    per['timescale'] = readouts.groupby(keys)['timescale'].median()
    names = open_latents[['round', 'task', 'value', 'fold', 'copy', 'latent', 'sigma']].drop_duplicates()
    table = names.merge(per.reset_index(), on=keys)
    table['round'] = pd.Categorical(table['round'], ['score', 'choose'], ordered=True)
    table = table.sort_values(['round', 'value', 'fold', 'copy', 'sigma'], ascending=[True, False, True, True, True])
    return table.drop(columns='task')


def run(a):
    import numpy as np
    import pandas as pd

    from sound_categorisation.data.paths import build_metadata, resolve_run
    from sound_categorisation.disrnn import choose, latents, sweep
    from sound_categorisation.disrnn.data import load_folds

    run_path = resolve_run('disrnn', a.cohort, a.run_id)
    directory = sweep.split_dir(run_path, a.split)
    plan = sweep.read_plan(directory)
    chosen = sweep.read_chosen(directory)
    folds = load_folds(a.cohort, a.split, preset=a.preset)
    animal_ids = folds[0].train.animal_ids
    skip = set(choose.read_skipped(directory))
    curves = choose.read_round(directory, animal_ids, len(folds), plan, skip=skip)
    grid = sweep.score_grid(sweep.score_rows(chosen), plan)
    absent = sweep.missing(directory, 'score', grid)
    if absent:
        raise SystemExit(f'{len(absent)} of {grid.n} round-2 networks are missing (first: {absent[:10]}); '
                         f'train them first (sc-disrnn-train --round score)')
    reads = latents.strengths_below(chosen, plan.strengths, sweep.ALL, below=a.below)
    t0 = time.time()

    bottlenecks, tables, jobs = [], [], []
    data = {}

    def network_data(fold, network):
        if (fold, network) not in data:
            inputs, _, animals = sweep.network_data(folds[fold].train, network)
            data[(fold, network)] = (inputs, list(animals))
        return data[(fold, network)]

    for task_id, task in sweep.choose_grid(animal_ids, len(folds), plan).all():
        kind, value = task['setting']
        if kind != 'disrnn' or task_id in skip:
            continue
        step = plan.steps[choose.chosen_step(kind, curves[(task['fold'], task['network'], kind, value)])]
        try:
            params, labels = sweep.load_choose(directory, task_id, step)
        except KeyError as e:
            raise SystemExit(f'round-1 task {task_id} kept no parameters ({e}): its round 1 ran before 3 December '
                             f'2026; train round 1 again in a new run') from None
        b = latents.bottleneck_table(params)
        ids = _ids('choose', task_id, labels, step)
        bottlenecks.append(_tag(b, ids))
        table = latents.latent_table(b)
        tables.append(_tag(table, ids))
        if task['network'] == sweep.ALL and np.isclose(reads.get(task['fold'], []), value).any():
            jobs.append((ids, params, *network_data(task['fold'], sweep.ALL), table))
    n_first = len(jobs)

    edges = []
    for task_id in range(grid.n):
        params, labels = sweep.load_scored(directory, task_id)
        if labels['kind'] != 'disrnn':
            continue
        ids = _ids('score', task_id, labels, labels['step'])
        b = latents.bottleneck_table(params)
        bottlenecks.append(_tag(b, ids))
        table = latents.latent_table(b)
        tables.append(_tag(table, ids))
        edges.append(_tag(latents.graph_edges(b), ids))
        jobs.append((ids, params, *network_data(labels['fold'], labels['network']), table))
    every = pd.concat(tables, ignore_index=True)
    scored = every[every['round'] == 'score']
    left_out = f' ({len(skip)} round-1 tasks left out, as sc-disrnn-choose did: {sorted(skip)})' if skip else ''
    print(f'disrnn/{a.cohort}/{run_path.name}/{a.split}: {len(every) - len(scored)} round-1 and {len(scored)} '
          f'round-2 latents read{left_out}; the open latents of {len(jobs) - n_first} scored networks and of '
          f'{n_first} round-1 all-mice networks run (strengths {reads}), {a.jobs} at a time')
    if a.jobs == 1:
        results = [_read(*job) for job in jobs]
    else:
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=a.jobs)(delayed(_read)(*job) for job in jobs)

    out = directory / 'latents'
    out.mkdir(exist_ok=True)
    (out / 'held.csv').unlink(missing_ok=True)                     # the count of runs read before 9 December 2026
    pd.concat(bottlenecks, ignore_index=True).to_csv(out / 'bottlenecks.csv', index=False)
    every.to_csv(out / 'latents.csv', index=False)
    pd.concat(edges, ignore_index=True).to_csv(out / 'edges.csv', index=False)
    written = {}
    for k, name in enumerate(('readouts', 'rules', 'choice_rules')):
        parts = [r[k] for r in results if len(r[k])]
        columns = {'readouts': latents.READOUT_COLUMNS, 'rules': latents.RULE_COLUMNS,
                   'choice_rules': latents.CHOICE_RULE_COLUMNS}[name]
        written[name] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=list(columns))
        written[name].to_csv(out / f'{name}.csv', index=False)
    meta = build_metadata('disrnn_latents', vars(a), run_id=run_path.name)
    (out / 'meta_latents.json').write_text(json.dumps(meta, indent=2, default=str))

    n_open = scored.groupby('task')['open'].sum()
    print(f'open latents per scored network: median {n_open.median():g}, {n_open.min()} to {n_open.max()}')
    table = summary(every[every['open']], written['readouts'], written['rules'], sweep.ALL)
    if len(table):
        print('the all-mice network, each open latent read: its sigma, and its change in one trial with the previous '
              'choice, category and outcome over its 10-90 % range (oriented: > 0 towards B after B; medians over '
              'the mice), the category share and the timescale in trials')
        with pd.option_context('display.width', 160):
            print(table.round(3).assign(value=table['value']).to_string(index=False, formatters={'value': '{:g}'.format}))
    print(f'done in {time.time() - t0:.0f} s -> {out}')


if __name__ == '__main__':
    main()
