"""
sc-disrnn-latents: the latents of the trained disRNNs (thesis analysis 5, step 6; ``disrnn/latents.py`` says how):
which are open, what feeds them, which hold across the copies, and for the scored networks their update rules,
timescales, choice rules and choice weights, mouse by mouse.

    sc-disrnn-latents --cohort all-mice --split session --run-id ID --jobs 4

Reads round 1 (every disRNN at the end of training, where ``sc-disrnn-choose`` takes it: the parameters round 1
keeps from 3 December 2026; without the tasks ``sc-disrnn-choose --skip`` left out) and round 2 (the scored
networks); the GRUs are not read. Writes ``<split>/latents/``:

    bottlenecks.csv     every bottleneck's sigma, each round-1 and round-2 disRNN
    latents.csv         per latent of those networks: sigma, open, signature; ``counted`` for round 2
    held.csv            per fold, network and chosen strength: how often each signature holds
    edges.csv           each round-2 network's bottleneck graph
    readouts.csv        per round-2 open latent and mouse: 10/50/90 % values, retention, timescale, choice weight
    rules.csv           the update rules of those latents
    choice_rules.csv    their choice rules
    meta_latents.json

Every table but ``held.csv`` names its network by ``round`` and ``task`` (the task id of that round) with its fold,
network, value (the strength), step and copy. Laptop or cluster, in the sound_cat_disrnn environment; ``--jobs``
networks at a time, one thread each.
"""

from __future__ import annotations

import argparse
import json
import os
import time


def main(argv=None):
    from sound_categorisation.disrnn.data import SPLITS

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True)
    p.add_argument('--split', required=True, choices=list(SPLITS))
    p.add_argument('--run-id', required=True, help='the disrnn run')
    p.add_argument('--preset', default='model_id_uniform', help="sessions, as the BE/SC fits' and the training's")
    p.add_argument('--jobs', type=int, default=1)
    a = p.parse_args(argv)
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


def _read(task: int, params, labels: dict, inputs, animals, table):
    from sound_categorisation.disrnn import latents
    ids = _ids('score', task, labels, labels['step'])
    return tuple(_tag(t, ids) for t in latents.read_network(params, inputs, animals, table))


def run(a):
    import pandas as pd

    from sound_categorisation.data.paths import build_metadata, resolve_run
    from sound_categorisation.disrnn import choose, latents, sweep
    from sound_categorisation.disrnn.data import load_folds

    run_path = resolve_run('disrnn', a.cohort, a.run_id)
    directory = sweep.split_dir(run_path, a.split)
    plan = sweep.read_plan(directory)
    chosen = pd.read_csv(directory / 'chosen.csv')
    folds = load_folds(a.cohort, a.split, preset=a.preset)
    animal_ids = folds[0].train.animal_ids
    skip = set(choose.read_skipped(directory))
    curves = choose.read_round(directory, animal_ids, len(folds), plan, skip=skip)
    grid = sweep.score_grid(sweep.score_rows(chosen), plan)
    absent = sweep.missing(directory, 'score', grid)
    if absent:
        raise SystemExit(f'{len(absent)} of {grid.n} round-2 networks are missing (first: {absent[:10]}); '
                         f'train them first (sc-disrnn-train --round score)')
    t0 = time.time()

    bottlenecks, tables = [], []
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
        tables.append(_tag(latents.latent_table(b), ids))
    first = pd.concat(tables, ignore_index=True)
    held = latents.held_signatures(first, chosen, plan.strengths)

    scored, edges, jobs = [], [], []
    for task_id in range(grid.n):
        params, labels = sweep.load_scored(directory, task_id)
        if labels['kind'] != 'disrnn':
            continue
        ids = _ids('score', task_id, labels, labels['step'])
        b = latents.bottleneck_table(params)
        bottlenecks.append(_tag(b, ids))
        table = latents.latent_table(b)
        scored.append(_tag(table, ids))
        edges.append(_tag(latents.graph_edges(b), ids))
        inputs, _, animals = sweep.network_data(folds[labels['fold']].train, labels['network'])
        jobs.append((task_id, params, labels, inputs, list(animals), table))
    second = pd.concat(scored, ignore_index=True)
    second['counted'] = latents.count_latents(second, held)
    left_out = f' ({len(skip)} round-1 tasks left out, as sc-disrnn-choose did: {sorted(skip)})' if skip else ''
    print(f'disrnn/{a.cohort}/{run_path.name}/{a.split}: {len(first)} round-1 and {len(second)} round-2 latents '
          f'read{left_out}; the open latents of {len(jobs)} scored networks run, {a.jobs} at a time')
    if a.jobs == 1:
        results = [_read(*job) for job in jobs]
    else:
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=a.jobs)(delayed(_read)(*job) for job in jobs)

    out = directory / 'latents'
    out.mkdir(exist_ok=True)
    pd.concat(bottlenecks, ignore_index=True).to_csv(out / 'bottlenecks.csv', index=False)
    pd.concat([first, second], ignore_index=True).to_csv(out / 'latents.csv', index=False)
    held.to_csv(out / 'held.csv', index=False)
    pd.concat(edges, ignore_index=True).to_csv(out / 'edges.csv', index=False)
    for k, name in enumerate(('readouts', 'rules', 'choice_rules')):
        parts = [r[k] for r in results if len(r[k])]
        columns = {'readouts': latents.READOUT_COLUMNS, 'rules': latents.RULE_COLUMNS,
                   'choice_rules': latents.CHOICE_RULE_COLUMNS}[name]
        table = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=list(columns))
        table.to_csv(out / f'{name}.csv', index=False)
    meta = build_metadata('disrnn_latents', vars(a), run_id=run_path.name)
    (out / 'meta_latents.json').write_text(json.dumps(meta, indent=2, default=str))

    n_open = second.groupby('task')['open'].sum()
    print(f'open latents per scored network: median {n_open.median():g}, {n_open.min()} to {n_open.max()}; '
          f'counted: {int(second["counted"].sum())} of {int(second["open"].sum())} open')
    print(f'done in {time.time() - t0:.0f} s -> {out}')


if __name__ == '__main__':
    main()
