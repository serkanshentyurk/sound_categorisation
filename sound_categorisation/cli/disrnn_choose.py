"""
sc-disrnn-choose: round 1 of the disRNN and GRU sweep -> ``chosen.csv``, and ``curves.csv`` for the figures (thesis
analysis 5; ``disrnn/choose.py`` says how). Between ``sc-disrnn-train --round choose`` and ``--round score``.

    sc-disrnn-choose --cohort all-mice --split session --run-id ID

Seconds, tables only (no JAX): it runs in either environment, on the laptop or the login node.
"""

from __future__ import annotations

import argparse


def main(argv=None):
    from sound_categorisation.disrnn.data import SPLITS

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True)
    p.add_argument('--split', required=True, choices=list(SPLITS))
    p.add_argument('--run-id', required=True)
    p.add_argument('--preset', default='model_id_uniform', help="sessions, as the BE/SC fits'")
    a = p.parse_args(argv)

    from sound_categorisation.data.paths import resolve_run
    from sound_categorisation.disrnn import choose, sweep
    from sound_categorisation.disrnn.data import load_folds

    directory = sweep.split_dir(resolve_run('disrnn', a.cohort, a.run_id), a.split)
    plan = sweep.read_plan(directory)
    folds = load_folds(a.cohort, a.split, preset=a.preset)
    curves = choose.read_round(directory, folds[0].train.animal_ids, len(folds), plan)
    table = choose.choose(curves, plan)
    out = directory / 'chosen.csv'
    table.to_csv(out, index=False)
    choose.curve_table(directory, folds[0].train.animal_ids, len(folds), plan).to_csv(directory / 'curves.csv',
                                                                                     index=False)
    summary = table.groupby(['kind', 'rule']).agg(networks=('network', 'size'), median_value=('value', 'median'),
                                                   median_step=('step', 'median'))
    print(summary.to_string())
    again = sweep.retried(directory, 'choose')
    n = sweep.choose_grid(folds[0].train.animal_ids, len(folds), plan).n
    print(f'networks trained again after diverging: {len(again)} of {n}'
          + (f' (tasks {", ".join(map(str, again))})' if again else ''))
    print(f'-> {out}')


if __name__ == '__main__':
    main()
