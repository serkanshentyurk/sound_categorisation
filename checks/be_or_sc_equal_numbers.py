"""How well BE and SC can be told apart among accurate simulated mice, with equally many of each (thesis, section 4.2).

The classifier of Fig 4.2 C (sc-sbi-range) learns from every draw of both models. Among the draws that pass the
accuracy rule, SC is then about five times as common as BE under the final ranges, so it leans towards SC there. Here it
learns from, and is tested on, 500 passing draws of each model, for the first and for the final ranges
(`priors`: manuscript and learning), with the ten SBI statistics and cross-validation.

    python checks/sbi_statistics_final_ranges.py OUT_FOLDER     # first: makes the cohort of the final ranges
    python checks/be_or_sc_equal_numbers.py OUT_FOLDER          # about 7 minutes on four cores

Printed on 30 December 2026: first ranges BE 0.98-0.99 and SC 0.99; final ranges BE 0.84-0.86 and SC 0.81.
"""
import sys
from pathlib import Path

import numpy as np
import sbi_statistics_final_ranges as selection
from joblib import Parallel, delayed
from sound_categorisation.inference.prior_range import recognised
from sound_categorisation.models import priors
from sound_categorisation.settings import SBI_STATS

WANTED, BATCH = 500, {'be': 1000, 'sc': 400}


def passing_draws(model, number):
    """`WANTED` mice of `model` from the first ranges that pass the accuracy rule, and how many draws that took."""
    kept, drawn = [], 0
    while len(kept) < WANTED:
        _, theta = priors.sample_prior(model, 'manuscript', BATCH[model], np.random.default_rng([9, number, drawn]))
        rows = Parallel(n_jobs=-1, batch_size=8)(delayed(selection.simulate_one)(model, t, [9, number, drawn, i])
                                                 for i, t in enumerate(theta))
        for row in rows:
            drawn += 1
            if row is not None:
                kept.append(row)
            if len(kept) == WANTED:
                break
    return np.array(kept), drawn


if __name__ == '__main__':
    out = Path(sys.argv[1])
    saved = out / 'accurate_first.npz'
    if not saved.exists():
        (be, n_be), (sc, n_sc) = passing_draws('be', 0), passing_draws('sc', 1)
        np.savez_compressed(saved, X_be=be, X_sc=sc, n_be=n_be, n_sc=n_sc, columns=np.array(selection.COLS))
    first, final = np.load(saved), np.load(out / 'cohort_training.npz')
    columns = [selection.COLS.index(name) for name in SBI_STATS]
    print(f"first ranges: {WANTED} passing draws of {int(first['n_be'])} for BE and of {int(first['n_sc'])} for SC")
    for name, cohort in (('first', first), ('final', final)):
        mice = {model: cohort[f'X_{model}'][:WANTED, columns] for model in ('be', 'sc')}
        for seed in range(3):
            right = recognised(mice, seed=seed)
            print(f"{name} ranges, seed {seed}: BE {right['be'].mean():.3f}, SC {right['sc'].mean():.3f}")
