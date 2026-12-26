#!/usr/bin/env python
"""Run the pretrained BE and SC networks on any animals: each model's best parameters, its update-matrix error, and
the winning model (``inference.pretrained``). Nothing is trained.

    sc-sbi-pretrained DATA --networks FOLDER

DATA is a CSV in the lab's format (docs/lab_csv.md) or a behav_utils store (a folder: the snapshot, or anything
experiment.save wrote). FOLDER holds snpe_pooled_BE_uniform.pkl and snpe_pooled_SC_uniform.pkl; on the cluster:

    sc-sbi-pretrained my_mice.csv --networks /ceph/akrami/Serkan/Head_Fixed_Behavior/Data/Processed/snpe_networks/2026-12-thesis

START_HERE.md, "Run the pretrained networks", has the laptop version and how to read the output. The same steps one at
a time: notebooks/01_pretrained_networks.ipynb.

Prints the tables and writes them to <results root>/pretrained/<data name>/<run id>/, or to --output:

    results.csv      one row per animal: the winner, both update-matrix errors, the best parameters, a note
    parameters.csv   one row per animal, model and parameter: the best value and its 90 % interval
    sessions.csv     every session: used, or why not
    README.md        what each column means and what the networks cannot tell
    meta.json        the networks, the data, settings, versions and commit
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

from sound_categorisation.data.paths import build_metadata, start_run
from sound_categorisation.inference.pretrained import (
    ALPHA,
    PRESET,
    UNSURE_P,
    choose_animals,
    describe_networks,
    fit_pretrained,
    load_data,
    load_networks,
)
from sound_categorisation.settings import MODEL_ID_MIN_SESSIONS, SBI_N_CV_REPEATS

MIN_REPEATS = 6             # the smallest p of a Wilcoxon over 5 pairs is 0.0625: no winner could be called

README = """# BE and SC fits from the pretrained networks

Written by `sc-sbi-pretrained`. Data: `{data}`. Networks: `{networks}`.

## results.csv, one row per animal

| column | what it is |
|---|---|
| `n_sessions`, `n_trials` | the sessions used and their answered trials. `sessions.csv` lists every session and why it was left out |
| `winner` | BE or SC: the model with the lower update-matrix error, if `p_value` is below {alpha}; `Unclear` otherwise; `not fitted` with fewer than {min_sessions} sessions that qualify, or with stimuli on another scale |
| `p_value` | paired Wilcoxon over {n_repeats} repeats of the comparison, each with new random draws on the same sessions: not how likely the animal is to be BE or SC. A second run with other draws gives another p. In two runs of the thesis's 18 mice no call with p below {unsure_low} changed; two of the others did, one mouse going from 0.12 to 0.003 |
| `um_error_BE`, `um_error_SC` | the update-matrix error: parameters estimated from half of the sessions, the model simulated on the other half, mean squared difference between its update matrix and the animal's there. Both directions, mean over the repeats. Lower is better |
| `um_error_floor` | the same error between the animal's own two halves. A correct model scores about this |
| `um_error_no_history` | the same error for the animal's psychometric curve with no effect of the previous trial. A model that does not beat it adds nothing on these sessions |
| `BE_...`, `SC_...` | the best parameters: the median of the network's posterior given all the sessions used. `parameters.csv` adds the 5 % and 95 % points and the range the network was trained over |
| `note` | what to check before using the row (below) |

## The notes

- **p between {unsure_low} and {unsure_high}: other random draws can change this call.** Do not rest a conclusion on it.
- **neither model beats the curve with no trial history: the updating is too weak to show.** The winner is only the better
  of the two. It is no sign of a wrong model: the right one did not beat the curve either in 14 of 108 simulated BE mice
  with the thesis mice's parameters and trial counts.
- **outside what the network was trained on.** The named statistics of the animal lie outside the central 99 % of the
  simulations, so the network extrapolates, and the parameters are less certain than their intervals say. 16 of the
  thesis's 18 mice have such a note, mostly for the side bias (`mu`, the midpoint of the psychometric curve) or for
  `perseveration`: neither model has a parameter for these.

## The parameters

| parameter | model | what it is |
|---|---|---|
| `sigma_percep` | both | sensory noise (standard deviation, in units of the stimulus, -1 to 1) |
| `A_repulsion` | both | how strongly the previous sound pushes the perceived one away |
| `eta_learning` | BE | how far one trial moves the believed boundary |
| `eta_relax` | BE | how fast that belief relaxes back to flat |
| `gamma` | SC | how much of the two category distributions is kept from trial to trial (1: nothing is learned) |
| `sigma_update` | SC | how widely one sound changes them |

## What the networks cannot tell

- They know Uniform sessions only: {min_sessions} or 5 expert sessions of 250 to 600 answered trials (preset `{preset}` in
  `config.yaml`), with stimuli from -1 to 1 and the category boundary at 0.
- `eta_relax` and `gamma` cannot be recovered from Uniform sessions: their values stay near the middle of the range
  whatever the animal does. SC's `sigma_percep` and `sigma_update` are recovered moderately.
- The best parameters of a model mean little for an animal the model does not describe: compare its error with the
  floor and with no history first.
- `winner` is one vote. On simulated mice it called 13 % of the true SC mice BE and 1 % of the true BE mice SC. The
  thesis also asks the grid search (`sc-grid-search`, `sc-consensus`).
"""


def _shown(table: pd.DataFrame, formats: dict) -> str:
    """``table`` as text; ``formats`` = {column: function}; empty cells for NaN."""
    shown = table.copy()
    for column, form in formats.items():
        shown[column] = [form(v) if pd.notna(v) else '' for v in table[column]]
    return shown.to_string(index=False)


def print_fits(fits) -> None:
    """The results as four blocks: the comparison, each model's best parameters, the notes."""
    r = fits.results
    errors = [c for c in r.columns if c.startswith('um_error')]
    print('\nWinning model, and update-matrix errors on sessions the parameters were not estimated from (lower is better)')
    print(_shown(r[['animal', 'n_sessions', 'n_trials', 'winner', 'p_value', *errors]],
                 {'p_value': lambda p: '<0.001' if p < 0.001 else f'{p:.3f}', **dict.fromkeys(errors, '{:.5f}'.format)}))
    for model, rows in fits.parameters.groupby('model'):
        names = list(rows['parameter'].unique())
        best = rows.pivot(index='animal', columns='parameter', values='best')[names].reset_index()
        print(f'\nBest parameters, {model}')
        print(_shown(best, dict.fromkeys(names, '{:.3g}'.format)))
    print('\nNotes')
    for animal, note in zip(r['animal'], r['note']):
        if note:
            print(f'  {animal}: {note}')
    print('  eta_relax (BE) and gamma (SC) cannot be recovered from Uniform sessions: do not interpret them')


def make_folder(output: str | None, data: str) -> Path:
    """Where the tables go: ``output``, or a new run folder named after the data file."""
    if output is None:
        name = re.sub(r'[^A-Za-z0-9._-]+', '-', Path(data).expanduser().resolve().stem)
        try:
            return start_run('pretrained', name)
        except RuntimeError as e:                       # on the cluster without BEHAV_DATA_DIR
            raise RuntimeError(f'{e}\nOr say where the results go: --output FOLDER') from None
    folder = Path(output).expanduser()
    if (folder / 'results.csv').exists():
        raise ValueError(f'{folder} already holds a results.csv: give --output another folder')
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('data', help="a CSV in the lab's format, or a behav_utils store (a folder)")
    p.add_argument('--networks', required=True,
                   help='the folder with snpe_pooled_BE_uniform.pkl and snpe_pooled_SC_uniform.pkl')
    p.add_argument('--animals', nargs='+', default=None, help='only these animals (default: all)')
    p.add_argument('--stage', default=None, help="the full task's Stage in these data (default: Full_Task_Cont)")
    p.add_argument('--output', default=None, help='write into this folder instead of the results root')
    p.add_argument('--n-repeats', type=int, default=SBI_N_CV_REPEATS,
                   help=f'repeats of the comparison (default {SBI_N_CV_REPEATS}, as the thesis; at least {MIN_REPEATS})')
    p.add_argument('--jobs', type=int, default=1, help='animals at a time (your number of cores minus two; same numbers)')
    args = p.parse_args(argv)
    if args.n_repeats < MIN_REPEATS:
        p.error(f'--n-repeats must be at least {MIN_REPEATS}: with fewer pairs the test cannot give p < {ALPHA}')
    try:                                    # what a user can get wrong: one line, not a traceback
        networks = load_networks(args.networks)
        experiment = load_data(args.data)
        animals = choose_animals(experiment, args.animals)
        folder = make_folder(args.output, args.data)
    except (OSError, ValueError, ImportError, RuntimeError) as e:
        sys.exit(f'sc-sbi-pretrained: {e}')
    print(f'Networks: {args.networks}')
    for line in describe_networks(networks):
        print(f'  {line}')
    print(f'Data: {args.data} ({len(animals)} animals)')

    fits = fit_pretrained(experiment, networks, animals, stage=args.stage, n_repeats=args.n_repeats, jobs=args.jobs)
    fits.results.to_csv(folder / 'results.csv', index=False)
    fits.parameters.to_csv(folder / 'parameters.csv', index=False)
    fits.sessions.to_csv(folder / 'sessions.csv', index=False)
    (folder / 'README.md').write_text(README.format(
        data=args.data, networks=args.networks, alpha=ALPHA, min_sessions=MODEL_ID_MIN_SESSIONS, preset=PRESET,
        n_repeats=args.n_repeats, unsure_low=UNSURE_P[0], unsure_high=UNSURE_P[1]))
    meta = build_metadata('sbi_pretrained', vars(args), run_id=folder.name)
    meta['networks'] = {model: str(net.path) for model, net in networks.items()}
    (folder / 'meta.json').write_text(json.dumps(meta, indent=2, default=str))
    print_fits(fits)
    print(f'\nSaved in {folder} (README.md there explains every column)')


if __name__ == '__main__':
    main()
