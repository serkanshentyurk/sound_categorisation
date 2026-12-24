"""
Chapter 3's inputs: the snapshot's expert mice and the switch runs of both Hard designs, as ``runs.yaml`` pins
them. Only the build cells use it; the figure cells read ``data/``.

    from behaviour_runs import *

The expert mice are model identification's (``cohort.select_animals`` on the register's cohort, preset
``model_id_uniform``, at least four sessions, without the animals ``config.yaml`` leaves out), as in notebook 10
(``nb_setup.expert_animals``, whose few lines this repeats so that a figure does not import a notebook's setup).
A switch run that holds an animal ``config.yaml`` leaves out stops the figure: its pooled curves include it.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from common import RUNS, SYNTHETIC, drop_excluded, find_run

__all__ = ['EXPERT_PRESET', 'SWITCH_TABLES', 'switch_runs', 'read_switches', 'biased_mice', 'design_of',
           'load_experiment', 'expert_animals']

EXPERT_PRESET = 'model_id_uniform'      # expert Uniform sessions without light: the ones model identification fits
SWITCH_TABLES = ('animals', 'bias', 'convergence', 'overnight', 'pre_post', 'psychometrics', 'sessions')


def switch_runs(*, required: bool = True) -> dict:
    """{cohort: run directory} of the ``switch_adaptation`` runs in the register (blocks: behaviour1; daily
    alternation: opto1)."""
    return {cohort: find_run('switch_adaptation', cohort, run_id, required=required)
            for cohort, run_id in RUNS['switch_adaptation'].items()}


def read_switches(runs: dict, names=SWITCH_TABLES) -> dict:
    """{table: the runs' ``switches/<table>.csv`` one after the other} (each row keeps its ``cohort``); a table
    no run has is empty. A run holding an animal config.yaml leaves out stops the figure (``drop_excluded``)."""
    out = {}
    for name in names:
        frames = [drop_excluded(pd.read_csv(p), 'animal', f'{Path(r).name} switches/{name}', pooled=True)
                  for r in runs.values() if r is not None and (p := Path(r) / 'switches' / f'{name}.csv').exists()]
        frames = [f for f in frames if len(f)]
        out[name] = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return out


def biased_mice(bias: pd.DataFrame) -> list:
    """The mice the switch run's bias check calls biased (``bias.csv``, the one list every report uses)."""
    if not len(bias):
        return []
    flag = bias['biased_animal'].astype(str).str.lower().isin(['true', '1', '1.0'])
    return sorted(set(bias.loc[flag, 'animal']))


def design_of(animals: pd.DataFrame) -> dict:
    """{animal: 'blocked' or 'daily'} from the switch run's ``animals.csv``."""
    return animals.groupby('animal')['design'].first().to_dict() if len(animals) else {}


def load_experiment():
    """The real snapshot, or the synthetic experiment under ``SC_NB_SYNTHETIC=1``."""
    if SYNTHETIC:
        from sound_categorisation.data.cohort import ensure_presets
        from sound_categorisation.data.synthetic import synthetic_experiment
        ensure_presets()
        return synthetic_experiment()
    from sound_categorisation.data.cohort import load_experiment_any
    return load_experiment_any()


def expert_animals(experiment) -> dict:
    """{animal: its expert sessions without light}: the mice and sessions model identification fits
    (``select_animals`` on the register's cohort). Synthetic sessions are too short for the preset's 250-trial
    threshold, so under ``SC_NB_SYNTHETIC`` each synthetic animal's last five regular Uniform sessions stand in."""
    from behav_utils import select_sessions
    if SYNTHETIC:
        out = {}
        for aid, animal in sorted(experiment.animals.items()):
            sessions = (select_sessions(animal, preset=EXPERT_PRESET)
                        or select_sessions(animal, distribution='Uniform', session_type='regular', last_n=5))
            if sessions:
                out[aid] = sessions
        return out
    from sound_categorisation.data.cohort import select_animals
    records, _ = select_animals(RUNS['cohort'], preset=EXPERT_PRESET, experiment=experiment)
    return {r.animal_id: r.sessions for r in sorted(records, key=lambda r: r.animal_id)}
