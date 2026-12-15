"""
Shared setup for the notebooks: which cohorts, which run, and loaders for a run's tables.

    from nb_setup import *

Notebooks READ tables that the `sc-*` commands wrote; they do not recompute. Every notebook opens a run
with `open_run(report, cohort)` ('latest' unless `SC_NB_RUN` is set) and draws from its CSVs. Two
exceptions use `load_experiment()`: a single-animal cell per notebook that walks the library pipeline so the
numbers are traceable, and notebook 10, which computes point estimates (no resampling) for the expert
sessions without light (`expert_animals`: the mice and sessions model identification fits).

Environment switches:
    SC_NB_SYNTHETIC=1   read the synthetic runs (`sc-make-synthetic-run`) and the in-memory synthetic
                        experiment instead of the real cohorts — what CI uses
    SC_NB_RUN=<id>      a run id instead of 'latest'
    SC_NB_GRU_RUN=<id>  notebooks 14 and 15: a GRU-only disrnn run (sc-disrnn-train --gru-only) whose GRU replaces
                        the disrnn run's own (``gru_tables``)
    SC_RESULTS_ROOT / SC_DATA_ROOT   as everywhere else (see sound_categorisation/data/paths.py)
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from behav_utils.plotting import COLOURS, PALETTE, apply_style
from sound_categorisation.data.paths import REPO_ROOT, data_root, resolve_run, results_root
from sound_categorisation.reports.tables import normalise_site

SYNTHETIC = os.environ.get('SC_NB_SYNTHETIC', '') not in ('', '0')
RUN = os.environ.get('SC_NB_RUN', 'latest')
GRU_RUN = os.environ.get('SC_NB_GRU_RUN') or None

if SYNTHETIC:
    OPTO_COHORT, SWITCH_COHORT, MODEL_COHORT = 'synthetic', 'synthetic', 'synthetic_uniform'
    VALIDATION_COHORT = 'synthetic_uniform'
else:
    OPTO_COHORT, SWITCH_COHORT, MODEL_COHORT = 'opto1-cohort', 'behaviour1-cohort', 'all-mice'
    VALIDATION_COHORT = 'synthetic_uniform_learning_k100'   # read by notebooks 11 (noise floor) and 91

apply_style()
pd.set_option('display.width', 160)
pd.set_option('display.max_columns', 40)
pd.set_option('display.precision', 3)

GENOTYPE_COLOUR = {'wt': PALETTE[0], 'het': PALETTE[1], 'unknown': '0.5'}


def banner() -> None:
    mode = 'SYNTHETIC (SC_NB_SYNTHETIC=1)' if SYNTHETIC else 'real cohorts'
    print(f'mode: {mode} | results root: {results_root()} | data root: {data_root()} | run: {RUN}')


# ── runs ─────────────────────────────────────────────────────────────────────

def open_run(report: str, cohort: str, run: str = RUN) -> Path:
    """The run directory for (report, cohort); a readable error naming the command that creates it."""
    try:
        path = resolve_run(report, cohort, run)
    except FileNotFoundError as e:
        hint = {'opto_contrasts': f'sc-reports opto-contrasts --all --cohort {cohort}   (or sc-reports battery)',
                'switch_adaptation': f'sc-reports switch-adaptation --cohort {cohort}',
                'light_artefact': f'sc-reports light-artefact --cohort {cohort}',
                'model_identification': 'slurm/submit.sh grid-search / condition, then sc-consensus (see docs/runs.md)',
                'noise_floor': f'sc-noise-floor --cohort {cohort}',
                'blocked_update': f'sc-blocked-update --cohort {cohort} --fits all-mice/<model-identification run id>',
                'hard_predictions': f'sc-hard-predictions --cohort {cohort} --fits all-mice/<model-identification run id>',
                'disrnn': f'sc-disrnn-train, sc-disrnn-choose, sc-disrnn-score, sc-disrnn-latents --cohort {cohort} '
                          f'(docs/runs.md, "disRNN and the GRU")',
                }.get(report, 'see docs/runs.md')
        raise FileNotFoundError(f'{e}\nNo {report} run for cohort {cohort!r}. Create one with:\n    {hint}'
                                + ('\n(or set SC_NB_SYNTHETIC=1 after sc-make-synthetic-run)' if not SYNTHETIC else ''))
    print(f'{report}/{cohort}/{path.name}')
    return path


def _read_all(run: Path, name: str, exclude_group: bool = True) -> pd.DataFrame:
    files = sorted(glob.glob(str(run / '**' / f'{name}.csv'), recursive=True))
    if exclude_group:
        files = [f for f in files if '/group/' not in f]
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return normalise_site(df) if name in ('contrasts', 'levels', 'equivalence', 'group_rows', 'group_tests',
                                          'trajectory') else df


def load_contrasts(run: Path) -> pd.DataFrame:
    """Every per-animal contrasts.csv of an opto-contrasts run, one frame (columns include distribution,
    site (ppc | alm_uni | alm_bi), trial_class, kind, unit, stat, diff, ci_lo, ci_hi, boot_p, perm_p)."""
    return _read_all(run, 'contrasts')


def load_equivalence(run: Path) -> pd.DataFrame:
    """Every per-animal equivalence.csv: the within contrast (trials unit) against the margins set in advance,
    one row per animal, condition and statistic, with the verdict. Empty for a run made before the table
    existed."""
    return _read_all(run, 'equivalence')


def load_levels(run: Path) -> pd.DataFrame:
    """Every per-animal levels.csv: the observed value of each stat in each condition the contrasts were
    built from — (kind, phase) names the condition, e.g. within/non_opto = laser-off trials of opto sessions."""
    return _read_all(run, 'levels')


def load_group(run: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(group_rows, group_tests) across every condition of an opto run."""
    return _read_all(run, 'group_rows', exclude_group=False), _read_all(run, 'group_tests', exclude_group=False)


def load_trajectory(run: Path) -> pd.DataFrame:
    """Per-session trajectory rows of an opto run (one copy per session)."""
    t = _read_all(run, 'trajectory')
    if len(t):
        t = t.drop_duplicates(subset=['animal', 'session_idx', 'trial_class'])
    return t


def condition_dir(run: Path, distribution: str, site: str = 'ppc', trial_class: str = 'opto') -> Path:
    """<run>/<distribution>/<site>_<trial_class>, site in ppc | alm_uni | alm_bi."""
    return run / distribution / f'{site}_{trial_class}'


def load_readouts(run: Path, animal: str, distribution: str, site: str = 'ppc', trial_class: str = 'opto') -> dict:
    """The readouts.npz of one animal/condition as a dict of arrays (keys like
    'opto__non_opto__curve_x', 'masking__opto__um'); empty if the run was --fast."""
    f = condition_dir(run, distribution, site, trial_class) / animal / 'readouts.npz'
    if not f.exists():
        return {}
    z = np.load(f, allow_pickle=True)
    return {k: z[k] for k in z.files}


def load_switches(run: Path) -> dict:
    """The switch-adaptation tables: switches, convergence, sessions, overnight, animals, bias, psychometrics,
    psychometric_curves, and pre_post (blocked switches only)."""
    d = run / 'switches'
    return {f.stem: pd.read_csv(f) for f in sorted(d.glob('*.csv'))}


def load_light_artefact(run: Path, distribution: str = 'Uniform') -> dict:
    """The light-artefact tables for one distribution: contrasts (light-on − off per set and stat, plus
    kind='site_dod'), levels, bins (P(B) per stimulus bin on vs off), group_rows, group_tests."""
    d = run / distribution
    out = {'contrasts': _read_all(d, 'light_contrasts'), 'levels': _read_all(d, 'levels'),
           'bins': _read_all(d, 'choice_by_bin')}
    out['group_rows'] = pd.read_csv(d / 'group' / 'group_rows.csv') if (d / 'group' / 'group_rows.csv').exists() else pd.DataFrame()
    out['group_tests'] = pd.read_csv(d / 'group' / 'group_tests.csv') if (d / 'group' / 'group_tests.csv').exists() else pd.DataFrame()
    return out


def load_validation_tables(run: Path) -> dict:
    """Every CSV that sc-validation-tables (``<run>/tables/``) and sc-sbi-check
    (``<run>/network_check/``) wrote into a validation run, by file stem; the network checks are
    keyed ``check_<label>`` and the session comparisons keep their ``sessions_...`` stem."""
    out = {}
    for p in sorted((run / 'tables').glob('*.csv')):
        out[p.stem] = pd.read_csv(p)
    for p in sorted((run / 'network_check').glob('*.csv')):
        out[p.stem if p.stem.startswith('sessions_') else f'check_{p.stem}'] = pd.read_csv(p)
    return out


def load_consensus(run: Path, distribution: str = 'uniform') -> tuple[pd.DataFrame, str]:
    """(assignments, summary text) of a model-identification run for one distribution."""
    d = run / 'consensus' / distribution
    return pd.read_csv(d / 'assignments.csv'), (d / 'summary.txt').read_text()


# ── the experiment (for the single-animal pipeline cells) ───────────────────

def load_experiment():
    """The real snapshot, or the synthetic experiment under SC_NB_SYNTHETIC=1."""
    if SYNTHETIC:
        from sound_categorisation.data.cohort import ensure_presets
        from sound_categorisation.data.synthetic import synthetic_experiment
        ensure_presets()
        return synthetic_experiment()
    from sound_categorisation.data.cohort import load_experiment_any
    return load_experiment_any()


EXPERT_PRESET = 'model_id_uniform'      # expert Uniform sessions without light: the ones model identification fits


def expert_sessions(animal) -> list:
    """The animal's expert sessions without light (the ``model_id_uniform`` preset). Synthetic sessions are too
    short for its 250-trial threshold, so under SC_NB_SYNTHETIC the last five regular Uniform sessions stand in."""
    from behav_utils import select_sessions
    sessions = select_sessions(animal, preset=EXPERT_PRESET)
    if not sessions and SYNTHETIC:
        sessions = select_sessions(animal, distribution='Uniform', session_type='regular', last_n=5)
    return sessions


def expert_animals(experiment) -> dict:
    """{animal: its expert sessions without light}: the mice and sessions model identification fits, from
    ``cohort.select_animals`` on MODEL_COHORT (the ``model_id_uniform`` preset, aborted trials dropped, at least
    ``MODEL_ID_MIN_SESSIONS`` sessions). Under SC_NB_SYNTHETIC: every synthetic animal with ``expert_sessions``."""
    if SYNTHETIC:
        return {aid: s for aid, a in sorted(experiment.animals.items()) if (s := expert_sessions(a))}
    from sound_categorisation.data.cohort import select_animals
    records, _ = select_animals(MODEL_COHORT, preset=EXPERT_PRESET, experiment=experiment)
    return {r.animal_id: r.sessions for r in sorted(records, key=lambda r: r.animal_id)}


def cohorts_by_animal(animals) -> dict:
    """{animal: its cohort in config.yaml}, the smallest cohort that lists it (so not the umbrella 'all-mice');
    'synthetic' for every animal under SC_NB_SYNTHETIC, '?' for an animal no cohort lists."""
    if SYNTHETIC:
        return {aid: 'synthetic' for aid in animals}
    from behav_utils.config import load_cohorts
    cohorts = load_cohorts(REPO_ROOT / 'config.yaml')
    out = {}
    for aid in animals:
        named = [(len(ids), name) for name, ids in cohorts.items() if aid in ids]
        out[aid] = min(named)[1] if named else '?'
    return out


def save_figure(fig, name: str) -> Path:
    """Save ``fig`` as a PDF at ``<results root>/figures/<name>.pdf`` (``name`` may hold folders, made as needed),
    with its fonts embedded as TrueType so that its text stays editable in a drawing program. Returns the path."""
    path = results_root() / 'figures' / f'{name}.pdf'
    path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({'pdf.fonttype': 42}):
        fig.savefig(path, bbox_inches='tight')
    print(f'saved {path}')
    return path


def gru_tables(cohort: str, split: str, tables: dict) -> dict:
    """``tables`` (file stem -> a disrnn run's table of ``split``, or None) with the GRU of the GRU-only run
    ``SC_NB_GRU_RUN`` in place of the run's own (``disrnn.score.replace_kind``); as they are without it."""
    if not GRU_RUN:
        return tables
    from sound_categorisation.disrnn.score import replace_kind
    d = open_run('disrnn', cohort, GRU_RUN) / split
    print(f'GRU from disrnn/{cohort}/{d.parent.name} (SC_NB_GRU_RUN): its readout reads the sound')
    return {n: replace_kind(t, pd.read_csv(d / f'{n}.csv')) if t is not None and (d / f'{n}.csv').exists() else t
            for n, t in tables.items()}


def first_animal(df: pd.DataFrame, genotype: str | None = None) -> str:
    sub = df if genotype is None else df[df.genotype == genotype]
    return sorted(sub.animal.unique())[0]


__all__ = ['SYNTHETIC', 'RUN', 'GRU_RUN', 'gru_tables', 'OPTO_COHORT', 'SWITCH_COHORT', 'MODEL_COHORT', 'VALIDATION_COHORT', 'REPO_ROOT',
           'GENOTYPE_COLOUR', 'COLOURS', 'PALETTE', 'np', 'pd', 'plt', 'Path',
           'banner', 'open_run', 'load_contrasts', 'load_levels', 'load_equivalence', 'load_group', 'load_trajectory', 'condition_dir',
           'load_readouts', 'load_switches', 'load_light_artefact', 'load_consensus', 'load_validation_tables',
           'load_experiment', 'first_animal', 'save_figure',
           'EXPERT_PRESET', 'expert_sessions', 'expert_animals', 'cohorts_by_animal']
