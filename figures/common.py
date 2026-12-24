"""
What every thesis figure shares: the page size and print style, the run register (``runs.yaml``), the animals
``config.yaml`` leaves out, where a figure's data and PDF go, the ``data/`` tables (update matrices included) and
``meta.json``, saving, panel letters.

Each figure's first cell finds this file and imports it:

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path.cwd().parents[1]))      # figures/
    from common import *

A figure runs in its own folder (Jupyter opens a notebook there; ``make.py`` runs the script there). Its build cell
writes ``data/`` (with ``meta.json``) from the runs; its figure cell draws from ``data/`` only. Under
``SC_NB_SYNTHETIC=1`` the synthetic runs are read and everything goes to ``data_synthetic/`` and
``<name>.synthetic.pdf``, so a synthetic figure never meets a real one (``make.py --collect`` skips them).
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import warnings
from datetime import UTC, datetime
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.text
import numpy as np
import pandas as pd
import yaml
from behav_utils.plotting import UM_CMAP, apply_style
from behav_utils.readouts import UpdateMatrix
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from sound_categorisation.data.cohort import excluded_animals
from sound_categorisation.data.paths import REPO_ROOT, list_runs, read_split, resolve_run

try:                                                   # Jupyter shows tables; a plain run prints them
    from IPython.display import display
except ImportError:                                    # pragma: no cover - IPython comes with Jupyter
    display = print

warnings.filterwarnings('ignore', message='FigureCanvasAgg is non-interactive')  # plt.show() under make.py
pd.set_option('display.width', 160)                    # a plain run prints a table whole
pd.set_option('display.max_columns', 30)

__all__ = ['FIGURES', 'SYNTHETIC', 'WIDTH', 'WIDTH_MM', 'SCALE', 'MATRIX_CMAP', 'RUNS', 'EXCLUDED', 'Path',
           'UpdateMatrix', 'np', 'pd', 'plt', 'display', 'style', 'register', 'find_run', 'drop_excluded', 'data_dir',
           'needs_build', 'write_tables',
           'read_table', 'write_meta', 'read_meta', 'um_rows', 'read_um', 'matrix_rows', 'read_matrix', 'save',
           'save_tex', 'letter', 'shrink', 'legend_handles', 'matrix_colourbar', 'matrix_ticks', 'banner']

FIGURES = Path(__file__).resolve().parent              # figures/
SYNTHETIC = os.environ.get('SC_NB_SYNTHETIC', '') not in ('', '0')
WIDTH_MM = 150                                         # the text width: A4 with UCL's 40 mm binding and 20 mm margins
WIDTH = WIDTH_MM / 25.4                                # inches, for figsize
SCALE = 0.15                                           # update matrices: the manuscript's colour scale, +-
MATRIX_CMAP = UM_CMAP.with_extremes(bad='#d9d9d9')     # grey: too few pairs for the cell

PRINT_STYLE = {'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
               'legend.fontsize': 6, 'legend.title_fontsize': 6, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
               'ytick.major.width': 0.6, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
               'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
               'lines.linewidth': 1.0, 'lines.markersize': 3.5, 'patch.linewidth': 0.6, 'figure.dpi': 150,
               'pdf.fonttype': 42}             # TrueType: the text stays editable in Inkscape


def style() -> None:
    """The library's style, then print size: 6-7 pt text, thin lines. Every figure calls it in its first cell."""
    apply_style()
    plt.rcParams.update(PRINT_STYLE)


# ── the run register ─────────────────────────────────────────────────────────

def register(path: Path | None = None, synthetic: bool | None = None) -> dict:
    """``runs.yaml``'s block for this mode: ``real``, or ``synthetic`` under ``SC_NB_SYNTHETIC=1``."""
    table = yaml.safe_load(Path(path or FIGURES / 'runs.yaml').read_text())
    return table['synthetic' if (SYNTHETIC if synthetic is None else synthetic) else 'real']


RUNS = register()


def find_run(report: str, cohort: str, run_id: str | None, split: str | None = None, *, required: bool = True):
    """The run directory of ``report/cohort/run_id``. ``run_id`` 'latest' takes the cohort's latest run; 'newest'
    the newest model-identification run whose fits use ``split`` (``data.paths.read_split``). A run this machine does
    not have stops the figure (``required``) or gives None with a note (a part that needs it is left out)."""
    try:
        if run_id is None:
            raise FileNotFoundError('no run in the register')
        if run_id == 'newest':
            held = [r for r in list_runs(report, cohort)
                    if read_split(resolve_run(report, cohort, r)) == split]
            if not held:
                raise FileNotFoundError(f'no {report}/{cohort} run of split {split!r}')
            run_id = held[-1]
        path = resolve_run(report, cohort, run_id)
    except FileNotFoundError as e:
        message = f'missing: {report}/{cohort}/{run_id} ({e})'
        if required:
            raise SystemExit(message + '; fetch it (sc-fetch results ...) or change runs.yaml') from None
        print(message + '; the parts that need it are left out')
        return None
    print(f'{report}/{cohort}/{path.name}')
    return path


# ── the animals config.yaml leaves out ───────────────────────────────────────

EXCLUDED = excluded_animals()           # custom.excluded_animals: {animal: reason}


def drop_excluded(table: pd.DataFrame | None, column: str = 'animal', what: str = 'a run', *,
                  pooled: bool = False) -> pd.DataFrame | None:
    """``table`` without the rows of the animals ``config.yaml`` leaves out (``EXCLUDED``), with a printed line naming
    them: a per-animal table of a run made before they were left out (the analyses leave them out themselves:
    ``data.cohort.without_excluded``). ``column`` holds the animal (a network's: 'network'). ``pooled``: the run also
    pools its animals (group tests, pooled curves), which no row can take back, so the figure stops instead: such a run
    must be made again. A table that is None or has no ``column`` comes back as it is."""
    if table is None or column not in table.columns:
        return table
    held = sorted(set(table[column].astype(str)) & set(EXCLUDED))
    if not held:
        return table
    listed = ', '.join(f'{a} ({EXCLUDED[a]})' for a in held)
    if pooled:
        raise SystemExit(f'{what} holds {listed}, which config.yaml leaves out (custom.excluded_animals), and pools its '
                         f'animals: make it again, so that it leaves them out')
    print(f'{what}: left out {listed} (config.yaml: custom.excluded_animals)')
    return table[~table[column].astype(str).isin(held)].reset_index(drop=True)


# ── a figure's folder: data/, meta.json ──────────────────────────────────────

def data_dir(here: Path | None = None) -> Path:
    """The figure's ``data/`` (``data_synthetic/`` under ``SC_NB_SYNTHETIC=1``)."""
    return Path(here or Path.cwd()) / ('data_synthetic' if SYNTHETIC else 'data')


def needs_build(data: Path, rebuild: bool = False) -> bool:
    """Whether the build cell runs: ``rebuild`` (or ``make.py --rebuild``, which sets ``SC_FIG_REBUILD=1``), or no
    finished ``data/`` (``meta.json`` is written last)."""
    forced = rebuild or os.environ.get('SC_FIG_REBUILD', '') not in ('', '0')
    if not forced and (data / 'meta.json').exists():
        print(f'data/ built {read_meta(data).get("built", "?")}: drawing from it (REBUILD = True to build again)')
    return forced or not (data / 'meta.json').exists()


def write_tables(data: Path, **tables) -> None:
    """Each table as ``data/<name>.csv`` (a None table is skipped)."""
    data.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if table is not None:
            table.to_csv(data / f'{name}.csv', index=False)


def read_table(data: Path, name: str, *, required: bool = True) -> pd.DataFrame | None:
    """``data/<name>.csv``; None if absent and not ``required``."""
    path = data / f'{name}.csv'
    if not path.exists():
        if required:
            raise FileNotFoundError(f'{path} is missing: build the data again (REBUILD = True)')
        return None
    return pd.read_csv(path)


def _git(*args) -> str:
    try:
        return subprocess.run(['git', *args], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return '?'


def write_meta(data: Path, runs: dict, **extra) -> dict:
    """``data/meta.json``, written last by every build: the runs read (``{what: run directory}``, kept as
    ``report/cohort/run id``), the commit
    (with ``-dirty`` for uncommitted changes), the package versions, the animals config.yaml left out, when, and
    anything else given (seeds, settings). Returns what it wrote."""
    import behav_utils
    import sound_categorisation
    dirty = _git('status', '--porcelain', '--untracked-files=no')
    meta = {'built': datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC'),
            'synthetic': SYNTHETIC,
            'runs': {k: ('/'.join(Path(v).parts[-3:]) if v is not None else None) for k, v in runs.items()},
            'commit': _git('rev-parse', '--short', 'HEAD') + ('-dirty' if dirty not in ('', '?') else ''),
            'sound_categorisation': sound_categorisation.__version__,
            'behav_utils': behav_utils.__version__,
            'python': platform.python_version(),
            'excluded_animals': EXCLUDED,
            **extra}
    data.mkdir(parents=True, exist_ok=True)
    (data / 'meta.json').write_text(json.dumps(meta, indent=1, default=str) + '\n')
    print(f'wrote {data}/ ({", ".join(sorted(p.name for p in data.glob("*.csv")))} and meta.json)')
    return meta


def read_meta(data: Path) -> dict:
    return json.loads((data / 'meta.json').read_text())


# ── update matrices in data/ tables ──────────────────────────────────────────
# behav_utils' UpdateMatrix.to_rows keeps the cells only, so a matrix read back would lose its unconditional curve,
# coverage and counts; these keep every field. (They would sit better in behav_utils, as UpdateMatrix.from_rows.)

UM_FIELDS = ('n_trials', 'trial_filter', 'n_sources')


def um_rows(um: UpdateMatrix, **labels) -> pd.DataFrame:
    """Every field of ``um``, one row per cell (``cur``, ``prev``; per-row ``unconditional``, per-column ``n_pairs``,
    the scalars repeated), with ``labels`` as leading columns (e.g. ``call='BE', row='data'``)."""
    n = um.n_bins
    cur, prev = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    table = pd.DataFrame({'cur': cur.ravel(), 'prev': prev.ravel(), 'shift': np.asarray(um.matrix).ravel(),
                          'conditional': np.asarray(um.conditional).ravel(),
                          'unconditional': np.asarray(um.unconditional)[cur.ravel()],
                          'n_pairs': np.asarray(um.n_pairs)[prev.ravel()],
                          'coverage': np.nan if um.coverage is None else np.asarray(um.coverage).ravel(),
                          'sem': np.nan if um.sem is None else np.asarray(um.sem).ravel(),
                          'n_trials': um.n_trials, 'trial_filter': um.trial_filter, 'n_sources': um.n_sources})
    for k, (name, value) in enumerate(labels.items()):
        table.insert(k, name, value)
    return table


def read_um(rows: pd.DataFrame, **labels) -> UpdateMatrix:
    """The ``UpdateMatrix`` that ``um_rows`` wrote, picked from ``rows`` by ``labels`` (e.g. ``call='BE'``)."""
    for name, value in labels.items():
        rows = rows[rows[name] == value]
    if rows.empty:
        raise KeyError(f'no matrix with {labels}')
    n = int(rows['cur'].max()) + 1
    if len(rows) != n * n:
        raise ValueError(f'{labels}: {len(rows)} rows for a {n} x {n} matrix; name it fully')
    rows = rows.sort_values(['cur', 'prev'])

    def cells(column):
        return rows[column].to_numpy(float).reshape(n, n)

    first = rows.iloc[0]
    coverage = None if rows['coverage'].isna().all() else cells('coverage').astype(int)
    sem = None if rows['sem'].isna().all() else cells('sem')
    return UpdateMatrix(matrix=cells('shift'), conditional=cells('conditional'),
                        unconditional=cells('unconditional')[:, 0], n_pairs=cells('n_pairs')[0].astype(int),
                        n_trials=int(first['n_trials']), trial_filter=str(first['trial_filter']),
                        n_sources=int(first['n_sources']), coverage=coverage, sem=sem)


def matrix_rows(matrix, **labels) -> pd.DataFrame:
    """A bare (n, n) array (a model's matrix), one row per cell (``row``, ``col``, ``value``), ``labels`` leading."""
    m = np.asarray(matrix, dtype=float)
    r, c = np.meshgrid(np.arange(m.shape[0]), np.arange(m.shape[1]), indexing='ij')
    table = pd.DataFrame({'row': r.ravel(), 'col': c.ravel(), 'value': m.ravel()})
    for k, (name, value) in enumerate(labels.items()):
        table.insert(k, name, value)
    return table


def read_matrix(rows: pd.DataFrame, **labels) -> np.ndarray:
    """The array ``matrix_rows`` wrote, picked by ``labels``."""
    for name, value in labels.items():
        rows = rows[rows[name] == value]
    if rows.empty:
        raise KeyError(f'no matrix with {labels}')
    m = np.full((int(rows['row'].max()) + 1, int(rows['col'].max()) + 1), np.nan)
    m[rows['row'].to_numpy(int), rows['col'].to_numpy(int)] = rows['value'].to_numpy(float)
    return m


# ── drawing and saving ───────────────────────────────────────────────────────

def save(fig, name: str, here: Path | None = None) -> Path:
    """``fig`` as ``<name>.pdf`` in the figure's folder (``<name>.synthetic.pdf`` under ``SC_NB_SYNTHETIC=1``),
    trimmed to what is drawn, fonts as TrueType. Prints its printed size: wider than ``WIDTH_MM`` and the page
    would shrink it, so it says so."""
    path = Path(here or Path.cwd()) / (f'{name}.synthetic.pdf' if SYNTHETIC else f'{name}.pdf')
    fig.savefig(path, bbox_inches='tight')
    width, height = _pdf_size_mm(path)
    note = '' if width is None or width <= WIDTH_MM + 1 else f': wider than the {WIDTH_MM} mm text width'
    print(f'saved {path.name}' + ('' if width is None else f', {width:.0f} x {height:.0f} mm{note}'))
    return path


def save_tex(text: str, name: str, here: Path | None = None) -> Path:
    """A LaTeX table as ``<name>.tex`` in the figure's folder (``<name>.synthetic.tex`` under ``SC_NB_SYNTHETIC``)."""
    path = Path(here or Path.cwd()) / (f'{name}.synthetic.tex' if SYNTHETIC else f'{name}.tex')
    path.write_text(text)
    print(f'saved {path.name}')
    return path


def _pdf_size_mm(path: Path):
    """The page size of a one-page PDF matplotlib wrote, in mm (None, None if it cannot be read)."""
    import re
    match = re.search(rb'/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]', path.read_bytes())
    if not match:
        return None, None
    return float(match.group(1)) * 25.4 / 72, float(match.group(2)) * 25.4 / 72


def letter(ax, text: str, x: float = -0.14) -> None:
    """A panel letter above the axes' top left corner, bold, 9 pt (``shrink`` leaves it alone)."""
    ax.text(x, 1.04, text, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='right',
            gid='letter')


def shrink(fig, largest: float = 7.0) -> None:
    """Print size: no text above ``largest`` pt (some plotting functions set 8-9 pt titles), the letters aside."""
    for text in fig.findobj(matplotlib.text.Text):
        if text.get_gid() != 'letter' and text.get_fontsize() > largest:
            text.set_fontsize(largest)


def legend_handles(ax):
    """The handles and labels of the legend a plotting function drew (to draw it again elsewhere)."""
    old = ax.get_legend()
    handles = old.legend_handles if hasattr(old, 'legend_handles') else old.legendHandles
    return handles, [t.get_text() for t in old.get_texts()]


def matrix_colourbar(fig, axes=None, cax=None, **kw):
    """One colour bar for update matrices drawn at the fixed scale: beside ``axes``, or in ``cax``."""
    bar = fig.colorbar(ScalarMappable(norm=Normalize(-SCALE, SCALE), cmap=MATRIX_CMAP), ax=axes, cax=cax,
                       fraction=0.025, pad=0.02, label='shift in P(choice B)', **kw)
    bar.set_ticks([-SCALE, 0, SCALE], labels=[f'{-SCALE:g}'.replace('-', '\u2212'), '0', f'{SCALE:g}'])
    return bar


def matrix_ticks(ax, left: bool = True, bottom: bool = True) -> None:
    """Print-size ticks for an update matrix: a minor tick on every cell, labels at the end cells and at 0 (the
    boundary, between the middle cells); ``left``/``bottom=False`` leave the labels to the panel beside or below."""
    for axis, labelled in ((ax.xaxis, bottom), (ax.yaxis, left)):
        texts = [t.get_text() for t in axis.get_ticklabels()]
        n = len(texts)
        axis.set_ticks(range(n), minor=True)
        axis.set_ticks([0, (n - 1) / 2, n - 1])
        axis.set_ticklabels([texts[0].replace('-', '\u2212'), '0', texts[-1]] if labelled else [], rotation=0)


def banner(here: Path | None = None) -> None:
    here = Path(here or Path.cwd())
    mode = 'SYNTHETIC (SC_NB_SYNTHETIC=1)' if SYNTHETIC else 'real runs'
    print(f'{here.name}: {mode}; text width {WIDTH_MM} mm; python {sys.version.split()[0]}')
