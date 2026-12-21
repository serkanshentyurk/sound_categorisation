"""
Build the thesis figures: sync each figure's script and notebook, run the scripts headless, collect the PDFs.

    python figures/make.py                      every figure
    python figures/make.py fig4_1 fig5_3        these figures
    python figures/make.py --chapter 4          one chapter (A: the appendix)
    python figures/make.py --rebuild fig5_2     build data/ again from the runs, then draw
    python figures/make.py --list               each figure, when its data/ was built, its PDFs
    python figures/make.py --sync               only sync the script/notebook pairs
    python figures/make.py --strip              clear the notebooks' outputs (before a commit: the repo is public)
    python figures/make.py --collect            copy every PDF and .tex to figures/_overleaf/, to upload

A figure is a folder ``figures/<chapter>/<name>/`` holding ``<name>.py`` and ``<name>.ipynb``, the same cells
(jupytext percent format). It runs in its folder: the script with plain Python (Agg backend), the notebook in
Jupyter. Without ``--rebuild`` a figure draws from its ``data/`` and builds it only where it is missing, so a style
change runs in seconds; ``--rebuild`` reads the runs again (``runs.yaml``) and may need the cluster's results fetched.
Figs 4.1 and 5.3 build in the ``sound_cat_disrnn`` environment (they simulate the models and run a network); every
other figure, and every figure's drawing, runs in either.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

FIGURES = Path(__file__).resolve().parent
OVERLEAF = FIGURES / '_overleaf'
CHAPTERS = {'A': 'appendix', 'appendix': 'appendix'}


def figures(names=(), chapter: str | None = None) -> list[Path]:
    """The figure folders, in chapter and figure order: those named, or a chapter's, or all."""
    found = sorted(d for d in FIGURES.glob('*/*') if d.is_dir() and (d / f'{d.name}.py').exists())
    if chapter is not None:
        want = CHAPTERS.get(str(chapter), f'chapter{chapter}')
        found = [d for d in found if d.parent.name == want]
    if names:
        known = {d.name: d for d in found}
        unknown = [n for n in names if n not in known]
        if unknown:
            raise SystemExit(f'no figure {unknown}; figures: {sorted(known)}')
        found = [known[n] for n in names]
    return found


def has_jupytext() -> bool:
    return importlib.util.find_spec('jupytext') is not None


def sync(folder: Path) -> None:
    """Bring the pair in step (the newer file wins); make the notebook where there is none."""
    script, notebook = folder / f'{folder.name}.py', folder / f'{folder.name}.ipynb'
    args = ['--to', 'ipynb'] if not notebook.exists() else ['--sync']
    out = subprocess.run([sys.executable, '-m', 'jupytext', *args, '--quiet', str(script)], capture_output=True,
                         text=True)
    if out.returncode:
        raise SystemExit(f'jupytext could not sync {folder.name}:\n{out.stderr or out.stdout}')


def strip(folder: Path) -> bool:
    """Clear the notebook's outputs and execution counts; True if it had any."""
    path = folder / f'{folder.name}.ipynb'
    if not path.exists():
        return False
    nb = json.loads(path.read_text())
    changed = False
    for cell in nb['cells']:
        if cell['cell_type'] == 'code' and (cell.get('outputs') or cell.get('execution_count') is not None):
            cell['outputs'], cell['execution_count'] = [], None
            changed = True
    if changed:
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n')
    return changed


def run(folder: Path, rebuild: bool) -> tuple[bool, float]:
    """Run the figure's script in its folder; its output goes to ``<name>.log`` there, and its end to the screen
    if it fails."""
    env = {**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONUNBUFFERED': '1'}
    if rebuild:
        env['SC_FIG_REBUILD'] = '1'
    start = time.time()
    log = folder / f'{folder.name}.log'
    with open(log, 'w') as f:
        out = subprocess.run([sys.executable, f'{folder.name}.py'], cwd=folder, env=env, stdout=f,
                             stderr=subprocess.STDOUT)
    elapsed = time.time() - start
    lines = log.read_text().splitlines()
    for line in lines:
        if line.startswith('saved ') or 'NOT AS THE REGISTER' in line or line.startswith('missing'):
            print('   ', line)
    if out.returncode:
        print('    ' + '\n    '.join(lines[-25:]))
    return out.returncode == 0, elapsed


def collect() -> list[Path]:
    """Every real figure's PDFs and .tex tables (not the synthetic ones) into ``_overleaf/``, flat."""
    OVERLEAF.mkdir(exist_ok=True)
    copied = []
    for folder in figures():
        for path in sorted(list(folder.glob('*.pdf')) + list(folder.glob('*.tex'))):
            if '.synthetic.' not in path.name:
                shutil.copy2(path, OVERLEAF / path.name)
                copied.append(path)
    return copied


def describe(folder: Path) -> str:
    meta = folder / 'data' / 'meta.json'
    built = json.loads(meta.read_text()).get('built', '?') if meta.exists() else 'not built'
    outputs = sorted(p.name for p in list(folder.glob('*.pdf')) + list(folder.glob('*.tex'))
                     if '.synthetic.' not in p.name)
    return f'{folder.parent.name}/{folder.name:<18} data: {built:<22} {", ".join(outputs) or "no PDF yet"}'


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('names', nargs='*', help='figure names (folder names, e.g. fig4_1); default all')
    p.add_argument('--chapter', help='only this chapter: 3, 4, 5, 6 or A (the appendix)')
    p.add_argument('--rebuild', action='store_true', help="build each figure's data/ again from the runs")
    p.add_argument('--list', action='store_true', help='list the figures and stop')
    p.add_argument('--sync', action='store_true', help='only sync the script/notebook pairs')
    p.add_argument('--strip', action='store_true', help="only clear the notebooks' outputs")
    p.add_argument('--collect', action='store_true', help='only copy the PDFs and tables to _overleaf/')
    a = p.parse_args(argv)
    chosen = figures(a.names, a.chapter)

    if a.list:
        print('\n'.join(describe(f) for f in chosen))
        return 0
    if a.strip:
        cleared = [f.name for f in chosen if strip(f)]
        print(f"outputs cleared: {', '.join(cleared) or 'none had any'}")
        return 0
    if a.collect:
        copied = collect()
        print(f'{len(copied)} files -> {OVERLEAF}')
        return 0
    if has_jupytext():
        for folder in chosen:
            sync(folder)
    else:
        print('jupytext is not installed here: the pairs are not synced (pip install jupytext)')
    if a.sync:
        print(f'synced {len(chosen)} figures')
        return 0

    failed = []
    for folder in chosen:
        print(f'{folder.parent.name}/{folder.name}' + (' (rebuild)' if a.rebuild else ''))
        ok, elapsed = run(folder, a.rebuild)
        print(f"    {'done' if ok else 'FAILED'} in {elapsed:.0f} s (log: {folder.name}/{folder.name}.log)")
        if not ok:
            failed.append(folder.name)
    print(f'{len(chosen) - len(failed)} of {len(chosen)} figures built'
          + (f'; failed: {", ".join(failed)}' if failed else ''))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
