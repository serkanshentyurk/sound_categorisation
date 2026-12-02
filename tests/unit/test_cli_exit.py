"""A console command that succeeds exits 0. The console script runs ``sys.exit(main())``, so a ``main`` that
returns its output folder exits 1 (Python prints the object and exits with status 1), and a ``&&`` chain stops
after it: the hard predictions of 1 December stopped the next two commands that way. ``main`` returns nothing,
or an exit status on purpose."""

import ast
from pathlib import Path

import pytest
import sound_categorisation.cli as cli

EXIT_STATUS = {'daily_tracker', 'fetch', 'update'}          # their main returns an exit status on purpose


def _returns(path):
    tree = ast.parse(path.read_text())
    mains = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main']
    return [ast.unparse(n.value) for m in mains for n in ast.walk(m) if isinstance(n, ast.Return) and n.value]


@pytest.mark.parametrize('path', sorted(Path(cli.__file__).parent.glob('*.py')), ids=lambda p: p.stem)
def test_main_returns_nothing(path):
    if path.stem not in EXIT_STATUS:
        assert not _returns(path), f'{path.stem}.main returns {_returns(path)}: its command would exit 1'


def test_the_exit_statuses_are_numbers():
    for name in EXIT_STATUS:
        path = Path(cli.__file__).parent / f'{name}.py'
        assert all(r.isdigit() or r.endswith('returncode') for r in _returns(path)), (name, _returns(path))
