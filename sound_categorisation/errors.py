"""
What a user can get wrong, answered in one line: a mistyped cohort or run id, a missing file, no data folder.

Code that meets such a mistake raises ``InputError`` with a message that says what to do. Every sc-* command has
``one_line_errors`` on its ``main``, which prints the message and stops. Any other error is a fault in the code and
keeps its traceback.
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path

__all__ = ['InputError', 'one_line_errors']


class InputError(ValueError, FileNotFoundError, FileExistsError, RuntimeError):
    """Something the user gave is wrong, or something they need is missing. It is one of each built-in error that fits
    such a case, so code that catches one of them catches it."""


def one_line_errors(main):
    """``main`` of a command, printing an ``InputError`` as '<command>: <message>' (exit code 1), not as a traceback."""
    @functools.wraps(main)
    def command(argv=None):
        try:
            return main(argv)
        except InputError as e:
            sys.exit(f'{Path(sys.argv[0]).name}: {e}')
    return command
