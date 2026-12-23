"""Which way each blocked switch moved the criterion (``behaviour.switches.switch_moves``) and the count per mouse
(``move_counts``): towards the new distribution's normative PSE, none (below the tolerance), away, or no fit."""

import numpy as np
import pandas as pd
import pytest
from sound_categorisation.behaviour.switches import MOVES, move_counts, switch_moves

NORMATIVE = {'Uniform': 0.0, 'Hard-A': 0.09, 'Hard-B': -0.09}
SCHEDULE = [('Uniform', 'Hard-B'), ('Hard-B', 'Hard-A'), ('Hard-A', 'Hard-B')]


def _pre_post(deltas: dict, with_from: bool = True) -> pd.DataFrame:
    """One row per switch: ``deltas`` maps a mouse to its PSE changes over the three switches (None: no fit)."""
    rows = []
    for animal, changes in deltas.items():
        pse = 0.0
        for k, ((frm, to), d) in enumerate(zip(SCHEDULE, changes)):
            after = np.nan if d is None else pse + d
            rows.append({'animal': animal, 'switch_idx': k, 'from_distribution': frm, 'to_distribution': to,
                         'normative_pse': NORMATIVE[to], 'pse_pre': pse, 'pse_post': after,
                         'delta': np.nan if d is None else d,
                         **({'normative_from': NORMATIVE[frm]} if with_from else {})})
            pse = pse if d is None else after
    return pd.DataFrame(rows).sample(frac=1, random_state=0)       # the order must not matter


@pytest.mark.parametrize('with_from', [True, False])
def test_each_switch_is_judged_by_the_direction_it_moves_the_ideal_observer(with_from):
    # Uniform → Hard-B moves the normative PSE down, Hard-B → Hard-A up, Hard-A → Hard-B down.
    moves = switch_moves(_pre_post({'M1': [-0.10, +0.20, -0.15], 'M2': [+0.10, -0.20, -0.01]}, with_from))
    got = moves.set_index(['animal', 'switch_idx'])['moved']
    assert got['M1'].tolist() == ['towards'] * 3
    assert got['M2'].tolist() == ['away', 'away', 'none']
    assert moves['animal'].tolist() == ['M1'] * 3 + ['M2'] * 3                  # sorted by mouse and switch


def test_a_missing_or_out_of_range_pse_is_no_fit():
    pp = _pre_post({'M1': [-0.10, None, -0.15]})
    pp.loc[(pp['animal'] == 'M1') & (pp['switch_idx'] == 2), 'pse_post'] = -1.4   # chose mostly one side
    assert switch_moves(pp)['moved'].tolist() == ['towards', 'no fit', 'no fit']


def test_the_tolerance_sets_what_counts_as_no_move():
    pp = _pre_post({'M1': [-0.04, +0.06, -0.15]})
    assert switch_moves(pp)['moved'].tolist() == ['none', 'towards', 'towards']
    assert switch_moves(pp, tol=0.1)['moved'].tolist() == ['none', 'none', 'towards']


def test_the_count_per_mouse_leaves_no_fit_out_of_the_share():
    moves = switch_moves(_pre_post({'M1': [-0.10, None, +0.15], 'M2': [-0.10, +0.20, -0.01], 'M3': [0.1] * 3}))
    counts = move_counts(moves, animals=['M2', 'M1']).set_index('animal')
    assert counts.index.tolist() == ['M2', 'M1']                              # the order asked for; M3 left out
    assert list(counts.columns[:len(MOVES)]) == list(MOVES)
    assert counts.loc['M1', ['towards', 'none', 'away', 'no fit']].tolist() == [1, 0, 1, 1]
    assert counts.loc['M1', 'n_switches'] == 2 and counts.loc['M1', 'towards_share'] == 0.5
    assert counts.loc['M2', 'towards_share'] == pytest.approx(2 / 3)
    every = move_counts(moves)
    assert every['animal'].tolist() == ['M1', 'M2', 'M3'] and every.loc[2, 'away'] == 2
