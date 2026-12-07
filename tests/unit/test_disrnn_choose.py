"""Choosing the disRNN strength and GRU size from round 1 (``sound_categorisation.disrnn.choose``): the
one-standard-error rule, the step each kind is taken at, the two rules on hand-made curves, and the round's files.
No JAX."""

import numpy as np
import pandas as pd
import pytest
from sound_categorisation.disrnn import choose, sweep

PLAN = sweep.Plan(strengths=(1e-4, 1e-3, 1e-2), gru_sizes=(4, 8), copies=2, steps=(10, 20, 30), warmup=5,
                  learning_rate=5e-3)


def _trials(mean, sd=0.08, n=100, seed=0):
    """``n`` per-trial log-likelihoods with exactly this mean and standard deviation (SE = sd / sqrt(n))."""
    z = np.random.default_rng(seed).normal(size=n)
    z = (z - z.mean()) / z.std(ddof=1)
    return mean + sd * z


def _curve(best_mean, best_index=1, n=100, seed=0):
    """(steps, trials): the given mean at ``best_index``, lower elsewhere."""
    return np.stack([_trials(best_mean - (0 if i == best_index else 0.05), n=n, seed=seed + i) for i in range(3)])


def test_one_standard_error_takes_the_strongest_within_reach():
    candidates = [(1e-2, _trials(-0.545)), (1e-3, _trials(-0.522)), (1e-4, _trials(-0.520))]   # strongest first
    value, best_value, best_mean, se = choose.one_standard_error(candidates)
    assert (value, best_value) == (1e-3, 1e-4)
    assert best_mean == pytest.approx(-0.520) and se == pytest.approx(0.008)
    value, *_ = choose.one_standard_error([(1e-2, _trials(-0.545)), (1e-4, _trials(-0.520))])
    assert value == 1e-4                                                     # 0.025 is beyond one error


def test_preference_and_steps():
    assert choose.preference('disrnn', [1e-4, 1e-2, 1e-3]) == [1e-2, 1e-3, 1e-4]
    assert choose.preference('gru', [8, 2, 4]) == [2, 4, 8]
    assert choose.best_step(_curve(-0.5, best_index=2)) == 2
    assert choose.chosen_step('gru', _curve(-0.5, best_index=0)) == 0                # a GRU at its best step
    assert choose.chosen_step('disrnn', _curve(-0.5, best_index=0)) == 2             # a disRNN at the end


def test_likelihood_at_step():
    rows = [{'kind': kind, 'value': 1.0, 'copy': c, 'step': step, 'held_back': h - 0.01 * c}
            for kind in ('disrnn', 'gru') for c in (0, 1) for step, h in ((10, -0.5), (20, -0.6))]
    at = choose.likelihood_at_step(pd.DataFrame(rows)).set_index(['kind', 'copy'])
    assert at.loc[('disrnn', 0), 'step'] == 20 and at.loc[('gru', 0), 'step'] == 10   # peaks at 10 in both
    assert at.loc[('disrnn', 1), 'likelihood'] == pytest.approx(np.exp(-0.61))


def test_own_and_common_rules():
    curves = {}
    means = {'M1': {1e-4: -0.50, 1e-3: -0.505, 1e-2: -0.60}, 'M2': {1e-4: -0.50, 1e-3: -0.60, 1e-2: -0.61},
             sweep.ALL: {1e-4: -0.55, 1e-3: -0.552, 1e-2: -0.553}}
    for network, by_value in means.items():
        for value, mean in by_value.items():
            curves[(0, network, 'disrnn', value)] = _curve(mean, best_index=1 if network == 'M1' else 2)
        for size, mean in ((4, -0.615), (8, -0.61)):
            curves[(0, network, 'gru', size)] = _curve(mean)
    table = choose.choose(curves, PLAN).set_index(['network', 'kind', 'rule'])
    assert table.loc[('M1', 'disrnn', 'own'), 'value'] == 1e-3           # within one error of 1e-4
    assert table.loc[('M1', 'disrnn', 'own'), 'step'] == 30               # the end of training, past its best (20)
    assert table.loc[('M1', 'disrnn', 'own'), 'held_back'] == pytest.approx(-0.555)
    assert table.loc[('M1', 'gru', 'own'), 'step'] == 20                  # a GRU at its best step
    assert table.loc[('M2', 'disrnn', 'own'), 'value'] == 1e-4
    assert table.loc[(sweep.ALL, 'disrnn', 'own'), 'value'] == 1e-2       # all three within reach: the strongest
    assert table.loc[('M1', 'gru', 'own'), 'value'] == 4                  # 0.005 below the best: the smaller
    common = table.xs('common', level='rule').loc[(slice(None), 'disrnn'), 'value']
    assert set(common) == {1e-4}                                          # M2 rules out 1e-3 for both
    assert (sweep.ALL, 'disrnn', 'common') not in table.index
    assert list(choose.choose(curves, PLAN).columns) == list(choose.CHOSEN_COLUMNS)


def test_read_round_needs_every_task_and_averages_the_copies(tmp_path):
    animals = ('M1', 'M2')
    grid = sweep.choose_grid(animals, 1, PLAN)
    (tmp_path / 'choose').mkdir()
    for i, task in grid.all():
        if i == 0:
            continue
        held = np.full((3, 50), -0.5 - 0.1 * task['copy'])
        np.savez(sweep.task_path(tmp_path, 'choose', i), steps=np.asarray(PLAN.steps), held_back=held)
    with pytest.raises(FileNotFoundError, match='1 of'):
        choose.read_round(tmp_path, animals, 1, PLAN)
    np.savez(sweep.task_path(tmp_path, 'choose', 0), steps=np.asarray(PLAN.steps), held_back=np.full((3, 50), -0.5))
    curves = choose.read_round(tmp_path, animals, 1, PLAN)
    assert len(curves) == 3 * len(PLAN.settings)
    np.testing.assert_allclose(curves[(0, 'M1', 'disrnn', 1e-4)], -0.55)


def test_read_round_leaves_out_the_skipped_tasks(tmp_path):
    animals = ('M1', 'M2')
    grid = sweep.choose_grid(animals, 1, PLAN)
    (tmp_path / 'choose').mkdir()
    for i, task in grid.all():
        if i != 0:                                                  # task 0: M1, 1e-4, copy 0, diverged
            held = np.full((3, 50), -0.5 - 0.1 * task['copy'])
            np.savez(sweep.task_path(tmp_path, 'choose', i), steps=np.asarray(PLAN.steps), held_back=held)
    curves = choose.read_round(tmp_path, animals, 1, PLAN, skip=(0,))
    np.testing.assert_allclose(curves[(0, 'M1', 'disrnn', 1e-4)], -0.6)      # copy 1 alone
    np.testing.assert_allclose(curves[(0, 'M2', 'disrnn', 1e-4)], -0.55)
    assert len(choose.curve_table(tmp_path, animals, 1, PLAN, skip=(0,))) == (grid.n - 1) * len(PLAN.steps)
    with pytest.raises(ValueError, match='have their output'):
        choose.read_round(tmp_path, animals, 1, PLAN, skip=(0, 1))
    with pytest.raises(ValueError, match='not round-1 tasks'):
        choose.read_round(tmp_path, animals, 1, PLAN, skip=(grid.n,))
    sweep.task_path(tmp_path, 'choose', 1).unlink()
    with pytest.raises(ValueError, match='every copy'):
        choose.read_round(tmp_path, animals, 1, PLAN, skip=(0, 1))
    with pytest.raises(FileNotFoundError, match='--skip'):
        choose.read_round(tmp_path, animals, 1, PLAN, skip=(0,))
    assert choose.read_skipped(tmp_path) == ()
    choose.write_skipped(tmp_path, (1, 0))
    assert choose.read_skipped(tmp_path) == (0, 1)
