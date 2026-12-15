"""End-to-end: the report pipeline on synthetic data — schema, persistence round-trip, the opto run
with summary pages, the switch report, and a committed reference that pins every number the fast
settings produce.

If a deliberate change moves the numbers, regenerate the reference on purpose and say so in the commit:

    pytest tests/e2e -q --regen-reference

To keep the synthetic outputs for inspection: ``pytest tests/e2e -q --basetemp=/tmp/sc_e2e``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sound_categorisation.behaviour.contrasts import VERDICTS
from sound_categorisation.data.synthetic import synthetic_experiment
from sound_categorisation.reports import (
    CONTRAST_COLUMNS,
    EQUIVALENCE_COLUMNS,
    Settings,
    compute_animal,
    compute_group,
    group_tables,
    read_result,
    readout_arrays,
    to_tables,
    write_result,
)

pytestmark = pytest.mark.e2e

REFERENCE = Path(__file__).parent / 'reference' / 'e2e_contrasts.csv'


@pytest.fixture(scope='module')
def exp():
    return synthetic_experiment()


@pytest.fixture(scope='module')
def fast_result(exp):
    return compute_animal(exp, 'ST00', 'Uniform', 'opto', cohort='synthetic', settings=Settings.fast())


def test_levels_table(fast_result):
    """levels.csv names every condition the contrasts were built from, with the observed stat values."""
    lv = to_tables(fast_result)['levels']
    assert {'kind', 'phase', 'n_trials', 'n_sessions', 'stat', 'value', 'site', 'trial_class'} <= set(lv.columns)
    assert {('within', 'opto'), ('within', 'non_opto'), ('within_masking', 'opto'), ('between', 'masking'),
            ('compensation', 'laser_off')} <= set(zip(lv.kind, lv.phase))
    off = lv[(lv.kind == 'within') & (lv.phase == 'non_opto')].set_index('stat')['value']
    assert 0 <= off['accuracy'] <= 1 and np.isfinite(off['side_bias'])     # fast settings: scalar stats only
    assert (lv.site == 'ppc').all()


def test_contrast_table_schema(fast_result):
    t = to_tables(fast_result)['contrasts']
    assert list(t.columns) == CONTRAST_COLUMNS
    assert set(t['kind']) == {'within', 'within_masking', 'between', 'compensation', 'dod'}
    assert set(t['unit']) == {'trials', 'sessions'}
    assert t['perm_p'].notna().sum() > 0 and t.loc[t['kind'] == 'between', 'perm_p'].isna().all()


def test_equivalence_table(fast_result):
    """equivalence.csv: the within contrast on trials against the margins, one row per stat with a margin."""
    tables = to_tables(fast_result)
    eq = tables['equivalence']
    assert list(eq.columns) == EQUIVALENCE_COLUMNS and set(eq['stat']) == {'accuracy', 'side_bias'}
    assert set(eq['verdict']) <= set(VERDICTS) and (eq['margin'] == 0.05).all()
    c = tables['contrasts']
    within = c[(c.kind == 'within') & (c.unit == 'trials')].set_index('stat')
    for _, row in eq.iterrows():
        assert row['ci_lo'] == within.loc[row['stat'], 'ci_lo'] and row['ci_hi'] == within.loc[row['stat'], 'ci_hi']


def test_alm_site_has_vs_ppc(exp):
    r = compute_animal(exp, 'ST00', 'Uniform', 'opto', design='alm', site='uni', settings=Settings.fast())
    t = to_tables(r)['contrasts']
    assert 'vs_ppc' in set(t['kind'])
    assert {'reaction_time', 'reaction_time_jitter'} <= set(t['stat'])


def test_write_read_roundtrip(fast_result, tmp_path):
    tables = to_tables(fast_result)
    write_result(tmp_path, tables, readout_arrays(fast_result), {'animal': 'ST00'})
    back, readouts, meta = read_result(tmp_path)
    assert set(back) == {k for k, v in tables.items() if len(v.columns)} and meta['animal'] == 'ST00'
    assert 'behav_utils' in meta['versions']
    num = ['diff', 'ci_lo', 'ci_hi', 'boot_p', 'perm_p']
    pd.testing.assert_frame_equal(back['contrasts'][num], tables['contrasts'][num], check_dtype=False)
    assert list(back['contrasts']['stat']) == list(tables['contrasts']['stat'])
    assert (back['contrasts']['site'] == 'ppc').all()          # one site column: ppc | alm_uni | alm_bi
    assert set(back) >= {'contrasts', 'levels'}            # trajectory is empty (no Hard sessions requested)


def test_readouts_and_trajectory_present_when_enabled(exp):
    r = compute_animal(exp, 'ST00', 'Hard-A', 'opto', settings=Settings(n_boot=10, n_perm=0, curve_bootstrap=0))
    assert ('opto', 'non_opto') in r.readouts and r.readouts[('opto', 'all')].update_matrix is None
    assert r.trajectory is not None and set(r.trajectory.distributions) == {'Hard-A', 'Hard-B'}
    arrays = readout_arrays(r)
    assert any(k.endswith('__um') for k in arrays)
    t = to_tables(r)['trajectory']
    assert {'order', 'distribution', 'phase', 'session_type', 'pse', 'pse_fixed', 'pse_pinned', 'pse_tau', 'delta_from_prev',
            'baseline_pse', 'convergence_100_300', 'convergence_final', 'span', 'flagged', 'biased_animal'} <= set(t.columns)
    assert set(t['distribution']) == {'Hard-A', 'Hard-B'} and (t['phase'] == 'Hard-A').all()
    assert list(t['order']) == sorted(t['order'])                      # acquisition order
    assert (t['session_type'].iloc[0] == 'opto') and (t['session_type'].iloc[-1] == 'masking')   # laser half first
    curves = to_tables(r)['trajectory_curves']
    assert len(curves) and curves['trial'].max() <= 200                # trial index within a session
    assert curves.groupby('session_idx')['trial'].diff().dropna().eq(10).all()     # running windows, every 10 trials
    assert r.trajectory.bias is not None and set(r.trajectory.bias['to_distribution']) == {'Hard-A', 'Hard-B'}


def test_group_fold(exp):
    g = compute_group(exp, list(exp.animals), 'Uniform', 'opto', settings=Settings.fast())
    assert set(g.rows['kind']) == {'within', 'within_masking', 'between', 'compensation', 'dod'}
    assert set(g.rows['group']) == {'wt', 'het'}
    assert {'kind', 'stat', 'p', 'n_a', 'n_b'} <= set(g.tests.columns)
    gt = group_tables(g)
    assert 'group_rows' in gt and 'group_tests' in gt


def test_reference_numbers(fast_result, request):
    got = to_tables(fast_result)['contrasts'].sort_values(['kind', 'unit', 'stat']).reset_index(drop=True)
    if request.config.getoption('--regen-reference'):
        REFERENCE.parent.mkdir(parents=True, exist_ok=True)
        got.to_csv(REFERENCE, index=False)
        pytest.skip(f'reference regenerated: {REFERENCE}')
    if not REFERENCE.exists():
        pytest.fail(f'no reference at {REFERENCE}; run with --regen-reference once and commit it')
    ref = pd.read_csv(REFERENCE).sort_values(['kind', 'unit', 'stat']).reset_index(drop=True)
    assert list(got['stat']) == list(ref['stat'])
    for col in ('diff', 'ci_lo', 'ci_hi', 'boot_p', 'perm_p'):
        np.testing.assert_allclose(got[col].to_numpy(dtype=float), ref[col].to_numpy(dtype=float),
                                   rtol=1e-6, atol=1e-9, equal_nan=True, err_msg=col)


def test_summary_pages_draw(exp, tmp_path):
    """The four summary pages build from written tables (synthetic, fast + one full animal)."""
    import matplotlib
    matplotlib.use('Agg')
    from types import SimpleNamespace

    from sound_categorisation.data.paths import latest_run, start_run
    from sound_categorisation.reports.cli import run_animal, run_group
    from sound_categorisation.reports.summary import write_summary
    ids = list(exp.animals)
    run = start_run('opto_contrasts', 'synthetic', fast=True, root=tmp_path)
    assert run.name.endswith('_fast') and (run / 'logs').is_dir()
    assert latest_run('opto_contrasts', 'synthetic', root=tmp_path) == run
    a = SimpleNamespace(cohort='synthetic', snapshot=None, config=None, fast=True, run_path=run, run_id=run.name)
    per = run_animal(exp, ids, 'Uniform', 'opto', 'ppc', None, a, Settings.fast())
    run_group(exp, ids, 'Uniform', 'opto', 'ppc', None, a, Settings.fast(), per)
    full = Settings(n_boot=10, n_perm=0, curve_bootstrap=0)
    per = run_animal(exp, ids[:2], 'Hard-A', 'opto', 'ppc', None, a, full)
    run_group(exp, ids[:2], 'Hard-A', 'opto', 'ppc', None, a, full, per)
    path = write_summary(run, 'synthetic')
    assert path.exists() and (run / 'summary_hard_a.png').exists()
    meta = json.loads((run / 'Uniform' / 'ppc_opto' / ids[0] / 'meta.json').read_text())
    assert meta['run_id'] == run.name and 'argv' in meta and 'git_dirty' in meta


def test_switches_pipeline(exp, tmp_path):
    """Blocked and daily animals: switches, labels, table schema, the shared bias check, summary pages."""
    import matplotlib
    matplotlib.use('Agg')
    from sound_categorisation.behaviour.adaptation import bias_sessions, compute_switches
    from sound_categorisation.behaviour.switches import (
        compute_switches_cohort,
        distribution_fits,
        distribution_tests,
        normative_by_distribution,
        switch_tables,
    )
    from sound_categorisation.reports.switches import run_switches
    res = compute_switches(exp.animals['SB00'], min_block_trials=300, max_trials=800)
    assert [r.to_distribution for r in res] == ['Hard-B', 'Hard-A', 'Hard-B', 'Hard-A']
    assert [r.transition for r in res] == ['first', 'novel', 'return', 'return']
    assert {r.design for r in res} == {'blocked'} and [r.switch_kind for r in res] == [r.transition for r in res]
    r = res[1]
    assert set(r.convergence['method']) == {'manuscript', 'pinned', 'pinned_running'}
    assert (r.convergence['trial'] >= 1).all()
    assert r.convergence.loc[r.convergence['method'] == 'manuscript', 'convergence_clipped'].dropna().between(0, 1).all()
    assert {'pse_tau', 'trials_to_criterion', 'plateau', 'pse_shape_daic', 'convergence_100_300', 'convergence_final',
            'span'} <= set(r.dynamics.index)
    assert len(r.sessions) == r.n_sessions_after and len(r.overnight) == r.n_sessions_after - 1
    days = compute_switches(exp.animals['ST00'])
    assert {r.design for r in days} == {'daily'} and len(days) == 12 and all(r.n_sessions_after == 1 for r in days)
    assert [r.switch_kind for r in days] == ['first day'] + ['laser day'] * 5 + ['mixed day'] + ['masking day'] * 5
    assert {r.trials for r in days if r.switch_kind == 'laser day'} == {'non_opto'}
    assert {r.trials for r in days if r.switch_kind == 'masking day'} == {'all'}
    g = compute_switches_cohort(exp, ['SB00', 'SB01', 'ST00'], cohort='synthetic', min_block_trials=300, max_trials=800)
    assert g.animals == ['SB00', 'SB01', 'ST00'] and g.designs == {'SB00': 'blocked', 'SB01': 'blocked', 'ST00': 'daily'}
    T = switch_tables(g)
    assert set(T) == {'switches', 'pre_post', 'convergence', 'sessions', 'overnight', 'psychometrics', 'psychometric_curves',
                      'bias', 'animals'}
    assert {'animal', 'switch_idx', 'transition', 'design', 'switch_kind', 'trials', 'stat', 'value'} <= set(T['switches'].columns)
    assert set(T['pre_post']['animal']) == {'SB00', 'SB01'}                  # before/after per block: blocks only
    assert {'normative_from', 'normative_shift', 'block_convergence'} <= set(T['pre_post'].columns)
    assert {'masking day', 'laser day'} <= set(T['animals'].loc[T['animals']['animal'] == 'ST00', 'switch_kind'])
    an = T['animals']                                                         # the result for each design, the other left empty
    assert an.loc[an['design'] == 'blocked', ['convergence_100_300', 'convergence_final']].isna().all().all()
    assert an.loc[an['design'] == 'daily', 'block_convergence'].isna().all()
    assert an.loc[(an['design'] == 'daily') & (an['switch_kind'] == 'masking day'), 'convergence_100_300'].notna().all()
    assert {'pre_shape_sigma', 'shape_sigma', 'normative_from'} <= set(T['switches']['stat'])
    F = distribution_fits(T['psychometrics'], animals=['SB00', 'SB01'])        # group tests: blocked mice, pooled fits
    assert len(F) == 6 and set(F['distribution']) == {'Uniform', 'Hard-A', 'Hard-B'}
    G = distribution_tests(F, normative_by_distribution(T['pre_post']))
    ab = G[(G['stat'] == 'pse') & (G['test'] == 'paired t') & (G['contrast'] == 'Hard-A − Hard-B')].iloc[0]
    assert ab['animals'] == 'SB00,SB01' and ab['normative'] > 0
    one = bias_sessions(exp.animals['ST00'])                                   # the one bias check, as the report has it
    assert T['bias'].loc[T['bias']['animal'] == 'ST00', 'flagged'].tolist() == one['flagged'].tolist()
    from sound_categorisation.data.paths import start_run
    run = start_run('switch_adaptation', 'synthetic', root=tmp_path)
    out = run_switches(exp, ['SB00', 'SB01', 'ST00'], run, 'synthetic', min_block_trials=300, max_trials=800)
    assert out == run / 'switches'
    assert (out / 'summary_switches.pdf').exists() and (out / 'pdf' / 'SB00_switches.pdf').exists()
    assert (out / 'bias.csv').exists() and (out / 'animals.csv').exists()


def test_bias_rule_flags_distribution_independent_bias():
    """A clean animal is not flagged; an animal with |PSE| > 0.4 of the same sign on A and B blocks is."""
    import pandas as pd
    from sound_categorisation.behaviour.adaptation import flag_biased_sessions
    rows = []
    for k in range(10):
        dist = 'Hard-A' if k % 2 else 'Hard-B'
        rows.append({'animal': 'clean', 'to_distribution': dist, 'pse_fixed': 0.05 * (1 if dist == 'Hard-A' else -1),
                     'lapse_low': 0.05, 'lapse_high': 0.05, 'accuracy': 0.8})
        rows.append({'animal': 'biased', 'to_distribution': dist, 'pse_fixed': 0.7,
                     'lapse_low': 0.05, 'lapse_high': 0.05, 'accuracy': 0.65})
        rows.append({'animal': 'flips', 'to_distribution': dist, 'pse_fixed': 0.7 * (1 if dist == 'Hard-A' else -1),
                     'lapse_low': 0.05, 'lapse_high': 0.05, 'accuracy': 0.65})
    f = flag_biased_sessions(pd.DataFrame(rows))
    by = f.groupby('animal')['biased_animal'].first()
    assert not by['clean'] and by['biased']
    assert not by['flips']          # large but distribution-following PSE is not "independent of the distribution"
    assert f.loc[f['animal'] == 'clean', 'flagged'].sum() == 0
    assert f.loc[f['animal'] == 'biased', 'flagged'].all()


def test_phase_psychometrics_tables(exp):
    from sound_categorisation.behaviour.switches import compute_switches_cohort, switch_tables
    g = compute_switches_cohort(exp, ['SB00'], cohort='synthetic', min_block_trials=300, max_trials=800)
    T = switch_tables(g)
    P = T['psychometrics']
    assert list(P.sort_values('order')['phase']) == ['Uniform', 'Hard-B #1', 'Hard-A #1', 'Hard-B #2', 'Hard-A #2', 'Hard-A all', 'Hard-B all']
    assert {'pse', 'sigma', 'accuracy', 'hard_accuracy', 'n_trials', 'n_sessions'} <= set(P.columns)
    assert {'flagged', 'biased_animal'} <= set(T['sessions'].columns)
    assert len(T['psychometric_curves']) == 7 * 200


def test_light_artefact_report(exp, tmp_path):
    """Every light-carrying set gets an on−off contrast; the site interaction is written; the fold runs."""
    from sound_categorisation.data.paths import start_run
    from sound_categorisation.reports.light_artefact import run_light_artefact
    run = start_run('light_artefact', 'synthetic', fast=True, root=tmp_path)
    out = run_light_artefact(exp, ['ST00', 'ST01', 'SB00'], run, 'synthetic', 'Uniform', fast=True)
    c = pd.read_csv(out / 'ST00' / 'light_contrasts.csv')
    assert {'ppc_opto', 'ppc_sham', 'alm_uni', 'alm_bi', 'site_dod'} <= set(c.kind)
    assert {'criterion', 'dprime', 'mu', 'side_bias'} <= set(c.stat) and {'trials', 'sessions'} == set(c.unit)
    assert not (out / 'SB00').exists()                         # no light sessions → skipped, not written empty
    bins = pd.read_csv(out / 'ST00' / 'choice_by_bin.csv')
    assert bins.groupby('set').size().eq(8).all()
    assert (out / 'pdf' / 'ST00_light.pdf').exists() and (out / 'pdf' / 'group_light.pdf').exists()
    assert (out / 'group' / 'group_rows.csv').exists() and (run / 'README.md').exists()


def test_battery_sequence(exp, tmp_path, monkeypatch):
    """battery --fast runs check → opto-contrasts → light-artefact → summary, each in its own run, and
    `latest` ends on the full opto-contrasts run (the one summary read)."""
    import argparse

    from sound_categorisation.data.paths import latest_run, list_runs
    from sound_categorisation.reports import cli
    from sound_categorisation.reports.compute import Settings

    ids = [a for a in exp.animals if a.startswith('ST')]
    monkeypatch.setattr(cli, '_load', lambda a: (exp, ids[: a.limit] if a.limit else ids,
                                                 Settings.fast() if a.fast else Settings()))
    a = argparse.Namespace(cohort='synthetic', snapshot=None, config=None, root=tmp_path, run_id=None,
                           limit=2, fast=True, skip=None, only=None)
    cli.cmd_battery(a)
    opto = list_runs('opto_contrasts', 'synthetic', root=tmp_path)
    assert len(opto) == 2 and {r.rsplit('_', 1)[-1] for r in opto} == {'check', 'fast'}      # check + full (fast here)
    full = latest_run('opto_contrasts', 'synthetic', root=tmp_path)
    assert (full / 'summary.pdf').exists() and (full / 'README.md').exists()
    assert (full / 'Hard-B' / 'ppc_opto' / 'group' / 'group_tests.csv').exists()   # --all covered the Hard phases
    light = latest_run('light_artefact', 'synthetic', root=tmp_path)
    assert (light / 'Uniform' / 'pdf' / 'group_light.pdf').exists()
    # --only reruns a single stage without touching the others
    cli.cmd_battery(argparse.Namespace(**{**vars(a), 'only': 'summary'}))
    assert len(list_runs('opto_contrasts', 'synthetic', root=tmp_path)) == 2
