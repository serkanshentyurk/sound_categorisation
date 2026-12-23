"""Reading an opto run's tables (``reports.tables.read_tables``) and counting the equivalence verdicts
(``behaviour.contrasts.verdict_counts``), as the chapter 6 figures and the summary pages do."""

import pandas as pd
from sound_categorisation.behaviour.contrasts import VERDICTS, verdict_counts
from sound_categorisation.reports.tables import read_tables


def test_read_tables_takes_the_animals_files_and_skips_empty_ones(tmp_path):
    for animal, rows in (('A1', 2), ('A2', 0)):
        folder = tmp_path / 'Uniform' / 'ppc_opto' / animal
        folder.mkdir(parents=True)
        pd.DataFrame({'animal': [animal] * rows, 'stat': ['mu'] * rows, 'site': ['ppc'] * rows}).to_csv(
            folder / 'contrasts.csv', index=False)
    group = tmp_path / 'Uniform' / 'ppc_opto' / 'group'
    group.mkdir()
    pd.DataFrame({'stat': ['mu'], 'p': [0.5]}).to_csv(group / 'contrasts.csv', index=False)
    df = read_tables(tmp_path, 'contrasts')
    assert len(df) == 2 and set(df['animal']) == {'A1'}                       # the group file and the empty one left out
    assert len(read_tables(tmp_path, 'contrasts', exclude_group=False)) == 3
    assert read_tables(tmp_path, 'missing').empty


def test_read_tables_puts_only_the_opto_tables_through_the_site_shim(tmp_path):
    pd.DataFrame({'animal': ['A1'], 'design': ['alm'], 'site': ['bi']}).to_csv(tmp_path / 'equivalence.csv', index=False)
    pd.DataFrame({'animal': ['A1'], 'set': ['ppc_opto']}).to_csv(tmp_path / 'choice_by_bin.csv', index=False)
    assert read_tables(tmp_path, 'equivalence')['site'].tolist() == ['alm_bi']
    assert 'site' not in read_tables(tmp_path, 'choice_by_bin')
    assert read_tables(tmp_path, 'choice_by_bin', site=True)['site'].tolist() == ['ppc']


def test_verdict_counts_per_statistic():
    eq = pd.DataFrame({'stat': ['mu', 'mu', 'mu', 'sigma'], 'genotype': ['het'] * 4,
                       'verdict': ['within margin', 'unclear', 'unclear', 'effect']})
    counts = verdict_counts(eq).set_index('stat')
    assert list(counts.columns) == [*VERDICTS, 'n']
    assert counts.loc['mu', 'unclear'] == 2 and counts.loc['mu', 'n'] == 3
    assert counts.loc['sigma', 'effect'] == 1 and counts.loc['sigma', 'within margin'] == 0
    by_two = verdict_counts(eq, by=('genotype', 'stat'))
    assert list(by_two.columns[:2]) == ['genotype', 'stat'] and by_two['n'].sum() == 4
    assert list(verdict_counts(eq.iloc[:0]).columns) == ['stat', *VERDICTS, 'n']
