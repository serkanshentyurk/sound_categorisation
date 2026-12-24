"""cohort.mouse_counts: mice per cohort and genotype for named sets of mice (Table 2.1)."""

from sound_categorisation.data.cohort import mouse_counts

COHORT_OF = {'A1': 'first', 'A2': 'first', 'A3': 'first', 'B1': 'second', 'B2': 'second'}
GENOTYPE_OF = {'A1': 'het', 'A2': 'wt', 'A3': 'WT', 'B1': 'het', 'B2': 'het'}


def test_every_set_has_every_cohort_and_genotype_seen():
    counts = mouse_counts({'all': ['A1', 'A2', 'A3', 'B1', 'B2'], 'some': ['A1', 'B2']}, COHORT_OF, GENOTYPE_OF)
    assert list(counts.columns) == ['set', 'cohort', 'genotype', 'n', 'animals']
    assert list(zip(counts['cohort'], counts['genotype']))[:3] == [('first', 'het'), ('first', 'wt'),
                                                                  ('second', 'het')]
    n = counts.set_index(['set', 'cohort', 'genotype'])['n']
    assert n[('all', 'first', 'wt')] == 2                      # 'WT' counts as 'wt'
    assert n[('some', 'first', 'wt')] == 0                     # a cell the set does not fill is there, as 0
    assert n.groupby(level='set').sum().to_dict() == {'all': 5, 'some': 2}
    cell = counts[(counts['set'] == 'all') & (counts['cohort'] == 'second')].iloc[0]
    assert cell['animals'] == 'B1 B2'
    assert list(dict.fromkeys(counts['set'])) == ['all', 'some']          # the sets in the order given


def test_unknown_cohort_and_genotype_and_the_cohort_order():
    counts = mouse_counts({'mice': ['A1', 'B1', 'C9', 'B1']}, COHORT_OF, {**GENOTYPE_OF, 'B1': None},
                          cohorts=['second'])
    pairs = list(zip(counts['cohort'], counts['genotype']))
    assert pairs == [('second', 'unknown'), ('first', 'het'), ('other', 'unknown')]
    assert counts['n'].tolist() == [1, 1, 1]                   # B1 twice is one mouse
