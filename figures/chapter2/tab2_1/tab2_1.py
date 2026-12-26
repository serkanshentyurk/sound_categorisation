# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Table 2.1 · Mice per cohort and genotype, and how many each analysis used
#
# **Shows.** A column per cohort and genotype (behaviour1, behaviour only; opto1, the optogenetics cohort; HET and
# WT) and a row per set of mice: the cohort's mice with data, then the mice each analysis used (LaTeX, booktabs;
# `\usepackage{booktabs}` in the preamble).
#
# **Reads.** The snapshot (cohorts, genotypes, expert sessions), the switch runs of chapter 3, and the opto-contrast
# and blocked-update runs of chapter 6, as `runs.yaml` pins them. Each row takes its mice as its figures do: Fig 3.1's
# expert mice, the switch runs' mice (Figs 3.3-3.6), the laser-trial contrasts at PPC (Figs 6.1 and 6.5) and the
# blocked-update summary (Fig 6.4). **Writes** `tab2_1.tex`: in Overleaf, `\input{tab2_1}` where the table goes.
#
# **Caption notes** are in the caption below. The checks list every cell's mice and any mouse whose genotype in a
# run differs from the snapshot's; a mouse that `config.yaml` lists but the snapshot lacks is named there too. A mouse
# that `config.yaml` leaves out of every analysis (`custom.excluded_animals`) is in no row; the caption names it, with
# the reason `config.yaml` gives.

# %%
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[1]))                  # figures/
from common import *

banner()
REBUILD = False                       # True: build data/ again from the snapshot and the runs
DATA = data_dir()
COHORTS = {'behaviour1-cohort': 'behaviour1', 'opto1-cohort': 'opto1'}     # config.yaml's cohorts, in column order
GENOTYPE_NAMES = {'het': 'HET', 'wt': 'WT'}
HARD = ('Hard-A', 'Hard-B')
ROWS = {'cohort': 'With data',                                  # the table's rows; the data has two more sets,
        'expert': 'Expert Uniform (ch. 3--5)',                  # laser_hard_a and laser_hard_b, for the checks
        'switches': 'Distribution switches (ch. 3)',
        'laser_uniform': 'Laser at PPC, Uniform (ch. 6)',
        'laser_hard': 'Laser at PPC, Hard (ch. 6)',
        'blocked_update': 'Blocked-update test (ch. 6)'}

# %% [markdown]
# ## Build: each set's mice, counted by cohort and genotype

# %%
if needs_build(DATA, REBUILD):
    from behav_utils.config import load_cohorts
    from behaviour_runs import expert_animals, load_experiment, read_switches, switch_runs
    from opto_runs import OPTO_STATS, condition, opto_run, read_blocked, read_opto

    from sound_categorisation.data.cohort import gather_genotypes, mouse_counts, without_excluded
    from sound_categorisation.data.paths import REPO_ROOT

    experiment = load_experiment()
    genotype_of, _ = gather_genotypes(experiment)
    if SYNTHETIC:
        members, absent, left_out = {experiment.metadata.get('cohort', 'synthetic'): sorted(experiment.animals)}, {}, {}
    else:
        listed = load_cohorts(REPO_ROOT / 'config.yaml')
        members = {c: [a for a in without_excluded(listed[c], what=c) if a in experiment.animals] for c in COHORTS}
        absent = {c: sorted(set(listed[c]) - set(experiment.animals)) for c in COHORTS}
        absent = {c: animals for c, animals in absent.items() if animals}
        left_out = {a: [c, EXCLUDED[a]] for c in COHORTS for a in listed[c] if a in EXCLUDED}
    cohort_of = {a: c for c, animals in members.items() for a in animals}

    switches = switch_runs()
    moved = read_switches(switches, names=('animals',))['animals']
    _, opto = opto_run('opto_contrasts')
    contrasts = read_opto(opto)['contrasts']
    laser = {d: condition(contrasts, distribution=d, kind='within', unit='trials', stat=list(OPTO_STATS))
             for d in ('Uniform', *HARD)}
    _, blocked = opto_run('blocked_update')
    summary = read_blocked(blocked).get('summary', pd.DataFrame(columns=['animal', 'genotype']))

    def mice(table):
        return sorted(table['animal'].astype(str).unique()) if len(table) else []

    sets = {'cohort': list(cohort_of), 'expert': list(expert_animals(experiment)), 'switches': mice(moved),
            'laser_uniform': mice(laser['Uniform']),
            'laser_hard': sorted({*mice(laser['Hard-A']), *mice(laser['Hard-B'])}),
            'blocked_update': mice(summary),
            'laser_hard_a': mice(laser['Hard-A']), 'laser_hard_b': mice(laser['Hard-B'])}
    in_runs = pd.concat([t[['animal', 'genotype']] for t in (*laser.values(), summary) if len(t)], ignore_index=True)
    in_runs = in_runs.assign(animal=in_runs['animal'].astype(str),
                             genotype=in_runs['genotype'].astype(str).str.lower())
    write_tables(DATA, counts=mouse_counts(sets, cohort_of, genotype_of, cohorts=list(members)),
                 genotypes=in_runs.drop_duplicates().assign(snapshot=lambda t: t['animal'].map(genotype_of)))
    write_meta(DATA, {**{f'switch adaptation, {c}': r for c, r in switches.items()}, 'opto contrasts': opto,
                      'blocked update': blocked}, absent_from_snapshot=absent, left_out=left_out)

# %% [markdown]
# ## Checks: the counts, every cell's mice, genotypes that disagree

# %%
COUNTS = read_table(DATA, 'counts')
GENOTYPES = read_table(DATA, 'genotypes')
display(COUNTS.pivot_table(index='set', columns=['cohort', 'genotype'], values='n', aggfunc='sum', sort=False))
for name, cells in COUNTS[COUNTS['n'] > 0].groupby('set', sort=False):
    print(f'{name}: ' + '; '.join(f'{c} {g} {n}: {a}' for c, g, n, a in cells[['cohort', 'genotype', 'n', 'animals']]
                                  .itertuples(index=False)))
odd = GENOTYPES[GENOTYPES['genotype'] != GENOTYPES['snapshot'].astype(str).str.lower()]
print('genotype in a run differs from the snapshot:', odd.to_dict('records') or 'none')
print('listed in config.yaml, not in the snapshot:', read_meta(DATA).get('absent_from_snapshot') or 'none')
LEFT_OUT = read_meta(DATA).get('left_out') or {}                # {mouse: [cohort, reason]}
print('left out of every analysis by config.yaml:',
      '; '.join(f'{a} ({c}): {reason}' for a, (c, reason) in LEFT_OUT.items()) or 'none')

# %% [markdown]
# ## Table

# %%
CAPTION = (r'Mice per cohort and genotype, and how many each analysis used. HET, heterozygous VGAT-ChR2-EYFP (ChR2 '
           r'active); WT, wild type (light-delivery control). behaviour1, behaviour only, before the optogenetic '
           r"experiments; opto1, the optogenetics cohort. With data: the cohort's mice with sessions in the data. "
           r'Expert Uniform: mice with at least four expert Uniform sessions without light (at least 70\,\% correct '
           r'and 250 trials), as in Figs~3.1--3.2 and chapters~4--5. Distribution switches: the mice of '
           r'Figs~3.3--3.6 (Hard blocks in behaviour1, daily alternation in opto1). Laser at PPC: mice with '
           r'laser-trial contrasts at PPC on that distribution (Figs~6.1 and 6.5; Hard, Hard-A or Hard-B). '
           r'Blocked-update test: the mice of Fig.~6.4.')


def tex(text) -> str:
    """``config.yaml``'s words as LaTeX text: & % $ # _ { } escaped."""
    return re.sub(r'([&%$#_{}])', r'\\\1', str(text))


if LEFT_OUT:                          # each with config.yaml's reason
    CAPTION += (' Left out of every analysis, and of this table: '
                + ', '.join(f'{a} ({COHORTS.get(c, c)}; {tex(reason)})'
                            for a, (c, reason) in LEFT_OUT.items()) + '.')
pairs = list(dict.fromkeys(zip(COUNTS['cohort'], COUNTS['genotype'])))
groups = list(dict.fromkeys(c for c, _ in pairs))
n = COUNTS.set_index(['set', 'cohort', 'genotype'])['n']
head, rules, column = [''], [], 2
for c in groups:
    width = sum(cohort == c for cohort, _ in pairs)
    head.append(rf'\multicolumn{{{width}}}{{c}}{{{COHORTS.get(c, c)}}}')
    rules.append(rf'\cmidrule(lr){{{column}-{column + width - 1}}}')
    column += width
lines = [r'\begin{table}[htbp]', r'\centering', r'\small', rf'\caption{{{CAPTION}}}', r'\label{tab:mice}',
         r'\begin{tabular}{l' + 'r' * (len(pairs) + 1) + '}', r'\toprule', ' & '.join(head) + r' & \\',
         ''.join(rules), ' & ' + ' & '.join(GENOTYPE_NAMES.get(g, g) for _, g in pairs) + r' & All \\', r'\midrule']
for i, (key, label) in enumerate(ROWS.items()):
    values = [int(n.get((key, c, g), 0)) for c, g in pairs]
    lines.append(' & '.join([label, *map(str, values), str(sum(values))]) + r' \\')
    if i == 0:
        lines.append(r'\addlinespace')
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
save_tex('\n'.join(lines) + '\n', 'tab2_1')
print('\n'.join(lines[7:]))
