"""
Model Assignment Consensus

Combines the per-method BE/SC calls into a single consensus label per animal.
This is the *canonical* consensus logic — notebooks import from here, never
reimplement it.

Each "method" is a (source, rep, fit_target) triple resolving to a results
directory written in the neutral CV schema (save_cv_result). load_cv_results +
compare_models turn that directory into per-animal winners + p-values, so this
module never re-reads pickles or recomputes winners by hand — it only loads,
joins, and votes. That keeps it in lock-step with sc-grid-search / sc-sbi-condition via the
shared ``paths.model_id_dir`` layout and the shared on-disk schema. Everything is read from ONE
run directory (``model_identification/<cohort>/<run_id>/``) and one distribution.

Methods (configurable):
    ('grid_search', None, ft) -> GS-UM / GS-CP      dir: <run>/grid_search/<ft>/<distribution>
    ('sbi', rep, ft)          -> SBI-{rep}-UM / -CP  dir: <run>/sbi/<ft>/<distribution>/<rep>

DEFAULT_METHODS is the current run: update matrix only (the conditional-psychometric
target is not fitted now), grid search plus the pooled SBI representation. REPORTED_METHODS are
listed in the same table but do not vote: the single-session SBI representation, whose held-out
error comes from half-session update matrices (exploratory). Their columns are
``{label}_be`` / ``{label}_sc`` (mean held-out error per model), ``{label}_lower`` (the model with
the lower error) and ``{label}_lower_pvalue``. The rule counts a column ``K`` that has a sibling
``K_p``; these names give it none, so a reported method cannot vote. Until mid-November 2026 the moments representation was a third vote.

Consensus rule (configurable):
    1. Collect significant (p < alpha) BE/SC votes across methods.
    2. Fewer than min_significant_votes significant -> 'Unclear'.
    3. Strict majority on one model -> that model.
    4. Tie / no majority -> 'Split'.
With the default min_significant_votes=1 this calls the model with more significant votes
(at least one). A call made with a significant vote against it (2 vs 1) stands but is
flagged ``contested``; the counts behind every call are kept (``n_sig_BE``, ``n_sig_SC``).
With the two DEFAULT_METHODS voters no call can be contested (one vote each way is 'Split'):
the flag needs three or more voters, as when the moments representation voted.
The thesis reports this rule and min_significant_votes=2 side by side.

Each method's vote is the manuscript's model selection (Methods, "Model selection"): repeated
cross-validation, the lower-error model called when p < 0.05. The manuscript used an ANOVA over 64
seeds; here it is a paired Wilcoxon over seeds (grid search) or posterior-resampling repeats (SBI),
see ``cv_utils.compare_models``. The seeds and repeats vary simulation noise and posterior samples,
not the data split, so p covers that noise alone. A vote with p above 0.001 is not firm even so: the
pooled SBI fits of the thesis's 18 mice, run again with other posterior samples (26 December 2026),
changed two votes (p 0.12 became 0.003 for one mouse, 0.026 became 0.17 for the other) and none
with p below 0.001.

With ground truth (synthetic cohorts), ``consensus_correct`` is True/False for animals that were
called (BE or SC) and NaN for Unclear / Split, so its mean is the accuracy among called animals;
the summary reports how many were called alongside it.
"""

from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Tuple

import numpy as np
import pandas as pd

from sound_categorisation.data.paths import model_id_dir
from sound_categorisation.inference.cv_utils import load_cv_results

if TYPE_CHECKING:
    from behav_utils.data import ExperimentData


FT_LABEL = {'update_matrix': 'UM', 'conditional_psych': 'CP'}

# A method is (source, rep, fit_target). rep is None for grid search.
Method = Tuple[str, str | None, str]

DEFAULT_METHODS: List[Method] = [
    ('grid_search', None, 'update_matrix'),
    ('sbi', 'pooled', 'update_matrix'),
]
REPORTED_METHODS: List[Method] = [
    ('sbi', 'single', 'update_matrix'),
]


# ── method -> label / directory ──────────────────────────────────────────────

def _method_label(source: str, rep: str | None, fit_target: str) -> str:
    ft = FT_LABEL[fit_target]
    if source == 'grid_search':
        return f'GS-{ft}'
    if source == 'sbi':
        return f'SBI-{rep}-{ft}'
    return f'{source}-{rep}-{ft}'


def _method_dir(source: str, rep: str | None, fit_target: str, run: Path, distribution: str) -> Path:
    return model_id_dir(run, source, fit_target, distribution, rep if source == 'sbi' else None)


# ── consensus rule (row-based; auto-detects method columns) ──────────────────

def _significant_votes(row: dict, alpha: float = 0.05) -> Counter:
    """Significant BE/SC votes in a row: Counter({'BE': n, 'SC': m}).

    A method column K is any key with a sibling '{K}_p'. K contributes a vote
    when its value is 'BE'/'SC' and its p-value is < alpha. The auto-detection
    keeps the rule agnostic to which methods are present.
    """
    votes = Counter()
    for key in list(row):
        p_key = f'{key}_p'
        if p_key not in row:
            continue
        val, p = row.get(key), row.get(p_key)
        if val in ('BE', 'SC') and pd.notna(p) and p < alpha:
            votes[val] += 1
    return votes


def _compute_consensus(row: dict, alpha: float = 0.05,
                       min_significant_votes: int = 1) -> str:
    """Majority vote over a row's significant method votes (see _significant_votes)."""
    votes = _significant_votes(row, alpha)
    n = sum(votes.values())
    if n < min_significant_votes:
        return 'Unclear'
    top_model, top_count = votes.most_common(1)[0]
    return top_model if top_count > n / 2 else 'Split'


# ── public API ───────────────────────────────────────────────────────────────

def load_all_assignments(
    run: Path,
    distribution: str,
    methods: List[Method] | None = None,
    experiment: Optional['ExperimentData'] = None,
    alpha: float = 0.05,
    min_significant_votes: int = 1,
    reported: List[Method] | None = None,
) -> pd.DataFrame:
    """Load each method's BE/SC call and compute a consensus per animal.

    Args:
        run: The run directory (``model_identification/<cohort>/<run_id>``) sc-grid-search / sc-sbi-condition wrote into.
        distribution: The phase ('uniform' / 'hard_a' / 'hard_b') — one consensus per phase.
        methods: (source, rep, fit_target) triples; defaults to DEFAULT_METHODS.
        experiment: If given, animals present in it but absent from results are
            still listed (an all-missing row -> 'Unclear').
        alpha, min_significant_votes: consensus-rule parameters.
        reported: methods listed without voting; defaults to REPORTED_METHODS (pass ``[]`` for
            none). A reported method with no results in the run adds no columns.

    Returns:
        One row per animal: 'id', then per method '{label}', '{label}_p',
        '{label}_be', '{label}_sc' ('_be' / '_sc': the mean held-out error per model); per
        reported method '{label}_be', '{label}_sc', '{label}_lower', '{label}_lower_pvalue';
        'true_model' if any method carried ground
        truth; 'Consensus'; 'n_sig_BE' / 'n_sig_SC' (significant votes per model);
        'contested' (a BE/SC call with at least one significant vote for the other model);
        and 'consensus_correct' when truth is known (NaN for an animal that was not
        called: Unclear / Split).
    """
    methods = methods or DEFAULT_METHODS
    reported = REPORTED_METHODS if reported is None else reported
    reported = [m for m in reported if m not in methods]

    per_method = {}                 # label -> {animal_id: (winner, p, be, sc)}
    true_model_by_animal = {}
    not_voting = set()
    for source, rep, ft in [*methods, *reported]:
        label = _method_label(source, rep, ft)
        cv = load_cv_results(_method_dir(source, rep, ft, run, distribution))
        comp = cv.comparison
        rows = {}
        if comp is not None and len(comp):
            for _, r in comp.iterrows():
                rows[r['animal_id']] = (r.get('winner'), r.get('p_value'),
                                        r.get('be_mean'), r.get('sc_mean'))
                tm = r.get('true_model')
                if tm in ('BE', 'SC'):
                    true_model_by_animal[r['animal_id']] = tm
        if (source, rep, ft) in reported:
            if not rows:
                continue                              # not run: no columns
            not_voting.add(label)
        per_method[label] = rows

    ids = set().union(*[set(d) for d in per_method.values()]) if per_method else set()
    if experiment is not None:
        exp_ids = getattr(experiment, 'animal_ids', None)
        if exp_ids is None:
            exp_ids = list(getattr(experiment, 'animals', {}))
        ids |= set(exp_ids)

    has_truth = bool(true_model_by_animal)
    out_rows = []
    for aid in sorted(ids):
        row = {'id': aid}
        for label, rows in per_method.items():
            winner, p, be, sc = rows.get(aid, (None, np.nan, np.nan, np.nan))
            if label in not_voting:                   # listed, never counted (no '{label}' / '_p' pair)
                row[f'{label}_lower'] = winner
                row[f'{label}_lower_pvalue'] = p
            else:
                row[label] = winner
                row[f'{label}_p'] = p
            row[f'{label}_be'] = be
            row[f'{label}_sc'] = sc
        if has_truth:
            row['true_model'] = true_model_by_animal.get(aid)
        votes = _significant_votes(row, alpha)
        row['Consensus'] = _compute_consensus(
            row, alpha=alpha, min_significant_votes=min_significant_votes)
        row['n_sig_BE'] = votes['BE']
        row['n_sig_SC'] = votes['SC']
        other = {'BE': 'SC', 'SC': 'BE'}.get(row['Consensus'])
        row['contested'] = bool(other is not None and votes[other] > 0)
        if has_truth:
            tm = true_model_by_animal.get(aid)
            called = row['Consensus'] in ('BE', 'SC')
            row['consensus_correct'] = (bool(row['Consensus'] == tm)
                                        if called and tm in ('BE', 'SC') else np.nan)
        out_rows.append(row)

    return pd.DataFrame(out_rows)


def compute_consensus_summary(assign_df: pd.DataFrame) -> str:
    """Printable consensus summary: counts per label; with ground truth, how many animals were
    called (BE or SC) and the accuracy among those. Unclear / Split are not counted as wrong."""
    if 'Consensus' not in assign_df or len(assign_df) == 0:
        return 'no assignments'
    counts = assign_df['Consensus'].value_counts()
    lines = [f'{len(assign_df)} animals total', 'Consensus:']
    for label, n in counts.items():
        lines.append(f'  {label}: {n}')
    if 'contested' in assign_df:
        n_contested = int(assign_df['contested'].fillna(False).astype(bool).sum())
        lines.append(f'contested calls (a significant vote against the call): {n_contested}')
    if 'consensus_correct' in assign_df:
        with_truth = (assign_df['true_model'].isin(['BE', 'SC']) if 'true_model' in assign_df
                      else pd.Series(True, index=assign_df.index))
        called = assign_df.loc[with_truth, 'consensus_correct'].dropna().astype(bool)
        lines.append(f'called (BE or SC): {len(called)}/{int(with_truth.sum())} animals with known truth')
        if len(called):
            lines.append(f'correct among called: {int(called.sum())}/{len(called)} ({called.mean():.2f})')
    labels = [c[:-3] for c in assign_df.columns if c.endswith('_be') and f'{c[:-3]}_sc' in assign_df]
    if labels:
        lines.append('mean held-out error over animals (BE / SC; lower for BE / SC in n animals):')
        for label in labels:
            be, sc = assign_df[f'{label}_be'], assign_df[f'{label}_sc']
            if be.isna().all() and sc.isna().all():
                lines.append(f'  {label}: no results in this run')
                continue
            role = '' if label in assign_df else '  [reported, not a vote]'
            lines.append(f'  {label}: {be.mean():.5f} / {sc.mean():.5f}  '
                         f'({int((be < sc).sum())} / {int((sc < be).sum())}){role}')
    return '\n'.join(lines)
