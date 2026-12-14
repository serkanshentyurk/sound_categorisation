"""Tests for inference.consensus: the majority-vote rule and the per-animal
× per-method assignment table."""

import numpy as np
import pandas as pd
from sound_categorisation.inference.consensus import (
    _compute_consensus,
    _method_dir,
    compute_consensus_summary,
    load_all_assignments,
)
from sound_categorisation.inference.cv_utils import save_cv_result


class TestComputeConsensus:
    """Tests for _compute_consensus majority vote."""

    def _make_row(self, gs_um='BE', gs_cp='BE', sbi_um='BE', sbi_cp='BE',
                  gs_um_p=0.001, gs_cp_p=0.001, sbi_um_p=0.001, sbi_cp_p=0.001):
        """Helper: create a row dict matching expected format."""
        return {
            'GS-UM': gs_um, 'GS-UM_p': gs_um_p,
            'GS-CP': gs_cp, 'GS-CP_p': gs_cp_p,
            'SBI-UM': sbi_um, 'SBI-UM_p': sbi_um_p,
            'SBI-CP': sbi_cp, 'SBI-CP_p': sbi_cp_p,
        }

    def test_unanimous_be(self):
        """All methods say BE with p<0.05 → BE."""
        row = self._make_row('BE', 'BE', 'BE', 'BE')
        assert _compute_consensus(row) == 'BE'

    def test_unanimous_sc(self):
        """All methods say SC with p<0.05 → SC."""
        row = self._make_row('SC', 'SC', 'SC', 'SC')
        assert _compute_consensus(row) == 'SC'

    def test_majority_be(self):
        """3 BE, 1 SC → BE."""
        row = self._make_row('BE', 'BE', 'BE', 'SC')
        assert _compute_consensus(row) == 'BE'

    def test_majority_sc(self):
        """1 BE, 3 SC → SC."""
        row = self._make_row('BE', 'SC', 'SC', 'SC')
        assert _compute_consensus(row) == 'SC'

    def test_split_2v2(self):
        """2 BE, 2 SC → Split."""
        row = self._make_row('BE', 'BE', 'SC', 'SC')
        assert _compute_consensus(row) == 'Split'

    def test_non_significant_excluded(self):
        """Methods with p>0.05 are excluded from vote."""
        row = self._make_row(
            'BE', 'SC', 'SC', 'SC',
            gs_um_p=0.001, gs_cp_p=0.5, sbi_um_p=0.001, sbi_cp_p=0.001,
        )
        # GS-CP excluded (p=0.5). Votes: BE(GS-UM), SC(SBI-UM), SC(SBI-CP) → SC
        assert _compute_consensus(row) == 'SC'

    def test_all_non_significant(self):
        """All methods p>0.05 → Unclear."""
        row = self._make_row(
            gs_um_p=0.5, gs_cp_p=0.5, sbi_um_p=0.5, sbi_cp_p=0.5,
        )
        assert _compute_consensus(row) == 'Unclear'

    def test_missing_values(self):
        """NaN assignments → excluded from vote."""
        row = self._make_row()
        row['GS-UM'] = np.nan
        row['GS-CP'] = np.nan
        row['GS-UM_p'] = np.nan
        row['GS-CP_p'] = np.nan
        # Only SBI votes: BE, BE → BE
        assert _compute_consensus(row) == 'BE'

    def test_custom_alpha(self):
        """Custom alpha threshold."""
        row = self._make_row(
            gs_um_p=0.02, gs_cp_p=0.02, sbi_um_p=0.02, sbi_cp_p=0.02,
        )
        # With alpha=0.01, all are excluded
        assert _compute_consensus(row, alpha=0.01) == 'Unclear'
        # With alpha=0.05, all pass
        assert _compute_consensus(row, alpha=0.05) == 'BE'


class TestLoadAllAssignments:
    """load_all_assignments builds the per-animal × per-method winner table.

    The run directory is a tmp tree (no real results root is touched); fabricated
    BE/SC files in the neutral schema stand in for sc-grid-search / sc-sbi-condition output.
    """

    DIST = 'uniform'

    def _patch(self, monkeypatch, root):
        self.RUN = root / 'model_identification' / 'c' / '2026-01-01_0000000'

    def _write_method(self, source, rep, ft, animal, true_model, be_lo, sc_lo):
        """Write a paired BE/SC result (8 reps) where BE wins iff be_lo < sc_lo."""
        d = _method_dir(source, rep, ft, self.RUN, self.DIST)
        tp = {'sigma_percep': 0.2, 'eta_learning': 0.1}
        be = [be_lo + 0.001 * i for i in range(8)]
        sc = [sc_lo + 0.001 * i for i in range(8)]
        save_cv_result(d / f'{animal}_BE.pkl', animal, 'BE',
                       [{'rep': i, 'test_error': be[i], 'best_params': tp}
                        for i in range(8)],
                       ft, true_model=true_model, true_params=tp)
        save_cv_result(d / f'{animal}_SC.pkl', animal, 'SC',
                       [{'rep': i, 'test_error': sc[i], 'best_params': {'gamma': 0.5}}
                        for i in range(8)],
                       ft, true_model=true_model, true_params=tp)

    def test_winner_per_method_and_consensus(self, tmp_path, monkeypatch):
        """Two agreeing methods → per-method winners + consensus + correctness."""
        self._patch(monkeypatch, tmp_path)
        methods = [('grid_search', None, 'update_matrix'),
                   ('sbi', 'pooled', 'update_matrix')]
        for s, rp, ft in methods:
            self._write_method(s, rp, ft, 'A', 'BE', be_lo=0.10, sc_lo=0.20)
            self._write_method(s, rp, ft, 'B', 'SC', be_lo=0.20, sc_lo=0.10)
        df = load_all_assignments(self.RUN, self.DIST, methods=methods).set_index('id')
        assert df.loc['A', 'GS-UM'] == 'BE' and df.loc['A', 'SBI-pooled-UM'] == 'BE'
        assert df.loc['A', 'Consensus'] == 'BE'
        assert df.loc['B', 'Consensus'] == 'SC'
        assert bool(df.loc['A', 'consensus_correct']) is True
        assert bool(df.loc['B', 'consensus_correct']) is True

    def test_column_schema(self, tmp_path, monkeypatch):
        """Each method contributes winner / p / be / sc columns."""
        self._patch(monkeypatch, tmp_path)
        methods = [('grid_search', None, 'update_matrix')]
        self._write_method('grid_search', None, 'update_matrix', 'A', 'BE', 0.10, 0.20)
        df = load_all_assignments(self.RUN, self.DIST, methods=methods)
        for col in ['id', 'GS-UM', 'GS-UM_p', 'GS-UM_be', 'GS-UM_sc',
                    'true_model', 'Consensus', 'consensus_correct']:
            assert col in df.columns

    def test_disagreement_is_split(self, tmp_path, monkeypatch):
        """One BE method + one SC method, both significant → Split."""
        self._patch(monkeypatch, tmp_path)
        methods = [('grid_search', None, 'update_matrix'),
                   ('sbi', 'pooled', 'update_matrix')]
        self._write_method('grid_search', None, 'update_matrix', 'A', 'BE', 0.10, 0.20)
        self._write_method('sbi', 'pooled', 'update_matrix', 'A', 'BE', 0.20, 0.10)
        df = load_all_assignments(self.RUN, self.DIST, methods=methods).set_index('id')
        assert df.loc['A', 'GS-UM'] == 'BE' and df.loc['A', 'SBI-pooled-UM'] == 'SC'
        assert df.loc['A', 'Consensus'] == 'Split'

    def test_missing_method_dir_is_nan(self, tmp_path, monkeypatch):
        """A requested method with no results directory → NaN column, others vote."""
        self._patch(monkeypatch, tmp_path)
        methods = [('grid_search', None, 'update_matrix'),
                   ('sbi', 'pooled', 'update_matrix')]
        self._write_method('grid_search', None, 'update_matrix', 'A', 'BE', 0.10, 0.20)
        df = load_all_assignments(self.RUN, self.DIST, methods=methods).set_index('id')
        assert df.loc['A', 'GS-UM'] == 'BE'
        assert pd.isna(df.loc['A', 'SBI-pooled-UM'])
        assert df.loc['A', 'Consensus'] == 'BE'      # single significant vote

    def test_custom_single_method(self, tmp_path, monkeypatch):
        """The method list is configurable (here a single GS-CP method)."""
        self._patch(monkeypatch, tmp_path)
        methods = [('grid_search', None, 'conditional_psych')]
        self._write_method('grid_search', None, 'conditional_psych', 'A', 'BE', 0.10, 0.20)
        df = load_all_assignments(self.RUN, self.DIST, methods=methods).set_index('id')
        assert 'GS-CP' in df.columns
        assert df.loc['A', 'Consensus'] == 'BE'

    def test_unclear_is_not_counted_as_wrong(self, tmp_path, monkeypatch):
        """With truth: a called animal is True/False, an Unclear one NaN; the summary separates the two."""
        from sound_categorisation.inference.consensus import compute_consensus_summary
        self._patch(monkeypatch, tmp_path)
        methods = [('grid_search', None, 'update_matrix')]
        self._write_method('grid_search', None, 'update_matrix', 'A', 'BE', be_lo=0.10, sc_lo=0.20)
        self._write_method('grid_search', None, 'update_matrix', 'B', 'SC', be_lo=0.10, sc_lo=0.10)   # no difference
        df = load_all_assignments(self.RUN, self.DIST, methods=methods)
        rows = df.set_index('id')
        assert rows.loc['A', 'Consensus'] == 'BE' and bool(rows.loc['A', 'consensus_correct']) is True
        assert rows.loc['B', 'Consensus'] == 'Unclear' and pd.isna(rows.loc['B', 'consensus_correct'])
        text = compute_consensus_summary(df)
        assert 'called (BE or SC): 1/2' in text and 'correct among called: 1/1' in text

    def test_no_truth_omits_correct_columns(self, tmp_path, monkeypatch):
        """Files without true_model → no true_model / consensus_correct columns."""
        self._patch(monkeypatch, tmp_path)
        d = _method_dir('grid_search', None, 'update_matrix', self.RUN, self.DIST)
        save_cv_result(d / 'A_BE.pkl', 'A', 'BE',
                       [{'rep': i, 'test_error': 0.1 + 0.001 * i, 'best_params': {'a': 1}}
                        for i in range(8)], 'update_matrix')
        save_cv_result(d / 'A_SC.pkl', 'A', 'SC',
                       [{'rep': i, 'test_error': 0.2 + 0.001 * i, 'best_params': {'a': 1}}
                        for i in range(8)], 'update_matrix')
        df = load_all_assignments(self.RUN, self.DIST,
                                  methods=[('grid_search', None, 'update_matrix')])
        assert 'consensus_correct' not in df.columns
        assert 'true_model' not in df.columns
        assert df.set_index('id').loc['A', 'Consensus'] == 'BE'


class TestVoteCountsAndContested:

    def test_counts(self):
        from sound_categorisation.inference.consensus import _significant_votes
        row = {'A': 'BE', 'A_p': 0.01, 'B': 'SC', 'B_p': 0.02, 'C': 'BE', 'C_p': 0.5}
        v = _significant_votes(row)
        assert v['BE'] == 1 and v['SC'] == 1

    def test_two_against_one_is_called_and_contested(self, tmp_path, monkeypatch):
        t = TestLoadAllAssignments()
        t._patch(monkeypatch, tmp_path)
        methods = [('grid_search', None, 'update_matrix'), ('sbi', 'pooled', 'update_matrix'),
                   ('sbi', 'moments', 'update_matrix')]
        t._write_method(*methods[0], 'A', 'BE', be_lo=0.10, sc_lo=0.20)
        t._write_method(*methods[1], 'A', 'BE', be_lo=0.10, sc_lo=0.20)
        t._write_method(*methods[2], 'A', 'BE', be_lo=0.20, sc_lo=0.10)     # the dissenting vote
        t._write_method(*methods[0], 'B', 'SC', be_lo=0.20, sc_lo=0.10)
        t._write_method(*methods[1], 'B', 'SC', be_lo=0.20, sc_lo=0.10)
        t._write_method(*methods[2], 'B', 'SC', be_lo=0.20, sc_lo=0.10)
        df = load_all_assignments(t.RUN, t.DIST, methods=methods).set_index('id')
        assert df.loc['A', 'Consensus'] == 'BE' and bool(df.loc['A', 'contested'])
        assert (df.loc['A', 'n_sig_BE'], df.loc['A', 'n_sig_SC']) == (2, 1)
        assert df.loc['B', 'Consensus'] == 'SC' and not bool(df.loc['B', 'contested'])
        two = load_all_assignments(t.RUN, t.DIST, methods=methods, min_significant_votes=2).set_index('id')
        assert two.loc['A', 'Consensus'] == 'BE' and two.loc['B', 'Consensus'] == 'SC'
        summary = compute_consensus_summary(df.reset_index())
        assert 'contested calls (a significant vote against the call): 1' in summary




def test_with_experiment_lists_the_cohorts_animals_without_results(tmp_path, monkeypatch):
    """sc-consensus --with-experiment: a cohort animal with no results gets an Unclear row; an animal of
    the snapshot outside the cohort gets none."""
    from behav_utils.data import ExperimentData
    from sound_categorisation.data.cohort import cohort_experiment
    t = TestLoadAllAssignments()
    t._patch(monkeypatch, tmp_path)
    methods = [('grid_search', None, 'update_matrix')]
    t._write_method(*methods[0], 'A', 'BE', be_lo=0.10, sc_lo=0.20)
    cfg = tmp_path / 'config.yaml'
    cfg.write_text('cohorts:\n  c: [A, Z]\n')
    snapshot = ExperimentData(animals={'A': None, 'Z': None, 'Q': None})
    df = load_all_assignments(t.RUN, t.DIST, methods=methods,
                              experiment=cohort_experiment('c', config_path=cfg, experiment=snapshot))
    assert df['id'].tolist() == ['A', 'Z']
    assert df.set_index('id').loc['Z', 'Consensus'] == 'Unclear'


class TestReportedMethods:
    """The single-session representation is listed beside the votes and never counted."""

    def _run(self, tmp_path, monkeypatch, single=True):
        t = TestLoadAllAssignments()
        t._patch(monkeypatch, tmp_path)
        for method in (('grid_search', None, 'update_matrix'), ('sbi', 'pooled', 'update_matrix')):
            t._write_method(*method, 'A', 'BE', be_lo=0.10, sc_lo=0.20)
        if single:
            t._write_method('sbi', 'single', 'update_matrix', 'A', 'BE', be_lo=0.30, sc_lo=0.10)   # says SC
        return t

    def test_defaults_vote_with_grid_search_and_pooled_and_report_single(self, tmp_path, monkeypatch):
        from sound_categorisation.inference.consensus import DEFAULT_METHODS, REPORTED_METHODS
        assert DEFAULT_METHODS == [('grid_search', None, 'update_matrix'), ('sbi', 'pooled', 'update_matrix')]
        assert REPORTED_METHODS == [('sbi', 'single', 'update_matrix')]
        t = self._run(tmp_path, monkeypatch)
        row = load_all_assignments(t.RUN, t.DIST).set_index('id').loc['A']
        assert row['Consensus'] == 'BE' and (row['n_sig_BE'], row['n_sig_SC']) == (2, 0)
        assert not bool(row['contested'])                          # the single network's SC is no vote
        assert row['SBI-single-UM_lower'] == 'SC' and row['SBI-single-UM_lower_pvalue'] < 0.05
        assert row['SBI-single-UM_be'] > row['SBI-single-UM_sc']   # its mean held-out errors are there
        assert 'SBI-single-UM' not in row.index and 'SBI-single-UM_p' not in row.index

    def test_summary_gives_the_mean_held_out_error_of_every_method(self, tmp_path, monkeypatch):
        t = self._run(tmp_path, monkeypatch)
        summary = compute_consensus_summary(load_all_assignments(t.RUN, t.DIST))
        assert 'mean held-out error over animals' in summary
        line = next(ln for ln in summary.splitlines() if ln.strip().startswith('SBI-single-UM'))
        assert '[reported, not a vote]' in line and '(0 / 1)' in line
        assert '[reported' not in next(ln for ln in summary.splitlines() if ln.strip().startswith('GS-UM'))

    def test_a_reported_method_that_was_not_run_adds_no_columns(self, tmp_path, monkeypatch):
        t = self._run(tmp_path, monkeypatch, single=False)
        df = load_all_assignments(t.RUN, t.DIST)
        assert not [c for c in df.columns if c.startswith('SBI-single')]
        assert load_all_assignments(t.RUN, t.DIST, reported=[]).columns.tolist() == df.columns.tolist()
