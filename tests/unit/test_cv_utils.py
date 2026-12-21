"""
Tests for inference/cv_utils.py — the cross-method CV comparator and schema I/O.

compare_models / save_cv_result / load_cv_results / compute_seed_errors are the
load-bearing, method-agnostic core shared by grid-search and SBI, so they are
exercised directly here (torch-free).
"""

import numpy as np
import pandas as pd
import pytest

# ── params_to_str ────────────────────────────────────────────────────────────

class TestParamsToStr:
    def test_returns_string(self):
        from sound_categorisation.inference.cv_utils import params_to_str
        result = params_to_str({'sigma_percep': 0.1, 'eta_learning': 0.3})
        assert isinstance(result, str) and len(result) > 0

    def test_none_returns_empty(self):
        from sound_categorisation.inference.cv_utils import params_to_str
        assert params_to_str(None) == ''


# ── compute_seed_errors ──────────────────────────────────────────────────────

class TestComputeSeedErrors:
    def test_extracts_errors_and_best(self):
        from sound_categorisation.inference.cv_utils import compute_seed_errors
        data = {'results': [
            {'rep': 0, 'test_error': 0.3, 'best_params': {'a': 1}},
            {'rep': 1, 'test_error': 0.1, 'best_params': {'a': 2}},
        ]}
        errors, best = compute_seed_errors(data)
        assert errors == [0.3, 0.1]
        assert best == {'a': 2}                 # from the lowest-error rep

    def test_filters_nan_errors(self):
        from sound_categorisation.inference.cv_utils import compute_seed_errors
        data = {'results': [
            {'rep': 0, 'test_error': np.nan, 'best_params': {'a': 1}},
            {'rep': 1, 'test_error': 0.2, 'best_params': {'a': 2}},
        ]}
        errors, best = compute_seed_errors(data)
        assert errors == [0.2]
        assert best == {'a': 2}

    def test_empty_results(self):
        from sound_categorisation.inference.cv_utils import compute_seed_errors
        errors, best = compute_seed_errors({'results': []})
        assert errors == [] and best is None


# ── compare_models (within-method BE vs SC) ──────────────────────────────────

class TestCompareModels:
    def test_be_wins_on_lower_mean(self):
        from sound_categorisation.inference.cv_utils import compare_models
        _, comp = compare_models('A', [0.1, 0.1, 0.1], [0.3, 0.3, 0.3])
        assert comp['winner'].iloc[0] == 'BE'
        assert comp['be_mean'].iloc[0] < comp['sc_mean'].iloc[0]

    def test_sc_wins_on_lower_mean(self):
        from sound_categorisation.inference.cv_utils import compare_models
        _, comp = compare_models('A', [0.5, 0.5], [0.2, 0.2])
        assert comp['winner'].iloc[0] == 'SC'

    def test_p_value_significant_when_separated(self):
        from sound_categorisation.inference.cv_utils import compare_models
        be = [0.10 + 0.001 * i for i in range(8)]
        sc = [0.20 + 0.001 * i for i in range(8)]
        _, comp = compare_models('A', be, sc)
        assert comp['p_value'].iloc[0] < 0.05   # all BE<SC -> significant

    def test_empty_returns_none(self):
        from sound_categorisation.inference.cv_utils import compare_models
        long_df, comp = compare_models('A', [], [0.1])
        assert long_df is None and comp is None

    def test_nan_drops_its_pair_without_shifting_the_rest(self):
        """A NaN on one side drops that rep only. Paired by position after dropping NaNs (the old
        behaviour) these lists give SC lower on every pair; paired by rep, BE is lower on all six."""
        from sound_categorisation.inference.cv_utils import compare_models
        be = [np.nan, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        sc = [0.9, 1.1, 2.2, 3.3, 4.4, 5.5, 6.6]
        long_df, comp = compare_models('A', be, sc)
        assert comp['n_pairs'].iloc[0] == 6
        assert comp['winner'].iloc[0] == 'BE'
        assert comp['p_value'].iloc[0] < 0.05
        assert len(long_df) == 12 and 0 not in set(long_df['seed'])

    def test_reps_are_matched_by_key(self):
        """A rep missing on one side (a failed task) leaves the others paired by their own rep."""
        from sound_categorisation.inference.cv_utils import compare_models
        be = {s: 0.10 + 0.01 * s for s in range(1, 8)}
        sc = {s: 0.20 + 0.01 * s for s in (1, 3, 4, 5, 6, 7)}          # seed 2 never ran for SC
        _, comp = compare_models('A', be, sc)
        assert comp['n_pairs'].iloc[0] == 6
        assert comp['be_mean'].iloc[0] == pytest.approx(np.mean([0.10 + 0.01 * s for s in (1, 3, 4, 5, 6, 7)]))

    def test_no_common_finite_rep_returns_none(self):
        from sound_categorisation.inference.cv_utils import compare_models
        assert compare_models('A', {1: 0.1}, {2: 0.2}) == (None, None)
        assert compare_models('A', [np.nan], [0.2]) == (None, None)

    def test_long_df_has_seed_column(self):
        from sound_categorisation.inference.cv_utils import compare_models
        long_df, _ = compare_models('A', [0.1, 0.2], [0.3, 0.4])
        assert 'seed' in long_df.columns        # plot_cv_comparison compatibility
        assert set(long_df['model']) == {'BE', 'SC'}


# ── save_cv_result / load_cv_results round-trip ──────────────────────────────

class TestSaveLoadRoundtrip:
    def _write_pair(self, d, aid, be_err, sc_err, true_model, tp):
        from sound_categorisation.inference.cv_utils import save_cv_result
        save_cv_result(d / f'{aid}_BE.pkl', aid, 'BE',
                       [{'rep': i, 'test_error': e, 'best_params': tp}
                        for i, e in enumerate(be_err)],
                       'update_matrix', true_model=true_model, true_params=tp)
        save_cv_result(d / f'{aid}_SC.pkl', aid, 'SC',
                       [{'rep': i, 'test_error': e, 'best_params': {'gamma': 0.5}}
                        for i, e in enumerate(sc_err)],
                       'update_matrix', true_model=true_model, true_params=tp)

    def test_roundtrip_comparison_and_recovery(self, tmp_path):
        from sound_categorisation.inference.cv_utils import load_cv_results
        tp = {'sigma_percep': 0.2, 'eta_learning': 0.1}
        self._write_pair(tmp_path, 'A', [0.1, 0.1, 0.1], [0.3, 0.3, 0.3], 'BE', tp)
        cv = load_cv_results(tmp_path)
        assert cv.comparison['winner'].iloc[0] == 'BE'
        assert bool(cv.comparison['correct'].iloc[0]) is True   # winner == true_model
        assert set(cv.recovery['param']) == {'sigma_percep', 'eta_learning'}

    def test_missing_seed_pairs_by_rep(self, tmp_path):
        """load_cv_results pairs on each entry's 'rep', so a missing or failed seed does not shift the others."""
        from sound_categorisation.inference.cv_utils import load_cv_results, save_cv_result
        tp = {'sigma_percep': 0.2}
        save_cv_result(tmp_path / 'A_BE.pkl', 'A', 'BE',
                       [{'rep': s, 'test_error': 1.0 * s, 'best_params': tp} for s in range(1, 8)],
                       'update_matrix', true_model='BE', true_params=tp)
        save_cv_result(tmp_path / 'A_SC.pkl', 'A', 'SC',
                       [{'rep': s, 'test_error': 1.0 * s + 0.1 * s, 'best_params': tp} for s in (1, 3, 4, 5, 6, 7)]
                       + [{'rep': 2, 'test_error': np.nan, 'best_params': None}],
                       'update_matrix', true_model='BE', true_params=tp)
        comp = load_cv_results(tmp_path).comparison
        assert comp['n_pairs'].iloc[0] == 6 and comp['winner'].iloc[0] == 'BE'
        assert comp['p_value'].iloc[0] < 0.05

    def test_reads_results_written_with_a_package_it_lacks(self, tmp_path, monkeypatch):
        """Results written where torch is installed carry ``torch.__version__`` in their metadata, a str subclass
        defined in torch, and the disRNN environment has no torch: sc-disrnn-score stopped there on 2 December 2026.
        A module that is gone at reading time stands in for torch."""
        import pickle
        import sys
        import types

        from sound_categorisation.inference.cv_utils import load_cv_results, save_cv_result

        module = types.ModuleType('package_gone_when_read')

        class Version(str):
            pass

        Version.__module__, Version.__qualname__ = module.__name__, 'Version'
        module.Version = Version
        monkeypatch.setitem(sys.modules, module.__name__, module)
        for model, error in (('BE', 0.1), ('SC', 0.3)):
            save_cv_result(tmp_path / f'A_{model}.pkl', 'A', model,
                           [{'rep': i, 'test_error': error, 'best_params': {}} for i in range(3)],
                           'update_matrix', metadata={'versions': {'torch': Version('2.5.1')}})
        monkeypatch.delitem(sys.modules, module.__name__)
        with open(tmp_path / 'A_BE.pkl', 'rb') as f, pytest.raises(ModuleNotFoundError):
            pickle.load(f)                                       # what sc-disrnn-score met
        comp = load_cv_results(tmp_path).comparison
        assert comp['winner'].iloc[0] == 'BE'
        assert comp['be_mean'].iloc[0] == pytest.approx(0.1) and comp['sc_mean'].iloc[0] == pytest.approx(0.3)

    def test_unpaired_animal_dropped(self, tmp_path):
        from sound_categorisation.inference.cv_utils import load_cv_results, save_cv_result
        save_cv_result(tmp_path / 'X_BE.pkl', 'X', 'BE',
                       [{'rep': 0, 'test_error': 0.1, 'best_params': {'a': 1}}],
                       'update_matrix')                          # only BE, no SC
        cv = load_cv_results(tmp_path)
        assert len(cv.comparison) == 0                          # needs both fits

    def test_partials_subdir_skipped(self, tmp_path):
        from sound_categorisation.inference.cv_utils import load_cv_results, save_cv_result
        tp = {'sigma_percep': 0.2}
        self._write_pair(tmp_path, 'A', [0.1, 0.1], [0.3, 0.3], 'BE', tp)
        (tmp_path / 'partials').mkdir()
        save_cv_result(tmp_path / 'partials' / 'A_BE_seed0.pkl', 'A', 'BE',
                       [{'rep': 0, 'test_error': 0.9, 'best_params': {'a': 1}}],
                       'update_matrix')
        cv = load_cv_results(tmp_path)
        assert len(cv.comparison) == 1                          # partials ignored


# ── posterior_medians ────────────────────────────────────────────────────────

class TestPosteriorMedians:
    def test_reads_each_fits_point_estimate_and_skips_grid_search(self, tmp_path):
        from sound_categorisation.inference.cv_utils import MEDIAN_COLUMNS, posterior_medians, save_cv_result
        rep = [{'rep': 0, 'test_error': 0.1, 'best_params': {}}]
        save_cv_result(tmp_path / 'A_BE.pkl', 'A', 'BE', rep, 'update_matrix',
                       posterior={'point_estimate': {'sigma_percep': 0.2, 'eta_learning': 0.3}})
        save_cv_result(tmp_path / 'A_SC.pkl', 'A', 'SC', rep, 'update_matrix',
                       posterior={'point_estimate': {'gamma': 0.9}})
        save_cv_result(tmp_path / 'B_BE.pkl', 'B', 'BE', rep, 'update_matrix')          # grid search: no posterior
        table = posterior_medians(tmp_path)
        assert list(table.columns) == MEDIAN_COLUMNS and len(table) == 3
        got = table.set_index(['animal', 'model', 'param'])['value']
        assert got[('A', 'BE', 'eta_learning')] == pytest.approx(0.3) and got[('A', 'SC', 'gamma')] == 0.9
        assert 'B' not in set(table['animal'])

    def test_fits_by_animal_and_median_fit(self):
        from sound_categorisation.inference.cv_utils import MEDIAN_COLUMNS, fits_by_animal, median_fit
        rows = pd.DataFrame([('A', 'BE', 'eta', 0.1), ('A', 'BE', 'sigma', 0.2), ('A', 'SC', 'gamma', 0.9),
                             ('B', 'BE', 'eta', 0.3), ('B', 'BE', 'sigma', 0.4), ('C', 'BE', 'eta', 0.8),
                             ('C', 'BE', 'sigma', 0.0)], columns=MEDIAN_COLUMNS)
        fits = fits_by_animal(rows)
        assert fits['A'] == {'BE': {'eta': 0.1, 'sigma': 0.2}, 'SC': {'gamma': 0.9}} and set(fits['B']) == {'BE'}
        assert median_fit(rows, 'BE') == pytest.approx({'eta': 0.3, 'sigma': 0.2})
        assert median_fit(rows, 'BE', animals=['A', 'B']) == pytest.approx({'eta': 0.2, 'sigma': 0.3})
        with pytest.raises(KeyError, match='no .SC. fits'):
            median_fit(rows, 'SC', animals=['B'])

    def test_empty_directory(self, tmp_path):
        from sound_categorisation.inference.cv_utils import MEDIAN_COLUMNS, posterior_medians
        assert list(posterior_medians(tmp_path).columns) == MEDIAN_COLUMNS and posterior_medians(tmp_path).empty
