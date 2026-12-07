"""
Tests for utils/fold_utils.py.

Block-aware CV fold construction.
"""

import numpy as np


class TestSplitFoldsByBlock:
    """split_folds_by_block takes per-row block_ids, returns (train_mask, test_mask) pairs."""

    def test_folds_balanced_by_block_count_not_trials(self):
        """One long session and three short ones: 2 folds of 2 sessions, never 1 vs 3."""
        from sound_categorisation.inference.fold_utils import split_folds_by_block
        block_ids = np.concatenate([np.repeat(0, 500), np.repeat(1, 260), np.repeat(2, 255), np.repeat(3, 270)])
        folds = split_folds_by_block(block_ids, n_folds=2)
        for train_mask, test_mask in folds:
            assert len(np.unique(block_ids[train_mask])) == 2
            assert len(np.unique(block_ids[test_mask])) == 2
        block_ids = np.concatenate([np.repeat(b, n) for b, n in enumerate([500, 260, 255, 270, 300])])
        for train_mask, test_mask in split_folds_by_block(block_ids, n_folds=2):
            assert min(len(np.unique(block_ids[train_mask])), len(np.unique(block_ids[test_mask]))) >= 2

    def test_returns_list_of_pairs(self):
        from sound_categorisation.inference.fold_utils import split_folds_by_block
        block_ids = np.repeat([0, 1, 2, 3], 50)
        folds = split_folds_by_block(block_ids, n_folds=2)
        assert isinstance(folds, list)
        assert len(folds) == 2
        for fold in folds:
            assert len(fold) == 2  # (train_mask, test_mask)

    def test_train_test_complementary(self):
        """train_mask and test_mask are complementary boolean arrays."""
        from sound_categorisation.inference.fold_utils import split_folds_by_block
        block_ids = np.repeat([0, 1, 2, 3], 50)
        folds = split_folds_by_block(block_ids, n_folds=2)
        for train_mask, test_mask in folds:
            assert train_mask.dtype == bool
            assert test_mask.dtype == bool
            # mutually exclusive + total
            assert np.all(train_mask ^ test_mask)
            assert np.all(train_mask | test_mask)

    def test_test_indices_match_one_or_more_blocks(self):
        """Test fold corresponds to whole blocks (preserves block structure)."""
        from sound_categorisation.inference.fold_utils import split_folds_by_block
        block_ids = np.repeat([0, 1, 2, 3], 50)
        folds = split_folds_by_block(block_ids, n_folds=2)
        for train_mask, test_mask in folds:
            # Blocks appearing in test should not appear in train
            test_blocks = set(np.unique(block_ids[test_mask]))
            train_blocks = set(np.unique(block_ids[train_mask]))
            assert test_blocks.isdisjoint(train_blocks)


class TestSplitMasks:
    """split_masks: the session split is split_folds_by_block's two folds; the last split holds out the last block."""

    def test_session_is_split_folds_by_block(self):
        from sound_categorisation.inference.fold_utils import split_folds_by_block, split_masks
        block_ids = np.repeat([0, 1, 2, 3, 4], 30)
        pairs = zip(split_masks(block_ids, 'session'), split_folds_by_block(block_ids, 2))
        assert all((a == c).all() and (b == d).all() for (a, b), (c, d) in pairs)

    def test_last_holds_out_the_last_block(self):
        from sound_categorisation.inference.fold_utils import split_masks
        block_ids = np.repeat([0, 1, 2, 3, 4], 30)
        (train, test), = split_masks(block_ids, 'last')
        assert set(block_ids[test]) == {4} and set(block_ids[train]) == {0, 1, 2, 3}
        assert np.all(train ^ test)

    def test_errors(self):
        import pytest
        from sound_categorisation.inference.fold_utils import split_masks
        with pytest.raises(ValueError, match='at least 2 blocks'):
            split_masks(np.zeros(10), 'last')
        with pytest.raises(ValueError, match='unknown split'):
            split_masks(np.repeat([0, 1], 5), 'even_odd')


class TestMergeSmallestAdjacent:
    """merge_smallest_adjacent groups adjacent blocks into n_folds groups."""

    def test_returns_groups_of_labels(self):
        from sound_categorisation.inference.fold_utils import merge_smallest_adjacent
        groups = merge_smallest_adjacent(
            block_sizes=[100, 30, 80, 20, 60],
            labels=['A', 'B', 'C', 'D', 'E'],
            n_folds=2,
        )
        assert isinstance(groups, list)
        assert len(groups) == 2
        # Each group is a list of labels
        for g in groups:
            assert isinstance(g, list)

    def test_all_labels_preserved(self):
        """Every input label appears in exactly one group."""
        from sound_categorisation.inference.fold_utils import merge_smallest_adjacent
        labels = ['A', 'B', 'C', 'D', 'E']
        groups = merge_smallest_adjacent(
            block_sizes=[100, 30, 80, 20, 60],
            labels=labels,
            n_folds=3,
        )
        all_in_groups = [label for g in groups for label in g]
        assert sorted(all_in_groups) == sorted(labels)
