"""
Block-Level CV Fold Splitting

Splits one animal's trials into training and test trials by session (block), preserving the sequential
structure within each fold. ``split_masks`` is the one definition of the thesis's two splits (``SPLITS``), used by
the grid search, the SBI conditioning (``selection.fold_sessions``), the noise floor and the networks
(``disrnn.data``):

    session  the two-fold session split (``split_folds_by_block``): the first sessions against the last, then the
             other way round
    last     every session but the last against the last (split 2, from 7 December 2026: the fits on the sessions
             before it, the last held out)

Usage:
    from sound_categorisation.inference.fold_utils import split_masks

    for train_mask, test_mask in split_masks(block_ids, 'session'):
        train_stim = stimuli[train_mask]
        test_stim = stimuli[test_mask]
"""

from typing import List, Tuple

import numpy as np

SPLITS = ('session', 'last')


def merge_smallest_adjacent(
    block_sizes: list,
    labels: list,
    n_folds: int,
) -> List[List]:
    """
    Merge adjacent blocks until we have exactly n_folds groups.

    Greedily merges the smallest block with its smallest neighbour.
    Preserves temporal contiguity (only adjacent blocks are merged).

    Args:
        block_sizes: List of trial counts per block
        labels: List of block identifiers (same length as block_sizes)
        n_folds: Target number of groups

    Returns:
        List of lists, each containing the block labels in that fold
    """
    labeled_blocks = [[label] for label in labels]
    sizes = list(block_sizes)

    while len(sizes) > n_folds:
        min_idx = min(range(len(sizes)), key=lambda i: sizes[i])

        if min_idx == 0:
            adj = 1
        elif min_idx == len(sizes) - 1:
            adj = len(sizes) - 2
        else:
            adj = (min_idx - 1
                   if sizes[min_idx - 1] < sizes[min_idx + 1]
                   else min_idx + 1)

        if min_idx < adj:
            labeled_blocks[min_idx].extend(labeled_blocks.pop(adj))
            sizes[min_idx] += sizes.pop(adj)
        else:
            labeled_blocks[adj].extend(labeled_blocks.pop(min_idx))
            sizes[adj] += sizes.pop(min_idx)

    return labeled_blocks


def split_folds_by_block(
    block_ids: np.ndarray,
    n_folds: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Split trial indices into CV folds by block grouping.

    Preserves sequential trial order within each fold. Folds are contiguous runs of
    blocks, balanced by BLOCK COUNT (sessions), not by trial count: with sessions of unequal
    length (real animals, 250-500 valid trials) the earlier trial-balanced greedy merge could
    leave one fold with a single session, which the moments representation (mean + variance
    across sessions) cannot condition on. With n_folds=2 and 4+ blocks every fold holds at
    least 2 blocks (4 -> 2/2, 5 -> 3/2, 6 -> 3/3).

    Args:
        block_ids: Per-trial block identifier array
        n_folds: Number of folds

    Returns:
        List of (train_mask, test_mask) boolean arrays

    Raises:
        ValueError: If fewer than 2 blocks available
    """
    unique_blocks = np.unique(block_ids)

    n_actual_folds = min(n_folds, len(unique_blocks))
    if n_actual_folds < 2:
        raise ValueError(
            f"Need at least 2 blocks for CV, got {len(unique_blocks)}"
        )

    fold_groups = [list(g) for g in np.array_split(unique_blocks, n_actual_folds)]

    folds = []
    for test_fold_idx in range(n_actual_folds):
        test_blocks = set(fold_groups[test_fold_idx])
        test_mask = np.isin(block_ids, list(test_blocks))
        train_mask = ~test_mask
        folds.append((train_mask, test_mask))

    return folds


def split_masks(block_ids: np.ndarray, split: str = 'session',
                n_folds: int = 2) -> List[Tuple[np.ndarray, np.ndarray]]:
    """``(train_mask, test_mask)`` per fold of ``split`` (``SPLITS``): 'session', ``split_folds_by_block``'s
    ``n_folds`` folds; 'last', one fold, the last block (the highest id, as ``split_folds_by_block`` orders them)
    against the others.

    Raises:
        ValueError: an unknown split, or fewer than 2 blocks.
    """
    if split == 'session':
        return split_folds_by_block(block_ids, n_folds)
    if split != 'last':
        raise ValueError(f'unknown split {split!r}; splits: {list(SPLITS)}')
    blocks = np.asarray(block_ids)
    unique_blocks = np.unique(blocks)
    if len(unique_blocks) < 2:
        raise ValueError(f"Need at least 2 blocks for CV, got {len(unique_blocks)}")
    test_mask = blocks == unique_blocks[-1]
    return [(~test_mask, test_mask)]
