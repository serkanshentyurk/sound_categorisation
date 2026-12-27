"""SBI conditioning for model identification (BE vs SC).

``condition_sbi(sessions, net, model)`` produces ONE model's held-out MSE
results -- a list of per-rep ``{rep, test_error, best_params[, fold_errors | n_valid]}`` entries
-- ready for ``cv_utils.save_cv_result``. It conditions a pre-trained net
and scores held-out matrices; it never trains and never picks a winner.
``condition_posterior(sessions, net)`` is the one all-session conditioning whose
samples are SAVED (intervals, narrowing, the example posterior); its median is
also the ``best_params`` every CV rep carries. The
BE-vs-SC decision is ``cv_utils.compare_models`` (method-agnostic, shared
with grid_search); the cross-method consensus is ``consensus``.

Two rep paths, chosen by the net's session count:

  multi-session (``net.N > 1``; the pooled / moments reps):
      Block-level CV over sessions (``fold_sessions``, the split grid_search uses:
      ``session``, first vs second half, or ``last``, the last session against the
      ones before it). Condition on the train fold, simulate on the test fold,
      score the held-out update-matrix (or conditional-psychometric) MSE.
      rep-axis = repeats (posterior resampling + simulation seed -> the spread
      the Wilcoxon consumes). ``best_params`` is the median of the one
      all-session conditioning (``condition_posterior``; stable, for the
      recovery plot), identical across reps.

  single-session (``net.N == 1``):
      Per session, a within-session first/second-half TRIAL split: condition on
      one half, score the UM on the other, swap, mean -> that session's MSE.
      rep-axis = sessions. A session whose stats are degenerate (e.g. an
      error-free expert session -> NaN win_stay, which ``condition`` rejects) is
      skipped, not imputed. Each entry carries ``n_valid`` (the session's
      valid-trial count) so downstream averaging can weight by it. The held-out
      UM here comes from a single ~half-session and is correspondingly noisy --
      this rep leans on aggregation across sessions, by design.

Reuses (no metric reimplemented):
    inference.fold_utils.split_masks                 block-level CV folds of either split
    behav_utils.data.pool_arrays                     block-aware pooling
    behav_utils.data.session_from_arrays             half-session construction
    behav_utils.readouts.fit_update_matrix, matrix_error
    models.simulate.simulate_choices                 params -> choices
"""

from contextlib import contextmanager
from typing import Any, Dict, List, Tuple

import numpy as np
from behav_utils.data import pool_arrays, session_from_arrays
from behav_utils.readouts import fit_update_matrix, matrix_error

from sound_categorisation.inference.fold_utils import split_masks
from sound_categorisation.inference.grid_search import score_choices
from sound_categorisation.inference.types import as_model
from sound_categorisation.models.simulate import simulate_choices

# ── shared helpers ───────────────────────────────────────────────────────────

def _block_ids(sessions: List) -> np.ndarray:
    """Per-trial session(block) index, in session order."""
    pooled = pool_arrays(sessions)
    sizes = np.diff(pooled['session_boundaries'])
    return np.repeat(np.arange(len(sizes)), sizes)


def fold_sessions(sessions: List, n_folds: int = 2, split: str = 'session') -> List[Tuple[List, List]]:
    """The block-level CV folds over ``sessions`` as ``(train, test)`` session lists: the split the
    multi-session conditioning and the grid search score on (``fold_utils.split_masks``, one block per
    session). ``'session'``: ``n_folds`` folds; with two, the first sessions against the last (5 sessions ->
    first 3, last 2), then the other way round. ``'last'``: one fold, the sessions before the last against it."""
    block_ids = _block_ids(sessions)
    return [([sessions[int(b)] for b in np.unique(block_ids[train])],
             [sessions[int(b)] for b in np.unique(block_ids[test])])
            for train, test in split_masks(block_ids, split, n_folds)]


def session_halves(session, session_idx: int):
    """``(first half, second half)`` of a session's trials, each as a session: the split the
    single-session conditioning scores on. None when the session is too short to split (< 8 trials)."""
    a = session.get_arrays()
    stim, ch, cat = a['stimuli'], a['choices'], a['categories']
    n = len(stim)
    if n < 8:
        return None
    mid = n // 2
    return (session_from_arrays(stim[:mid], ch[:mid], cat[:mid], session_idx=session_idx),
            session_from_arrays(stim[mid:], ch[mid:], cat[mid:], session_idx=session_idx))


def choice_matrices(choices: np.ndarray, pooled: Dict[str, np.ndarray], n_bins: int, *,
                    correct: np.ndarray | None = None, trial_filter: str = 'post_correct'):
    """behav_utils' ``fit_update_matrix`` of ``choices`` made on ``pooled``'s trials, with the animal's no-response
    trials left out: ``(update matrix, conditional matrix, info)``. Scored by the task (``score_choices``), or by
    ``correct`` when given (the animal's own score, ``pooled['correct']``). ``trial_filter``: the pairs read,
    'post_correct' (every fit's target), 'post_error' or 'all'."""
    if correct is None:
        correct = score_choices(choices, pooled['truth'], pooled['task'])
    return fit_update_matrix(
        pooled['stimuli'], choices, correct=correct,
        n_bins=n_bins, trial_filter=trial_filter,
        no_response=pooled['no_response'],
        not_blockstart=pooled['prev_has_prev'],
    )


def empirical_target(pooled: Dict[str, np.ndarray], fit_target: str, n_bins: int):
    """The animal's held-out matrix: update (or conditional-psychometric) matrix of ``pooled``'s own choices."""
    um, cm, _ = choice_matrices(pooled['choices'], pooled, n_bins, correct=pooled['correct'])
    return um if fit_target == 'update_matrix' else cm


def target_from_choices(choices: np.ndarray, pooled: Dict[str, np.ndarray], fit_target: str, n_bins: int):
    """The matrix of simulated ``choices`` made on ``pooled``'s trials: scored by the task, with the animal's
    no-response trials left out, as a fit's held-out matrix is computed."""
    um, cm, _ = choice_matrices(choices, pooled, n_bins)
    return um if fit_target == 'update_matrix' else cm


def simulated_choices(model, params: Dict[str, float], pooled: Dict[str, np.ndarray], burn_in: int,
                      seed: int) -> np.ndarray:
    """``model`` with ``params`` simulated once on ``pooled``'s stimuli: its choices, NaN on the trials the animal did
    not answer, which the model skips as in the grid search."""
    return simulate_choices(model, params, pooled['stimuli'], pooled['categories'], burn_in=burn_in, seed=seed,
                            no_response=pooled['no_response'])


def simulated_target(model, params: Dict[str, float],
                     pooled: Dict[str, np.ndarray], fit_target: str,
                     n_bins: int, burn_in: int, seed: int):
    """A fit's held-out matrix: ``model`` with ``params`` simulated once on ``pooled``'s stimuli."""
    return target_from_choices(simulated_choices(model, params, pooled, burn_in, seed), pooled, fit_target, n_bins)


def _as_update_matrix(choices: np.ndarray, pooled: Dict[str, np.ndarray], n_bins: int,
                      correct: np.ndarray | None = None):
    """``choice_matrices`` (after correct trials) as behav_utils' ``UpdateMatrix``, its conditional curves kept."""
    from behav_utils.readouts import UpdateMatrix
    um, cm, info = choice_matrices(choices, pooled, n_bins, correct=correct)
    return UpdateMatrix(matrix=np.asarray(um, float), conditional=np.asarray(cm, float),
                        unconditional=np.asarray(info['total_curve'], float),
                        n_pairs=np.asarray(info['bin_counts']), n_trials=int(info['total_trials']),
                        trial_filter='post_correct')


def update_matrices(pooled: Dict[str, np.ndarray], fits: Dict[str, Dict[str, float]], n_bins: int, *,
                    n_sims: int, burn_in: int, seed: int) -> Dict[str, Any]:
    """The animal's update matrix on ``pooled``'s trials and each fitted model's there, as behav_utils'
    ``UpdateMatrix`` (after correct trials; each keeps its conditional psychometric curves, P(B) per current and
    previous bin, and the unconditional one): ``{'data': the animal's own choices, model: the cell-wise mean over
    n_sims simulations of the model at its parameters (seeds seed + k)}``, for each model in ``fits`` ({'BE':
    parameters, ...}). The manuscript's Fig S4 draws these for each subject's fits."""
    from behav_utils.readouts import UpdateMatrix
    out = {'data': _as_update_matrix(pooled['choices'], pooled, n_bins, correct=pooled['correct'])}
    for model, params in fits.items():
        sims = [_as_update_matrix(np.asarray(simulated_choices(str(model).lower(), params, pooled, burn_in, seed + k),
                                             dtype=float), pooled, n_bins) for k in range(n_sims)]
        out[model] = UpdateMatrix.average(sims)
    return out


def animal_update_matrices(records: List, fits: Dict[str, Dict[str, Dict[str, float]]], n_bins: int, *,
                           n_sims: int, burn_in: int, seed: int, jobs: int = 1) -> Dict[str, Dict[str, Any]]:
    """``update_matrices`` for each animal of ``records`` (``data.cohort.select_animals``' records), on all its
    sessions pooled, at its own fits: ``{animal: {'data': ..., model: ...}}``. ``fits``: ``{animal: {model:
    parameters}}`` (``cv_utils.fits_by_animal``); an animal without fits is left out. ``jobs`` animals at a time
    (joblib); the result does not depend on it. The appendix's conditional psychometric curves (the manuscript's
    Fig S4C-D) read these."""
    from joblib import Parallel, delayed
    todo = [r for r in sorted(records, key=lambda r: r.animal_id) if r.animal_id in fits]
    out = Parallel(n_jobs=jobs)(
        delayed(update_matrices)(pool_arrays(r.sessions), fits[r.animal_id], n_bins, n_sims=n_sims,
                                 burn_in=burn_in, seed=seed) for r in todo)
    return dict(zip([r.animal_id for r in todo], out))


def model_matrix(model, params: Dict[str, float], n_bins: int, *, n_sessions: int = 40, n_trials: int = 500,
                 burn_in: int, seed: int) -> np.ndarray:
    """The model's own update matrix at ``params``, apart from any animal's trials: its choices on ``n_sessions``
    uniform sessions of ``n_trials`` trials (each after a fresh burn-in of ``burn_in`` trials, the sessions drawn
    from ``np.random.default_rng(seed)``), pooled and scored as an animal's held-out matrix is
    (``empirical_target``). Chapter 4's Fig 4.1 E draws it at the mice's median fits."""
    from sound_categorisation.inference.simulator import simulate_sessions
    sessions = simulate_sessions(str(model).lower(), params, ['uniform'] * n_sessions, n_trials, burn_in,
                                 np.random.default_rng(seed))
    return empirical_target(pool_arrays(sessions), 'update_matrix', n_bins)


def _safe_condition(net, sessions: List, n_posterior_samples: int
                    ) -> Dict[str, float] | None:
    """Condition; return the point-estimate dict, or None if the obs is
    degenerate (``condition`` raises on non-finite stats) or theta is non-finite.
    """
    cond = _safe_condition_full(net, sessions, n_posterior_samples)
    return None if cond is None else cond['point_estimate']


def _safe_condition_full(net, sessions: List, n_posterior_samples: int) -> Dict[str, Any] | None:
    import warnings
    try:
        cond = net.condition(sessions, n_samples=n_posterior_samples)
    except ValueError as e:
        warnings.warn(f'conditioning skipped ({len(sessions)} sessions): {e}', stacklevel=3)
        return None
    theta = cond['point_estimate']
    if not all(np.isfinite(v) for v in theta.values()):
        warnings.warn(f'conditioning skipped ({len(sessions)} sessions): non-finite point estimate',
                      stacklevel=3)
        return None
    return cond


def condition_posterior(sessions: List, net, n_samples: int = 1000) -> Dict[str, Any] | None:
    """The one all-session conditioning that is saved per animal.

    Returns ``{'posterior_samples': (n_samples, n_params), 'param_names',
    'point_estimate', 'prior_bounds': {name: (lo, hi)}, 'prior', 'log_uniform',
    'acceptance_rate'}``, or None when the observation is degenerate. Samples, estimates and
    bounds are in the parameters' own units; ``prior`` is the network's prior variant and
    ``log_uniform`` the parameters it draws uniformly in the logarithm. ``acceptance_rate`` is the
    fraction of flow proposals inside the prior box (see
    ``AmortisedSBI._sample_within_prior``); near 0 means the net puts almost
    no mass on these data -- flag such animals. ``posterior_samples`` is None for a net whose
    ``condition`` does not return samples (test stubs).
    """
    cond = _safe_condition_full(net, sessions, n_samples)
    if cond is None:
        return None
    from sound_categorisation.models import priors
    prior_name = getattr(net, 'prior_name', None) or 'manuscript'      # a stub or an early network
    key = getattr(net.model, 'value', net.model)
    lo, hi = priors.bounds_arrays(key, prior_name)
    names = list(cond['param_names'])
    return {
        'posterior_samples': cond.get('posterior_samples'),
        'param_names': names,
        'point_estimate': dict(cond['point_estimate']),
        'prior_bounds': {n: (float(lo[i]), float(hi[i])) for i, n in enumerate(names)},
        'prior': prior_name,
        'log_uniform': list(priors.log_uniform_params(key, prior_name)),
        'acceptance_rate': cond.get('acceptance_rate'),
    }


@contextmanager
def seeded_draws(seed: int):
    """Inside, a network's posterior draws start from ``seed``, so a second run gives the same ones (they come from
    torch's random numbers, which are left as they were after). One block per animal and step: its numbers then do not
    depend on which other animals are fitted."""
    import torch
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        yield


# ── multi-session path (pooled / moments) ────────────────────────────────────

def _condition_multi(sessions, net, model, fit_target, n_folds,
                     n_repeats, n_posterior_samples, n_bins, seed, best=None, split='session'):
    if len(sessions) < 2:
        raise ValueError(f'Need >= 2 sessions for CV, got {len(sessions)}')

    burn_in = getattr(net, 'burn_in', 1000)
    fold_data = []
    for train_sessions, test_sessions in fold_sessions(sessions, n_folds, split):
        test_pooled = pool_arrays(test_sessions)
        emp = empirical_target(test_pooled, fit_target, n_bins)
        fold_data.append((train_sessions, test_pooled, emp))

    # One all-session conditioning -> stable recovered params (recovery plot). The caller
    # passes the saved posterior's median (condition_posterior) so the two agree.
    if best is None:
        best = _safe_condition(net, sessions, n_posterior_samples)

    results = []
    for rep in range(n_repeats):
        rep_seed = seed + rep
        fold_errs = []
        for train_sessions, test_pooled, emp in fold_data:
            theta = _safe_condition(net, train_sessions, n_posterior_samples)
            if theta is None:
                fold_errs = []
                break
            sim = simulated_target(model, theta, test_pooled,
                                   fit_target, n_bins, burn_in, rep_seed)
            fold_errs.append(float(matrix_error(emp, sim)))
        if not fold_errs:
            continue
        err = float(np.mean(fold_errs))
        if not np.isfinite(err):
            continue
        # fold_errors[k]: held-out error with the k-th contiguous group of sessions as the
        # test half (split_folds_by_block order: 5 sessions -> first 3, then last 2; one fold for 'last')
        results.append({'rep': rep, 'test_error': err, 'best_params': best,
                        'fold_errors': fold_errs})
    return results


# ── single-session path ──────────────────────────────────────────────────────

def _condition_single(sessions, net, model, fit_target,
                      n_posterior_samples, n_bins, seed):
    burn_in = getattr(net, 'burn_in', 1000)
    results = []
    for si, session in enumerate(sessions):
        halves = session_halves(session, si)
        if halves is None:              # too short to split into two usable halves
            continue
        a = session.get_arrays()
        stim, ch, cat = a['stimuli'], a['choices'], a['categories']
        half_a, half_b = halves
        full = session_from_arrays(stim, ch, cat, session_idx=si)

        # Conditioning must stay in-distribution for all three; skip on any NaN.
        theta_a = _safe_condition(net, [half_a], n_posterior_samples)
        theta_b = _safe_condition(net, [half_b], n_posterior_samples)
        theta_full = _safe_condition(net, [full], n_posterior_samples)
        if theta_a is None or theta_b is None or theta_full is None:
            continue

        pooled_a, pooled_b = pool_arrays([half_a]), pool_arrays([half_b])
        emp_a = empirical_target(pooled_a, fit_target, n_bins)
        emp_b = empirical_target(pooled_b, fit_target, n_bins)
        sess_seed = seed + si
        # condition on A -> predict B, condition on B -> predict A, then mean.
        sim_on_b = simulated_target(model, theta_a, pooled_b,
                                    fit_target, n_bins, burn_in, sess_seed)
        sim_on_a = simulated_target(model, theta_b, pooled_a,
                                    fit_target, n_bins, burn_in, sess_seed)
        err = 0.5 * (float(matrix_error(emp_b, sim_on_b)) +
                     float(matrix_error(emp_a, sim_on_a)))
        if not np.isfinite(err):
            continue

        results.append({
            'rep': si,
            'test_error': err,
            'best_params': theta_full,
            'n_valid': int(np.sum(~np.isnan(ch))),
        })
    return results


# ── public entry point ───────────────────────────────────────────────────────

def condition_sbi(
    sessions: List,
    net,
    model,
    fit_target: str = 'update_matrix',
    n_folds: int = 2,
    n_repeats: int = 64,
    n_posterior_samples: int = 50,
    n_bins: int = 8,
    seed: int = 42,
    best_params: Dict[str, float] | None = None,
    split: str = 'session',
) -> List[Dict[str, Any]]:
    """Produce one model's held-out MSE results for the BE-vs-SC comparison.

    Args:
        sessions: One animal's pre-filtered SessionData list.
        net: A trained AmortisedSBI. ``net.N == 1`` selects the single-session
            path; otherwise the block-CV (pooled / moments) path.
        model: ModelType or 'be'/'sc' -- the model whose net this is.
        fit_target: 'update_matrix' or 'conditional_psych'.
        n_folds: Block-level CV folds (multi-session path only).
        n_repeats: Repeats over posterior resampling + sim seed (multi-session
            path only; the single path's spread is across sessions).
        n_posterior_samples: Samples per conditioning (median = point estimate).
        n_bins: Update-matrix bins.
        seed: Base seed (BE and SC must share it so the comparison pairs).
        best_params: Point estimate to stamp on every rep (multi-session path);
            the caller passes ``condition_posterior(...)['point_estimate']`` so
            the saved posterior and the recovery value agree. Default: one
            extra all-session conditioning at ``n_posterior_samples``.
        split: ``fold_sessions``' split of the sessions (multi-session path):
            ``'session'`` or ``'last'``. The single-session path splits each
            session in half and has no other split.

    Returns:
        List of ``{rep, test_error, best_params[, fold_errors | n_valid]}`` -- the ``results``
        argument for ``save_cv_result``. rep is the repeat index (multi) or the
        session index (single).

    Raises:
        ValueError: the single-session network with ``split`` other than ``'session'``.
    """
    if fit_target not in ('update_matrix', 'conditional_psych'):
        raise ValueError(f"Unknown fit_target {fit_target!r}")
    model = as_model(model)

    if getattr(net, 'N', None) == 1:
        if split != 'session':
            raise ValueError(f'the single-session network splits each session in half: no split {split!r}')
        return _condition_single(sessions, net, model, fit_target,
                                 n_posterior_samples, n_bins, seed)
    return _condition_multi(sessions, net, model, fit_target, n_folds,
                            n_repeats, n_posterior_samples, n_bins, seed, best=best_params, split=split)
