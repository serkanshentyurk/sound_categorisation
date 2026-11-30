"""Real cohort records drop aborted trials (``filter_trials``), so no fit, held-out score or SBI observation sees
one. The rig writes the previous trial's lick on an aborted row, so an abort left in would count as a response."""

import numpy as np
from behav_utils.data import AnimalData, ExperimentData, filter_trials, pool_arrays, session_from_arrays
from sound_categorisation.data.cohort import ensure_presets, select_animals
from sound_categorisation.inference.representation import DESIGN_FEATURES, to_stat_vector


def _rig_sessions(rng, n_sessions=5, n=400, p_abort=0.1, p_no_response=0.05):
    """Sessions as the rig writes them: an aborted row keeps the previous trial's lick."""
    out = []
    for i in range(n_sessions):
        stim = rng.uniform(-1, 1, n)
        stim[np.abs(stim) < 0.02] = 0.5
        choice = (rng.random(n) < 1 / (1 + np.exp(-stim / 0.15))).astype(float)
        choice[rng.random(n) < p_no_response] = np.nan
        abort = rng.random(n) < p_abort
        for k in np.flatnonzero(abort):
            choice[k] = choice[k - 1] if k else np.nan
        out.append(session_from_arrays(stim, choice, session_idx=i, abort=abort, animal_id='M1',
                                       stage='Full_Task_Cont', distribution='Uniform'))
    return out


def _records(raw, tmp_path):
    ensure_presets()
    experiment = ExperimentData(metadata={})
    experiment.add_animal(AnimalData(animal_id='M1', sessions=raw))
    cfg = tmp_path / 'config.yaml'
    cfg.write_text('cohorts:\n  c: [M1]\n')
    records, table = select_animals('c', config_path=cfg, experiment=experiment)
    assert len(records) == 1 and table.kept.all()
    return records[0]


def test_records_have_no_aborts(tmp_path):
    raw = _rig_sessions(np.random.default_rng(0))
    assert not np.isnan(np.concatenate([s.trials.choice[s.trials.abort] for s in raw])).all()   # aborts carry a lick
    record = _records(raw, tmp_path)
    assert len(record.sessions) == len(raw)                                  # every session the preset chose
    for raw_s, s in zip(raw, record.sessions):
        assert not s.trials.abort.any()
        assert s.trials.n_trials == int((~raw_s.trials.abort).sum())
        assert np.isnan(s.trials.choice).any()                               # no-response trials stay
    assert len(pool_arrays(record.sessions)['stimuli']) == sum(int((~s.trials.abort).sum()) for s in raw)


def test_sbi_observation_counts_no_abort(tmp_path):
    raw = _rig_sessions(np.random.default_rng(1))
    record = _records(raw, tmp_path)
    kept = filter_trials(raw, trial_type='all', min_trials=0)
    for mode in ('pooled', 'moments'):
        obs = to_stat_vector(record.sessions, mode, design_features=DESIGN_FEATURES)
        np.testing.assert_array_equal(obs, to_stat_vector(kept, mode, design_features=DESIGN_FEATURES))
        assert to_stat_vector(raw, mode, design_features=DESIGN_FEATURES)[-1] > obs[-1]   # n_valid_trials
