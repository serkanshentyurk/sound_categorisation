"""
Project settings: distributions, model types, fit grid sizes, SBI simulation sizes,
expert-selection thresholds, seeds. Pure constants — no I/O, no imports of project code.
"""

# =============================================================================
# FIT TARGETS (shared vocabulary)
# =============================================================================

FIT_TARGETS = ('update_matrix', 'conditional_psych')


# =============================================================================
# MODEL TYPES
# =============================================================================

MODEL_TYPES = ('BE', 'SC')
MODEL_TYPES_LOWER = ('be', 'sc')


# =============================================================================
# DISTRIBUTIONS
# =============================================================================

DISTRIBUTIONS = ('uniform', 'hard_a', 'hard_b')


# =============================================================================
# SIMULATION & FITTING PARAMETERS
# =============================================================================

# Grid search
GS_N_FOLDS = 2
GS_N_SEEDS = 16             # real and synthetic cohorts alike, so a validation run repeats the
                            # real run's procedure; sc-grid-search --n-seeds overrides
GS_BURN_IN = 1000
GS_N_BINS = 8

# SBI training
SBI_N_SIMULATIONS = 50_000
SBI_N_GENERIC_TRIALS = 2500
SBI_BURN_IN = 1000
SBI_PRIOR = 'learning'      # the prior variant (models/priors.py) the model fits use: the networks, the
                            # grid, synthetic cohorts and SBC draws. 'manuscript' is the ranges of the
                            # networks trained before mid-November 2026; a saved network records its own.
SBI_MAX_DRAWS = 5_000_000   # most prior draws one network may simulate to reach its training set when
                            # only draws passing the accuracy rule are kept (a stop, not a target)

# SBI conditioning / CV
SBI_N_CV_REPEATS = 64
SBI_N_POSTERIOR_SAMPLES = 50        # samples per conditioning INSIDE the CV repeats (median = point estimate)
SBI_N_POSTERIOR_SAMPLES_SAVED = 1000  # samples of the one all-session conditioning saved per animal
                                      # (intervals, narrowing, the example posterior)

# SBC calibration (sc-sbi-sbc): fresh prior draws per network, each processed like an animal.
# One array task per (rep, model, session count): for pooled, 5 sessions is an animal's full data
# and 3 and 2 are the CV halves the same network is conditioned on inside the model comparison; the
# single-session network is calibrated on one session.
SBC_DRAWS = {'pooled': {5: 1000, 3: 500, 2: 500}, 'moments': {5: 1000, 3: 500, 2: 500}, 'single': {1: 1000}}
SBC_COVERAGE_LEVELS = (0.50, 0.80, 0.90, 0.95)
SBC_POSTERIOR_QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)   # stored per draw (recovery, widths)

# Model identification: an animal needs this many selected sessions, so that each of the two
# CV halves has at least 2
MODEL_ID_MIN_SESSIONS = 4

# The summary statistics of an SBI observation (scalar summaries only: no update matrix, no conditional
# psychometric). Chosen by sc-feature-selection (results/feature_selection/uniform, Oct 2026; 2,000 BE +
# 2,000 SC simulated animals x 2,500 Uniform trials, HGB surrogate, 5-fold CV):
#   - identity (BE vs SC) saturates at AUC ~0.97 with a handful of history stats;
#     psychometric + win_stay/lose_shift/recency carry it (logistic_history scored
#     higher alone but is a fitted regression; it adds about 0.02 of AUC to the ten);
#   - parameters: sigma_percep from the psychometric block (BE R^2 ~0.77), A_repulsion from
#     perseveration / recency (~0.5), eta_learning from win_stay / lose_shift (~0.45);
#   - NOT recoverable from any scalar in the pool on Uniform sessions: eta_relax (BE) and
#     gamma (SC); SC's sigma_percep / sigma_update only moderately (0.3-0.5). Their
#     posteriors stay close to the prior -- report that, do not claim recovery.
# Dropped from the previous vector: stimulus_recency (identical to recency on these data),
# side_bias and choice_entropy (uninformative on Uniform). The moments representation uses
# the same stats (mean + variance of each across sessions).
# Those animals were not the networks' (first ranges, any accuracy, a shorter axis: docs/runs.md). The choice repeated on
# the networks' kind (checks/sbi_statistics_final_ranges.py, Dec 2026): the ten reach AUC 0.935, with logistic_history
# 0.954, all 17 0.958. New networks could add it; it needs a new training run.
# Changing this list invalidates every trained network (AmortisedSBI.condition warns).
SBI_STATS = [
    'accuracy', 'mu', 'sigma', 'lapse_low', 'lapse_high', 'stimulus_sensitivity',
    'recency', 'win_stay', 'lose_shift', 'perseveration',
]

# SBI representations. N / T / mode flow into AmortisedSBI.
#   n_simulations   the size of the training set (simulations KEPT)
#   accuracy_rule   keep a simulation only if every simulated session reaches the session filter's
#                   minimum accuracy (config.yaml: model_id_<distribution>), as every selected real
#                   session does. For several sessions the rule is information the observation
#                   does not carry, so the filtered network is the one that matches selected
#                   animals. For one session the rule can be read off the accuracy statistic, so it
#                   changes nothing about the posterior, and the half-sessions the single-session
#                   test conditions on are not selected by it: no filter there.
SBI_SESSIONS_RANGE = (2, 5)   # multi-session reps draw N ~ uniform{2..5} per simulation: an animal's
                              # full data (4-5 sessions) and the CV halves the networks are also
                              # conditioned on (2-3 sessions). Until mid-Nov 2026: (2, 6); before
                              # Nov 2026: (4, 6).
SBI_TRAIN_T = (250, 600)   # trials per session of the multi-session reps: T ~ uniform{250..600} per
                           # session. 250 is the model_id preset's min_trials; some animals' sessions
                           # pass 500 valid trials. Until mid-Nov 2026: (250, 500). An int fixes T instead.
SBI_SINGLE_T = (100, 600)  # the single-session network is also conditioned on half a session
                           # (inference.selection._condition_single), so it trains from 100 trials
SBI_DESIGN_FEATURES = ('n_sessions', 'n_valid_trials')
                           # how much data x was built from, appended after the statistics, so
                           # the posterior's width follows the data actually given (a CV half
                           # or an animal's full data). Networks saved before Nov 2026 have none.
SBI_REPRESENTATIONS = {
    'pooled':  {'N': SBI_SESSIONS_RANGE, 'T': SBI_TRAIN_T,  'mode': 'pooled',  'n_simulations': 100_000,
                'accuracy_rule': True},
    'moments': {'N': SBI_SESSIONS_RANGE, 'T': SBI_TRAIN_T,  'mode': 'moments', 'n_simulations': 150_000,
                'accuracy_rule': True},
    'single':  {'N': 1,                  'T': SBI_SINGLE_T, 'mode': 'pooled',  'n_simulations': 200_000,
                'accuracy_rule': False},
}
# Per-distribution SBI training: conditioning is always on a single, KNOWN phase
# (uniform / hard_a / hard_b), so a specialist network matched to each phase beats
# one network marginalising over phase (which you'd never need, since the phase is
# always supplied). The job grids train the SBI_TRAIN_REPS x SBI_TRAIN_DISTRIBUTIONS subset
# below (4 networks now). Conditioning routes to the matching network via snpe_net_path's filename.
SBI_TRAIN_DISTRIBUTIONS = ('uniform',)
# Which representations / distributions the training and conditioning arrays cover NOW. The
# others stay available by name (sc-sbi-train --rep moments --distribution hard_a) but are not in
# the job grids. Widen these tuples to bring them back.
# 'pooled' votes in the consensus; 'single' is reported beside it (per-session fits, exploratory).
# 'moments' was trained until mid-Nov 2026: its between-session variances rest on 2-5 sessions, and
# an animal may vary across days in ways that a model with fixed parameters cannot.
SBI_TRAIN_REPS = ('pooled', 'single')

# Fast runs: used when --fast is passed on the command line (same code path, fewer draws)
FAST_GS_N_SEEDS = 2
FAST_SBI_N_SIMULATIONS = 500
FAST_SBI_N_GENERIC_TRIALS = 200
FAST_N_ANIMALS_LIMIT = 2
FAST_SBC_N_DRAWS = 10


# =============================================================================
# SESSION SELECTION
# =============================================================================

EXPERT_MIN_ACCURACY = 0.70
EXPERT_LAST_FRACTION = 0.50
MIN_VALID_TRIALS = 30
STAGE = 'Full_Task_Cont'


# =============================================================================
# EQUIVALENCE MARGINS (prediction 1: PPC dispensable in experts)
# =============================================================================
# Fixed in November 2026, before the laser effect was read against them. mu and sigma: about the
# criterion shift an ideal observer makes when the distribution changes, so an effect this size
# would matter against the task's own demands. The rest: five percentage points. A laser effect
# whose 95 % interval lies inside +/- margin counts as absent (behaviour/contrasts.py:
# equivalence_verdict; the opto-contrasts report writes equivalence.csv). A statistic without a
# margin gets no verdict.
EQUIVALENCE_MARGINS = {
    'mu': 0.10, 'sigma': 0.10,
    'accuracy': 0.05, 'hard_accuracy': 0.05, 'easy_accuracy': 0.05, 'side_bias': 0.05,
    'lapse_low': 0.05, 'lapse_high': 0.05, 'recency': 0.05, 'win_stay': 0.05, 'lose_shift': 0.05,
}


# =============================================================================
# disRNN AND THE GRU (thesis analysis 5; sound_categorisation/disrnn)
# =============================================================================

DISRNN_STRENGTHS = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)   # bottleneck strengths: the paper's
                            # wide grid (its Appendix B), for the synthetic check; the real mice get the few
                            # values it points to (sc-disrnn-train --strengths)
DISRNN_GRU_SIZES = (1, 2, 4, 8, 16)   # GRU hidden units (2-16 in the runs before 15 December 2026)
DISRNN_COPIES = 3           # trainings of each setting from different random starts (the paper's Appendix B)
DISRNN_STEPS = (1_000, 2_000, 3_000, 5_000, 10_000, 20_000, 30_000, 50_000, 100_000)   # where the choosing
                            # networks are scored on the held-back sessions, counted after the warm-up
GRU_STEPS = (250, 500) + DISRNN_STEPS   # a GRU-only sweep's checkpoints (sc-disrnn-train --gru-only): the GRUs
                            # of the runs before 15 December 2026 peaked at their first, 1,000
DISRNN_WARMUP_STEPS = 1_000   # the library notebook's warm-up: no bottleneck noise or penalty, the learning
                            # rate ramped up from 0
DISRNN_LEARNING_RATE = 5e-3   # Adam, as in the paper
DISRNN_PLAYS = 16           # plays of the test sessions per scored network (as the noise floor's simulations)
DISRNN_OPEN_SIGMA = 0.3     # a bottleneck is open below this sigma (the paper's Appendix B; the library's default 0.1)
DISRNN_RULE_STIMULI = (-0.75, -0.25, 0.25, 0.75)   # the previous trial's sounds the update rules are drawn at
DISRNN_RULE_SOUNDS = (-0.5, 0.0, 0.5)              # the current sounds the choice rules are drawn at
DISRNN_RULE_POINTS = 25     # values of a latent a rule is evaluated at, over its 5-95 % range on the mouse's trials
DISRNN_SLOW_RETENTION = 0.95   # a latent's retention r at or above this: its timescale (-1/ln r, 19.5 trials and
                            # up) rests on a slope near 0 and is flagged, not read as a measurement
AFTER_ERRORS_N_BINS = 4     # previous-sound bins of the update matrices after errors (sc-disrnn-score): errors are
                            # a minority of trials and rare after easy sounds, so 8 would leave most columns empty
AFTER_ERRORS_MIN_PAIRS = 20   # the fewest pairs a column of those matrices, and each half of the towards-choice
                            # number, needs per mouse (behav_utils' own minimum, 10, is thin for a 4-parameter fit)
FAST_DISRNN_STRENGTHS = (1e-3, 1e-2)
FAST_DISRNN_GRU_SIZES = (4,)
FAST_DISRNN_COPIES = 1
FAST_DISRNN_STEPS = (20, 40)
FAST_DISRNN_WARMUP_STEPS = 20
FAST_GRU_STEPS = (10, 20, 40)


# =============================================================================
# RANDOM SEED (base)
# =============================================================================

BASE_SEED = 42
# Validation data (SBC draws, synthetic cohorts) are seeded from here. Training draw i uses numpy
# seed BASE_SEED + i (i < SBI_MAX_DRAWS), so nothing seeded from this base can replay a training
# simulation's stimulus stream.
VALIDATION_SEED = 10_000_000
