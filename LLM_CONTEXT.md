# LLM_CONTEXT — sound_categorisation

Read this first if you are an AI assistant working on this repository; a new person should start with
START_HERE.md. This is the orientation the code cannot give you: what the science is, how the code is
layered, the rules that hold, and where the traps are. The library lives in its own repository
(github.com/serkanshentyurk/behav_utils) and has its own LLM_CONTEXT.md there.

## The science in six lines
Head-fixed mice categorise sounds (2-AFC). The stimulus distribution is switched (Uniform → Hard-A ↔
Hard-B). PPC is silenced optogenetically on 30 % of trials (VGAT-ChR2-EYFP HET; WT littermates get the
same light with no opsin). Hypothesis: PPC is causally necessary while the animal's statistical model of
the task is being updated, dispensable once it is adequate. Two behavioural strategies are modelled: BE
(boundary estimation) and SC (statistical categorisation). Aims: characterise behaviour and identify the
model (grid search + simulation-based inference); silence PPC in expert and post-shift phases; image PPC.

## What the data say — do not contradict these without new tables

Each group names the runs it comes from; the numbers live in those runs' tables.

Opto battery of 4–5 November 2026. Its conclusions stand in the rerun of 19 November
(`opto_contrasts/opto1-cohort/2026-11-19_0041_ac1c40a`, behav_utils 1.1.0), whose tables hold the final
numbers. Medians are WT vs HET (4 vs 5 animals on Uniform, 3 vs 4 on Hard); `min_p` is the smallest p those
sizes allow.

- Expert Uniform, HET: no large effect of silencing; median within-session effects near zero (`mu` +0.006,
  accuracy +0.003). Equivalence (notebook 20, §4b; 95 % intervals inside ±0.10 for `mu`/`sigma`, ±0.05 for the
  rest, set in advance): within margin in 2 of 5 HET animals for `mu`, accuracy, easy accuracy and the lapses;
  unclear in all 5 for hard accuracy and the history statistics (intervals wider than the margin). Side bias
  shifts on laser trials in 4 of 5 HET animals (median −0.05), the same direction as the WT light effect
  (−0.12, 4 of 4), so likely the light. Prediction 1 is consistent with the data, not shown as a null.
- Expert Uniform, WT: light alone shifts the criterion toward A, `mu` +0.19 vs +0.01 (p 0.016 = `min_p`: all
  four WT above all five HET); not at ALM (WT criterion about 0.04); masking does not reproduce it (`mu` −0.16
  vs −0.04, p 0.29). The WT animals are the light control, not the masking sessions.
- Compensation (laser-off trials of laser sessions vs the unflagged trials of masking sessions): WT `mu` −0.24
  vs HET +0.06, p 0.11 — the same direction as before the reference was corrected, smaller, not separated.
- ALM in HET: large criterion medians on laser trials (0.94 unilateral, 1.16 bilateral, against 0.04; p
  0.19–0.29), and the laser-off trials of ALM sessions shift too (`mu` +0.42 / +0.33; side bias −0.20
  unilateral, p 0.016). ALM silencing seems to act on the whole session.
- Carry-over: none; every post-opto median near zero, no p below 0.06.
- Hard phase (opto1), the light: the WT light effect has the same direction as on Uniform (`mu` +0.36 Hard-A,
  +0.15 Hard-B, vs about +0.06; p 0.114, `min_p` 0.057).

Adaptation: the final switch runs at 2e52ece (26 November 2026),
`switch_adaptation/behaviour1-cohort/2026-11-26_1321_2e52ece` and `switch_adaptation/opto1-cohort/2026-11-26_1321_2e52ece`;
notebook 13.

- Daily alternation (opto1, the six mice the bias check keeps): the criterion followed partly at most.
  Convergence over trials 100–300 (0 = the criterion before the switch, 1 = the normative one): masking days
  0.41 [−0.04, 0.85], laser days on their laser-off trials 0.24 [−0.15, 0.62].
- Blocks (behaviour1, the five mice the bias check keeps, whole-block fits): one mouse followed every switch by
  about the normative amount (SS09), two partly (SS04, SS06), one until its last block went one-sided (SS07), one
  the wrong way (SS05). The whole
  block's share of the normative shift, mean over the mice with a measurable block: Uniform → Hard-B 0.91
  [−0.91, 2.72], Hard-B → Hard-A 0.65 [−0.68, 1.98], Hard-A → Hard-B 0.06 [−1.30, 1.42]. A slow upward drift
  across days would work against Hard-A → Hard-B, so that switch is the one that tells following from drift; within
  the blocks the criterion shows none (Fig 3.5 A).
- Which animals the bias check flags: each switch run's `switches/bias.csv` (`biased_animal`). Read it there;
  lists copied into notes have gone stale before.
- Prediction 2 (post-shift opto) is untested: the opto cohort followed its daily alternation partly at most,
  so silencing had little updating to disrupt, and the cohort that followed in blocks had no laser. Untested,
  not refuted.

Model identification, November 2026: notebooks 11 and 91. The runs on real mice below were made after the abort
fix (CHANGELOG, 29 November); before it, the records kept the aborted trials, 10 % of them, as responses. The
method is the lab manuscript's
(update matrices, two-fold CV repeated over seeds, the lower-error model called at p < 0.05) with four
departures: fits on Uniform only (the manuscript fitted Hard-A plus Uniform where it had both), 16 grid-search
seeds (the manuscript's 64), SBI beside grid search, and a grid over the SBI prior instead of the manuscript's
(`grid_search.MANUSCRIPT_GRID`): σ_percep to 0.50 where it stopped at 0.30 (the pooled SC posterior medians of 10
of the 19 mice lie above 0.30), BE's learning rates down to 0.005 and 0.001, log-spaced, where they started at 0.1
and 0.05, and SC's γ from 0.30 and σ_update from 0.05, where both started at 0.1. It is descriptive: too few mice
to test BE against SC.

- SS12, one of the 19 mice below, is left out of every analysis since 24 December 2026 (no genotype recorded:
  `config.yaml`, `custom.excluded_animals`). Without it the calls are 14 BE and 4 unclear of 18, grid search is
  significant in 2 (SS09, SS13), and 12 BE calls still rest on SBI alone. The runs named here were made before and hold
  its rows; the thesis figures drop them (`figures/common.drop_excluded`).
- Calls (`model_identification/all-mice/2026-11-30_1603_92f93bc`, 19 mice): 15 BE, 4 unclear (SS06, SS18, SS21,
  SS23); no SC, split or contested call. Grid search is significant in 3 of 19 (SS09, SS12, SS13, all BE); 12 of
  the 15 BE calls rest on SBI alone; the two-vote rule calls only SS09, SS12 and SS13. The manuscript's mice: 24 BE,
  7 SC of 31. Dropping the aborted trials changed 8 of 19 calls (before the fix, `all-mice/2026-11-17_2256_195866b`:
  11 BE, 2 SC, 1 split, 5 unclear): both SC calls (SS14, SS22) and the split (SS07) became BE, three unclear mice
  became BE (SS04, SS15, SS20) and two BE mice unclear (SS18, SS21). The October networks were a first attempt; the
  thesis does not describe them.
- The same pooled SBI vote run again with other posterior draws (`sc-sbi-pretrained`, 26 December 2026,
  `results/pretrained/check_4614089`, 18 mice): the same sessions, errors within 3 %, the same vote in 16. SS06 went from
  unclear (p = 0.12) to BE (0.003) and SS14 from BE (0.026) to unclear (0.17), so the counts stay 14 BE and 4 unclear. No
  mouse with p below 0.001 changed. On split 1 neither model beats the curve with no trial history for SS01, SS04, SS07
  (called BE) and SS23 (unclear): weak updating, not a wrong model. The right model with its true parameters fails this
  too in 14 of 108 simulated BE mice (the real mice's fitted BE parameters and trial counts, six of each;
  `animal_noise_floor` with `truth`).
- Validation (`model_identification/synthetic_uniform_learning_k100/2026-11-17_2358_195866b`, 100 synthetic mice
  per model shaped like the real ones): the consensus is right for 136 of 154 calls; SBI-pooled calls 13 % of true
  SC mice BE, 1 % the other way; grid search leaves 83 % of BE mice uncalled; SBC: 2 of 32 KS tests below 0.05.
  The 90 % intervals run slightly narrow: 29 of 32 coverage cells below 0.90, median 0.887. The single-session
  network cannot vote: its comparison has one pair per session, and with at most 5 pairs the exact Wilcoxon's
  smallest p is 0.0625.
- Range check (the all-mice run, `range/uniform/`): 12 of 38 mouse–model rows lie outside the simulations under
  the learning prior (30 under the manuscript's). BE calls with BE statistics outside: SS04, SS07, SS13, SS15,
  SS22; all but SS13 are called on SBI alone and were not BE before the abort fix.
- Noise floor (`noise_floor/all-mice/2026-11-30_1721_92f93bc`): a model with no trial history scores a median 1.15
  times the floor between sessions (above 1.35 in 6 of 19 mice: SS02, SS06, SS11, SS12, SS13, SS21) and 1.09
  within sessions (above 1.35 in 2: SS11, SS13). 1.35 is a correct model's 90th percentile: on 44 simulated mice
  the true model averaged 1.03 times the floor, 0.76–1.35 for 80 % of them (`inference/noise_floor.py`). BE
  and SC fitted by pooled SBI score a median 0.97 and 1.03 times the floor between sessions (grid search 1.17 and
  1.08). For most mice the held-out errors of two history models can differ only by a small fraction of the floor.
- Hard sessions predicted from the Uniform fits of the all-mice run
  (`hard_predictions/behaviour1-cohort/2026-12-01_0138_39465c3`, `hard_predictions/opto1-cohort/2026-12-01_1433_39465c3`;
  notebook 11 §6): both models under-predict the Hard-phase criterion (the observed block PSE inside the 10–90 %
  range in 2 of 15 rows for BE, 3 for SC; above each model's median in 11 of 15, as an upward drift would make
  them). On the Hard-A − Hard-B shift SC predicts +0.08 to +0.12 in every kept block mouse; BE predicts less for
  SS04 and SS07 (+0.03, +0.045) and about as much as SC for SS05, SS06 and SS09. Four of the five shifted the
  normative way (+0.095 to +0.28); SS05 moved the wrong way (−0.23), which both models miss. SC is closer on that
  shift for all five, clearly only for SS04 and SS07; on block convergence (CRPS summed over the switches) SC is
  closer for SS04, SS05 and SS07, BE for SS06, and SS09 is a tie. Opto cohort: BE is closer on masking days for 3 of
  the 6 kept mice (SS15, SS18, SS21) and on laser days for 2 (SS15, SS21; with learning on laser trials SS23 as
  well); learning on laser trials or not does not separate the genotypes (CRPS differences of −0.08 to +0.11 on
  laser days, of either sign in both). The manuscript's Fig 3 fitted Hard-A and both models reproduced the Hard-B
  shift.
- Silenced-trial memory (`blocked_update/opto1-cohort/2026-12-01_1506_39465c3`, on the all-mice run's fits): no
  reading is consistent with blocking, and the test rarely decides. Of the 30 HET readings (5 mice, 3 measures, 2
  models), 21 are too weak to test and 9 unclear; WT gives 8 too weak, 6 unclear and 4 not fully blocked (SS20).
  Complete blocking would move recency and win-stay by about −0.04 to −0.05 under BE and −0.03 under SC, lose-shift
  by −0.02 and −0.03 (HET medians), against observed 95 % intervals of ±0.14 to ±0.22.

## Repository shape
Two packages, imports one way: `sound_categorisation` (project) → `behav_utils` (library, v1.2.1). Both are
pip installed (`pip install -e .`, which pulls `behav_utils[store]` from its tagged release and installs the
`sc-*` commands); nothing in the packages manipulates `sys.path`. Import library names from their public
homes (`behav_utils.data`, `.stats`, `.readouts`, `.models`, …), never from module paths below them. Layout
and module roles: `ARCHITECTURE.md`. Installing: `SETUP.md`. Data folders and routines:
`START_HERE.md`.

Paths: every path comes from `data/paths.py`. On the cluster all of them hang off `BEHAV_DATA_DIR` (raw
data in `Raw`, snapshot and networks in `Processed`, results in `Processed/results`); the code stops if it
is not set. `slurm/env.sh` is the cluster environment; `sc-update` pulls and reinstalls; `sc-fetch` copies
cluster folders to the same place on a laptop.

## Rules that hold
1. The library is task-agnostic. Distribution names, session types, genotypes, normative observers, cohort
   logic and report layouts are project code. If a library change needs the word `masking`, stop.
2. Pipeline: `load → select_sessions → filter_trials → TrialArrays → compute_x → plot_x`. Computes take
   pre-filtered sessions; plots compute nothing.
3. Every compute returns a typed result (Series/DataFrame or a frozen dataclass with `to_rows()`).
   Contrasts are `DeltaStats` / `Interaction`; the project wraps them in `OptoContrasts`.
4. Reports are a pipeline: scripts compute from the snapshot and write tidy tables + `meta.json`; figures
   and summary pages read results/tables; notebooks read a run's tables (`paths.resolve_run`). Do not put a bootstrap in a
   notebook, and do not draw a page from anything but a result or a table.
5. Numbers are pinned: `tests/e2e/reference/e2e_contrasts.csv`. A change that moves a number must
   regenerate it deliberately (`pytest tests/e2e --regen-reference`) and say so in the commit.
6. Statistics honesty: permutation p only for within-session contrasts (label randomised per trial);
   session-level contrasts get session-bootstrap intervals and no p; genotype rank tests have a floor
   (`min_achievable_p`) — per-animal consistency is the evidence.
7. Working style: agree the design before code for anything above a bug fix; deliver complete files;
   run `ruff check .`, `pytest tests/unit tests/e2e -q`; British
   English; say what a change costs and what could go wrong.

## Where to look for
- which sessions an animal has of each type → `data/cohort.py: collect_sessions_ppc / _alm`; `config.yaml: session_types`
- what a contrast is → `behaviour/contrasts.py` docstring; `docs/results_guide.md` in words
- the numbers behind any page → `results/opto_contrasts/<cohort>/latest/<dist>/<design>_<trial_class>/<animal>/contrasts.csv`
- BE and SC on any animals with the trained networks → `sc-sbi-pretrained`, `inference/pretrained.py`,
  `notebooks/01_pretrained_networks.ipynb`; START_HERE.md, "Run the pretrained networks"
- which command writes what, and where → `docs/runs.md`; where the data live → `START_HERE.md`
- per-session adaptation → `behaviour/adaptation.py` (`Trajectory`); columns explained in the generated results README
- SLURM job counts → `inference/tasks.py`; never hard-code an `--array`
- run provenance → `meta.json` in every results folder (snapshot, config, settings, versions, git SHA)
- BE/SC as behav_utils models (for `simulate`, `simulate_responses`, the synthetic generators) →
  `models/simulate.py` (`make_model`); the rig's distributions as a `StimulusDistribution` →
  `data/stimuli.RigDistribution`

## Traps
- Uniform ran masking block *then* laser block; Hard ran laser sessions *then* masking sessions. Any
  between-session contrast contains time. The trajectory rows on the Hard pages show the drift.
- Each Hard session is one switch; there is no multi-session block after a switch. Do not analyse
  "trials since switch across sessions".
- `expert_uniform` and other presets exist only after a config/snapshot is loaded; for in-memory data
  call `sound_categorisation.data.cohort.ensure_presets()`.
- `filter_trials(trial_type='all')` keeps laser trials (and drops aborts, like every trial type).
- Loading is strict (behav_utils 1.0): a session that fails to load raises, and so does an `Animal_ID`
  column naming another animal than the folder (SS21's 4 July 2026 run is in `sessions_to_ignore` for that).
  `strict=False` warns instead, but look at the files first: a skipped session shifts every later
  `session_idx`. A session whose only file has fewer than `min_trials_per_file` (10) rows is not loaded.
- Session ids are `<animal>_<YYYYMMDD>` (the date from the folder name); the folder's name is
  `SessionData.source_id`, its path `SessionData.source` (a folder, not a CSV). A trial key is a hash of
  experimenter, animal and session id with the trial number in its low bits: `project.experimenter` is
  empty; set it before aligning neural data on `trial_key`, never after.
- The task scores: `TrialData.correct` / `TrialArrays.correct` are its score, `TrialData.outcome` holds
  outcome codes, and the rig's labels and `Correct` column are kept as `outcome_recorded` /
  `correct_recorded` (the daily tracker counts no-responses and early licks from those labels). In the early
  training stages the rig's `Correct` means something else; never analyse `correct_recorded`.
  `prev_correct` is NaN after a trial without a score. `fit_update_matrix` takes the score as `correct=`
  (simulated choices: `grid_search.score_choices`).
- The snapshot is a behav_utils store (Parquet), format 4; pickles are refused. It keeps every trial with its
  stimulus check, and loading removes the silent ones, because a store rebuilds the lag-1 view from the
  trials it holds. Session types and `sessions_to_ignore` are applied when the data are loaded, so after
  editing them export again.
- A `BoundaryEstimation` / `StatisticalCategorisation` run equals `simulate_choices` with one seed drawn from
  the run's rng; keep it so (tests pin it), or the trained SBI networks no longer match their simulator.
- `animal.session_table` is counts + accuracy, for picking sessions; per-session statistics come from
  `compute_phase_stats(..., per_session=True)`. `compare_groups` returns a `GroupComparison`
  (`.test(stat)`, `.table()`), not a dict.
- Per-session PSE at this cohort's sigma has SE ≈ 0.1; `pse_fixed` (only the criterion free) is steadier.
  `pse_dynamics` τ is not identifiable at ~500 trials; it is in the tables and per-animal PDFs, not on the
  summary pages, for that reason.
- Neither October validation run (`model_identification/synthetic_uniform_k50/2026-11-10_0841_08dbd30`,
  `…_0842_08dbd30`) holds model-identification results: there is no recovery of the October networks to compare,
  and the comparison is dropped (28 November 2026).
- A validation run's network checks are in its `network_check/`, beside `tables/`: a copy of `tables/` alone
  leaves notebook 91 §1 empty.
- SS03 has no data. SS10, SS17 and SS19 have Uniform sessions but fewer than 4 that pass the model-identification
  selection, so the fits cover 19 mice. SS02, SS10, SS12, SS17, SS19 and SS22 have no Hard sessions; SS19 has no
  laser or masking sessions either. The snapshot also holds eight later mice (SS25–SS35) and `TEST`, one session
  each, in no cohort.
- The Hard-A/B hard side is the rig's truncated exponential (rate 2.15329, `data/stimuli.py`), not the
  legacy density; normative PSEs depend on it.
- `post_opto` is compared with the other laser-off trials; post-opto trials are laser-off trials, and
  `behav_utils` refuses to permute phases that share trials.
- The model-ID p-values come from seeds that vary simulation noise on a fixed data split (the manuscript's
  recipe). They cover that noise alone, not the choice of sessions, and a call with p above 0.001 can change in a second
  run: the thesis's SBI fits draw from the networks without a seed (`sc-sbi-pretrained` sets one).
- Data before 5 October 2026 carry rig faults (START_HERE.md, caveats); they are kept and stated. About 1 %
  of Hard trials may still be silent (the unchecked end of each run, and 13 Hard sessions with no check).
- The lab's flat trial CSV (`sc-lab-csv`, `docs/lab_csv.md`) has exactly the 25 columns of the mouse file the lab
  shares, nothing added (S, 15 December 2026): `block` is the session's number, `choice` the lick side and
  `choice_cat_int` the category. Light sessions are left out by default because no column can mark them. The washout
  days are in it, unmarked too: `load_lab_csv` gives them their type back from `config.yaml`'s `session_types`.
- `*.egg-info`, `build/`, `__pycache__` are build artefacts; they must not be tracked.

## Open work (26 December 2026)
The thesis data are the snapshot of 14 November 2026, frozen: no new data, no re-export. Every analysis of the
thesis is done, and so are its coded figures (`figures/`, chapters 1 to 6 and the appendix); what is left is the
drawings (Fig 4.1 A-B among them, adapted from the lab's manuscript) and the writing. Done: the opto battery; model identification (networks retrained Uniform
only under the `learning` prior, `settings.SBI_PRIOR`, with the number of sessions and valid trials as inputs; pooled
votes with grid search, single is listed beside them; rerun without aborted trials on 30 November and 1 December);
the noise floor; disRNN (JAX in its own environment; `sc-disrnn-*` in
`docs/runs.md`, notebooks 14 and 15): disRNNs read at the end of training, the latents read on the all-mice network
as Miller et al. (2023) read theirs, by their sigmas and update rules, the one-mouse disRNNs for fit only, and the
after-errors check; all of it on split 1 and again on split 2 (the last session held out), a robustness check. The
all-mice disRNNs and GRUs were trained again without SS12 on 24 December. `figures/` draws every coded figure from the
runs pinned in `figures/runs.yaml`; the thesis plan is kept outside the repository. Primary consensus rule: more significant votes (≥ 1), contested calls
flagged (only possible with three or more voters); the two-vote rule alongside. Split 1's calls favour BE; split 2
does not confirm them and cannot rank the models, so the calls are tentative.
After an error the mice repeat their previous choice more than BE and SC at their fits (+0.07 against about 0 and
-0.07) and less than the all-mice networks (disRNN +0.11, GRU +0.10) on split 1; on split 2 the mice show about 0, so the reading rests on
split 1. A habit and a slowly drifting side bias both explain it; the lag analysis that would separate them is not
run for the thesis.
Not in the thesis: the disRNN across the Hard blocks. The GRU was redesigned on 15 December 2026 (its readout reads
the sound beside its state, as disRNN's choice network does) and trained again in GRU-only runs; the direct model
classifier, dropped on 29 November, whose message the noise floor, the range check's separability and the confusion
matrix already carry. The thesis claims follow what this cohort shows; the PhD
proposal's predictions are background and future work, not its frame.
Optional: the learning phase (state-space models). Not planned: Hard-distribution and moments networks (both
still train by name, e.g. `sc-sbi-train --rep moments`).
Next-cohort design (blocked distributions, interleaved session types, opsin-negative light control at
matched power).
Neural data (Aim 3): align on `TrialArrays.trial_key`; the alignment layer is project code, not library.
