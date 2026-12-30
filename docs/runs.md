# Runs — every command, what it computes, where it writes

Find a command in the table; its name leads to what it reads and writes, its options and its time. Where to run each
command, and the one-time settings, are in [START_HERE.md](../START_HERE.md). `<command> --help` lists every option.

In the table, "both" means that a command runs on a laptop and on the cluster. A mistyped cohort, run id or file is
answered in one line; a long Python error means a fault in the code instead.

| command | what for | where | time |
|---|---|---|---|
| **[Everyday](#everyday)** | | | |
| [`load-env`](#load-env) | go to the repository and load the environment | cluster | |
| [`sc-update`](#sc-update) | get the newest code and install it | both | |
| [`sc-fetch`](#sc-fetch) | copy the snapshot, networks or results from ceph | laptop | |
| [`sc-daily-tracker`](#sc-daily-tracker) | a page on how each animal is doing | laptop | |
| **[Behaviour reports](#behaviour-reports)** | | | |
| [`sc-reports opto-contrasts`](#sc-reports-opto-contrasts) | what the laser changes, per animal and WT vs HET | laptop | minutes per animal |
| [`sc-reports summary`](#sc-reports-summary) | the summary pages of an opto run | laptop | seconds |
| [`sc-reports battery`](#sc-reports-battery) | all the opto reports in one go | laptop | about 6 h, less with `--jobs` |
| [`sc-reports light-artefact`](#sc-reports-light-artefact) | what the light alone changes | laptop | minutes |
| [`sc-reports switch-adaptation`](#sc-reports-switch-adaptation) | how fast the criterion follows a switch | laptop | minutes |
| **[Predictions from the fitted models](#predictions-from-the-fitted-models)** | | | |
| [`sc-blocked-update`](#sc-blocked-update) | is a silenced trial remembered on the next one? | laptop | up to 1.5 h on one core |
| [`sc-hard-predictions`](#sc-hard-predictions) | which model, fitted on Uniform, predicts the Hard sessions? | both | up to 12 h on one core |
| **[Data](#data)** | | | |
| [`sc-export-snapshot`](#sc-export-snapshot) | make the snapshot that every analysis loads | cluster | minutes |
| [`sc-lab-csv`](#sc-lab-csv) | write or read the lab's flat trial CSV | both | a minute or two |
| [`sc-make-synthetic-cohort`](#sc-make-synthetic-cohort) | animals simulated from BE and SC | both | seconds |
| [`sc-new-run`](#sc-new-run) | an empty run folder; prints its id | both | seconds |
| [`sc-make-synthetic-run`](#sc-make-synthetic-run) | synthetic runs for the notebooks and GitHub's tests | both | minutes |
| **[Feature selection](#feature-selection)** | | | |
| [`sc-feature-selection`](#sc-feature-selection) | which summary statistics should the SBI networks see? | laptop | up to 30 min |
| **[The pretrained networks on any animals](#the-pretrained-networks-on-any-animals)** | | | |
| [`sc-sbi-pretrained`](#sc-sbi-pretrained) | fit BE and SC to any animals with the trained networks | both | minutes per animal |
| **[Model identification](#model-identification)** | | | |
| [`sc-smoke`](#sc-smoke) | the whole chain, small, after a change to the code | cluster | up to 1 h |
| [`sc-sbi-train`](#sc-sbi-train) | train the SBI networks | cluster | up to 30 h per task |
| [`sc-grid-search`](#sc-grid-search) | fit BE and SC by grid search | cluster | up to 12 h per task |
| [`sc-sbi-condition`](#sc-sbi-condition) | fit BE and SC with the trained networks | cluster | minutes per task |
| [`sc-consensus`](#sc-consensus) | one BE or SC call per animal | both | seconds |
| [`sc-noise-floor`](#sc-noise-floor) | the held-out error that a correct model would have | laptop | minutes |
| [`sc-sbi-range`](#sc-sbi-range) | are the animals like the simulations? | both | about 70 min on one core |
| **[SBI validation](#sbi-validation)** | | | |
| [`sc-sbi-sbc`](#sc-sbi-sbc) | are the networks calibrated? | cluster | up to 4 h per task |
| [`sc-sbi-check`](#sc-sbi-check) | do the networks still match the code? | cluster | up to 2 h |
| [`sc-validation-tables`](#sc-validation-tables) | the thesis tables of a validation run | both | minutes |
| **[disRNN and the GRU](#disrnn-and-the-gru)** | | | |
| [`sc-disrnn-train`](#sc-disrnn-train) | train the disRNNs and GRUs, round 1 and round 2 | both | up to 7 h per task, some longer |
| [`sc-disrnn-choose`](#sc-disrnn-choose) | pick each network's setting from round 1 | both | minutes |
| [`sc-disrnn-score`](#sc-disrnn-score) | score round 2's networks on the test sessions | both | up to 4 h |
| [`sc-disrnn-latents`](#sc-disrnn-latents) | what the disRNNs keep in memory | both | up to 1 h |

[What reads what](#what-reads-what) says which run each notebook and later command needs.

## Where results go

All results go under one root (`paths.results_root()`): `<repo>/results` on a laptop,
`$BEHAV_DATA_DIR/Processed/results` on the cluster, `SC_RESULTS_ROOT` to override.

```
<results root>/<report>/<cohort>/<run_id>/...
<results root>/<report>/<cohort>/latest          → the newest run (symlink; latest.txt holds the id)
```

- **`latest`** moves when a run is created (`sc-new-run`, or a command started without `--run-id`), never when one is
  reopened (`--run-id`: a Slurm array task, `--gather`, a later step of the same run).
- **`run_id`** is `YYYY-MM-DD_HHMM_<git sha7>`, plus `_fast` for reduced runs and an optional label. A `--run-id` that
  is not there is refused, and the answer lists the ones that are.
- **`meta.json`** is in every folder a command writes: run id, argv, snapshot, config, settings, package versions, git
  sha and dirty flag.
- **`environment.txt`** is in every run folder: each installed package with its version, written when the run is
  created.

Inputs that are not results (the snapshot, synthetic cohorts, trained SBI networks) live under `paths.data_root()`:
`<repo>/../../data` on a laptop, `$BEHAV_DATA_DIR/Processed` on the cluster, `SC_DATA_ROOT` to override.

- The cluster is any machine with ceph mounted at `/ceph` (`SC_ON_CLUSTER=1` or `0` overrides).
- A network file records the commit and the torch and sbi that trained it. `sc-sbi-check` lists them; files from
  before 0.8.0 record none.
- The thesis networks are kept, unchanged, in `snpe_networks/2026-12-thesis/`.

Three kinds of run, three homes:

| kind | purpose | lives in | writes to |
|---|---|---|---|
| tests | prove the code works | `tests/{unit,e2e,fit}` (the library's suite lives in its own repo) | pytest `tmp_path` only |
| validation | prove the method works on synthetic ground truth | the same commands, on a `synthetic_*` cohort | `model_identification/synthetic_*/<run_id>/` |
| analysis | real cohorts | `sc-*` commands, `slurm/` | `<report>/<cohort>/<run_id>/` |

In the sections below, a path under **Writes** starts at the results root unless it says otherwise.

## Everyday

### `load-env`

Goes to the repository and loads the cluster environment (`slurm/env.sh`). It is a `~/.bashrc` alias: START_HERE.md says
how to set it.

### `sc-update`

```
sc-update [--keep-behav-utils]
```

`git pull`, then `pip install -e .`, then prints the versions. `--keep-behav-utils` installs every dependency except
`behav_utils`, so an editable copy stays.

### `sc-fetch`

```
sc-fetch snapshot | networks | synthetic [<sub-folder>]
sc-fetch results <report>/<cohort>[/<run_id>]
```

- The first line copies that folder, or one sub-folder of it (`sc-fetch networks 2026-12-thesis`), from
  `$BEHAV_DATA_DIR/Processed` on ceph to the same place under `data_root()`.
- The second copies results from ceph to the same place under `results_root()`.
- It uses rsync over ssh as `$SWC_USER`, through `ssh.swc.ucl.ac.uk` to `hpc-gw2`, or to the login node in `$SWC_NODE`
  (e.g. `hpc-gw1` when `hpc-gw2` does not answer).
- `--dry-run` lists what it would copy.

### `sc-daily-tracker`

```
sc-daily-tracker [--days N] [--cohort C] [--no-copy] [--no-open] [--dry-run]
```

How each animal is doing, from the session files on ceph (no snapshot needed). The guide is
[DAILY_TRACKER.md](../DAILY_TRACKER.md).

- Copies the shown animals' `Trial_Summary` and `Session_Parameters` to `<data root>/raw_mirror/`.
- Writes `<results root>/daily_tracker/daily_tracker_<date>.html` and opens it.
- Its numbers are in `config.yaml`, block `custom.daily_tracker`.
- It is used on a laptop. The guide has steps for a rig PC, but nobody has tried them: the rig PCs only have
  `behaviour_rig`.

## Behaviour reports

`sc-reports`, on the laptop. Options that its reports share: `--cohort` (default `opto1-cohort`), `--snapshot`,
`--config`, `--root`, `--run-id` (write into an existing run), `--fast` (few draws, scalar stats, no readouts),
`--limit N`, `--animals`.

### `sc-reports opto-contrasts`

```
sc-reports opto-contrasts --distribution D [--trial-class opto|post_opto] [--site ppc|alm_uni|alm_bi]
                          [--level animal|group|both] [--jobs N]
sc-reports opto-contrasts --all
```

The opto contrasts of one condition. `--all` does every site × distribution × trial class, into one run.

- **Reads** the snapshot and `config.yaml`.
- **Writes** `opto_contrasts/<cohort>/<run_id>/<D>/<design>[_<site>]_<trial_class>/`, with one folder per animal,
  `group/` and `pdf/`:
  - per animal `contrasts.csv`, `levels.csv` (every stat's value per condition), `trajectory*.csv`, `readouts.npz` and
    PDFs;
  - for the group, the WT-vs-HET fold: `group_rows.csv` and `group_tests.csv`.
- **Time**: minutes per animal, seconds with `--fast`, hours for `--all`.

### `sc-reports summary`

```
sc-reports summary [--run latest|<id>]
```

The four summary pages and the generated `README.md` and `GUIDE.md`, from a run's tables; nothing is computed again.

- **Reads** an opto run.
- **Writes** `<run>/summary.pdf`, `summary_*.png`, `README.md` and `GUIDE.md`.
- **Time**: seconds.

### `sc-reports battery`

```
sc-reports battery [--jobs N] [--limit N] [--fast] [--skip S…] [--only S]
```

Four stages, one after the other:

1. `check`: a fast check of the structure on one animal, in a `_fast` run of its own;
2. `opto-contrasts --all`;
3. `light-artefact` (Uniform);
4. `summary`.

- `--jobs N` computes N animals at once in `opto-contrasts` (same numbers).
- `--fast` makes it a pipe-clean of the whole sequence. `--only` resumes one stage.
- **Reads** the snapshot. **Writes** one run per stage; `latest` ends on the full ones.
- **Time**: about 6 h with `--jobs 1`, roughly that divided by N.

### `sc-reports light-artefact`

```
sc-reports light-artefact [--distribution Uniform] [--fast]
```

Light-on − light-off on every set of sessions with light: `ppc_opto`, `ppc_sham`, `alm_uni`, `alm_bi`.

- **Computes** the contrasts, with `criterion` and `dprime`; P(B) per stimulus bin, light on against off; the
  `ppc_sham − alm` site test; the WT-vs-HET fold.
- **Reads** the snapshot.
- **Writes** `light_artefact/<cohort>/<run_id>/<distribution>/{<animal>/, group/, pdf/}` and `README.md`.
- **Time**: minutes.

### `sc-reports switch-adaptation`

```
sc-reports switch-adaptation --cohort C
```

How fast the criterion follows the distribution after every switch into Hard-A or Hard-B. The design is decided per
animal: a block of days (`behaviour1-cohort`), or each day of the daily alternation (`opto1-cohort`; laser days on
laser-off trials).

- **The curve**: the criterion in running 50-trial windows, with slope and lapses fixed at the fit of its phase (a
  block, or the days of one distribution and session type). 0 = before the switch, 1 = normative, unclipped.
- **One number per animal and kind of switch** (`animals.csv`): `convergence_100_300` for days; `block_convergence` for
  blocks, which is the whole block's move as a share of the normative shift, from `pre_post.csv`.
- **Beside it**: the manuscript's Fig. 5C recipe, pre/post, session dynamics, overnight, psychometrics.
- **`bias.csv`** is the one bias check every report uses.
- **Reads** the snapshot.
- **Writes** `switch_adaptation/<cohort>/<run_id>/switches/`, with per-animal and summary PDFs. Notebook 13 reads one
  run per cohort.
- **Time**: minutes.

## Predictions from the fitted models

### `sc-blocked-update`

```
sc-blocked-update --fits <cohort>/<run_id> [--cohort C] [--opto-run latest|<id>] [--draws N] [--jobs N]
                  [--animals …]
```

Whether a silenced trial is remembered on the next one.

- **The simulation**: each of an animal's fitted models (BE and SC) runs on the animal's own Uniform opto sessions
  twice, with the same random numbers: once learning from every trial, once not learning on laser trials. The
  parameters are the first N samples of the pooled network's saved posterior (`--draws`, default 50).
- **The effect**: blocked − normal on the post-laser contrast (the trial after a laser trial against the other laser-off
  trials). It is what complete blocking would do to recency, win-stay and lose-shift.
- **The reading**: that effect against the animal's observed post-laser delta-of-deltas (opto − masking sessions), with
  the equivalence margins. The answer is one of: too weak to test, not fully blocked, consistent with blocking, beyond
  blocking, unclear.
- The light is off during feedback, so complete blocking is an upper bound.
- An animal without a fit or without Uniform opto sessions is left out and named.
- **Reads** the snapshot, a model-identification run's SBI posteriors, and the cohort's opto-contrasts run with the
  post-laser condition.
- **Writes** `blocked_update/<cohort>/<run_id>/{predicted.csv, summary.csv, sessions.csv, meta.json}`.
- **Time**: upper estimate 1.5 h on one core for 8 animals and 50 draws; `--jobs N` divides it by about N.

### `sc-hard-predictions`

```
sc-hard-predictions --fits <cohort>/<run_id> --cohort C [--draws N] [--laser-learning both|on|off] [--jobs N]
                    [--animals …]
```

Which model, fitted on Uniform only, predicts how the criterion moves on the Hard sessions (thesis analysis 3).

- **The sessions**: each animal runs from its fitted Uniform sessions (the fit run's `sessions/uniform.csv`) straight
  into its Hard sessions, from its first switch into Hard to its last Hard session. What lies between is left out and
  listed.
- **The copies**: for each model and parameter draw (the first N samples of the pooled network's saved posterior,
  default 200), a copy of the animal plays that span in one continuous run: one burn-in; the animal's stimuli, aborts,
  no-response trials and laser flags; learning from feedback across days.
- **Laser trials**: the copy learns on them as on any other, or not at all. Both are run by default, for animals with
  laser trials (`--laser-learning`).
- **The computation** is the switch report's own, for the animal and for every copy. The Uniform reference is the fitted
  sessions for both.
- **What is scored**, by design:
  - blocks, per switch: the PSE before it, the block's PSE, the block's share of the normative shift and the accuracy on
    hard stimuli; per animal, the mean block PSE of Hard-A − Hard-B;
  - daily alternation, per animal and kind of day: the convergence over trials 100–300.
- **The scores**: the observed value's percentile among the predictions, and its CRPS, summed per model over the
  animals. The animals the bias check keeps and those it flags are summed apart.
- An animal without a fit, fitted sessions or Hard sessions is left out and named.
- **Reads** the snapshot, and a model-identification run's SBI posteriors and `sessions/uniform.csv`.
- **Writes** `hard_predictions/<cohort>/<run_id>/`: `observed.csv`, `predicted.csv`, `scores.csv`, `totals.csv`,
  `trajectories.csv`, `sessions.csv`, `meta.json`.
- **Time**: upper estimate with 200 draws about 12 CPU-hours for `behaviour1-cohort` and 9 for `opto1-cohort` (scaled
  from the synthetic mice). `--jobs N` divides it by about N, up to one job per animal, model and laser variant.

## Data

Animals left out of every analysis are named in `config.yaml` (`custom.excluded_animals`), each with its reason: SS12
from 24 December 2026 (no genotype recorded).

- Every command that takes a cohort's animals leaves them out and says so in its log (`data.cohort.without_excluded`:
  `select_animals`, `cohort_experiment`, `sc-reports`, `sc-blocked-update`, `sc-hard-predictions`).
- The lab CSV and the daily tracker keep them.
- The thesis figures drop their rows from runs made before, and stop at a run that pools its animals, which must be made
  again (`figures/common.drop_excluded`).

### `sc-export-snapshot`

```
sc-export-snapshot [--check-only]
```

The experiment every analysis loads, as a behav_utils store. Run it on the cluster. It also prints where behav_utils 1.0
can give another number than 0.10 on these data. `--check-only` compares the snapshot there is with the current data.

- **Reads** the session CSVs in `$BEHAV_DATA_DIR/Raw`, via `config.yaml`.
- **Writes** `<data root>/behaviour/snapshots/sound_cat_store/`.
- **Time**: minutes.

### `sc-lab-csv`

```
sc-lab-csv export [--cohort C] [--preset P] [--include-light] [--output F]
sc-lab-csv import FILE --output DIR [--overwrite]
```

**`export`** writes the cohort's trials as the lab's flat CSV, the format other projects share (its columns:
[lab_csv.md](lab_csv.md)). Light sessions are left out unless asked for. Then it reads the file back and checks it
against the snapshot.

- **Reads** the snapshot and `config.yaml`.
- **Writes** `<data root>/behaviour/lab_csv/sound_cat_<cohort>.csv`.
- **Time**: a minute or two.

**`import`** saves a lab-format CSV (ours or another project's) as a snapshot store, read with `config_lab_csv.yaml`.

- **Writes** `DIR`; pass it as `snapshot_path`.
- **Time**: seconds.

### `sc-make-synthetic-cohort`

```
sc-make-synthetic-cohort --distribution D [--name N] [--n-per-model K]
sc-make-synthetic-cohort --subset-of C --n-per-model K [--name N]
```

- The first line simulates a cohort with known BE/SC ground truth and writes `<data root>/synthetic_cohorts/<name>.pkl`.
  The cohort for a validation run needs two more options: [SBI validation](#sbi-validation).
- The second takes the first K animals of each model of the synthetic cohort C, ids, sessions and truths unchanged, so
  C's validation run covers them. It writes `<data root>/synthetic_cohorts/<C>_first<K>.pkl`. The disRNN synthetic
  check's 20 + 20 of the k100 cohort were made this way.
- **Time**: seconds.

### `sc-new-run`

```
sc-new-run --report R --cohort C [--fast] [--label L]
```

Makes an empty run directory `<R>/<C>/<run_id>/` with `logs/`, and prints the id. It takes a few seconds, because it
checks the cohort: a name that is neither in `config.yaml` nor a synthetic cohort is refused. Only the reports
`feature_selection` and `pretrained`, whose folders are not named after a cohort, take any name.

### `sc-make-synthetic-run`

```
sc-make-synthetic-run --results DIR --data DIR [--no-model-id]
```

Synthetic runs in the real layout, for the notebooks and CI: opto, switch, blocked-update, Hard-prediction (prior draws in
place of fits) and model-identification.

- **Writes** under `DIR`, for the cohort `synthetic`: `opto_contrasts/`, `switch_adaptation/`, `light_artefact/`,
  `blocked_update/` and `hard_predictions/`; for `synthetic_uniform`: `model_identification/` and `noise_floor/`.
- **Time**: minutes.

## Feature selection

### `sc-feature-selection`

```
sc-feature-selection [--distribution uniform] [--stats …] [--n-sims N] [--n-trials T] [--scorer hgb] [--fast]
```

Which summary stats the SBI networks should see: per-stat BE-vs-SC CV AUC, per-stat per-parameter CV R², stat–stat
correlations, a forward-selection curve and a proposed set. The simulated cohort is saved, so every table and plot can be
remade.

- **Reads** nothing but the models: prior draws, one long session per simulated animal.
- **Writes** `feature_selection/<distribution>/<run_id>/`: `identity_auc`, `recovery_r2*`, `stat_correlation_*` and
  `forward_selection`, each as `.csv` and `.png`; `proposed_stats.txt`, `cohort.pkl`, `meta.json`.
- **Time**: about 15–30 min, about 2 min with `--fast`.

`SBI_STATS` (`settings.py`) is set by hand from these outputs; the networks are trained on that vector.

The command does not simulate the mice that the networks are trained on. It draws from the first, narrower ranges
(`manuscript`) whatever `SBI_PRIOR` says, and it starts BE and SC from their default state, on an axis from -1 to 1 and
without the 1,000 trials of burn-in that every fit uses. BE is far more accurate that way. For the training set's own
mice use `python checks/sbi_statistics_final_ranges.py OUT_FOLDER` (thesis, appendix on the summary statistics).

## The pretrained networks on any animals

### `sc-sbi-pretrained`

```
sc-sbi-pretrained DATA --networks FOLDER [--animals …] [--stage NAME] [--output FOLDER] [--n-repeats N]
                  [--jobs N]
```

How to run it, step by step:
[START_HERE.md, "Run the pretrained networks"](../START_HERE.md#run-the-pretrained-networks-laptop-or-cluster).

It fits BE and SC to every animal of `DATA` with the two pooled Uniform networks in `FOLDER`, on the sessions the
`model_id_uniform` preset selects. For each animal it gives:

- each model's best parameters (the median of the posterior given all of the sessions);
- each model's held-out update-matrix error, beside the noise floor and the no-history reference;
- the winner: paired Wilcoxon over the repeats, p < 0.05, else Unclear;
- a note where other random draws can change the winner, where neither model beats the no-history reference, and where an
  animal's statistics leave the network's training simulations.

It runs the functions of `sc-sbi-condition` and `sc-consensus` (`inference/pretrained.py`), so the winner is their pooled
SBI vote; the grid search is not asked. The draws are seeded: the same data give the same numbers.

- **Reads** a lab-format CSV ([lab_csv.md](lab_csv.md)) or a behav_utils store; `snpe_pooled_BE_uniform.pkl`,
  `snpe_pooled_SC_uniform.pkl` and, for the note, their training sets beside them.
- **Writes** `pretrained/<data name>/<run_id>/`, or the `--output` folder: `results.csv`, `parameters.csv`,
  `sessions.csv`, `README.md` (every column) and `meta.json`.
- **Time**: a few minutes per animal.

## Model identification

On the cluster: one phase (`--distribution`) per launch, one run id per chain. The steps, in order, are in
[START_HERE.md, "Model identification"](../START_HERE.md#model-identification-cluster). What the commands below share:

- **`C`** is a synthetic cohort (`sc-make-synthetic-cohort`) or a cohort name from `config.yaml`; the kind is detected
  from the name.
- **`bash slurm/submit.sh <stage> …`** submits a stage to Slurm with the options of its command. It makes a run when no
  `--run-id` is given and prints its id. Slurm logs go to `<run>/logs/`.
- **Without Slurm**, `sc-grid-search`, `sc-sbi-condition`, `sc-sbi-train` and `sc-sbi-sbc` take the same options. They run
  every task, or only task `i` with `--task-id i` (which needs `--run-id`, except for `sc-sbi-train`).
- **`--fast`** on `sc-grid-search`, `sc-sbi-condition`, `sc-sbi-train` and `sc-sbi-sbc` uses the tiny grid, few repeats,
  few simulations or few draws, and suffixes the run id with `_fast`.
- **The sessions** of a real cohort come from the `model_id_<D>` preset (`config.yaml`: regular sessions only, the last 5
  that pass accuracy > 0.7 and ≥ 250 valid trials), read from the snapshot. An animal with fewer than
  `MODEL_ID_MIN_SESSIONS` (4) is left out. Every runner writes `<run>/sessions/<D>.csv`, which lists each animal's
  sessions, kept and dropped.
- **Aborted trials** are dropped (`filter_trials`). The rig writes the previous trial's lick on an aborted row, so one
  left in would count as a response.
- **The split** of the sessions into training and test is `--split session` or `--split last`. A run holds one split,
  recorded in `<run>/split.txt` (runs before 7 December 2026 have no record and hold the session split), so give the same
  `--split` to every stage of a run, `--gather` included.
- **Per-fold errors**: each repeat and seed keeps its own (`fold_errors`).

### `sc-smoke`

```
sc-smoke [--dir DIR] [--n-simulations N]
sbatch slurm/smoke.sh
```

The whole chain, small, in a scratch folder, with a check after each stage. Run it after a change to the fitting code,
before submitting anything real. It ends with `SMOKE PASSED` or the check that failed. It says that the code runs with
the current settings, not that the networks are good.

- **The stages**: four tiny networks with their training sets (and one retrained from its saved set, as a restart
  would), a synthetic cohort, conditioning, the tiny grid, calibration, the network check, consensus and the validation
  tables; then conditioning and the tiny grid again on split 2 (`--split last`, a second run).
- **Reads** nothing real; it needs torch and sbi.
- **Writes** `<data root>/smoke/<time>/`, with data and results roots of its own.
- **Time**: upper estimate 1 h on 20 cores.

### `sc-sbi-train`

```
bash slurm/submit.sh sbi-train [--overwrite] [--n-simulations N]
```

One amortised network per (rep, model, distribution). `TRAIN_GRID` is `SBI_TRAIN_REPS` × models ×
`SBI_TRAIN_DISTRIBUTIONS`: now pooled/single × BE/SC × uniform, 4 tasks. Widen the settings tuples for more.

- Every network is trained on the prior in use (`SBI_PRIOR`, [prior_variants.md](prior_variants.md)), with the number of
  sessions and valid trials as inputs (`SBI_DESIGN_FEATURES`).
- **Pooled**: 2–5 sessions of 250–600 trials, and only simulations whose every session passes the session filter's
  accuracy (the accuracy rule; prior draws are simulated until `n_simulations` are kept).
- **Single**: one session of 100–600 trials, no rule.
- **After a stop**: the simulations are saved beside the network before the density estimator trains
  (`inference/training_sets.py`). Run again with the same settings, a task reads them back instead of simulating, so a
  job that stopped after simulating is resubmitted as it was.
- **Earlier networks**: it refuses to replace a network trained with a different representation, or a training set made
  with other settings. Move them (`snpe_*`) into a dated subfolder first; `--overwrite` replaces both, simulating afresh.
- **Reads** the models and `SBI_STATS`.
- **Writes** `<data root>/snpe_networks/snpe_<rep>_<model>_<dist>.pkl` and `..._training.npz` (and `logs/`).
- **Time**: upper estimates per task on 20 cores: pooled BE 30 h, pooled SC 10 h, single 12 h.

### `sc-grid-search`

```
bash slurm/submit.sh grid-search --cohort C --distribution D --fit-target T [--run-id ID] [--grid G]
                                 [--split session|last] [--n-seeds N] [--coarse]
bash slurm/submit.sh grid-search ... --run-id ID --missing
sc-grid-search --cohort C --distribution D --fit-target T --run-id ID --gather
```

Grid-search CV, one task per (animal, model, seed). Three steps:

1. **The array** leaves one partial per task.
2. **`--missing`** resubmits the tasks of a run that left no partial (a time limit, a node failure), which it gets from
   `sc-grid-search ... --print-missing`. Use it once none of the run's tasks is still queued or running, or they would
   run twice.
3. **`--gather`** turns the partials into one final per (animal, model), in seconds, and names the pairs that are short.

- **The grid** spans the prior in use (8,000 points per model, log-spaced where the prior is log-uniform), so grid search
  and SBI search the same space. `--grid manuscript` is the grid of every run before mid-November 2026; `--coarse` is the
  coarse grid.
- **`--split last`** (split 2, from 7 December 2026) fits once, on the sessions before each animal's last, and scores the
  last (`fold_utils.split_masks`).
- **Seeds**: 16 for every cohort, so a synthetic validation run repeats the real procedure. `--n-seeds N` changes it.
- **Reads** the snapshot or the synthetic cohort.
- **Writes** `model_identification/<cohort>/<ID>/grid_search/<T>/<D>/partials/`; with `--gather`,
  `<animal>_<model>.pkl` in the folder above it.
- **Time**: on the learning-prior grid a median 1.4 h (BE) and 2.4 h (SC) per task, a few past 6 h; the limit is 12 h.

### `sc-sbi-condition`

```
bash slurm/submit.sh sbi-condition --cohort C --distribution D --run-id ID [--split session|last]
```

Conditions the phase-matched networks on every animal: `CONDITION_GRID`, 4 tasks.

- **The result**: the held-out MSE of each CV repeat, and the saved all-session posterior (key `posterior`,
  `SBI_N_POSTERIOR_SAMPLES_SAVED` samples).
- **`--split last`**: the pooled network is conditioned on the sessions before the last and scored on the last. The saved
  posterior is conditioned on those sessions too, so BE's and SC's matrices on the last session are held out. The
  single-session network's tasks do nothing, because it splits each session in half.
- **Run again, it gives the same numbers**: the draws from the networks are seeded (from 27 December 2026), as in
  [`sc-sbi-pretrained`](#sc-sbi-pretrained), so on the same sessions the two give the same ones. The runs before drew
  without a seed, the thesis's included: the same fit made again differs slightly from theirs.
- **Trials without an answer** are skipped in the held-out simulation, as in the grid search (from 27 December 2026; the
  mice of the thesis have none).
- **Reads** the networks, and the snapshot or the synthetic cohort.
- **Writes** `model_identification/<cohort>/<ID>/sbi/<T>/<D>/<rep>/<animal>_<model>.pkl`.
- **Time**: minutes per task.

### `sc-consensus`

```
sc-consensus --cohort C --distribution D [--run-id ID|latest] [--min-votes N] [--with-experiment]
```

One BE/SC call per animal, from the GS-UM and SBI-pooled-UM calls.

- **The call** follows the manuscript ([ARCHITECTURE.md](../ARCHITECTURE.md)): the model with more significant votes, at
  least one. A call made with a significant vote against it is flagged (`contested`). `--min-votes 2` is the stricter
  rule.
- **SBI-single-UM** is listed beside them without a vote (`_be` / `_sc`: its mean held-out error per model, `_lower`: the
  model with the lower one).
- **The summary** gives every method's mean held-out error and, with ground truth, how many animals were called and how
  many of those were right.
- **`--with-experiment`** (real cohorts) adds an Unclear row for each of the cohort's animals that is in the snapshot but
  has no results.
- **Reads** the finals of one run.
- **Writes** `model_identification/<cohort>/<ID>/consensus/<D>/{assignments.csv, summary.txt, meta.json}`.
- **Time**: seconds.

### `sc-noise-floor`

```
sc-noise-floor --cohort C [--distribution D] [--repeats N] [--jobs N] [--splits session last within]
```

The noise floor of the held-out error per animal: the update-matrix error between the two halves the fits are scored on.

- **The halves**, by split:
  - `session`, for grid search and the pooled network: sessions 1–3 against 4–5;
  - `last` (split 2): sessions 1–4 against 5, scored one way, so a correct model does not land at 1 times the floor there
    and the synthetic cohort's true model shows where it does;
  - `within`, for the single network: each session's first half of trials against its second.
- **How to read it**: a fit is scored on one simulation of itself, as noisy as the held-out half, so a correct model
  scores about the floor (1.03 times on average on 44 simulated mice, 0.76–1.35 for 80 % of them). A model's error over
  the floor says how close it gets. Notebook 11 §5 puts each model's held-out error over it.
- **Beside it**:
  - the no-history reference: the animal's psychometric with no dependence on the previous trial, scored the same way. It
    carries the average of the animal's updating, not its trial-to-trial dependence;
  - on a synthetic cohort, the true model.
- **Reads** the snapshot (or a synthetic cohort), sessions as the fits select them.
- **Writes** `noise_floor/<cohort>/<run_id>/{noise_floor.csv, noise_floor_sessions.csv, sessions.csv, meta.json}`.
- **Time**: minutes on a laptop; longer for a synthetic cohort, because it simulates the true models (`--jobs`).

### `sc-sbi-range`

```
sc-sbi-range --cohort C --distribution D [--prior manuscript|learning|all] [--run-id ID|latest] [--draws N] [--jobs N]
             [--fast]
```

Where each animal's statistics fall in what BE and SC simulate at the training configuration, under a prior variant
([prior_variants.md](prior_variants.md); default the prior in use). It needs no torch and no networks.

- **Per feature**: the percentile, and outside the central 99 % or not. **All features together**: `nearest_percentile`.
- Each against every prior draw, and against the draws that pass the session accuracy rule.
- It adds the saved posteriors' acceptance rates when the run has them from networks of that prior.
- Per prior, how well each model's draws are recognised as that model: what a wider prior costs.
- Then the variants simulated so far, side by side.
- **Reads** the snapshot (or a synthetic cohort).
- **Writes**, in `<run>/range/<D>/`: `<prior>/{simulated.csv, animals.csv, summary.csv, recognised.csv, meta.json}`,
  `comparison.csv` and `comparison_animals.csv`.
- **Time** per prior: about 70 min on one core for the default 2,000 draws per model, about 10 on eight cores (`--jobs`,
  all cores by default). `--prior all` takes twice that.

## SBI validation

Thesis-standard checks of the SBI model identification, on the cluster and then the laptop, all in one run of a synthetic
cohort shaped like the real animals. The real cohort gets a fresh run with the same commands, so every thesis number comes
from one code version.

The order:

1. `sc-smoke`;
2. archive the old networks, and train (`sc-sbi-train`);
3. make the cohort: `sc-make-synthetic-cohort --shape-from all-mice/<id> --accuracy-rule`. Each synthetic animal copies a
   real animal's session count and lengths, and a draw is kept only if every session passes the `model_id_<D>` accuracy
   threshold. The truths come from the prior in use;
4. the grid search, which is the long part and does not need the networks;
5. SBI conditioning, then `sc-consensus`;
6. `sc-sbi-sbc`, and `sc-sbi-check` on the current and the archived networks;
7. `sc-validation-tables`.

Notebook 91 reads `<run>/tables/` and `<run>/network_check/`.

### `sc-sbi-sbc`

```
bash slurm/submit.sh sbi-sbc --cohort C --distribution D --run-id ID [--draws N]
```

Calibration of each network (`SBC_GRID`, 8 tasks): pooled at 5 sessions (an animal's data) and at 3 and 2 (the CV halves),
single at 1 session.

- **The draws**: `SBC_DRAWS` fresh ones from the network's own prior, repeated until they pass its accuracy rule, and
  conditioned like animals. The seeds come from `VALIDATION_SEED`; the posterior samples are seeded too, from 27 December
  2026.
- **What it gives**: SBC ranks, KS p-values, coverage at 50/80/90/95 %; per draw the posterior mean, SD, quantiles and
  acceptance, stored where the prior is flat (the logarithm for a log-uniform parameter).
- **Reads** the networks.
- **Writes** `<run>/sbc/<D>/n<N>/<rep>/<model>.pkl` and `<model>_coverage.csv`.
- **Time**: ≤ 4 h per task.

### `sc-sbi-check`

```
bash slurm/submit.sh sbi-check --cohort C --run-id ID [--networks-dir DIR] [--real-run C/ID]
```

Every network in a directory against the current settings and code.

- **What it compares**: the stored config, the parameter order, the trained prior, and a fingerprint: feature medians of
  fresh simulations against those stored at training. The fingerprint takes 5,000 draws from the network's own prior; a
  network with the accuracy rule keeps those that pass.
- **`--real-run`** also compares that run's sessions with what the current code selects.
- **Reads** the networks, and the snapshot for `--real-run`.
- **Writes** `<run>/network_check/<label>.csv` and `sessions_<cohort>_<id>_<D>.csv`.
- **Time**: ≤ 2 h (one 20-core job).

### `sc-validation-tables`

```
sc-validation-tables --cohort C --run-id ID [--real C/ID] [--earlier C/ID] [--earlier-validation C/ID]
```

Every thesis table of a validation run: SBC summary, coverage, ECDF bands, parameter recovery, model recovery per voter
and consensus under both rules with intervals, contested calls, grid search by true σ_percep, the real animals' σ_percep
and calls.

- **`--real`** adds `real_votes.csv`: one row per run, animal and method, with the model with the lower mean held-out
  error, its p-value, the call and each model's mean held-out error.
- **`--earlier`** puts an earlier real run, such as October's, beside the current one in it.
- **`--earlier-validation`** adds `call_summary_compare.csv`: the earlier networks' validation run beside this one.
- The earlier runs are scored with today's two voters; the single and the moments network are listed without a vote.
- **Reads** the run's SBC and model-identification results.
- **Writes** `<run>/tables/*.csv`.
- **Time**: minutes, on a laptop or a login node.

## disRNN and the GRU

Thesis analysis 5, on the cluster or a laptop, in the environment `sound_cat_disrnn`. Two rounds and a choice between
them, all in one run under `disrnn/<cohort>/<run_id>/<split>/` (`disrnn/sweep.py` says what is trained on which sessions):

1. **Round 1** (`sc-disrnn-train --round choose`) trains one network for each fold, network (each mouse, and all mice
   together), setting (each bottleneck strength, each GRU size) and copy. It trains on the training sessions without each
   mouse's latest one, and scores that held-back session at each step of the plan.
2. **The choice** (`sc-disrnn-choose`) picks each network's strength or size by the one-standard-error rule: a disRNN at the
   end of training, a GRU at its best step (`disrnn/choose.py`).
3. **Round 2** (`sc-disrnn-train --round score`) trains only the chosen settings, on all the training sessions, in every
   copy.
4. **The scores** (`sc-disrnn-score`) come from the test sessions, which neither round touches.
5. **The latents** (`sc-disrnn-latents`) of the disRNNs are read last (`disrnn/latents.py`).

A task runs on one CPU thread and saves a checkpoint at each of the plan's steps (`<split>/state/`). Stopped, it continues
from there when run again. Locally, `--jobs N` runs N tasks at a time. A fast run:

```bash
RUN=$(sc-new-run --report disrnn --cohort C --fast)
```

then the commands with `--run-id $RUN --fast` (`--fast` in round 1).

**Who reads it.** Notebook 14 reads the tables: the latents on the all-mice network, mouse by mouse, and the one-mouse
disRNNs for fit only (agreed 6 December 2026 from the synthetic check's round 1). They are read as Miller et al. (2023) read
theirs, by the bottlenecks' sigmas and the update rules, across strengths, with no count across copies (from 9 December).

**The synthetic check** is the same run on `synthetic_uniform_learning_k100_first20`
(`sc-make-synthetic-cohort --subset-of`), with a noise-floor run of that cohort and
`--fits-run synthetic_uniform_learning_k100/<run id>`. Notebook 15 reads it and sets the latents against the true model
(`disrnn/synthetic.py`).

### The two GRUs

From 15 December 2026 the GRU reads the sound beside its state, as the disRNN does (`disrnn/networks.py`): its memory takes
the previous trial (and the mouse), and a readout network the size of disRNN's choice network takes its state and the
current sound (and the mouse).

The GRU of the runs before read every feature through its memory, and the choice through a linear readout of its state. So
the sound reached the choice only through the recurrence, and on the synthetic mice it never beat even the history-free
disRNN.

- **A run of its own**: the new GRU is trained with `--gru-only` (round 1: no strengths). Its checkpoints are
  `settings.GRU_STEPS`, from 250 steps, since the old GRU peaked at its first. It is scored as any run, with the same
  `--floor-run` and `--fits-run` as the disRNN run.
- **In the notebooks and figures** its GRU takes the place of the disRNN run's: `gru` and `check: gru` in
  `figures/runs.yaml`; `SC_NB_GRU_RUN` for notebooks 14 and 15; `disrnn.score.replace_kind`.
- **Which GRU a run has**: `plan.json` and every task file record its readout (`gru_readout`; none in the runs before: the
  linear one), so the earlier runs still load and score their own GRUs.
- **`--learning-rate`** (round 1, kept in `plan.json`) sets Adam's rate after the warm-up, 5e-3 unless given. At that rate
  the GRUs of 8 and 16 units trained unstably on the mice (16 December 2026), so the GRU-only runs after that give a lower
  one.
- **`latest`**: make the run id with `sc-new-run --report disrnn --cohort C --label gru`, which moves `latest`. Point it back
  at the disRNN run with `mark_latest` (`data/paths.py`) for the notebooks that read `latest`.
- **`--disrnn-only`** (round 1, from 24 December 2026) trains the disRNN without its GRUs, for a run whose figures take the
  GRU from a GRU-only run. It goes with neither `--gru-only` nor `--gru-sizes`.

### Runs trained with SS12

The all-mice networks of the runs before 24 December 2026 were trained with SS12, which `config.yaml` now leaves out
([Data](#data)). The thesis figures read the runs trained again without it (`figures/runs.yaml`), and
`figures/model_runs.py` warns when it reads a run whose all-mice networks were trained with a mouse that is now left out.

### `sc-disrnn-train`

```
sc-disrnn-train --cohort C --split session|last --round choose [--run-id ID] [--jobs N] [--strengths …]
                [--gru-sizes …] [--copies N] [--steps …] [--all-mice-only] [--gru-only] [--disrnn-only]
                [--learning-rate R] [--fast]
sc-disrnn-train ... --round score --run-id ID [--jobs N]
bash slurm/submit.sh disrnn-train ... [--missing]
```

**Round 1** (`--round choose`):

- The first call fixes the settings in `plan.json`: by default `settings.DISRNN_*`, with `--fast` the `FAST_DISRNN_*`
  ones. Every later call of the run must give the same.
- `--all-mice-only` trains the all-mice network without the one-mouse ones, as on split 2 (from 7 December 2026).
- **Reads** the snapshot (or a synthetic cohort), sessions as the BE/SC fits select them.
- **Writes** `<split>/plan.json` and `<split>/choose/<task>.npz`: the held-back log-likelihood per trial and the parameters
  at each step (`sweep.load_choose`). Runs before 3 December 2026 kept no parameters.
- **Time** per task, upper estimates at 10⁵ steps: about 1 h for a one-mouse network, 7 h for an all-mice one on the 19
  mice; the GRUs less. On the 40 synthetic mice of the check, fold 1's all-mice disRNNs ran past the 12 h limit.

**Round 2** (`--round score`):

- Each chosen setting on all the training sessions, up to its step.
- **Reads** `chosen.csv` and `plan.json`.
- **Writes** `<split>/score/<task>.npz`, the network's parameters (`sweep.load_scored`).
- **Time**: as round 1, per task. Every disRNN now trains the whole 10⁵ steps, so the all-mice ones can pass the 12 h limit.

**When a task stops or fails**:

- **It passed the 12 h limit**: `submit.sh disrnn-train ... --run-id ID --missing` resubmits stopped tasks, as for grid
  search, and carries them on from their last checkpoint (round 2 with `--round score --missing`).
- **Its last stretch alone takes over 12 h** (5 × 10⁴ steps; task 3161 of the synthetic check's run): it never finishes
  that way, because a resubmitted task starts again at its last checkpoint. In round 1, a task still unfinished after two
  limits is left out (`sc-disrnn-choose --skip`). In round 2, whose networks are the ones scored, submit it alone from the
  repository, with a longer limit on `cpu`:

  ```bash
  sbatch --array=ID --job-name=disrnn-train --time=2-00:00:00 -p cpu \
         --output=RUN/logs/disrnn-train_%A_%a.out --error=RUN/logs/disrnn-train_%A_%a.err \
         slurm/disrnn_train.sh --cohort C --split S --round score --run-id RUN_ID
  ```

- **It diverged** (NaN; before the fix, 21 of the 3198 tasks of the synthetic check's run): the stretch is trained again
  with a fresh key, up to 3 times; `retried` in the task's `.npz` and `sc-disrnn-choose`'s count report it. A task that
  diverges in every attempt (2 of that run) fails, and `sc-disrnn-choose --skip` leaves it out.

`--print-array` and `--print-missing` do not import JAX. `--print-missing` only reads: an id with no round 1 is an error.
Round 2 only takes the id of an existing run.

### `sc-disrnn-choose`

```
sc-disrnn-choose --cohort C --split S --run-id ID [--skip IDS]
```

Each network's strength (size): its own, and one common to the one-mouse networks. A disRNN is taken at the end of training,
a GRU at its best step (until 6 December 2026 every network at its best step).

- **`--skip`** leaves out round-1 tasks that could not be trained to the end (diverged in every attempt, or unfinished after
  two 12 h limits). Their settings are averaged over the other copies (from 7 December 2026).
- **Reads** round 1.
- **Writes**, in `<split>/`:
  - `chosen.csv`;
  - `curves.csv`: every task's mean held-back log-likelihood per trial at each step, for the sweep figure;
  - `skipped.json`: the tasks left out, which `sc-disrnn-latents` leaves out too.
- **Time**: minutes at most.

### `sc-disrnn-score`

```
sc-disrnn-score --cohort C --split S --run-id ID [--floor-run ID] [--fits-run ID|COHORT/ID] [--plays N]
                [--jobs N]
```

Every round-2 network on its fold's test sessions, mouse by mouse (`disrnn/score.py`):

- **its update-matrix error**, as BE and SC are scored: the network plays the mouse's test sessions itself, `--plays` times
  (default 16, as the noise floor's repeats);
- **its held-out likelihood**: the probability it gave each of the mouse's choices, fed the mouse's history.

The summary has, per mouse:

- the six networks (disRNN and GRU: own setting, common setting, all-mice network), the copies and folds averaged, and no
  history's likelihood;
- with `--floor-run`, the floor, no history's error, on a synthetic cohort the true model's, and each error over the floor,
  all on the networks' split. A floor run without that split stops it;
- with `--fits-run`, BE and SC (grid search, pooled SBI), fitted on the networks' split; another split stops it. The run is
  one of the cohort or, as `COHORT/ID`, of another cohort holding these animals (a synthetic subset's source).

Both runs are read before any network is scored, and an empty grid-search or SBI folder stops it.

- **Reads** round 2; a noise-floor run and a model-identification run (optional).
- **Writes**, in `<split>/`:
  - `scores.csv`, `summary.csv` and `meta_summary.json`;
  - `matrices.csv`, the update matrices for the figures, per mouse, fold and model: the mouse's held-out one, each network's
    mean over its plays and copies and, with `--fits-run`, BE's and SC's at their saved posterior median. On the session split
    that posterior is all-session, so not held out; on split 2 it comes from the sessions before the last, so held out;
  - `after_errors.csv` and `matrices_post_error.csv`, the after-errors check (from 9 December 2026), from the same plays and
    simulations. The first has, per mouse, fold and model, the shift towards the previous choice after errors and after
    correct trials (`disrnn/score.py`, `towards_choice`). The second has the update matrices after errors (4 bins, columns
    under 20 pairs left out) with each column's pairs. Neither is scored against a floor.
- **Time**, upper estimates on the cluster:
  - 30 s per network on one core, so up to 4 h for a full round 2 of up to 468 networks, about 1 h with `-c 8 --jobs 8`. The
    fast run's 81 networks took 445 s with `--jobs 4` there, about 20 s each, and 2 s each on the Mac;
  - `--fits-run` adds a fixed cost for BE's and SC's matrices, `--jobs` mice and models at a time. The 19 mice took 16 min
    one at a time, so up to 5 min with `--jobs 4`; 40 mice take about twice that;
  - the after-errors check fits a second set of psychometrics on every play and simulation, so up to twice these.

### `sc-disrnn-latents`

```
sc-disrnn-latents --cohort C --split S --run-id ID [--below N] [--jobs N]
```

The disRNNs' latents (`disrnn/latents.py`), read as Miller et al. (2023) read theirs. The GRUs are not read.

- **Every bottleneck's sigma**: round 1's, each strength at the step `sc-disrnn-choose` takes it, and round 2's.
- **Each latent**: open or not (sigma < 0.3, their Appendix B), and its signature: what passes that threshold into it,
  whether another latent feeds it, whether it reaches the choice. The signature is reported and, from 9 December 2026, no
  longer used to count latents across copies (an input at sigma 0.3–0.4 flips it).
- **Each round-2 network's bottleneck graph.**
- **For the open latents**, mouse by mouse: the update rule, timescale, choice rule and choice weight. They are those of
  round 2, and of round 1's all-mice networks at the chosen strength and the `--below` next weaker ones (default 2, the
  paper's reading of its rats across strengths).
- **Printed**: each open latent of the all-mice network with its sigma and its update-rule split (`latents.rule_split`: the
  change in one trial with the previous choice, category and outcome).
- **Reads** rounds 1 and 2, and `chosen.csv`.
- **Writes** `<split>/latents/{bottlenecks, latents, edges, readouts, rules, choice_rules}.csv` and `meta_latents.json`. A
  `held.csv` from before 9 December is removed.
- **Time**: upper estimate 10 s per network read on one core, plus a second per round-1 network: up to an hour for a full
  run on one core, less with `--jobs`.

## What reads what

| consumer | reads |
|---|---|
| `sc-reports summary` | the opto run it is given (`latest` by default) |
| `sc-consensus` | one `model_identification` run, one distribution |
| notebooks | a run's tables via `nb_setup.open_run` → `paths.resolve_run(report, cohort, 'latest')`; `SC_NB_SYNTHETIC=1` reads the synthetic runs |
| `sc-blocked-update` | a model-identification run's saved posteriors (`--fits`) and the cohort's opto-contrasts run (`--opto-run`) |
| `sc-hard-predictions` | a model-identification run's saved posteriors and fitted-session table (`--fits`), and the snapshot |
| `sc-disrnn-choose`, `sc-disrnn-train --round score` | one `disrnn` run's round 1 (`plan.json`, `choose/`), then its `chosen.csv` |
| `sc-disrnn-latents` | one `disrnn` run: round 1 (its parameters at each step), `chosen.csv` and round 2 |
| notebook 14 | one `disrnn` run's tables: `curves.csv`, `chosen.csv`, `summary.csv`, `matrices.csv`, `after_errors.csv`, `matrices_post_error.csv`, `latents/` |
| notebook 15 | the synthetic check's `disrnn` run (as notebook 14), the cohort's truths and the latest noise-floor run of it; it runs the round-2 disRNNs and the true models (sound_cat_disrnn environment) |
| `tests/e2e/` | nothing on disk; it builds the synthetic experiment, runs the pipeline into `tmp_path` and compares against `tests/e2e/reference/` |

## Not yet here

SLDS state assignment — planned under `sound_categorisation/slds/`.
