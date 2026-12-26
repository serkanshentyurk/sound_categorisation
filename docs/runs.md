# Runs — every command, what it computes, where it writes

Where to run each command, and the one-time settings, are in [START_HERE.md](../START_HERE.md). All results go
under one root (`paths.results_root()`: `<repo>/results` on a laptop, `$BEHAV_DATA_DIR/Processed/results` on
the cluster, `SC_RESULTS_ROOT` to override) as

```
<results root>/<report>/<cohort>/<run_id>/...
<results root>/<report>/<cohort>/latest          → the newest run (symlink; latest.txt holds the id)
```

`latest` moves when a run is created (`sc-new-run`, or a command started without `--run-id`), never when one is
reopened (`--run-id`: a Slurm array task, `--gather`, a later step of the same run).

`run_id` = `YYYY-MM-DD_HHMM_<git sha7>`, plus `_fast` for reduced runs and an optional label. Every folder a
command writes carries a `meta.json` (run id, argv, snapshot, config, settings, package versions, git sha
and dirty flag), and every run folder an `environment.txt`: each installed package with its version, written
when the run is created. Inputs that are not results — the snapshot, synthetic cohorts, trained SBI networks — live
under `paths.data_root()` (`<repo>/../../data` on a laptop, `$BEHAV_DATA_DIR/Processed` on the cluster,
`SC_DATA_ROOT` to override). The cluster is any machine with ceph mounted at `/ceph` (`SC_ON_CLUSTER=1` or `0`
overrides). A network file records the commit and the torch and sbi that trained it (`sc-sbi-check`
lists them; files from before 0.8.0 record none), and the thesis networks are kept, unchanged, in
`snpe_networks/2026-12-thesis/`.

Three kinds of run, three homes:

| kind | purpose | lives in | writes to |
|---|---|---|---|
| tests | prove the code works | `tests/{unit,e2e,fit}` (the library's suite lives in its own repo) | pytest `tmp_path` only |
| validation | prove the method works on synthetic ground truth | the same commands, on a `synthetic_*` cohort | `model_identification/synthetic_*/<run_id>/` |
| analysis | real cohorts | `sc-*` commands, `slurm/` | `<report>/<cohort>/<run_id>/` |

## Everyday

| command | does | where |
|---|---|---|
| `load-env` | goes to the repository and loads the cluster environment (`slurm/env.sh`); a `~/.bashrc` alias, see START_HERE.md | cluster |
| `sc-update [--keep-behav-utils]` | `git pull`, then `pip install -e .`, then prints the versions; `--keep-behav-utils` installs every dependency except `behav_utils`, so an editable copy stays | both |
| `sc-fetch snapshot \| networks \| synthetic [<sub-folder>]` | copies that folder (or one sub-folder of it: `sc-fetch networks 2026-12-thesis`) from `$BEHAV_DATA_DIR/Processed` on ceph to the same place under `data_root()` | laptop |
| `sc-fetch results <report>/<cohort>[/<run_id>]` | copies results from ceph to the same place under `results_root()` | laptop |
| `sc-daily-tracker [--days N] [--cohort C] [--no-copy] [--no-open] [--dry-run]` | how each animal is doing, from the session files on ceph (no snapshot): copies the shown animals' `Trial_Summary` and `Session_Parameters` to `<data root>/raw_mirror/`, writes `<results root>/daily_tracker/daily_tracker_<date>.html` and opens it; numbers in `config.yaml`, block `daily_tracker` | laptop or rig PC |

`sc-fetch` uses rsync over ssh as `$SWC_USER`, through `ssh.swc.ucl.ac.uk` to `hpc-gw2` (or the login node
in `$SWC_NODE`, e.g. `hpc-gw1` when `hpc-gw2` does not answer); `--dry-run` lists
what it would copy.

## Behaviour reports (laptop; `sc-reports`)

| command | computes | inputs | writes | time |
|---|---|---|---|---|
| `sc-reports opto-contrasts --distribution D [--trial-class opto\|post_opto] [--site ppc\|alm_uni\|alm_bi] [--level animal\|group\|both] [--jobs N]` | the opto contrasts of one condition: per-animal `contrasts.csv`, `levels.csv` (every stat's value per condition), `trajectory*.csv`, `readouts.npz`, PDFs; the WT-vs-HET fold (`group_rows.csv`, `group_tests.csv`) | snapshot, `config.yaml` | `opto_contrasts/<cohort>/<run_id>/<D>/<design>[_<site>]_<trial_class>/{<animal>/, group/, pdf/}` | minutes per animal (full), seconds (`--fast`) |
| `sc-reports opto-contrasts --all` | every site × distribution × trial class, into one run | as above | as above, every condition | hours |
| `sc-reports summary [--run latest\|<id>]` | the four summary pages + generated `README.md`/`GUIDE.md` from a run's tables (no recomputation) | an opto run | `<run>/summary.pdf`, `summary_*.png`, `README.md` | seconds |
| `sc-reports battery [--jobs N] [--limit N] [--fast] [--skip S…] [--only S]` | stages `check` (one-animal fast structure check, its own `_fast` run) → `opto-contrasts --all` → `light-artefact` (Uniform) → `summary`; `--jobs N` computes N animals at once in `opto-contrasts` (same numbers); `--fast` makes it a pipe-clean of the whole sequence; `--only` resumes one stage | snapshot | one run per stage; `latest` ends on the full ones | about 6 h with `--jobs 1`, roughly that divided by N |
| `sc-reports light-artefact [--distribution Uniform] [--fast]` | light-on − light-off on every light-carrying session set (`ppc_opto`, `ppc_sham`, `alm_uni`, `alm_bi`), with `criterion`/`dprime`; P(B) per stimulus bin on vs off; `ppc_sham − alm` site test; WT-vs-HET fold | snapshot | `light_artefact/<cohort>/<run_id>/<distribution>/{<animal>/, group/, pdf/}` + `README.md` | minutes |
| `sc-reports switch-adaptation --cohort C` | how fast the criterion follows the distribution after every switch into Hard-A or Hard-B: a block of days (`behaviour1-cohort`) or each day of the daily alternation (`opto1-cohort`; laser days on laser-off trials), decided per animal. The criterion with slope and lapses fixed at the fit of its phase (a block, or the days of one distribution and session type), running 50-trial windows, 0 = before the switch, 1 = normative, unclipped; one number per animal and kind of switch (`animals.csv`): `convergence_100_300` for days, `block_convergence` (the whole block's move as a share of the normative shift, from `pre_post.csv`) for blocks; the manuscript's Fig. 5C recipe beside it; pre/post, session dynamics, overnight, psychometrics; `bias.csv`, the one bias check every report uses; per-animal and summary PDFs. Notebook 13 reads one run per cohort | snapshot | `switch_adaptation/<cohort>/<run_id>/switches/` | minutes |

Common options: `--cohort` (default `opto1-cohort`), `--snapshot`, `--config`, `--root`, `--run-id`
(write into an existing run), `--fast` (few draws, scalar stats, no readouts), `--limit N`, `--animals`.

## Silenced-trial memory (laptop; `sc-blocked-update`)

| command | computes | inputs | writes | time |
|---|---|---|---|---|
| `sc-blocked-update --fits <cohort>/<run_id> [--cohort C] [--opto-run latest\|<id>] [--draws N] [--jobs N] [--animals …]` | whether a silenced trial is remembered on the next one. For each animal, each of its fitted models (BE and SC: the first N samples of the pooled network's saved posterior, default 50) is run on the animal's own Uniform opto sessions twice, learning from every trial and not learning on laser trials, with the same random numbers; blocked − normal on the post-laser contrast (the trial after a laser trial against the other laser-off trials) is the effect complete blocking would have on recency, win-stay and lose-shift. It is read against the animal's observed post-laser delta-of-deltas (opto − masking sessions) with the equivalence margins: too weak to test, not fully blocked, consistent with blocking, beyond blocking, unclear. The light is off during feedback, so complete blocking is an upper bound. An animal without a fit or without Uniform opto sessions is left out and named | the snapshot, a model-identification run's SBI posteriors, the cohort's opto-contrasts run with the post-laser condition | `blocked_update/<cohort>/<run_id>/{predicted.csv, summary.csv, sessions.csv, meta.json}` | upper estimate 1.5 h on one core for 8 animals and 50 draws; `--jobs N` divides it by about N |

## Hard sessions predicted from the Uniform fits (laptop or cluster; `sc-hard-predictions`)

| command | computes | inputs | writes | time |
|---|---|---|---|---|
| `sc-hard-predictions --fits <cohort>/<run_id> --cohort C [--draws N] [--laser-learning both\|on\|off] [--jobs N] [--animals …]` | which model, fitted on Uniform only, predicts how the criterion moves on the Hard sessions (thesis analysis 3). Each animal runs from its fitted Uniform sessions (the fit run's `sessions/uniform.csv`) straight into its Hard sessions, from its first switch into Hard to its last Hard session; what lies between is left out and listed. For each model and parameter draw (the first N samples of the pooled network's saved posterior, default 200), a copy of the animal plays that span in one continuous run (one burn-in, its stimuli, aborts, no-response trials and laser flags, learning from feedback across days); on laser trials it learns as on any other or not at all (both by default, for animals with laser trials). The animal and every copy go through the switch report's own computation, the Uniform reference being the fitted sessions for both. Scored readouts: blocks, per switch the PSE before it, the block's PSE, the block's share of the normative shift and the accuracy on hard stimuli, and per animal the mean block PSE of Hard-A − Hard-B; daily alternation, per animal and kind of day the convergence over trials 100–300. Scores: the observed value's percentile among the predictions and its CRPS, summed per model over the animals, the animals the bias check keeps and flags apart. An animal without a fit, fitted sessions or Hard sessions is left out and named | the snapshot; a model-identification run's SBI posteriors and `sessions/uniform.csv` | `hard_predictions/<cohort>/<run_id>/{observed.csv, predicted.csv, scores.csv, totals.csv, trajectories.csv, sessions.csv, meta.json}` | upper estimate with 200 draws: about 12 CPU-hours for `behaviour1-cohort` and 9 for `opto1-cohort` (scaled from the synthetic mice); `--jobs N` divides it by about N, up to one job per animal, model and laser variant |

## Data

Animals left out of every analysis are named in `config.yaml` (`custom.excluded_animals`), each with its reason:
SS12 from 24 December 2026 (no genotype recorded). Every command that takes a cohort's animals leaves them out and
says so in its log (`data.cohort.without_excluded`: `select_animals`, `cohort_experiment`, `sc-reports`,
`sc-blocked-update`, `sc-hard-predictions`); the lab CSV and the daily tracker keep them. The thesis figures drop
their rows from runs made before and stop at a run that pools its animals, which must be made again
(`figures/common.drop_excluded`).

| command | computes | inputs | writes | time |
|---|---|---|---|---|
| `sc-export-snapshot [--check-only]` | the experiment every analysis loads, as a behav_utils store (run it on the cluster); prints where behav_utils 1.0 can give another number than 0.10 on these data | the session CSVs in `$BEHAV_DATA_DIR/Raw`, via `config.yaml` | `<data root>/behaviour/snapshots/sound_cat_store/` | minutes |
| `sc-lab-csv export [--cohort C] [--preset P] [--include-light] [--output F]` | the cohort's trials as the lab's flat CSV (the format other projects share; columns in `docs/lab_csv.md`), light sessions left out unless asked; then reads the file back and checks it against the snapshot | the snapshot, `config.yaml` | `<data root>/behaviour/lab_csv/sound_cat_<cohort>.csv` | a minute or two |
| `sc-lab-csv import FILE --output DIR [--overwrite]` | a lab-format CSV (ours or another project's) as a snapshot store, read with `config_lab_csv.yaml` | the CSV | `DIR` (pass it as `snapshot_path`) | seconds |
| `sc-make-synthetic-cohort --distribution D [--name N] [--n-per-model K]` | a synthetic cohort with known BE/SC ground truth | — | `<data root>/synthetic_cohorts/<name>.pkl` | seconds |
| `sc-make-synthetic-cohort --subset-of C --n-per-model K [--name N]` | the first K animals of each model of synthetic cohort C, ids, sessions and truths unchanged (so C's validation run covers them): the disRNN synthetic check's 20 + 20 of the k100 cohort | C's pickle | `<data root>/synthetic_cohorts/<C>_first<K>.pkl` | seconds |
| `sc-new-run --report R --cohort C [--fast] [--label L]` | an empty run directory (+ `logs/`), prints the id | — | `<R>/<C>/<run_id>/` | instant |
| `sc-make-synthetic-run --results DIR --data DIR [--no-model-id]` | synthetic opto, switch, blocked-update and Hard-prediction (prior draws in place of fits) and model-identification runs in the real layout, for the notebooks and CI | — | `DIR/opto_contrasts/synthetic/…`, `switch_adaptation/synthetic/…`, `light_artefact/synthetic/…`, `blocked_update/synthetic/…`, `hard_predictions/synthetic/…`, `model_identification/synthetic_uniform/…`, `noise_floor/synthetic_uniform/…` | minutes |

## Feature selection (laptop; `sc-feature-selection`)

| command | computes | inputs | writes | time |
|---|---|---|---|---|
| `sc-feature-selection [--distribution uniform] [--stats …] [--n-sims N] [--n-trials T] [--scorer hgb] [--fast]` | which summary stats the SBI networks should see: per-stat BE-vs-SC CV AUC, per-stat per-parameter CV R², stat–stat correlations, a forward-selection curve and a proposed set; the simulated cohort is saved so every table and plot can be remade | the models (prior draws, one long session per simulated animal) | `feature_selection/<distribution>/<run_id>/{identity_auc, recovery_r2*, stat_correlation_*, forward_selection}.{csv,png}`, `proposed_stats.txt`, `cohort.pkl`, `meta.json` | ~15–30 min (full), ~2 min (`--fast`) |

`SBI_STATS` (`settings.py`) is set by hand from these outputs; the networks are trained on that vector.

## The pretrained networks on any animals (laptop or cluster; `sc-sbi-pretrained`)

How to run it, step by step: [START_HERE.md, "Run the pretrained networks"](../START_HERE.md#run-the-pretrained-networks-laptop-or-cluster).

| command | computes | inputs | writes | time |
|---|---|---|---|---|
| `sc-sbi-pretrained DATA --networks FOLDER [--animals …] [--stage NAME] [--output FOLDER] [--n-repeats N] [--jobs N]` | BE and SC fitted to every animal of `DATA` with the two pooled Uniform networks in `FOLDER`, on the sessions the `model_id_uniform` preset selects: each model's best parameters (the median of the posterior given all of them), its held-out update-matrix error beside the noise floor and the no-history reference, and the winner (paired Wilcoxon over the repeats, p < 0.05, else Unclear), with a note where other random draws can change the winner, where neither model beats the no-history reference, and where an animal's statistics leave the network's training simulations. The functions of `sc-sbi-condition` and `sc-consensus` (`inference/pretrained.py`), so the winner is their pooled SBI vote; the grid search is not asked. The draws are seeded: the same data give the same numbers | a lab-format CSV (`docs/lab_csv.md`) or a behav_utils store; `snpe_pooled_BE_uniform.pkl`, `snpe_pooled_SC_uniform.pkl` and, for the note, their training sets beside them | `pretrained/<data name>/<run_id>/{results,parameters,sessions}.csv`, `README.md` (every column), `meta.json`; or `--output` | a few minutes per animal |

## Model identification (cluster; one phase per launch, one run id per chain)

| command | computes | inputs | writes | time |
|---|---|---|---|---|
| `sc-smoke [--dir DIR] [--n-simulations N]` / `sbatch slurm/smoke.sh` | the whole chain below, small, in a scratch folder: four tiny networks with their training sets (and one retrained from its saved set, as a restart would), a synthetic cohort, conditioning, the tiny grid, calibration, the network check, consensus and the validation tables, then conditioning and the tiny grid again on split 2 (`--split last`, a second run), with a check after each stage; ends with `SMOKE PASSED` or the check that failed. Says the code runs with the current settings, not that the networks are good. Run it after a change to the fitting code, before submitting anything real | torch and sbi; nothing real | `<data root>/smoke/<time>/` (its own data and results roots) | upper estimate 1 h on 20 cores |
| `sc-sbi-train` / `slurm/submit.sh sbi-train` | one amortised network per (rep, model, distribution): `TRAIN_GRID` = `SBI_TRAIN_REPS` × models × `SBI_TRAIN_DISTRIBUTIONS` (now pooled/single × BE/SC × uniform = 4 tasks; widen the settings tuples for more). Every network is trained on the prior in use (`SBI_PRIOR`, [prior_variants.md](prior_variants.md)), with the number of sessions and valid trials as inputs (`SBI_DESIGN_FEATURES`). Pooled: 2–5 sessions of 250–600 trials, and only simulations whose every session passes the session filter's accuracy (the accuracy rule; prior draws are simulated until `n_simulations` are kept). Single: one session of 100–600 trials, no rule. The simulations are saved beside the network before the density estimator trains (`..._training.npz`, `inference/training_sets.py`); run again with the same settings, a task reads them back instead of simulating, so a job that stopped after simulating is resubmitted as it was. Refuses to replace a network trained with a different representation, or a training set made with other settings (`--overwrite` replaces both, simulating afresh); move earlier networks and their training sets (`snpe_*`) into a dated subfolder first | the models, `SBI_STATS` | `<data root>/snpe_networks/snpe_<rep>_<model>_<dist>.pkl` and `..._training.npz` (+ `logs/`) | upper estimates per task on 20 cores: pooled BE 30 h, pooled SC 10 h, single 12 h |
| `sc-grid-search --cohort C --distribution D --fit-target T --run-id ID [--task-id i] [--grid G] [--split session\|last]` / `submit.sh grid-search` | grid-search CV per (animal, model, seed) → partials. The grid spans the prior in use (8,000 points per model, log-spaced where the prior is log-uniform), so grid search and SBI search the same space; `--grid manuscript` is the grid of every run before mid-November 2026. `--split last` (split 2, from 7 December 2026) fits once, on the sessions before each animal's last, and scores the last (`fold_utils.split_masks`); a run holds one split, recorded in `<run>/split.txt` (runs before it: the session split), so give the same `--split` to every stage of a run, `--gather` included | snapshot or cohort | `model_identification/<cohort>/<ID>/grid_search/<T>/<D>/partials/` | on the learning-prior grid a median 1.4 h (BE) and 2.4 h (SC) per task, a few past 6 h; the limit is 12 h |
| `bash slurm/submit.sh grid-search ... --run-id ID --missing` | resubmits the tasks of a run that left no partial (a time limit, a node failure), from `sc-grid-search ... --print-missing`, once none of the run's tasks is still queued or running (they would run twice); `--gather` names the (animal, model) pairs that are short | the partials | `.../grid_search/<T>/<D>/partials/` | as above |
| `sc-grid-search ... --run-id ID --gather` | partials → one final per (animal, model) | the partials | `.../grid_search/<T>/<D>/<animal>_<model>.pkl` | seconds |
| `sc-sbi-condition --cohort C --distribution D --run-id ID [--task-id i] [--split session\|last]` / `submit.sh sbi-condition` | condition the phase-matched networks on every animal → held-out MSE per CV repeat plus the saved all-session posterior (`SBI_N_POSTERIOR_SAMPLES_SAVED` samples, key `posterior`), `CONDITION_GRID` (4 tasks). `--split last`: the pooled network conditioned on the sessions before the last and scored on the last, and the saved posterior conditioned on those sessions too, so BE's and SC's matrices on the last session are held out; the single-session network's tasks do nothing (it splits each session in half). One split per run, as the grid search's | networks, snapshot or cohort | `model_identification/<cohort>/<ID>/sbi/<T>/<D>/<rep>/<animal>_<model>.pkl` | minutes per task |
| `sc-sbi-sbc --cohort C --distribution D --run-id ID [--task-id i] [--draws N]` | calibration of each network: pooled at 5 sessions (an animal's data) and at 3 and 2 (the CV halves), single at 1 session. `SBC_DRAWS` fresh draws from the network's own prior, repeated until they pass its accuracy rule, conditioned like animals → SBC ranks, KS p-values, coverage at 50/80/90/95 %, and per draw the posterior mean, SD, quantiles and acceptance, stored where the prior is flat (the logarithm for a log-uniform parameter) (`SBC_GRID`, 8 tasks; seeds from `VALIDATION_SEED`) | networks | `<run>/sbc/<D>/n<N>/<rep>/<model>.pkl`, `<model>_coverage.csv` | ≤ 4 h per task |
| `sc-sbi-check --cohort C --run-id ID [--networks-dir DIR] [--real-run C/ID]` / `submit.sh sbi-check` | every network in a directory against the current settings and code: stored config, parameter order, trained prior, and a fingerprint (feature medians of fresh simulations against those stored at training: 5,000 draws from the network's own prior, of which a network with the accuracy rule keeps those that pass); with `--real-run`, that run's sessions against what the current code selects | networks (and the snapshot for `--real-run`) | `<run>/network_check/<label>.csv`, `sessions_<cohort>_<id>_<D>.csv` | ≤ 2 h (one 20-core job) |
| `sc-sbi-range --cohort C --distribution D [--prior manuscript\|learning\|all] [--run-id ID\|latest] [--draws N] [--fast]` | where each animal's statistics fall in what BE and SC simulate at the training configuration under a prior variant ([prior_variants.md](prior_variants.md); default the prior in use): per feature (percentile, outside the central 99 % or not), all features together (`nearest_percentile`), against every prior draw and against the draws that pass the session accuracy rule; adds the saved posteriors' acceptance rates when the run has them from networks of that prior; per prior, how well each model's draws are recognised as that model (what a wider prior costs); then the variants simulated so far side by side. No torch, no networks | the snapshot (or a synthetic cohort) | `<run>/range/<D>/<prior>/{simulated.csv, animals.csv, summary.csv, recognised.csv, meta.json}`, `<run>/range/<D>/{comparison.csv, comparison_animals.csv}` | per prior, about 70 min on one core for the default 2,000 draws per model, about 10 on eight cores (`--jobs`, all cores by default); `--prior all` twice that |
| `sc-validation-tables --cohort C --run-id ID [--real C/ID] [--earlier C/ID] [--earlier-validation C/ID]` | every thesis table of a validation run: SBC summary, coverage, ECDF bands, parameter recovery, model recovery per voter and consensus under both rules with intervals, contested calls, grid search by true σ_percep, the real animals' σ_percep and calls. With `--real`, also `real_votes.csv`: one row per run, animal and method, with the model with the lower mean held-out error, its p-value, the call and each model's mean held-out error (with `--earlier`, an earlier real run, such as October's, beside the current one). With `--earlier-validation`, `call_summary_compare.csv`: the earlier networks' validation run beside this one. The earlier runs are scored with today's two voters; the single and the moments network are listed without a vote | the run's SBC and model-identification results | `<run>/tables/*.csv` | minutes (laptop or login node) |
| `sc-noise-floor --cohort C [--distribution D] [--repeats N] [--jobs N] [--splits session last within]` | the noise floor of the held-out error per animal: the update-matrix error between the two halves the fits are scored on (sessions 1–3 against 4–5 for grid search and the pooled network; on split 2, `last`, sessions 1–4 against 5, scored one way, so a correct model does not land at 1 times the floor there and the synthetic cohort's true model shows where it does; each session's first half of trials against its second for the single network). A fit is scored on one simulation of itself, as noisy as the held-out half, so a correct model scores about the floor (1.03 times on average on 44 simulated mice, 0.76–1.35 for 80 % of them); a model's error over the floor reads as how close it gets. Beside it the no-history reference (the animal's psychometric with no dependence on the previous trial, scored the same way; it carries the average of the animal's updating, not its trial-to-trial dependence) and, on a synthetic cohort, the true model. Notebook 11 §5 puts each model's held-out error over it | the snapshot (or a synthetic cohort), sessions as the fits select them | `noise_floor/<cohort>/<run_id>/{noise_floor.csv, noise_floor_sessions.csv, sessions.csv, meta.json}` | minutes (laptop); a synthetic cohort longer, it simulates the true models (`--jobs`) |
| `sc-consensus --cohort C --distribution D [--run-id ID\|latest] [--with-experiment]` | GS-UM + SBI-pooled-UM calls → one BE/SC call per animal; SBI-single-UM is listed beside them without a vote (`_be` / `_sc`: its mean held-out error per model, `_lower`: the model with the lower one); the summary gives every method's mean held-out error. `--with-experiment` (real cohorts) adds an Unclear row for each of the cohort's animals that is in the snapshot but has no results | the finals of one run | `model_identification/<cohort>/<ID>/consensus/<D>/{assignments.csv, summary.txt, meta.json}` | seconds |

Real cohorts: sessions come from the `model_id_<D>` preset (`config.yaml`: regular sessions only, the last 5 that pass
accuracy > 0.7 and ≥ 250 valid trials), read from the snapshot, with their aborted trials dropped (`filter_trials`;
the rig writes the previous trial's lick on an aborted row, so one left in would count as a response); an animal
with fewer than `MODEL_ID_MIN_SESSIONS` (4) is left out. Every runner writes `<run>/sessions/<D>.csv` listing each
animal's sessions (kept and dropped). Grid-search seeds: 16 for every cohort, so a synthetic validation run repeats
the real procedure; `--n-seeds N` changes it (pass it through `submit.sh`). Each repeat and seed keeps its per-fold
errors (`fold_errors`). The BE/SC call follows the
manuscript (see ARCHITECTURE.md): the consensus calls the model with more significant votes (at least one) and flags a
call made with a significant vote against it (`contested`); `--min-votes 2` is the stricter rule. With ground truth,
`sc-consensus` reports how many animals were called and how many of those were right.

## SBI validation (cluster, then laptop)

Thesis-standard checks of the SBI model identification, all in one run of a synthetic cohort shaped like the real
animals (`sc-make-synthetic-cohort --shape-from all-mice/<id> --accuracy-rule`: each synthetic animal copies a real
animal's session count and lengths, and a draw is kept only if every session passes the `model_id_<D>` accuracy
threshold; truths come from the prior in use). The order: `sc-smoke`, archive old networks, train, make the cohort, then the grid search (the long part; it does not
need the networks), SBI conditioning, `sc-consensus`, `sc-sbi-sbc`, `sc-sbi-check` (current and archived networks), and
finally `sc-validation-tables`. Notebook 91 reads `<run>/tables/` and `<run>/network_check/`. The real cohort gets a
fresh run with the same commands, so every thesis number comes from one code version.

`--fast` on `sc-grid-search` / `sc-sbi-condition` / `sc-sbi-train` / `sc-sbi-sbc` uses the tiny grid / few repeats / few simulations / few draws and
suffixes the run id with `_fast`. `--coarse` on `sc-grid-search` selects the coarse grid. `submit.sh` creates the
run id when none is given and prints it; Slurm logs go to `<run>/logs/`. `C` is a synthetic cohort
(`sc-make-synthetic-cohort`) or a cohort name from `config.yaml`; the kind is detected from the name.

## disRNN and the GRU (thesis analysis 5; cluster or laptop, in `sound_cat_disrnn`)

Two rounds and a choice between them, all in one run under `disrnn/<cohort>/<run_id>/<split>/` (`disrnn/sweep.py`
says what is trained on which sessions). Round 1 (`--round choose`) trains, for each fold, network (each mouse, and
all mice together), setting (each bottleneck strength, each GRU size) and copy, one network on the training
sessions without each mouse's latest one, and scores that held-back session at each step of the plan. `sc-disrnn-choose`
picks each network's strength or size by the one-standard-error rule, a disRNN at the end of training and a GRU at
its best step (`disrnn/choose.py`), and round 2 (`--round score`) trains only the chosen settings, on all the
training sessions, in every copy. The test sessions are touched by neither round; `sc-disrnn-score` scores the
round-2 networks on them, and `sc-disrnn-latents` reads the disRNNs' latents (`disrnn/latents.py`). Notebook 14
reads the tables: the latents on the all-mice network, mouse by mouse, the one-mouse disRNNs for fit only (agreed 6
December 2026 from the synthetic check's round 1), read as Miller et al. (2023) read theirs, by the bottlenecks'
sigmas and the update rules, across strengths, with no count across copies (from 9 December). The synthetic check (step 7) is the same
run on `synthetic_uniform_learning_k100_first20` (`sc-make-synthetic-cohort --subset-of`), with a noise-floor run of
that cohort and `--fits-run synthetic_uniform_learning_k100/<run id>`; notebook 15 reads it and sets the latents
against the true model (`disrnn/synthetic.py`).

From 15 December 2026 the GRU reads the sound beside its state, as the disRNN does (`disrnn/networks.py`): its memory
takes the previous trial (and the mouse), and a readout network the size of disRNN's choice network takes its state
and the current sound (and the mouse). The GRU of the runs before read every feature through its memory and the
choice through a linear readout of its state, so the sound reached the choice only through the recurrence; on the
synthetic mice it never beat even the history-free disRNN. The new GRU is trained in runs of its own (`--gru-only`,
round 1: no strengths; checkpoints `settings.GRU_STEPS`, from 250 steps, since the old GRU peaked at its first),
scored as any run, with the same `--floor-run` and `--fits-run` as the disRNN run, and the notebooks take its GRU in
place of the disRNN run's (`gru` and `check: gru` in `figures/runs.yaml`; `SC_NB_GRU_RUN` for notebooks 14 and
15; `disrnn.score.replace_kind`). `plan.json` and every task file record the GRU's readout (`gru_readout`, none in
the runs before: the linear one), so the earlier runs still load and score their own GRUs. `--learning-rate` (round 1, kept
in `plan.json`) sets Adam's rate after the warm-up, 5e-3 unless given: at that rate the GRUs of 8 and 16 units trained
unstably on the mice (16 December 2026), so the GRU-only runs after that give a lower one. Make the run id with
`sc-new-run --report disrnn --cohort C --label gru`, which moves `latest`: point it back at the disRNN run with
`mark_latest` (`data/paths.py`) for the notebooks that read `latest`.

`--disrnn-only` (round 1, from 24 December 2026) trains the disRNN without its GRUs, for a run whose figures take the
GRU from a GRU-only run; it goes with neither `--gru-only` nor `--gru-sizes`. The all-mice networks of the runs
before 24 December 2026 were trained with SS12, which `config.yaml` now leaves out (see Data): the thesis figures
read the runs trained again without it (`figures/runs.yaml`), and `figures/model_runs.py` warns when it reads a run
whose all-mice networks were trained with a mouse that is now left out.

| command | computes | inputs | writes | time |
|---|---|---|---|---|
| `sc-disrnn-train --cohort C --split session\|last --round choose [--run-id ID] [--jobs N] [--strengths …] [--gru-sizes …] [--copies N] [--steps …] [--all-mice-only] [--gru-only] [--disrnn-only] [--learning-rate R] [--fast]` / `submit.sh disrnn-train` | round 1; the first call fixes the settings in `plan.json` (defaults `settings.DISRNN_*`, `--fast` the `FAST_DISRNN_*` ones; `--all-mice-only` the all-mice network without the one-mouse ones, as on split 2, from 7 December 2026), and every later call of the run must give the same | the snapshot (or a synthetic cohort), sessions as the BE/SC fits select them | `<split>/plan.json`, `<split>/choose/<task>.npz` (held-back log-likelihood per trial and the parameters at each step; `sweep.load_choose`. Runs before 3 December 2026 kept no parameters) | per task, upper estimates at 10⁵ steps: about 1 h for a one-mouse network, 7 h for an all-mice one on the 19 mice; the GRUs less. On the 40 synthetic mice of the check, fold 1's all-mice disRNNs ran past the 12 h limit: `submit.sh ... --missing` carries them on from their last checkpoint. A resubmitted task starts again at its last checkpoint, so one whose last stretch (5 × 10⁴ steps) alone takes over 12 h never finishes that way (task 3161 of that run). In round 1 a task still unfinished after two limits is left out (`sc-disrnn-choose --skip`); in round 2, whose networks are the ones scored, submit it alone with a longer limit on `cpu`: `sbatch --array=ID --job-name=disrnn-train --time=2-00:00:00 -p cpu --output=RUN/logs/disrnn-train_%A_%a.out --error=RUN/logs/disrnn-train_%A_%a.err slurm/disrnn_train.sh --cohort C --split S --round score --run-id RUN_ID` from the repository. A stretch that diverges (NaN, in 21 of 3198 tasks of that run before the fix) is trained again with a fresh key, up to 3 times; `retried` in the task's `.npz` and `sc-disrnn-choose`'s count report it; a task that diverges in every attempt (2 of that run) fails, and `sc-disrnn-choose --skip` leaves it out. `--print-missing` only reads: an id with no round 1 is an error |
| `sc-disrnn-choose --cohort C --split S --run-id ID [--skip IDS]` | each network's strength (size): own, and one common to the one-mouse networks; a disRNN at the end of training, a GRU at its best step (until 6 December 2026 every network at its best step). `--skip` leaves out round-1 tasks that could not be trained to the end (diverged in every attempt, or unfinished after two 12 h limits), their settings averaged over the other copies (from 7 December 2026) | round 1 | `<split>/chosen.csv`, `<split>/curves.csv` (every task's mean held-back log-likelihood per trial at each step, for the sweep figure), `<split>/skipped.json` (the tasks left out, which `sc-disrnn-latents` leaves out too) | minutes at most |
| `sc-disrnn-train ... --round score --run-id ID [--jobs N]` / `submit.sh disrnn-train ... --round score` | round 2: each chosen setting on all the training sessions, up to its step | `chosen.csv`, `plan.json` | `<split>/score/<task>.npz` (the network's parameters; `sweep.load_scored`) | as round 1, per task: every disRNN now trains the whole 10⁵ steps, so the all-mice ones can pass the 12 h limit; `submit.sh ... --round score --missing` carries them on |
| `sc-disrnn-score --cohort C --split S --run-id ID [--floor-run ID] [--fits-run ID\|COHORT/ID] [--plays N] [--jobs N]` | every round-2 network on its fold's test sessions, mouse by mouse (`disrnn/score.py`): its update-matrix error, as BE and SC are scored (the network plays the mouse's test sessions itself, `--plays` times, default 16, as the noise floor's repeats), and its held-out likelihood (the probability it gave each of the mouse's choices, fed the mouse's history). Summary per mouse: the six networks (disRNN and GRU: own setting, common setting, all-mice network), the copies and folds averaged; no history's likelihood; with `--floor-run` the floor, no history's error, on a synthetic cohort the true model's, and each error over the floor, all on the networks' split (a floor run without that split stops it); with `--fits-run` BE and SC (grid search, pooled SBI), from a run of the cohort or, as `COHORT/ID`, of another cohort holding these animals (a synthetic subset's source), fitted on the networks' split (another split stops it). Both runs are read before any network is scored, and an empty grid-search or SBI folder stops it | round 2; a noise-floor run and a model-identification run (optional) | `<split>/{scores.csv, summary.csv, matrices.csv, after_errors.csv, matrices_post_error.csv, meta_summary.json}`; the after-errors check (from 9 December 2026), from the same plays and simulations: `after_errors.csv` per mouse, fold and model, the shift towards the previous choice after errors and after correct trials (`disrnn/score.py`, `towards_choice`), and `matrices_post_error.csv` the update matrices after errors (4 bins, columns under 20 pairs left out) with each column's pairs; neither is scored against a floor; `matrices.csv` holds the update matrices for the figures, per mouse, fold and model (the mouse's held-out one, each network's mean over its plays and copies, and with `--fits-run` BE's and SC's at their saved posterior median: all-session on the session split, so not held out; the sessions before the last on split 2, so held out) | upper estimate 30 s per network on one core on the cluster (the fast run's 81 networks took 445 s with `--jobs 4` there, about 20 s each; 2 s on the Mac), so up to 4 h for a full round 2 of up to 468 networks, about 1 h with `-c 8 --jobs 8`; with `--fits-run`, BE's and SC's matrices add a fixed cost, `--jobs` mice and models at a time (the 19 mice took 16 min one at a time on the cluster, so up to 5 min with `--jobs 4`; 40 mice about twice that); the after-errors check fits a second set of psychometrics on every play and simulation, so up to twice these |
| `sc-disrnn-latents --cohort C --split S --run-id ID [--below N] [--jobs N]` | the disRNNs' latents (`disrnn/latents.py`), read as Miller et al. (2023) read theirs: every bottleneck's sigma (round 1, each strength at the step `sc-disrnn-choose` takes it, and round 2); each latent open or not (sigma < 0.3, their Appendix B) and its signature (what passes that threshold into it, whether another latent feeds it, whether it reaches the choice), reported and, from 9 December 2026, no longer used to count latents across copies (an input at sigma 0.3-0.4 flips it); each round-2 network's bottleneck graph; for the open latents of round 2, and of round 1's all-mice networks at the chosen strength and the `--below` next weaker ones (default 2, the paper's reading of its rats across strengths), mouse by mouse, the update rule, timescale, choice rule and choice weight. Prints each open latent of the all-mice network with its sigma and its update-rule split (`latents.rule_split`: the change in one trial with the previous choice, category and outcome). The GRUs are not read | rounds 1 and 2, `chosen.csv` | `<split>/latents/{bottlenecks, latents, edges, readouts, rules, choice_rules}.csv`, `meta_latents.json` (a `held.csv` from before 9 December is removed) | upper estimate 10 s per network read on one core, plus a second per round-1 network: up to an hour for a full run on one core, less with `--jobs` |

A task runs on one CPU thread and saves a checkpoint at each of the plan's steps (`<split>/state/`); stopped, it
continues from there when run again, so `submit.sh disrnn-train ... --run-id ID --missing` resubmits stopped tasks
as for grid search. `--print-array` and `--print-missing` do not import JAX. Locally, `--jobs N` runs N tasks at a
time. A fast run: `RUN=$(sc-new-run --report disrnn --cohort C --fast)`, then the commands with `--run-id $RUN
--fast` (round 1).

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
