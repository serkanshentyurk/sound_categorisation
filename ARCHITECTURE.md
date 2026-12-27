# Architecture — sound_categorisation

## Two packages, one direction

```
sound_categorisation  (project)  ──imports──▶  behav_utils  (library)
```
The library never imports the project. Everything that names a distribution, a session type, a genotype,
a normative observer or a cohort lives in the project. Everything that could apply to any 2-AFC task lives
in the library. When in doubt: if a new function needs the word `masking` or `Hard-A`, it is project code.

## The project layer

The one description of the package, module by module (the README and the package docstring point here).

```
settings.py          constants: DISTRIBUTIONS, MODEL_TYPES, FIT_TARGETS, GS_*/SBI_*/SYNTH_*/SMOKE_* sizes,
                     expert-selection thresholds, BASE_SEED
errors.py            InputError: what a user can get wrong (a mistyped name, a missing file), answered in one line by
                     every command (one_line_errors); any other error is a fault in the code and keeps its traceback
data/
  cohort.py          load_experiment_any (snapshot or CSV), gather_genotypes, ensure_presets,
                     collect_sessions_ppc / collect_sessions_alm (the per-animal session sets a design compares),
                     AnimalRecord + load_animals (real or synthetic animals for model identification)
  snapshot.py        export/load the snapshot store; silent trials removed when loading; presets from config
  lab_csv.py         the lab's flat trial CSV (docs/lab_csv.md): the experiment written in it (export_lab_csv),
                     a file in it read back (load_lab_csv: behav_utils' table reader + config_lab_csv.yaml),
                     the check that a written file reads back the same, a store from a file
  stimuli.py         Hard-A / Hard-B densities, normative PSE at a given sigma, stimulus sampling
  paths.py           every path: on the cluster all under $BEHAV_DATA_DIR (Raw, Processed, Processed/results),
                     on a laptop <repo>/../../data and <repo>/results; run ids, latest, build_metadata;
                     raw_source (local folder or ssh), raw_mirror_dir, daily_tracker_dir
  stimulus_check.py  was each trial's sound sent? read from the rig's Bonsai logs (snapshot.py attaches it);
                     also a script on its own: the silent trials of one session folder
  raw_mirror.py      the daily tracker's copy of Trial_Summary and Session_Parameters only: from the local
                     folder or over ssh (find + tar), shown animals' whole history, timestamps kept
  synthetic.py       synthetic ExperimentData with the real designs' shape (the e2e tests' and the synthetic
                     runs' data)
behaviour/
  light_artefact.py  LightArtefact: light-on − light-off per light-carrying session set (ppc_opto, ppc_sham,
                     alm_uni, alm_bi) with the SDT view, P(B) per bin, the ppc_sham − alm site interaction
  contrasts.py       OptoContrasts = the contrasts of the opto design, as typed library results:
                       within         opto sessions:    laser-on − laser-off trials     (permutation p valid)
                       within_masking masking sessions: flagged − unflagged trials      (null control)
                       (for post_opto, the post-opto trials are left out of the reference)
                       between        opto sessions − masking sessions, all trials      (bootstrap only)
                       compensation   laser-off trials of opto sessions − unflagged trials of masking sessions
                                      (bootstrap only)
                       dod            within − within_masking (Interaction)
                       vs_ppc         ALM sessions − PPC opto sessions (ALM design)
                     STATS / STATS_RT / SENSITIVITY / BIAS: which statistics each design reports
                     Every contrast resamples with its own seed (SEED + SEED_OFFSET), so the two sides of dod
                     never draw the same sessions. equivalence_verdict reads an interval against a margin
                     set in advance (settings.EQUIVALENCE_MARGINS); the report writes equivalence.csv.
  adaptation.py      how fast the criterion follows the distribution, measured one way everywhere: the
                     criterion as the 50 % point with slope and lapses fixed at the fit of its phase
                     (pinned_pse with phase_shape / phase_shapes: a block, or the days of one distribution
                     and session type; Uniform takes the expert-Uniform fit; a fit at the ±1 edge is missing),
                     its curve in running 50-trial windows (criterion_curve), convergence from the criterion
                     before the switch (0) to the normative one (1), unclipped, and convergence_100_300 (the
                     result for days); switches combined weighted by span (pool_convergence);
                     block_convergence, a whole block's move as a share of the normative shift (the result
                     for blocks). compute_trajectory(animal, distributions) -> Trajectory: one row per
                     session in order (the battery); compute_switches / SwitchResult: every switch into a Hard
                     distribution, a block of days or one day of the alternation (hard_design decides;
                     the switch report); BiasRule, bias_sessions: the one bias check every report uses
  switches.py        every animal's switches and the switch tables (compute_switches_cohort, switch_tables;
                     t_interval, pooled_curve, block_table): what the switch report draws and the Hard
                     predictions are measured with
  daily_tracker.py   DailyTracker: per-day rows, condition summaries (pooled and mean, light separately),
                     flags, move-on marks; settings from config.yaml's custom.daily_tracker block
models/              BE (boundary-estimation) and SC (statistical-categorisation) generative models;
                     (simulate.py: as behav_utils models, BoundaryEstimation and StatisticalCategorisation;
                     priors.py: the prior variants manuscript / learning, docs/prior_variants.md;
                     illustrate.py: each model's state before and after one trial, for the model figure)
inference/           amortised SBI (types, simulator, representation, selection, amortised, training_sets:
                     a network's simulations saved beside it),
                     grid_search (CV over model parameters, held-out UM / conditional-psychometric MSE),
                     cv_utils (CV result schema), fold_utils (block-aware folds), consensus (GS + SBI votes),
                     tasks (TaskGrid: TRAIN_GRID, CONDITION_GRID, SBC_GRID, gs_grid), calibration (SBC),
                     network_check (saved networks against the current code), validation (thesis tables),
                     prior_range (each animal's statistics against the models' simulated range),
                     pretrained (the trained pooled networks on any animals: load, choose sessions, best
                     parameters, held-out errors and winner; sc-sbi-pretrained and notebook 01),
                     noise_floor (per animal, the held-out error two halves of its own data give, on the
                     splits the fits are scored on, and a no-history reference: the absolute-fit scale)
                     blocked_update (each animal's fitted models on its own opto sessions, learning blocked
                     on laser trials or not: the effect complete blocking would have on the trial after a laser
                     trial, read against the observed post-laser delta-of-deltas)
                     hard_predictions (each animal's fitted models run continuously from its fitted Uniform
                     sessions through its Hard sessions, measured by the switch report like the animal; scored
                     by percentile and CRPS)
disrnn/              disRNN and the GRU (analysis 5; training needs JAX, in sound_cat_disrnn): data (the fits'
                     sessions as plain arrays, the one module that reads behav_utils), networks, training,
                     sweep (which network on which sessions, where the results go), choose (strength or size
                     from round 1), score (beside BE and SC, and the after-errors check), latents (read as
                     Miller et al. 2023 read theirs), agent (a network playing sessions itself), synthetic
                     (the synthetic check)
features/            feature_diagnostics: which summary statistics carry BE/SC identity and parameters
reports/             compute.py  AnimalResult / GroupResult / Settings (no matplotlib)
                     tables.py   to_tables, group_tables, readout_arrays, write_result / read_result
                     figures.py  one function per page; pdf.py  per-animal and group PDFs
                     summary.py  the four-page summary; switches.py  the switch-adaptation report's pages and
                                 run (both designs; the tables come from behaviour/switches.py)
                     light_artefact.py  the light-artefact report (tables, per-animal + group PDFs, fold)
                     daily_tracker.py   the daily tracker's self-contained HTML page
                     readme.py   the generated results README
                     cli.py      `python -m sound_categorisation.reports` / `sc-reports`
plotting/            project plotters (CV, opto swarms, assignment, SBI diagnostics, daily tracker, noise floor,
                     blocked update, Hard predictions, disRNN, the models on one trial)
cli/                 entry points (pyproject [project.scripts]): sc-reports, sc-export-snapshot, sc-lab-csv, sc-update,
                     sc-fetch, sc-make-synthetic-cohort, sc-make-synthetic-run, sc-new-run, sc-smoke, sc-sbi-pretrained,
                     sc-sbi-train, sc-sbi-condition, sc-sbi-sbc, sc-sbi-check, sc-sbi-range, sc-grid-search, sc-consensus,
                     sc-validation-tables, sc-noise-floor, sc-blocked-update, sc-hard-predictions,
                     sc-feature-selection, sc-daily-tracker, sc-disrnn-train, sc-disrnn-choose,
                     sc-disrnn-score, sc-disrnn-latents (docs/runs.md says what each does and writes);
                     make_synthetic_run.py also writes the synthetic runs for the notebooks and CI
slurm/               env.sh (module, conda env, threads; sourced by every job and by load-env), the job
                     scripts, submit.sh (array size from inference/tasks.py)
notebooks/           the story, one notebook per chapter (notebooks/README.md); nb_setup.py
figures/             the thesis figures, one folder per figure: a script and a notebook of the same cells, the
                     run register runs.yaml, make.py (figures/README.md); data and PDFs stay out of git
tests/               unit/ (fast) · e2e/ (report pipeline on synthetic data, pinned reference) · fit/ (torch) ·
                     disrnn/ (JAX)
docs/                runs.md (every command and where it writes), results_guide.md, prior_variants.md
```

## Runs: one root, one layout, one id

```
<results root>/<report>/<cohort>/<run_id>/...      results_root(): <repo>/results, or $BEHAV_DATA_DIR/Processed/results on the cluster
<results root>/<report>/<cohort>/latest            symlink (+ latest.txt) to the newest run
```
`report` ∈ `paths.REPORTS` (`opto_contrasts`, `switch_adaptation`, `light_artefact`, `model_identification`,
`feature_selection`, `noise_floor`, `blocked_update`, `hard_predictions`, `disrnn`, `pretrained`); `run_id` = `YYYY-MM-DD_HHMM_<sha7>`,
`_fast` for reduced runs. Every producer calls `paths.start_run` and stamps run id, argv and git state into
its `meta.json`; every consumer (`sc-reports summary`, `sc-consensus`, the notebooks) resolves a run with
`paths.resolve_run(report, cohort, 'latest' | run_id)`. On the cluster the run id is created once by
`slurm/submit.sh` (`sc-new-run`) and shared by every array task, whose logs land in `<run>/logs/`.
`start_run` also writes `<run>/environment.txt` (every installed package and its version) when it creates a run. Given a
run id that is not there, it stops: only `sc-new-run` and a command without `--run-id` make a run.

## The report pipeline

```
snapshot ──▶ compute_animal ──▶ AnimalResult ──▶ to_tables ──▶ contrasts.csv, equivalence.csv, trajectory.csv, readouts.npz, meta.json
                    │                                              │
                    └──▶ animal_pdf                                └──▶ summary (reads tables only)
         compute_group  ──▶ GroupResult   ──▶ group_tables ──▶ group_rows.csv, group_tests.csv
```
Scripts compute deterministically from the snapshot and write tidy tables with metadata (snapshot,
config, settings, package versions, git SHA). Figures are drawn from results or tables, never computed
in place. Notebooks are meant to read a run's tables and narrate (notebook 10 computes point estimates, no resampling); a notebook that runs a bootstrap is
a smell. `tests/e2e/reference/e2e_contrasts.csv` pins every number the fast settings produce; a change
that moves a number fails `tests/e2e` until the reference is regenerated on purpose (`--regen-reference`).

Resampling units: within-session contrasts use the trial bootstrap and a permutation p (the laser was
randomised per trial); between-session contrasts use the session bootstrap and no p (session type was
assigned per session, and masking sessions were recorded after laser sessions — an order confound the
pages state). Genotype comparisons are rank tests on per-animal effects; with 4 vs 5 animals the floor is
p = 0.016, so per-animal consistency carries the argument.

## The model-identification chain

```
sc-sbi-train    TRAIN_GRID (4 tasks)    simulate BE/SC → save the training set → train one amortised network per (rep, model, distribution)
sc-sbi-condition      CONDITION_GRID (4)      condition each animal's expert data → posterior + held-out MSE
sc-grid-search       gs_grid(animals, seeds) grid search CV per (animal, model, seed) → partials → --gather
sc-consensus                            GS + SBI calls → assignments.csv, summary.txt
sc-sbi-sbc           SBC_GRID (8)            calibration per (rep at one session count, model)
sc-sbi-check                            saved networks vs current settings and code
sc-sbi-range [--prior]                  each animal's statistics against what BE and SC simulate under a
                                        prior variant → range/<D>/<prior>/, and the variants compared
sc-validation-tables                    a validation run → tables/ (notebook 91)
sc-smoke / sbatch slurm/smoke.sh        the whole chain, small, in a scratch folder, with checks
slurm/submit.sh {train|condition|sbc|check|gs}  derives --array from the grids
```
`load_animals(source)` in `data/cohort.py` gives the same `AnimalRecord` shape for real and synthetic animals,
so the runners are identical downstream; synthetic cohorts carry ground truth for validation.

By default 4 networks are trained: pooled and single, BE and SC, Uniform only (`SBI_TRAIN_REPS` /
`SBI_TRAIN_DISTRIBUTIONS` in `settings.py`; another one can be trained by name, e.g.
`sc-sbi-train --rep moments --distribution hard_a`). Pooled votes in the consensus with the grid search;
single is reported beside them (per-session fits, exploratory). All model fits share one prior variant,
`settings.SBI_PRIOR` (`models/priors.py`, `docs/prior_variants.md`): the networks, the grid search grid,
synthetic cohorts and calibration draws. A saved network records the variant and the accuracy rule it was
trained with, and is conditioned, calibrated and checked with those.

The BE/SC call of each method is copied from the manuscript's model selection: repeat the cross-validation
over seeds and call the model with the lower error if p < 0.05. The manuscript used an ANOVA over 64 seeds;
here it is a paired Wilcoxon (16 grid-search seeds, or 64 SBI repeats). The seeds change the simulation
noise, not the data split, so p covers that noise alone, and a call with p above 0.001 can change in a second run; the
synthetic validation run (notebook 91) gives the procedure's correct, wrong and no-call rates. The consensus calls the
model with more significant votes (at least one) and flags a call with a significant vote against it as contested.

## Design as executed (opto1 cohort)
Expert Uniform: a masking block then a laser block per animal, plus ALM (uni/bi) sessions. Hard phase:
six laser sessions alternating Hard-A/Hard-B daily, then six masking sessions with the same alternation.
Each Hard session is therefore one switch, and the trajectory is per session, not per block.

## Notebooks
`notebooks/README.md` lists them, what each reads and how to run them. Each says what produced its tables and
how to run that, reads the run `latest` points at (`notebooks/nb_setup.py: open_run`), and walks one animal
through the library pipeline before showing the cohort. CI executes `00`, `10` to `13`, `20` and `21` (`nbmake`)
against `sc-make-synthetic-run` output with `SC_NB_SYNTHETIC=1`, and the two in `dev/`, which need no data; `14` and
`15` need the disRNN environment and `90` and `91` the SBI runs, so CI does not run them.

The thesis figures are not notebooks of the story but `figures/` (figures/README.md): one folder per figure, its
script and notebook the same cells (jupytext), reading the runs `figures/runs.yaml` pins, writing the numbers it
draws to its `data/` and drawing from them only.

## Conventions
- Verbs: `load_`, `select_`, `filter_`, `compute_`, `plot_`; results are typed; plotters draw only.
- CSV/JSON on disk for anything a human or notebook reads; the snapshot is a behav_utils store (Parquet);
  pickle only for networks and model-identification results.
- A user's mistake raises `errors.InputError` with a message that says what to do, before a run is made; a new command's
  `main` gets `@one_line_errors`.
- British English; line length 110; `ruff` clean; CI runs `tests/unit`, `tests/e2e`, `tests/fit`, `tests/disrnn` and
  the notebooks on synthetic runs; the library's own CI runs in its repository.
- Tests live in `tests/{unit,e2e,fit}` and write only to `tmp_path`; validation runs (synthetic cohorts,
  recovery) are analyses and go through the same `sc-*` commands as real data.
