
# Changelog — sound_categorisation

## Unreleased

- **The thesis's final labels and captions (30 December 2026).** No number changes, and every figure draws from the
  `data/` that is there. Fig 4.2 calls the priors as the thesis does, first and final ranges (`LABELS`; the data and the
  package keep `manuscript` and `learning`). Tables 2.1 and 4.1 write the thesis's captions and row names. Fig 6.3 leaves
  out the sessions with laser on both sides of ALM, which its checks still print. The notes of the appendix's
  overfitting figure say what its x axis is. `checks/sbi_statistics_final_ranges.py` repeats the choice of the ten SBI
  statistics on the mice that the networks learned from. `sc-feature-selection` simulates others: always the first
  ranges, and BE and SC from their default state, on an axis from -1 to 1 and without burn-in, where BE is far more
  accurate (docs/runs.md). Only the choice of the statistics rests on it.
  docs/prior_variants.md now says how to read Fig 4.2 C's passing draws: the classifier learns from every draw and leans
  towards SC there. `checks/be_or_sc_equal_numbers.py` gives the shares for equally many of each: 99 % for both models
  under the first ranges, 85 % (BE) and 81 % (SC) under the final ones.
- **Fig 3.4 opens with one mouse's curves (28 December 2026).** No number changes. A new panel A draws an example mouse's
  choices and its psychometric curves on Uniform, Hard-A and Hard-B (`plotting.switches.plot_distribution_curves`); the
  old panels A-C are now B-D. The example is the unbiased mouse with the largest Hard-A less Hard-B midpoint, chosen by
  the code; `EXAMPLE` names another. The curves are the switch run's (`behaviour.switches.distribution_curves`); the
  binned choices, which the run does not keep, come from the snapshot (`distribution_points`), and the checks say
  whether they are the trials that were fitted. `adaptation.phase_sessions` holds the sessions of each pooled fit in one
  place. Old `data/` lacks the new tables: draw with `--rebuild`.
- **Fig 3.6 compares Hard-A with Hard-B days (28 December 2026).** The figure asks of the daily alternation what Fig 3.4
  asks of the blocks: A draws each mouse's midpoint day by day beside the ideal observer's, B the Hard-A less Hard-B
  midpoint per mouse for the blocks, the laser days and the masking days (`behaviour.switches.hard_days`,
  `day_differences`, `difference_tests`; `plotting.switches.plot_hard_days` replaces `plot_day_curves`). The convergence
  after each day's switch leaves the figure and stays in notebook 13, which now says why: mice that ignore the
  distribution do not get 0 on it, so it cannot show whether they followed. Old `data/` lacks the new tables: draw with
  `--rebuild`.
- **Fig 3.5 B draws one curve, and Fig 3.4 leaves each mouse out in turn (28 December 2026).** No number changes. Fig
  3.5 B keeps the convergence measured as in the lab manuscript's Fig 5C and loses the unclipped curve
  (`plot_block_convergence` replaces `plot_convergence_methods`); its checks print the mean for trials 1-100, 101-600
  and later. The caption note says what the limits 0 and 1 do to the height. Fig 3.4's checks print the paired Hard-A
  against Hard-B test again with each mouse left out. Both draw from the `data/` that is there.
- **An unknown run id is refused by every command (27 December 2026).** No number changes. `--run-id` with an id that is
  not there made a new run under the mistyped name when a command was started without `slurm/submit.sh`. Now
  `data.paths.start_run` stops and lists the runs that are there; only `sc-new-run` and a command without `--run-id` make
  a run.
- **SBI fits that repeat, and trials without an answer (27 December 2026).** No thesis number changes. `sc-sbi-condition`
  and `sc-sbi-sbc` seed their draws from the networks (`inference.selection.seeded_draws`), with the seeds of
  `sc-sbi-pretrained`: a fit run again gives the same numbers, and the two commands give the same ones on the same
  sessions. The runs before, the thesis's included, drew without a seed, so the same fit made again differs slightly from
  theirs. SBI's held-out simulations now skip the trials that the animal did not answer, as the grid search's do
  (`simulate_choices(no_response=)`); the thesis's mice have none.
- **Fig 3.5's drift interval is over the mice (27 December 2026).** The check it prints took its t interval over the
  blocks, up to three of one mouse, as if they were independent. Now a mouse's mean over its blocks is one value. The
  drawing is unchanged.
- **The project's own colours, and behav_utils v1.3.0 (27 December 2026).** No number and no colour changes. BE, SC and the
  two calls without a winner have their colours in `plotting/_style.py` (`MODEL_COLOURS`, `CALL_COLOURS`); behav_utils
  v1.3.0 marks its project-specific names as leaving in 2.0. `pyproject.toml` and both lock files install v1.3.0.
- **The disRNN lock file rebuilds (27 December 2026).** It named a package as conda does (`python-graphviz`) where pip
  installs it (`graphviz`), so `conda env create` stopped there. Both lock files were built from nothing and tested.
- **Code written twice, merged (27 December 2026).** No number changes: the choices, matrices and densities are the same to
  the last bit on 80 parameter sets. The grid search simulates through `simulate_choices`, as everything else does;
  `inference.types.as_model` replaces three copies; the consensus and the validation tables name the methods from one list
  (`consensus.method_label`); `data/stimuli.py` reads a distribution's name in one place; every module takes the path of
  `config.yaml` from `data.paths.DEFAULT_CONFIG`.
- **The two notebooks in `notebooks/dev` run again (27 December 2026).** They called behav_utils functions that no longer
  exist. Rewritten on today's, shorter, and with what they said about the models corrected: `gamma` is what SC keeps, so
  a lower value learns faster; BE's update matrix has vertical bands, SC's a horizontal stripe. CI runs both;
  `ipywidgets`, for the sliders, joins the `dev` extra.
- **Mistakes answered in one line, and `docs/runs.md` rewritten (27 December 2026).** No number changes. A mistyped cohort,
  run id or statistic, a missing file or an unset data folder gave a Python traceback in at least 13 of the 27 commands;
  now every command says in one line what is wrong and what to do (`errors.py`: `InputError`, `one_line_errors`), and any
  other error keeps its traceback. The cohort, the networks and the runs to read are checked before a run is made and
  before anything long starts, so a mistyped cohort leaves no empty run and `latest` stays. `sc-new-run` refuses a cohort that is
  neither in `config.yaml` nor synthetic, so it takes a few seconds; `sc-grid-search --gather` and `--print-missing` and
  `sc-disrnn-train --round score` refuse a run id that is not there, and so does `slurm/submit.sh`. `docs/runs.md` has one
  table of all the commands and a short section for each, in place of table rows of up to 2,600 characters.
  Notebooks 10, 11, 12, 20, 90, 91 and `dev/models_be_vs_sc` have an id on every cell, which a later Jupyter will ask for.
  START_HERE and DAILY_TRACKER say that nobody has tried the daily tracker on a rig PC. New `tests/unit/test_errors.py`.
- **Results out of the files, and a licence (26 December 2026).** No number changes. The repository is public and
  the results are not published yet, so everything found in the real mice is out of the documents, the
  notebooks' text, the figures' caption notes, the comments and this changelog, and `figures/talk/` is gone. It is in
  `RESULTS.md`, outside git (START_HERE.md, "Status"). Licence: Apache-2.0, as behav_utils (`LICENSE`). START_HERE says
  that the trained networks are in Serkan's own folder on ceph. A test keeps the outputs of `notebooks/` empty, as it did
  those of `figures/`.
- **The pretrained networks on any animals, in one line or in a notebook (26 December 2026).** No number changes.
  `sc-sbi-pretrained DATA --networks FOLDER` fits BE and SC to every animal of a lab-format CSV or a behav_utils store
  with the two trained pooled networks, and gives each animal's best parameters under both models, their held-out
  update-matrix errors beside the noise floor and the no-history reference, the winning model, which sessions were used
  and why the others were not, and a note where an animal lies outside what a network was trained on. An animal whose
  stimuli are on another scale than -1 to 1 is not fitted: the networks would answer without a warning. New
  `inference/pretrained.py` (`load_networks`, `load_data`, `fit_pretrained`), which runs the functions of
  `sc-sbi-condition` and `sc-consensus` on the sessions `model_id_uniform` selects, with the posterior draws seeded.
  `notebooks/01_pretrained_networks.ipynb` goes through the same steps for one animal, with figures.
  `data.cohort.model_id_sessions` and `session_preset` are taken out of the code that model identification runs.
- **behav_utils v1.2.1 (26 December 2026).** The library's code is that of v1.2.0, so no number changes. Its licence is
  now written in the form that setuptools goes on supporting after 18 February 2027; with v1.2.0, new installs of this
  project could have failed from then on. `pyproject.toml` and both lock files install v1.2.1.
- **The pretrained line says when a call is not firm (26 December 2026).** No number changes. `sc-sbi-pretrained` ran on
  the thesis's 18 mice beside the run their calls come from: the same sessions and trials, update-matrix errors within
  3 %, but a call with p above 0.001 can change, because the thesis's posterior draws were not seeded. The `note` now
  marks a call with p between 0.001 and 0.2, and an animal whose no-history reference neither model beats (weak updating:
  the right model fails this too in 14 of 108 simulated BE mice). START_HERE, ARCHITECTURE, LLM_CONTEXT, notebooks 01, 11 and 91 and
  `inference/consensus.py` no longer say that a significant call is stable under simulation noise. START_HERE has the time
  measured on the cluster. `tests/fit/test_pretrained.py` is renamed `test_pretrained_networks.py`: a second test file of
  the same name stopped a plain `pytest`.
- **The lab CSV read back selects the sessions the snapshot does (26 December 2026).** The file cannot say what kind of
  session a day was, so this project's washout days came back as 'regular' and a preset could take them for expert
  sessions. `load_lab_csv` now gives them their type back from `config.yaml`'s `session_types`. It also refuses a file
  whose dates Excel has rewritten: read as they stand, day and month could be swapped and the sessions' order wrong.
- **Documents brought up to date (26 December 2026).** START_HERE gains a table of what to open for what, a section on
  the pretrained networks, and a Status that has SS12 left out (18 mice) and disRNN done; LLM_CONTEXT's calls and open
  work likewise. START_HERE, LLM_CONTEXT, the results guide, the switch report's README and notebook 13 speak of a slow
  upward drift of the criterion as a possibility only, as the figure captions do since 23 December. SETUP's
  troubleshooting installs behav_utils v1.2.0, not v1.0.0. Fig 3.1's notes say 18 mice; `figures/README.md` lists the
  figures that the synthetic runs cannot build. `figures/make.py` shows a figure's warnings.
- **Figs 5.2 and 5.3 print split 2's numbers; no false warning (26 December 2026).** No number or figure changes.
  Fig 5.2's checks print both splits' median held-out likelihoods (`likelihoods_last.csv`; D still draws split 1),
  and Fig 5.3's test the mice's shift after errors against the models on split 2 too (`after_tests_last.csv`, not
  drawn): the text quotes both. `figures/model_runs.py` warned that a disRNN run's networks were trained with a mouse
  left out whenever its tables lost that mouse's rows, also the floor's and BE's and SC's rows of `summary.csv`, which
  come from the per-mouse runs it was scored with; it now looks only at the networks' own rows (`_network_rows`).
- **The thesis figures read the networks trained without SS12 (26 December 2026).** `figures/runs.yaml` names the
  all-mice disRNN runs `2026-12-24_1402_60caaf8_no-ss12` (split 1) and `2026-12-24_1402_60caaf8_no-ss12-split2`
  (split 2), trained on the 18 mice with `sc-disrnn-train --disrnn-only`, and the GRU-only runs
  `2026-12-24_1402_60caaf8_gru-no-ss12` and `2026-12-24_1402_60caaf8_gru-no-ss12-split2`, also on the 18 mice. Every
  setting is that of the runs they replace. Figs 4.5, 5.2 and 5.3 and Appendix sweep build from them. Table 2.1's caption gives `config.yaml`'s reason for each mouse it leaves out
  (SS12: no genotype recorded). Appendix overfitting's notes no longer say that it draws the GRU: its run's one-mouse
  GRUs are of the GRU's first design, and the GRU-only runs train the all-mice network alone; the figure is unchanged.
- **SS12 left out of every analysis (24 December 2026).** `config.yaml` names the animals left out
  (`custom.excluded_animals`, with the reason: SS12, no genotype recorded). `data.cohort.excluded_animals` and
  `without_excluded` drop them wherever an analysis takes a cohort's animals (`select_animals`,
  `cohort_experiment`, `sc-reports`, `sc-blocked-update`, `sc-hard-predictions`), and the log says who and why;
  `sc-lab-csv` (`keep_excluded=True`) and the daily tracker keep them. The thesis figures drop their rows from
  runs made before (`figures/common.drop_excluded`), stop at a run that pools its animals, and record the
  animals left out in `meta.json`; `figures/model_runs.py` warns when a disRNN or GRU run's all-mice networks
  were trained with one. Table 2.1 leaves SS12 out and says so in its caption; Appendix overfitting draws five
  mice, from the one-mouse networks of the split-1 run (`one_mouse` in `figures/runs.yaml`). New
  `sc-disrnn-train --disrnn-only` (`sweep.make_plan(disrnn_only=True)`): the disRNN without its GRUs, for the
  all-mice networks trained again on the 18 mice, whose figures take the GRU from GRU-only runs.
- **Figs 4.3 and 5.2: letters clear of the y labels (24 December 2026).** Fig 5.2's y labels go on two lines,
  and Fig 4.3's letters A-B move left of theirs; each label was taller than its panel and ran into the letter.
  Fig 4.3's bottom row is spaced so that C's legend no longer runs into D's ticks.
- **Fig 6.3 C's y label on two lines (24 December 2026).** On one line, 'Δ P(choice B), light-on − off' was
  longer than the panel is tall and ran into its letter (`plotting.opto.plot_bin_shift`). The figure's left margin
  grows from 0.09 to 0.105 so that it stays 149 mm wide.
- **The older thesis figures follow the manuscript's labels and colours (24 December 2026).** No number changes;
  the figures redraw from their data/ folders. A switch takes the colour of the distribution it goes into, as in
  Fig 1.1 (Hard-A red, Hard-B blue; `plotting.switches.DIRECTION_COLOURS`, Figs 3.5 A and 3.6 C), the two
  switches into Hard-B told apart by the line (`DIRECTION_LINES`: dashed from Uniform). Fig 3.1 A's curves are
  Uniform green, as Appendix F's. Choice axes read 'distance from boundary' and 'P(choice B)' (Fig 3.1 A, Fig 6.3
  C, Appendix conditional, Fig 5.3 G, the update matrices' colour bar), the model panels of Fig 4.1 C-D
  'stimulus', as the manuscript's Figs 1, 4 and S4.

- **Table 2.1, the mice per cohort and genotype (24 December 2026).** No number changes.
  `figures/chapter2/tab2_1` counts, for behaviour1 and opto1 and for HET and WT, the mice with data and the mice
  each analysis used: Fig 3.1's expert mice, the switch runs' mice (Figs 3.3-3.6), the laser-trial contrasts at
  PPC on Uniform and on Hard (Figs 6.1 and 6.5) and the blocked-update test (Fig 6.4). Its checks list every
  cell's mice and any mouse whose genotype in a run differs from the snapshot's. New `data.cohort.mouse_counts`.

- **Figs 1.1 and 2.1's coded panels and Appendix F (23 December 2026).** No number changes. Drawn in the lab
  manuscript's style and colours (its Fig 1 B-C; Uniform green, Hard-A red, Hard-B blue, now
  `plotting._style.MANUSCRIPT_COLOURS`). `figures/chapter1/fig1_1`: the three distributions as the rig draws them
  and the ideal observer's choice curves at σ = 0.2. `figures/chapter2/fig2_1`: the normative midpoint against
  perceptual noise, which levels off near ±0.10 from σ ≈ 0.4 (±0.078 at 0.2). Neither reads a run.
  `figures/appendix/figA_per_mouse` (Appendix F): a page of every expert mouse's binned choices with exact
  intervals and its psychometric fit, and a page of its update matrices after correct trials, from the snapshot as
  Figs 3.1-3.2. New `data.stimuli.compute_normative_choice` (the ideal observer's P(choose B): one criterion at the
  normative PSE, checked against the likelihood rule at small and large noise), `plotting/stimuli.py`
  (`plot_distribution`, `plot_choice_curves`, `plot_pse_by_noise`) and `plotting.behaviour.plot_mouse_curve`.

- **Chapter 6's figures (23 December 2026).** No number changes. `figures/chapter6/fig6_1` to `fig6_5` and
  `figures/appendix/figA_equivalence` (Appendix G) draw the opto chapter from three runs, now in `runs.yaml`: the
  opto-contrasts run of 19 November (expert Uniform laser-on − laser-off per mouse with the equivalence margins and
  the HET verdict counts; laser sessions − masking sessions; the Hard days; every mouse's verdicts), the
  light-artefact run of 19 November (criterion and d′ on every light-carrying session set, WT's P(B) shift per
  stimulus bin) and the blocked-update run of 1 December (the trial after a laser trial against complete blocking).
  `figures/opto_runs.py` reads those inputs. `plotting/opto.py` gains `plot_forest`, `plot_verdict_counts`,
  `plot_verdict_grid`, `plot_genotype_dots`, `plot_set_dots` and `plot_bin_shift` (with `animal_order`,
  `genotype_handles` and the palettes); `behaviour.contrasts.verdict_counts` counts the verdicts; and
  `reports.tables.read_tables` reads every per-animal table of a run as one frame, which the summary pages now use
  in place of their own reader. The light-artefact run's `site_dod` is masking sessions − ALM, so it cannot show
  whether an effect of the light needs laser light at PPC: Fig 6.3 sets the WT mice at PPC beside the WT mice at ALM
  and reads the comparison descriptively.

- **Fig 3.6 C without the drift label (23 December 2026).** No number changes. The label "(drift works against)"
  under Hard-A → Hard-B is gone, and the captions of Figs 3.4–3.6 no longer claim a slow upward drift; Fig 3.5's checks
  print the drift within the blocks.

- **Chapter 3's figures (23 December 2026).** No number changes. `figures/chapter3/fig3_1` to `fig3_6`: expert
  behaviour on Uniform and its trial history from the snapshot (notebook 10's mice and fits, with the midpoints'
  bootstrap intervals), and from the two `switch_adaptation` runs of 26 November (now in `runs.yaml`) the bias
  check, the blocks (PSE across phases, Hard-A − Hard-B against the normative difference, each switch's
  direction), inside the blocks (drift, convergence by the manuscript's clipped recipe beside the unclipped measure,
  overnight) and notebook 13's speed figure. `figures/behaviour_runs.py` reads those inputs. The new
  `plotting/behaviour.py` (`plot_curves`, `plot_midpoints`, `plot_dots`) and `plotting/switches.py`
  (`plot_bias_grid`, `plot_phase_pse`, `plot_paired_difference`, `plot_move_counts`, `plot_within_block`,
  `plot_convergence_methods`, `plot_day_curves`) draw them. The towards / none / away count of each blocked switch
  moves from notebook 12 into `behaviour.switches` (`switch_moves`, `move_counts`, `MOVE_TOL`), with "reverse"
  now called "away"; notebook 12 calls it.

- **Fig 4.4: the recovery panels' axes span the draws (23 December 2026).** No number changes. Each panel's axes
  run over its draws' true values and posterior medians (padded, within the prior) instead of the whole prior:
  BE's perceptual-noise draws stop well short of the prior's top, because the accuracy rule drops the noisier
  ones, and sat in one corner. The other panels' draws fill the prior, so they barely change.
- **Figs 4.2-4.4 (21 December 2026).** No number changes. `figures/chapter4/fig4_2` draws the range check (`sc-sbi-range`):
  each mouse against each prior and model (statistics outside the central 99 % of the simulations, none nearby),
  each statistic's mice outside, and how often a classifier tells each model's simulations apart, per prior;
  `prior_range.cover_table` and `outside_counts` make its tables from the range run's `summary.csv` and
  `animals.csv`, and the new `plotting/prior_range.py` draws them (`plot_range_cover`, `plot_outside_counts`,
  `plot_recognised`). `fig4_3` (the pooled network's calibration and coverage) and `fig4_4` (parameter recovery,
  the voters' and the consensus' confusion matrices) read the validation run's `tables/` with the existing
  plotters. `figures/model_runs.py` gains `validation_run` and `read_validation`; the figures print tables whole.
- **Figure layout fixes after the first real build (21 December 2026).** No number changes. Fig 4.6 fits the
  150 mm width (it came out at 152 mm: the daily panels' axis labels overhung the right edge) and leaves out the
  mice the bias check flags in every panel, the daily ones too (`KEEP_FLAGGED`, as before, puts them back);
  Fig 5.2 C's legend goes below the axes and the sweep appendix's above the panels (inside, they covered the
  points); Fig 5.3 A and E write the bottleneck columns' names upright (at 60 degrees they overlapped). Table 4.1
  is a table per split, `tab4_1.tex` and `tab4_1_split2.tex` (both in one, 38 rows, were taller than the page);
  `validation.calls_latex(label_header=None)` leaves out the splits' column for one table. The figures no longer
  log matplotlib's warning that `plt.show()` cannot show a figure under `make.py`.
- **The thesis figures get a folder of their own (20 December 2026).** No number changes. `figures/` holds one
  folder per figure (`figures/README.md`): its script and notebook, the same cells kept in step by jupytext (now in
  the `dev` extra), which build the numbers the figure draws into the folder's `data/` (with `meta.json`: the runs,
  the commit, the versions) only when they are missing or `REBUILD` is set, then draw from `data/` alone, at the
  150 mm text width of UCL's margins. `figures/runs.yaml` pins every run a figure reads (notebook 40's register);
  `figures/make.py` syncs the pairs, runs the figures headless, clears the notebooks' outputs and collects the PDFs
  for Overleaf. `data/`, PDFs, `.tex` tables and logs stay out of git. Notebook 40 is split into Figs 4.1 C–E, 4.5,
  Table 4.1, 5.2 (its 4.6), 5.3 (its 4.8) and four appendix figures, and removed; Fig 4.6 (the Hard phases predicted
  from the Uniform fits) is new, from notebook 11's panels. What notebook 40 computed itself moved into the package:
  `selection.model_matrix` (a model's update matrix at a fit, on fresh uniform sessions) and
  `animal_update_matrices` (`update_matrices` for each animal at its own fits), `cv_utils.fits_by_animal` and
  `median_fit`, `latents.orient_trace` and `n_open`. A unit test fails on a figure notebook with outputs or out of
  step with its script; CI lints `figures/`.
- **The sweep's learning rate is a setting of the run (16 December 2026).** `sc-disrnn-train --learning-rate`
  (round 1; kept in `plan.json`, which round 2 reads, so every later call of the run gives the same) sets Adam's rate
  after the warm-up; `sweep.make_plan(learning_rate=)`, `settings.DISRNN_LEARNING_RATE` (5e-3, the paper's) unless
  given. On the mice, the GRUs of 8 and 16 units trained unstably at 5e-3 (split 1: held-back fit below chance at
  the first checkpoint, then large swings between checkpoints), so the GRU-only runs are trained again at a lower
  rate. No number changes; runs before read their rate from their `plan.json` as before.
- **The GRU reads the sound beside its state (15 December 2026).** The GRU of analysis 5 read every feature through
  its memory and the choice through a linear readout of its state, so the current sound reached the choice only
  through the recurrence, where disRNN gives it to a choice network outside the memory; on the synthetic mice no GRU
  beat even the history-free disRNN, so it was no upper bound for history models. Now (`networks.Gru` with
  `choice` features, `make_gru(..., choice, memory)`) its memory takes the previous trial (and the mouse), and a
  readout network the size of disRNN's choice network (the library's `ResMLP`, 2 layers of 4 units) takes its state
  and the current sound (and the mouse). GRU sizes 1, 2, 4, 8, 16 (`DISRNN_GRU_SIZES`; 2-16 before).
  `sc-disrnn-train --gru-only` trains the GRU alone (round 1; no strengths, checkpoints `settings.GRU_STEPS` from 250
  steps), and `disrnn.score.replace_kind` puts such a run's GRU in place of a disRNN run's in its tables: notebook
  40's `GRU` and `CHECK_GRU_RUN` register, `SC_NB_GRU_RUN` for notebooks 14 and 15. `plan.json` and every task file
  record the GRU's readout (`gru_readout`; runs before have none and read as the linear one, which is kept), so
  earlier runs still load and score their own GRUs; round 1 of an earlier run cannot be reopened by this code (its
  plan differs). No disRNN number changes; the GRU's do once the new runs are scored.
- **The lab's flat trial CSV (15 December 2026).** `sc-lab-csv export` writes the mice as the lab shares trial data
  between projects: one row per trial, the 25 columns of the shared mouse file in its order, nothing added
  (`docs/lab_csv.md`). Light sessions are left out unless `--include-light`, since no column can mark them. The
  command reads the file back and checks it against the snapshot. `sc-lab-csv import` and `load_lab_csv` read any
  file in the format into an experiment or a snapshot store (`config_lab_csv.yaml`). `data/snapshot.py` gains
  `snapshot_metadata` and `break_history`, which `export_snapshot` and `apply_stimulus_check` now use; no number
  changes.
- **Silent trials for one session folder (15 December 2026).** No number changes. `data/stimulus_check.py`
  gains `find_silent_trials(session_folder, summary=, epochs=, events=)`: every trial of every run in the folder
  with `sound_sent` True / False / NA, from the same check the snapshot uses. Run as a script
  (`python stimulus_check.py <folder> [--summary/--epochs/--events prefix] [--out silent.csv]`) it prints each
  run's silent trials; a wrong prefix lists how the folder's CSV files are named. `check_stimulus_delivery`
  takes the log names' prefixes too (`epochs=`, `events=`; defaults unchanged). The file still needs only numpy
  and pandas; a test runs a copy of it on its own.
- **Chapter 3 group tests across distributions (15 December 2026).** New numbers; none changes. The manuscript's
  group tests, on one pooled fit per mouse and distribution read from the switch run's `psychometrics.csv` (the
  Uniform reference and the all-blocks Hard-A and Hard-B fits): `behaviour.switches.distribution_fits`,
  `normative_by_distribution` (from `pre_post.csv`), `friedman` (exact p up to 8 mice with 3 distributions, the
  chi-squared approximation beyond) and `distribution_tests`: Friedman across Uniform / Hard-A / Hard-B for PSE,
  sigma and both lapses (manuscript Fig. 1D), paired differences with 95 % t intervals for each pair (in place of
  the manuscript's unpaired Mann-Whitney), and the Hard-A − Hard-B PSE by paired t-test beside, and against, each
  mouse's normative difference (Fig. 5B). A PSE outside the stimulus range is left out, as for
  `block_convergence`. Notebook 12 §6 prints them for the clean block mice (and the PSE rows with the flagged mice
  included) in place of the median criterion per phase, which mixed single blocks with the pooled ones.
- **Small fixes from the code review (11 December 2026).** No chapter 3 or 4 number changes.
  - Light artefact: each bin's P(B) was drawn at an equal-width bin centre, but the bins hold equal numbers of
    trials, so in a Hard session the outer points sat at the wrong stimulus. `centre` is now the mean stimulus of the
    bin's trials: the points move sideways, their P(B) and intervals do not.
  - `plot_cv_comparison` no longer runs its own Wilcoxon test for an animal missing from `compare_models`'s table
    (it paired seeds by position, not by number); such an animal is drawn without a verdict.
  - `hard_predictions.totals` sums only the readouts that every model scored, so the BE and SC sums cover the same
    mice and switches. Totals change only where one model lacks a score that another has.
  - `sc-grid-search --gather` lists the seeds that stopped with an error (NaN in the results) instead of passing
    over them.
  - Network files and cross-validation results are written to a `.part` file and renamed into place, so a job
    killed mid-write leaves no truncated pickle.
  - The cluster is any machine with ceph mounted at `/ceph` (`SC_ON_CLUSTER=1` or `0` overrides). It was any host
    whose name contains `hpc`, `gpu`, `enc` or `sgw`, which takes a laptop named, say, Lawrence's MacBook for the
    cluster.
  - `select_animals` refuses a synthetic cohort named like a cohort in `config.yaml`, which would have replaced
    the real mice.
  - BE's and SC's `update_belief` (the public update, on a copy of the state) call the in-place rule that the
    simulations use, instead of repeating its arithmetic; a test checks the two agree. `run_burn_in`'s docstrings
    say that burn-in stimuli are uniform over the model's whole grid, not over -1 to 1.
  - `reports.switches` sets `biased_animal` with `isin`, not `map(...).fillna(False)` on an object column (deprecated
    in pandas 2.2); same values.
  - The consensus docstring says that no call can be contested with the two default voters.
- **Tidying from the code review (step 6).** No number changes. Imports that moved (update your own notebooks):
  - `SBI_STATS` is in `settings` (`from sound_categorisation.settings import SBI_STATS`); `inference/constants.py`
    is gone. `data.paths` imported it from `inference`, which ran against the layers.
  - The switch computation is in `behaviour/switches.py` (`compute_switches_cohort`, `switch_tables`,
    `SwitchesResult`, `t_interval`, `pooled_curve`, `block_table`; `_wide` is `wide_switches`), where
    `inference.hard_predictions` takes it from; `reports/switches.py` keeps the pages and `run_switches`.
  - `write_synthetic_runs` is in `cli/make_synthetic_run.py`, the command it serves; `data/synthetic.py` keeps
    `synthetic_experiment`.
  - `blocked_update.draw_seed` (was `_draw_seed`) is public, since `hard_predictions` uses it; `hard_predictions`
    builds `SwitchesResult` by keyword.
  - `disrnn.choose.likelihood_at_step` takes each setting's step with `chosen_step`, the rule `choose` uses, instead
    of a copy of it.
- **Deleted, with the tests that covered only them** (nothing else used them): `plotting/sbi_posterior.py`;
  `plot_um_comparison`, `plot_param_distributions` and `plot_recovery` (`plotting/cv.py`); `plot_assignment_strip`
  (`plotting/assignment.py`); `simulator.wrap_for_sbi`; the `ParamConfig` layer (`inference/types.py` keeps
  `ModelType`; the simulator takes the parameters' names and bounds from `models.priors`, as `ParamConfig` did);
  `get_choice_probability` in both model cores; `network_check.check_network`; the `compute_cv_dataframes` alias;
  `snapshot.changes_since_0_10`, the export's table of where behav_utils 1.0 could differ from 0.10, and its
  `changes_since_0_10` metadata key; `plot_param_stat_correlations`, `plot_um_scalar_correlation` and
  `plot_selection_curve` (`plotting/sbi_validation.py`; notebook 90 draws its own figures) and
  `feature_diagnostics.compute_param_stat_correlations`. The parked `stat_contributions` and
  `stat_parameter_sensitivity` stay, with their plotters.
- **Documentation.** The package's layout is described once, module by module, in `ARCHITECTURE.md` (now with
  `disrnn/` and `behaviour/switches.py`; the notebooks are listed in `notebooks/README.md`); `README.md`, the package
  docstring and `LLM_CONTEXT.md` point to it. `LLM_CONTEXT.md`'s open work is brought to 14 December. Docstrings no
  longer name modules and scripts that are gone (`analysis.consensus`, `utils.cv_utils`, `run_gs`, `run_sbi`,
  `train_sbi`, `compute_model_update_matrix`, `BEModel.compute_log_likelihood`); `amortised.py` says that missing
  statistics are filled with the training medians; the headers of `cv_utils` and `plotting/cv.py` say they serve
  grid search and SBI alike; `models/trace.py` has a module docstring and no garbled characters. Notes on what the
  code did before, and results, are out of the docstrings (the history is in this file); notes on how older runs are
  read stay. `SETUP.md` §1 points to the lock files.
- `raw_mirror` closes the ssh pipes of a copy (each copy left two file handles open), and `sbc_summary_table` no
  longer warns when a network's acceptance rates are all missing.
- **Names, options and metadata from the code review (step 7).** No number changes: the grid search gives the
  same errors and best fits as before (checked on a 120-point grid that varies every parameter, BE and SC, both
  splits).
  - `ParameterGrid` maps each parameter's name to its values, in theta order
    (`ParameterGrid({'sigma_percep': ..., 'A_repulsion': ..., 'eta_learning': ..., 'eta_relax': ...})`), in place
    of the `sigma_percep_values`, `A_repulsion_values`, `model_param1_values`/`_name` and `model_param2_values`/`_name`
    fields; `names`, `shape`, `n_combinations` and `points()` read it. `simulate_model_matrices` takes
    `params={name: value}` instead of four values and two names. A grid built by hand needs the new form.
  - One name for each option across the commands: `--jobs` and `--draws` (`sc-grid-search`, `sc-sbi-check`,
    `sc-sbi-range`, `sc-sbi-sbc`), as `sc-hard-predictions` and `sc-blocked-update` already had them; and
    `sc-validation-tables --earlier` / `--earlier-validation`, which say what they compare rather than a month. The
    old names (`--n-jobs`, `--n-draws`, `--october`, `--october-validation`) still work. `sc-validation-tables`
    labels the earlier run `earlier` in what it writes (`earlier_rule1` in `real_calls.csv`, run `earlier` in
    `real_votes.csv` and `call_summary_compare.csv`; was `october`); tables already written keep `october`.
  - One metadata helper: `paths.provenance()` (run id, command line, time, host, Python, library versions, git
    state) starts every `meta.json`; `build_metadata` adds the command and its arguments and the
    model-identification settings, the reports (`write_result`, the light-artefact report) their own settings. The
    reports' `meta.json` therefore has `timestamp_utc` (was `written_utc`) and the full `versions` (numpy, scipy,
    pandas, torch, sbi and joblib too; the git state is in `git_sha` and `git_dirty`, no longer inside `versions`).
    The grid search and the SBI conditioning record their command as `grid_search` and `sbi_condition` (were
    `run_gs.py` and `run_sbi`, scripts that are gone).
  - The commands that draw to files (`sc-reports`, `sc-feature-selection`, `sc-make-synthetic-run`) choose the Agg
    backend in their `main()`. `reports/cli.py`, `reports/light_artefact.py` and `cli/feature_selection.py` chose it
    when imported, and `run_switches` when called, which switched a notebook that imported them to Agg. The tests
    set Agg themselves (`tests/conftest.py`).
  - `hard_predictions.measure` calls its tables `tables` (was `T`).
  - Every draw-only plotter is now drawn by a test, from the tables its command writes where there is one:
    `plot_readout`, `plot_trajectory`, `plot_blocked_update`, `plot_towards_choice`, `plot_after_error_matrix`,
    the feature-selection figures, and `plotting.cv`'s model-identification figures (`plot_cv_comparison`,
    `plot_winner_summary`, `plot_confusion`, `plot_update_matrix`). The parked `plot_stat_contributions` and
    `plot_stat_sensitivity` are not. The check found that `plot_readout` and `plot_trajectory` filled empty text
    columns read from a CSV with `fillna('')` on a float column, which pandas 3 warns will raise; they, and
    `normalise_site`, which did the same, now map missing values to ''.

## 0.8.0 — 2026-12 (the thesis analyses)

- **Versions pinned, networks record what wrote them, `latest` moves only for a new run (11 December 2026).** sbi
  0.28.0 (5 December) removed `SNPE`, which training imports, so the unpinned `[fit]` extra broke every new install
  and CI's fit job from 6 December: `[fit]` pins `torch==2.14.1` and `sbi==0.26.1`, the versions of
  `environment.lock.yml`, and CI installs that torch. `AmortisedSBI.save` writes `written_with` into the network file
  (the git state and the library versions, torch and sbi included; file version 8), `load` warns when the file was
  written with another torch or sbi release, and `sc-sbi-check` lists both against the installed ones (a file from
  before this records none). `environment.disrnn.lock.yml` is the cluster's `sound_cat_disrnn` after analysis 5's
  final runs (SETUP.md §7). `paths.start_run` points `latest` at a run only when it creates it: reopening one (a
  Slurm array task, `--gather`, `--print-missing`, a later step of the same run) moved it, so the commands and
  notebooks that read `latest` then read that run. `paths._get_versions` is `paths.library_versions`. No result
  changes.
- **Bottleneck graphs: no link hidden under the boxes (11 December 2026).** `plotting.disrnn.plot_graph` stopped each
  link 14 pt from the centres of its two boxes, so in a narrow panel, as in the three graphs of Fig 4.8 E, a link
  between a wide box and a near one ran under the boxes and could not be seen. Each link now runs from the edge of one box to the edge of the other (the boxes
  are placed before the links are drawn), still under any other box it crosses. Only the drawing changes.
- **Chapter 4 figures: fixes after the first real run, and print size (11 December 2026).** Three errors in the first
  real run's figures, all in the drawing. Fig 4.8 B and E left out links that are partly open (sigma 0.3 to 0.9), so a
  latent fed only through one looked fed by nothing: `disrnn.latents.graph_edges(..., partly=)` now adds them, marked
  in a new `open` column, and `plotting.disrnn.plot_graph` draws them dotted (`edges.csv` is unchanged). Fig 4.8 E
  drew every round-1 strength; it now draws the chosen one and the two weaker ones (`latents.strengths_below`), as
  planned. The all-mice network's chosen strength was labelled 'chosen, own' (`plot_sweep`, `plot_open_counts`). Also:
  every figure is drawn at the text width (`WIDTH`, 6.3 in, in the first cell; they were 9 to 38 in wide) with 6-7 pt
  text; Fig 4.8 A and E draw only the open latents' rows (`plot_bottlenecks(open_only=True)`), every latent keeping
  its column; both panels of 4.6 put the mice in one order (`plot_noise_floor(order=, legend=)`); 4.8 D and F have one
  legend for all four sounds (`plot_update_rule(cmap=, legend=)`, `sound_handles`), in the manuscript's pink and
  green, so red no longer means both a B sound and an error; the call 'Split' is shown as 'Tied' in the figures and
  the table (`plotting._style.CALL_NAMES`, `calls_latex(call_names=)`), so that it does not read as split 1 or 2; the
  split-2 call matrices are lettered and saved as `fig4_5_split2` (was `fig4_5_AB_split2`); the table caption explains
  the dagger only where a call is contested; cells with no bottleneck are hatched, self-loops visible and latents
  named L0, L1, ... throughout. `sc-disrnn-latents` printed strengths below 0.0005 as 0 (rounded before formatting);
  it prints them in full. Nothing a run writes changes.
- **Chapter 4 figures: notebook 40 (10 December 2026).** `40_chapter4_figures` draws the chapter's figures as PDFs
  in `<results root>/figures/chapter4/` (`nb_setup.save_figure`), panel by panel as agreed on 10 December, from runs
  pinned in its first code cell, so a newer `latest` does not change them. Fig 4.1 C-E: BE and SC on one easy and
  one hard trial from the models' own update rules, as the manuscript's Fig 4A-B (`models.illustrate.trial_updates`,
  `plotting.models.plot_trial_update`), and their update matrices at the mice's median fits. Fig 4.5: the mice
  grouped by their call, their matrices above BE's and SC's, as its Fig S4A-B (`disrnn.score.group_matrix`); the
  share of mice per call on both splits with exact 95 % intervals, as its Fig 4E (`validation.call_shares`,
  `plotting.assignment.plot_call_shares`); each mouse's errors, p-values and calls as a LaTeX table
  (`validation.calls_latex`). Fig 4.6: error over the noise floor on both splits, the sweep, the likelihoods. Fig
  4.8: the all-mice network read as Miller et al. (2023) read theirs, with its latents over one session
  (`disrnn.latents.latent_trace`, `plotting.disrnn.plot_latent_session`). Appendix: the sweep, overfitting, the
  conditional psychometric curves as the manuscript's Fig S4C-D (`selection.update_matrices`,
  `plotting.cv.plot_conditional_curves`) and the fitted parameters as its Fig S4E (`cv_utils.posterior_medians`,
  `plotting.cv.plot_parameter`). Also `data.Sequences.session` (one session of a mouse; `synthetic.session_trace`
  now uses it) and, in `plotting._style`, `CALL_COLOURS` and `PARAM_LABELS` (the manuscript's parameter names).
  Fig 4.1 A-B are drawings, not in the notebook. The notebook computes three things itself, seeded: the models at
  the median fits (4.1), each mouse's fits on its own trials (the appendix's curves) and one session's latents; the
  rest it reads from the runs. Nothing a run writes changes; `cohort_matrix` now calls `group_matrix` (the same
  numbers). Not run by CI.

- **Notebook 10 on model identification's own mice, with intervals on the midpoints (10 December 2026).** Figs 3.1
  and 3.2. Notebook 10 took every animal with at least one `model_id_uniform` session; it now takes its animals and
  sessions from `cohort.select_animals` on the all-mice cohort (new `nb_setup.expert_animals`), so it leaves out
  animals with fewer than `MODEL_ID_MIN_SESSIONS` sessions as model identification does. Each animal's midpoint
  gains a 95 % interval from a trial bootstrap of its pooled sessions (1,000 resamples; 200 under
  `SC_NB_SYNTHETIC`), in the table and in a new section 3, which counts the animals whose interval lies above 0,
  below 0 or across it. The aborted-trial fix of 29 November did not change this notebook: its `filter_trials`
  call has always dropped aborts.
- **After errors: corrected texts (10 December 2026).** Text only: nothing computed changes. On the synthetic cohort
  each model's mice match their own model's plays. The texts had quoted where BE and SC sat over the priors, not at the
  mice's fits; notebooks 14 (sections 5 and 6) and 15 (section 7, What it settles), the `disrnn/score.py` docstring and
  LLM_CONTEXT now read the models at the fits. They also state what the number cannot say: a habit of
  repeating choices and a slowly drifting side bias give the same number. A lag analysis would separate them; it is
  not run for the thesis (agreed 10 December), so notebook 14 gives the agreed wording with that caveat.
- **The after-errors check, behav_utils 1.2.0 (9 December 2026).** Every scored update matrix is post-correct, where
  the previous choice is the previous category, so a trace of the choices and BE's learning predict a shift towards
  the same side there; after an error they part (a choice trace towards the side just chosen, BE's and SC's
  learning towards the true category). `sc-disrnn-score` now reads its plays (the networks'), its simulations (BE's
  and SC's, simulated once for both readouts) and the mice's own choices a second way, into two new files beside the old,
  which are unchanged: `after_errors.csv` (`score.towards_choice`: the post-error pairs split by the previous choice,
  a psychometric fitted to each half, P(B | previous B) - P(B | previous A) over the bin centres; > 0 towards the
  previous choice, < 0 after errors towards the previous category; after correct trials as a reference; a half needs
  20 pairs) and `matrices_post_error.csv` (4 bins; a column needs 20 pairs; shown, not scored). Read with
  `towards_by_mouse`, `towards_tests` (the mice against each model, paired Wilcoxon over the mice, behav_utils'
  `rank_test`) and `cohort_matrix` (the mean over the mice where at least half have the cell, behav_utils'
  `UpdateMatrix.average`); drawn with `plot_towards_choice` and `plot_after_error_matrix`; notebooks 14 (section 5)
  and 15 (section 7). Caveat in both: the mice are read against BE's and SC's plays, not against 0, since a slowly
  drifting criterion alone gives a number above 0 after errors, and the models' repulsion from the previous percept
  alone gives one below 0 after correct trials and above 0 after errors (where each model ends up depends on its
  parameters; corrected 10 December, above). Behind it: behav_utils 1.2.0's
  `trial_filter='post_error'`, the pin moved to v1.2.0 (pyproject and the lock file); `selection.choice_matrices`
  (the one call to `fit_update_matrix` that `empirical_target` and `target_from_choices` now share) and
  `selection.simulated_choices`; `score.fit_matrices` became `fit_readouts`, which returns both readouts. Every
  post-correct number is unchanged. `selection.py` is imported by the grid-search tasks: no cluster pull while one runs.
- **Three display fixes (9 December 2026).** `sc-disrnn-latents` prints the strengths unrounded (3e-4 printed as
  0.000); `latents.rule_split` gives NaN, not +-inf, for a latent with no range on a mouse's trials, and
  `_read_latent` no longer warns on an All-NaN median; notebook 15's across-strengths table (and 14's) is no longer cut
  at 60 rows, its update-rule labels are shorter, and a timescale from a retention r >= 0.95
  (`settings.DISRNN_SLOW_RETENTION`, `latents.slow`) is flagged as only "slow".

- **The latents read as Miller et al. (2023) read theirs (9 December 2026).** The paper reads its networks by eye
  (bottleneck heatmaps, graphs, update rules) and mentions its three copies' agreement only in passing; the signature
  count of 6 December was our own, and it failed on the synthetic check: every copy of the all-mice network there has
  one latent of the same make, but its previous-choice and outcome inputs sit at sigma 0.29-0.38, either side of the
  0.3 threshold, so its signature flipped between copies and nothing counted. `held_signatures`, `count_latents`, `held.csv` and `latents.csv`'s `counted`
  are gone (`sc-disrnn-latents` removes an old `held.csv`); the signature stays, reported. New in `disrnn.latents`:
  `input_table` (each open latent's own sigma and the sigma of each thing that can feed it, as numbers),
  `strengths_below` (the chosen strength and the next weaker ones, as the paper reads its rats across strengths),
  `orientation` and `orient` (each latent signed so that a higher value means more B choices; copies of one latent
  can come out mirrored), and `rule_split` (an update rule's mean change in one trial with the previous choice, the
  previous category and the outcome, over the latent's 10-90 % range: a trace of the choices has only the first, a
  trace of the category only the second). `sc-disrnn-latents` also draws the rules of round 1's all-mice networks at
  the chosen strength and `--below` (default 2) weaker ones, and prints each open latent's sigma and split.
  `plot_update_rule` draws the paper's format: the value after a trial against the value before, one panel per
  previous choice and outcome, a line per previous sound, the copies over each other; `plot_bottlenecks` writes the
  value of every cell below 0.9, so a partly open bottleneck shows. Notebooks 14 (section 3) and 15 (section 6) read
  the latents this way, the per-mouse timescales and choice weights per fold (fold 0 trains on the later sessions);
  notebook 15's band test becomes "closer than no history". Nothing the training imports changes.
- **Split 2: each animal's last session held out (7 December 2026).** One definition of the splits,
  `fold_utils.split_masks` (`SPLITS`: `session`, `last`), behind `selection.fold_sessions(..., split=)`, the grid
  search (`compute_grid_search_cv(..., split=)`) and the networks (`disrnn.data`'s own `split_folds` is gone).
  `sc-grid-search` and `sc-sbi-condition` take `--split session|last`; a run holds one split, recorded in
  `<run>/split.txt` (`paths.record_split`, `read_split`; runs before it read as `session`), and each result stamps
  it. With `last` the pooled network's saved posterior is conditioned on the sessions before the last, so BE's and
  SC's matrices in `sc-disrnn-score` are held out, and the single-session network is not run. `sc-noise-floor` has
  `last` as a third split, scored one way (four sessions against one is not symmetric: the synthetic true model shows
  where a correct model lands). `sc-disrnn-score --split last` reads the floor's `last` rows and stops on a fits run
  of another split. `sc-disrnn-train --all-mice-only` trains the all-mice network alone (`Plan.all_mice_only`, in
  `plan.json`), for split 2. `sc-smoke` runs conditioning and the tiny grid again with `--split last`, in a second
  run (`check_split_two`). The cluster pull waits until no disRNN array runs: `inference/selection.py` and
  `inference/grid_search.py` are imported by every disRNN training task.
- **`sc-disrnn-choose --skip` (7 December 2026).** Three of the synthetic check's 2172 round-1 disRNNs could not be
  trained to the end: tasks 2190 and 2539 (one-mouse networks at 10⁻⁴ and 3 × 10⁻⁵) diverged with their first key and
  all three fresh ones, and task 3161 (the all-mice network at 10⁻⁵, fold 1) was unfinished after two 12 h limits, its
  last stretch of 5 × 10⁴ steps alone taking longer. Such a task is now left out by name, and its setting averaged
  over its other copies (`choose.read_round(..., skip=)`, `curve_table(..., skip=)`); the list is saved as
  `skipped.json` (`write_skipped`, `read_skipped`), printed, and read by `sc-disrnn-latents`. A task listed that has
  its output, or a setting with every copy listed, is an error. In round 2 nothing is left out: docs/runs.md gives the
  `sbatch` line for a long limit.
- **disRNNs read at the end of training; latents from the all-mice network (6 December 2026).** The synthetic
  check's round 1: 873 of 2172 disRNN settings peaked in held-back likelihood at the first checkpoint (1,000 steps)
  and 93 % before 10⁵, before the penalty had closed their bottlenecks; the paper trains to a fixed length and
  chooses only the strength. `choose.chosen_step` now takes a disRNN at the end of training and a GRU at its best
  step (the best a history model fits); `choose`, `likelihood_at_step` (was `likelihood_at_best`),
  `sc-disrnn-latents`' round-1 reading and the figures follow it. A latent counts when every copy at the chosen
  strength has it (`held_signatures`: `held` is the `chosen` count; `lower` and `higher` stay, reported): the
  all-mice network's counts fall by about one latent per strength step, so requiring the neighbours would count only
  what the stronger one keeps (none at 10⁻³, where the network kept one). The one-mouse disRNNs overfitted at the weak strengths (0.04–0.12 held-back likelihood per trial lost
  between their peak and 10⁵) and closed every latent from 10⁻², while the all-mice network closed them one by one;
  notebooks 14 and 15 read the latents on the all-mice network, mouse by mouse, and keep the one-mouse disRNNs for
  fit, which now includes any loss from training past the peak. Round 2 trains every disRNN the whole 10⁵ steps.
- **disRNN training survives a diverging stretch (6 December 2026).** In the synthetic check's round 1, 21 of 3198
  tasks stopped with the library's `ValueError: NaN in params`, all disRNNs, across mice, folds and strengths
  (10⁻⁵ to 0.03), after 1 min to 3 h; a task restarted from its checkpoint would replay the same key and fail
  again. `training.train` now trains a diverging segment again from the checkpoint before it with a fresh key (the
  bottleneck noise is the only randomness), up to `RETRIES` (3) times, and records it (`TrainState.retried`, saved
  with the state and as `retried` in both rounds' task files; `sweep.retried` reads them; `sc-disrnn-choose` and
  `sc-disrnn-score` print the count). A segment that does not diverge keeps its first key, so every network that
  finished is unchanged. `sc-disrnn-train --print-missing` no longer creates a run or moves `latest`: it reads an
  existing run and stops if the id has no round 1 (a check with a stale `RUN` had made an empty run and pointed
  `latest` at it).
- **The synthetic check's reference for the latents (5 December 2026).** The Mac's fast run showed 40-step
  networks reaching a median best |r| of 0.66 with BE's log-odds (SC 0.34): BE's boundary moves a lot on every
  trial, so much of its log-odds is the previous trial, which any network's latents carry. `synthetic.last_trial_r`
  gives how far the previous trial alone reaches (the log-odds fitted on the previous sound, choice and outcome and
  their products); `tracking_table` has it as `r_last`, and notebook 15 plots each mouse's best |r| minus it.
  Notebooks 14 and 15 now carry cell ids (nbformat warned of their absence).
- **disRNN synthetic check (analysis 5, step 7; 4 December 2026).** Read as Miller et al. (2023) read their
  synthetic agents: fit and open bottlenecks against the strength (their Fig. A3) and the latents beside the
  generating model (their Figs 3-4), with no likelihood bound or decoding measure of our own.
  `sc-make-synthetic-cohort --subset-of C --n-per-model K` writes C's first K animals of each model as a cohort
  (ids, sessions, truths unchanged), so C's validation run covers them; `sc-disrnn-score --fits-run` takes
  `COHORT/ID` for another cohort's fits (its errors kept to the cohort's mice), and with `--floor-run` the summary
  has the true model's error on a synthetic cohort (`floor_view`: `true_model`). BE's and SC's matrices run
  `--jobs` at a time (16 min one at a time on the cluster for 19 mice). `BEModel`/`SCModel.simulate_session` take
  `forced_choices` (the model still draws, so the random stream is unchanged, then takes the given choice; SC
  updates the density of the category taken, BE's update does not read the choice); `models.simulate.
  boundary_log_odds` replays a model on a session with known choices and returns, before each trial, the log-odds
  of B at the category boundary, the percept noise averaged: defined whatever the state's shape, where a crossing
  of SC's densities need not be (narrow updates make them spiky). New `disrnn/synthetic.py`: `fit_gaps` (each
  strength against the best GRU), `true_log_odds` (that replay on a mouse's sessions, 16 plays), `tracking_table`
  (each open latent of each scored disRNN against it, Pearson r) and `session_trace`; `latents.open_counts` (open
  latents and open update bottlenecks per network); `plot_open_counts` replaces `plot_open_latents`, and
  `plot_by_strength`, `plot_by_model`, `plot_tracking` are new. `choose.likelihood_at_best` (moved from the plots).
  The chosen-strength line no longer sits on the frame at the grid's ends, and the noise-floor and likelihood
  legends are outside the axes. Notebook 15 reads the check (sound_cat_disrnn environment; not run by CI).
- **disRNN latents and figures (analysis 5, step 6; 3 December 2026).** Round 1 keeps each step's parameters in its
  task file (`sweep.load_choose`; runs from before have none, and `sc-disrnn-latents` says so). `sc-disrnn-choose`
  also writes `curves.csv` (every round-1 task's held-back likelihood at each step), and `sc-disrnn-score` also
  writes `matrices.csv` (per mouse, fold and model: the mouse's held-out update matrix, each network's mean over its
  plays and copies, and with `--fits-run` BE's and SC's at their all-session posterior median, not held out).
  New `sc-disrnn-latents` (`disrnn/latents.py`) writes `<split>/latents/`: every bottleneck's sigma; each latent open
  or not (sigma < 0.3, `settings.DISRNN_OPEN_SIGMA`) and its signature; which signatures hold in every copy at the
  chosen strength and the strengths next to it, and which scored latents count; each scored network's bottleneck
  graph; and for its open latents, mouse by mouse, the update rule, timescale, choice rule and choice weight. The
  rules run the trained network itself (one step; the choice network on its own), checked against the whole
  network in `tests/disrnn/test_latents.py`; the graph is the library's with the sound's direct path added.
  `plotting/disrnn.py` draws one panel each; `plot_noise_floor` takes `models=` and has styles for the networks.
  Notebook 14 reads the tables; like 91 it is not run by CI (the notebook job has no JAX). `docs/runs.md`: scoring
  takes about 20 s per network on the cluster (upper estimate 30 s), not the Mac's 2 s.
- **BE and SC results read without torch (2 December 2026).** `sc-disrnn-score --fits-run` stopped on the cluster
  with `No module named 'torch'`: every result's metadata stores the package versions, and `torch.__version__` is
  a str subclass defined in torch, which the disRNN environment does not have. `load_cv_results` now reads each
  result with `read_cv_result`, which puts a placeholder where a module is missing (the numbers are plain), and new
  metadata stores the versions as plain strings. `tests/unit/test_cv_utils.py` writes a result with a module that
  is gone when it is read.
- **LLM_CONTEXT.md and START_HERE.md after the abort fix (2 December 2026).** The calls, range check, noise floor,
  Hard predictions and silenced-trial memory are now those of the runs of 30 November and 1 December
  (`model_identification/all-mice/2026-11-30_1603_92f93bc` and the runs that read its fits). The commands' examples
  name that run instead of October's.
- **Commands exit 0 (1 December 2026).** `sc-hard-predictions`, `sc-blocked-update`, `sc-noise-floor` and
  `sc-disrnn-choose` returned their output folder from `main`, which the console script turns into exit status 1
  (`sys.exit(path)` prints the path and exits 1): a `&&` chain stopped after the first of them, as the
  analysis 3 and 4 reruns did on 1 December. `main` now returns nothing; `data/synthetic.py` and the tests of the
  noise floor, hard predictions and blocked update take the run from `latest_run`. `tests/unit/test_cli_exit.py`
  checks that no command's `main` returns anything but an exit status.
- **Notebook 91 without the October runs (1 December 2026).** The October networks are out of the thesis (28
  November), and the validation tables were rewritten with `--real all-mice/2026-11-30_1603_92f93bc` and no
  `--october`, so section 7 shows the run after the abort fix alone. Section 1 shows the check of the networks in
  use; the session checks of the October run and the run before the abort fix are no longer shown. The text no
  longer describes the October comparison.
- `docs/runs.md`: `sc-disrnn-score`'s time, measured on the fast run (about 2 s a network).
- **disRNN and GRU scoring (thesis analysis 5, step 5, 1 December 2026).** `sc-disrnn-score` scores every round-2
  network on its fold's test sessions, mouse by mouse (`disrnn/score.py`; `docs/runs.md`, "disRNN and the GRU"). The
  update-matrix error is BE and SC's: the network plays the mouse's test sessions itself (`disrnn/agent.py`: its own
  choices sampled, its feedback from the sessions' categories, as BE and SC play them), and each play's matrix goes
  through `selection.target_from_choices` and `matrix_error` against the mouse's held-out matrix, averaged over 16
  plays (`settings.DISRNN_PLAYS`), then the copies, then the folds (NaN if a fold has none, as a fit's). The
  held-out likelihood is the probability the network gave each choice the mouse made, fed the mouse's history; no
  history's is the psychometric of the fold's training sessions. `summary.csv` adds, per mouse, the floor and no
  history's error from a noise-floor run (session split) and BE and SC from a model-identification run (grid
  search, pooled SBI), and every error over the floor. `disrnn/data.py`'s sequences now carry each trial's category.
  Tests: `tests/disrnn/test_agent.py` (fed the mouse's choices, the agent gives the trained network's own
  probabilities), `tests/unit/test_disrnn_score.py` (BE's choices through the scoring give exactly the noise floor's
  true-model error; the summary), `tests/disrnn/test_sweep.py` through the command.
- **disRNN and GRU training and choosing (thesis analysis 5, step 4, 1 December 2026).** Two rounds and a choice
  between them (`docs/runs.md`, "disRNN and the GRU"). `disrnn/training.py` trains one network on plain arrays with
  the library's trainer: the library notebook's warm-up (no bottleneck noise or penalty, the learning rate ramped up
  from 0), then Adam at 5 × 10⁻³ on the whole training set, scoring held-back sessions (noiseless) at each of the
  plan's steps; a run stopped at a checkpoint continues from it exactly. `disrnn/sweep.py` sets the tasks
  (`inference.tasks.TaskGrid`): round 1, for each fold, network (each mouse, all mice), setting (each strength,
  each GRU size) and copy, a network trained without each mouse's latest training session and scored on it; round
  2, the chosen settings trained on all the training sessions to their chosen step, in every copy. The test
  sessions are touched by neither. `disrnn/choose.py` (tables only) picks each network's strength (size) and step:
  the copies averaged, each setting at its best step, then the strongest bottleneck (smallest GRU) within one
  standard error of the best, per network (`own`) and once for all one-mouse networks (`common`). Commands
  `sc-disrnn-train` (local `--jobs`, `--task-id`, `--print-array`, `--print-missing`, `--fast`) and
  `sc-disrnn-choose`; `slurm/disrnn_train.sh` (cpu and cpu_backfill, 12 h, one thread) and a `disrnn-train` stage
  in `slurm/submit.sh` with `--missing`. New report `disrnn` (`paths.REPORTS`); settings `DISRNN_*`. Tests:
  `tests/disrnn/test_training.py`, `tests/disrnn/test_sweep.py` (the sweep end to end on a tiny synthetic cohort),
  `tests/unit/test_disrnn_choose.py`.
- **disRNN and GRU networks (thesis analysis 5, step 3, 30 November 2026).** `sound_categorisation/disrnn/networks.py`
  holds the four networks, on plain arrays: `network_inputs` builds one layout for all of them (a real-trial marker,
  the subject index, then the features). The disRNNs are the library's (`HkDisentangledRNN`, `MultisubjectDisRnn`)
  with two changes, made by subclassing: the features given as `choice` (the current sound) go straight to the
  choice network beside the latents, and the bottleneck penalty is zeroed on padding, which the library sums over
  every step. They keep the library's parameter names, so its bottleneck tools read them, and `library_params` lets
  its update- and choice-rule plots run. Every bottleneck penalty weighs 1 under one strength (the trainer's
  `loss_param`), without L2, as in the paper; sizes from the plan (5 latents, update networks 3 × 5, choice network
  2 × 4, subject embedding 2). The GRUs are Haiku's GRU with a linear readout, the all-mice one with the subject as
  a one-hot input. Nothing in the module reads behav_utils or the project's data code (tested); `disrnn/data.py` is
  the adaptor from sessions. Tests: `tests/disrnn/test_networks.py`.
- **SBI conditioning also runs on cpu_backfill (30 November 2026).** `slurm/sbi_condition.sh` asks for
  `cpu,cpu_backfill` and 12 h, as `slurm/grid_search.sh` does, where it asked for `cpu` alone and a day: the cpu
  partition's nodes (enc1-node1–13) were unavailable and the conditioning waited on them (`ReqNodeNotAvail`).
  A task takes up to about 2 h for the real cohort and 10 h for the 100-animal validation cohort.
- **Model identification no longer gives the models aborted trials (29 November 2026).** Real cohort records
  (`cohort.select_animals`) now drop aborted trials with `filter_trials(trial_type='all', min_trials=0)`, as
  behav_utils' `pool_arrays` and `representation.to_stat_vector` require. Until now the records kept them: 3,839
  of 37,113 trials (10 %) in the all-mice model-identification sessions. The rig writes the previous trial's lick
  on an aborted row (3,834 of the 3,839 carry it), so those aborts counted as responses (a repeat of the previous
  choice) in the SBI observation (psychometric, lapse and history statistics, `n_valid_trials`) and in the animal's
  update matrices; and BE and SC chose and learned on every abort wherever a model was simulated on an animal's
  sessions (the grid-search fits, the held-out scoring of grid search and SBI through `selection.simulated_target`).
  These sessions have no no-response trials. Unchanged: session selection (its valid-trial counts already left
  aborts out), synthetic cohorts (no aborts), analysis 6 and the opto battery (already filtered). Everything that
  reads the real all-mice model-identification run is rerun: grid search, SBI conditioning (the posteriors),
  consensus, noise floor, range check, validation tables, and analyses 3 and 4, which draw from the posteriors.
- **disRNN trial sequences (thesis analysis 5, step 2, 29 November 2026).** `sound_categorisation/disrnn/data.py`
  turns the BE/SC fits' sessions into the networks' arrays, starting from behav_utils throughout: the sessions from
  `select_animals`, split by `selection.fold_sessions` (or the last session held out), aborts dropped by
  `filter_trials(trial_type='all')`, each session read as `TrialArrays` with behav_utils' previous-trial view. One
  row per trial: the current stimulus, then the previous trial's stimulus, choice (-1 A, +1 B) and outcome (-1 error,
  +1 correct), 0 where there is none; the target is the choice (0 A, 1 B), -1 after a no-response and on padding.
  `cohort_folds` gives each fold's four sets: `choose` and `held_back` (each mouse's latest training session) to
  choose the bottleneck strength, `train` and `test` for the scored networks. numpy only, so it runs in the main
  environment. Tests: `tests/unit/test_disrnn_data.py`. SETUP.md: on the cluster's login node, JAX runs on one core
  (`taskset -c 0`), since the node's thread cap otherwise aborts Python.
- **The disRNN environment (thesis analysis 5, step 1, 29 November 2026).** A `[disrnn]` extra pins
  `disentangled-rnns` 0.2.0, JAX 0.10.2 and Haiku 0.0.17 for a second conda environment, `sound_cat_disrnn`, with no
  torch (SETUP.md §1). `source slurm/env.sh disrnn`, or `load-env disrnn`, loads it on the cluster. `tests/disrnn`
  (marker `disrnn`) checks that the pinned versions are installed, that the scoring code imports without torch, and
  that a small disRNN and a GRU train on simulated BE sessions; it skips itself without JAX, and CI runs it in a job
  of its own. No analysis code yet; no number changes.
- **The direct model classifier is dropped (29 November 2026).** `LLM_CONTEXT.md`'s open work no longer lists it,
  and says the thesis claims follow what this cohort shows. Notebook 91 §1 lists every configuration difference
  expected of the October networks (prior and bounds, accuracy rule, sessions, trials, data-amount inputs,
  simulations); the network check of 28 November found these and no fingerprint flag.
- **The October validation comparison is dropped (28 November 2026).** Both October validation runs are empty, and
  the October networks were a first attempt that the thesis does not describe. Notebook 91 loses its October
  validation section, says why the single-session network has no vote (one pair per session, at most 5: the exact
  Wilcoxon's smallest p is 0.0625) and where the network checks are (`<run>/network_check/`). Notebook 11 gives the
  validation cohort's size, 100 + 100. `LLM_CONTEXT.md`: the comparison with the October run's calls corrected; the grid
  over the SBI prior listed among the departures from the manuscript.
  `--october-validation` stays: it compares any older validation run.
- **Notebook 91 reads each network's SBC at its own full data** (5 sessions for pooled, 1 for single): it assumed 5
  for every network and stopped at the single network, whose SBC is at one session. The CV-halves panel lists only
  the networks that have halves. Neither October validation run (`synthetic_uniform_k50/2026-11-10_0841_08dbd30`,
  `…_0842_08dbd30`) holds model-identification results, so `call_summary_compare.csv` has nothing to compare; the
  notebook says so.
- **Records for the thesis (26 November 2026).** No report number changes; no option or function is renamed.
  - `sc-validation-tables` with `--real` also writes `real_votes.csv`: one row per run, animal and method, with the
    model with the lower mean held-out error, its p-value, the call (p < 0.05) and each model's mean held-out error;
    with `--october`, the October run beside the current one. A new `--october-validation C/ID` writes
    `call_summary_compare.csv`, the call summary of the October networks' validation run beside this run's. The
    October runs are scored with today's two voters (grid search and the pooled network), the single and the
    moments network listed without a vote (`validation.LISTED_METHODS`), so the October consensus in these tables
    is not the one reported in October. `real_calls.csv` and the other tables are unchanged.
  - `sc-consensus --with-experiment` lists only the cohort's animals that are in the snapshot but have no results
    (`data.cohort.cohort_experiment`); it listed every animal in the snapshot.
  - Notebooks 11 and 91 read the validation cohort `synthetic_uniform_learning_k100` (`nb_setup.VALIDATION_COHORT`).
    Notebook 91: 100 + 100 synthetic mice; the single network beside the two voters, without a vote; the moments
    panel gone; the two new tables; the grid search's σ_percep range as it now is (0.05–0.50, the prior's).
  - `environment.lock.yml`: the cluster environment of the final runs (26 November 2026, at 2e52ece), edited so that
    it rebuilds on Linux x86-64 (its header and SETUP.md §7 say how).
  - `LLM_CONTEXT.md` brought up to the final runs; its line on which mice lack which sessions corrected from the
    snapshot (SS03 has no data, not SS12; SS20 has Uniform laser sessions).
- **Analysis 3: the model copies of real mice lost their switches.** A session loaded from files carries its
  distribution on every trial; a synthetic one carries it in its metadata. `with_choices` rebuilt the copy's
  trials with `session_from_arrays`, which keeps the label in the metadata only, so every copy of a real session
  read 'Unknown', found no switch and was never scored (the runs of 25 November 2026 wrote empty score tables).
  The copy now takes the session's per-trial distribution. A test builds sessions the loader's way, which the
  synthetic experiment does not.
- **Which fitted model predicts the Hard sessions?** (thesis analysis 3, agreed 20 November 2026).
  `sc-hard-predictions --fits all-mice/<run id> --cohort C` (`inference/hard_predictions.py`,
  `plotting/hard_predictions.py`): each animal runs from its fitted Uniform sessions (the fit run's
  `sessions/uniform.csv`) straight into its Hard sessions, from its first switch into Hard to its last Hard session;
  what lies between (SS08's and SS13's toggles, the opto mice's Uniform masking and laser sessions) is left out and
  listed in `sessions.csv`. For each model and draw of its posterior (default 200), a copy of the animal plays that
  span in one continuous run, carrying what it learnt from day to day; on laser trials it learns as on any other or
  not at all (`--laser-learning`, both by default where there are laser trials). The animal and every copy go
  through the switch report's own computation; which sessions enter is fixed to the animal's, and the Uniform
  reference is one fit on the fitted sessions for both, so observed values can differ a little from the switch
  report's. Scored by the observed value's percentile among the predictions and its CRPS, summed per model over the
  animals, the animals the bias check keeps and flags apart. Writes `hard_predictions/<cohort>/<run_id>/`;
  notebook 11 §6 draws it (the former §6 is now §7). The synthetic runs add a Hard-prediction run with prior draws
  in place of fits. `reports.switches.animal_switch_result` is one animal's part of `compute_switches_cohort`, with
  the bias check optional; the switch report's tables are unchanged.
- **Grid search: a 12-hour limit, and one command to resubmit unfinished tasks.** On the learning-prior grid a task
  took a median 1.4 h (BE) and 2.4 h (SC), 90 % of them under 4 and 5 h. The 6-hour limit stopped 9 of the 608
  all-mice tasks (SC fits of SS20, SS21 and SS23) and 56 of the first thousand synthetic ones, so
  `slurm/grid_search.sh` now asks for 12 h. `bash slurm/submit.sh grid-search ... --run-id ID --missing` resubmits
  the tasks of a run that left no partial (a time limit, a node failure). `sc-grid-search --print-missing` now prints
  them as SLURM ranges ('0-3,7', `tasks.slurm_array`), or 'none', so thousands of tasks stay a short `--array`.
- **Is a silenced trial remembered on the next one?** (thesis analysis 4, agreed 18 November 2026).
  `sc-blocked-update --fits all-mice/<run id>` (`inference/blocked_update.py`, `plotting/blocked_update.py`) runs
  each animal's fitted BE and SC models (the first 50 samples of the pooled network's saved posterior) on its own
  Uniform opto sessions twice, learning from every trial and not learning on laser trials
  (`laser_blocks_update`), with the same random numbers; blocked − normal on the post-laser contrast is the effect
  complete blocking would have on recency, win-stay and lose-shift. It is read against the animal's observed
  post-laser delta-of-deltas from the battery (opto − masking sessions) and the equivalence margins: too weak to
  test, not fully blocked, consistent with blocking, beyond blocking, unclear. Masking sessions are not simulated:
  nothing is silenced there, so the two runs would be the same and that term cancels. Writes
  `blocked_update/<cohort>/<run_id>/{predicted, summary, sessions}.csv`; notebook 20 §7 draws it. Both models for
  every mouse, since model identification is descriptive. The synthetic runs add the post-laser condition on Uniform
  (every statistic, with intervals) and a blocked-update run with prior draws in place of fits.
- `cv_utils.read_cv_result` reads a saved fit on a machine without torch (moved from `prior_range`, which uses it).
- Summary pages: the overall page's panel titles ran into each other (now two lines each, and the page title too);
  the session-order panel on the Uniform page said grey = masking, but grey is every Uniform session without the
  laser (regular, masking, washout) and coloured is the laser at PPC or ALM; the Hard pages' PSE axis said
  "all trials", which stopped being true when laser days moved to their laser-off trials. Labels only:
  `sc-reports summary` redraws them from the tables.
- Notebooks: `open_run` gave a `KeyError` instead of its message for a report it had no hint for, so notebook 11 §5
  stopped when the validation cohort had no noise-floor run; every report now has a hint.
- **`no_learning` renamed `no_history`** in `noise_floor.csv`, `noise_floor_sessions.csv`, `floor_ratios` and the plot: the
  reference's curve is fitted on choices the animal made while updating, so it carries the average of that updating;
  it lacks only the dependence on the previous trial, which is what the update matrix measures. Rerun
  `sc-noise-floor`.
- **Laser days in the trajectory on laser-off trials.** `compute_trajectory` measured every session on all trials,
  so a laser day's criterion and the shape of the laser days included the laser-on trials, while the switch
  report measures a laser day on its laser-off trials, as the docs said both did. On the opto cohort's battery
  (6fd4a93) the two reports agreed exactly on masking days and differed on laser days. One rule now (`adaptation.measured_trials`: laser-off trials on a laser day, all trials otherwise),
  the trajectory's default (`trials='auto'`) and the switch report's; the shapes of a laser phase are fitted on
  the same trials. The battery's trajectory pages need a rerun; its contrasts are untouched.
- **Noise floor for the held-out error** (thesis analysis 1, agreed 18 November 2026). `sc-noise-floor --cohort C`
  (`inference/noise_floor.py`, `plotting/noise_floor.py`) writes `noise_floor/<cohort>/<run_id>/`: per animal, the
  update-matrix error between the two halves the fits are scored on (sessions 1–3 against 4–5; each session's first
  half against its second for the single network), a no-history reference (the animal's psychometric fitted on
  one half and scored on the other like a fit, with no dependence on the previous trial) and, on a synthetic cohort, the true
  model scored the same way. A fit is scored on one simulation of itself, as noisy as the held-out half, so a
  correct model scores about the floor, not half of it as the plan had said: on 44 simulated mice (five sessions
  of 250–500 trials) the true model averaged 1.03 times the floor, 0.76–1.35 for 80 % of them; with its matrix
  averaged over simulations it would be 0.56. Within a session the no-history reference sits barely above the
  floor (about 1.05 times on four simulated mice), so half-sessions hardly separate any model from one without history.
  Notebook 11 §5 draws each model's held-out error over the floor. `inference/selection.py` now names the fits'
  splits and scoring for reuse (`fold_sessions`, `session_halves`, `empirical_target`, `target_from_choices`,
  `simulated_target`; conditioning unchanged), and `sc-make-synthetic-run` adds the synthetic floor run.

- **Each phase's own shape for the criterion; blocks judged by their whole-block fit** (agreed 18 November 2026).
  - The criterion is fitted with the slope and lapses of its phase, not the expert-Uniform ones: one 4-parameter
    fit on the phase's pooled trials (`phase_shape`), a phase being a block of days or, in the daily alternation,
    every day of one distribution and session type (`phase_shapes`; laser days on laser-off trials); the Uniform
    phase keeps the expert-Uniform fit, and the criterion before a switch takes the previous phase's shape. A mouse may
    change its lapses between phases, and one shape for every phase reads that as a criterion shift: in simulation (six
    seeds) the expert shape reads a Hard-A − Hard-B of −0.162 as −0.235; each phase's shape reads −0.148. The cost is
    precision: Hard stimuli sit near the boundary and pin the lapses down loosely, so a phase's shape carries its
    own error. In simulation of opto-like mice (lapses the same in every phase, 400 trials a day, 40 mice per
    case) neither rule is biased, and the per-mouse spread of `convergence_100_300` (robust SD) goes from 0.16 to
    0.19 on masking days at half-following, 0.09 to 0.13 at full following, 0.30 to 0.45 on laser days with no
    following. For days the two rules are close; for blocks the bias was the larger error. The shapes are
    in `trajectory.csv` (`shape_*`) and `switches.csv` (`pre_shape_*`, `shape_*`). The bias check keeps the
    expert-Uniform shape (a coarse |criterion| > 0.4 screen; the excluded mice do not move with the method).
  - Blocks: the result per mouse is `block_convergence` (`pre_post.csv`, `animals.csv`): the whole block's pooled
    PSE − the previous phase's, over the normative shift, from 4-parameter fits on thousands of trials; empty when
    either PSE lies outside ±1. The curve's `convergence_100_300` and `convergence_final` are no longer given per
    mouse for blocks (one switch per kind, and a span that can be small against the noise of a window); the curve stays
    as a description (the mean over mice, no interval). The blocked speed page shows `block_convergence` by direction,
    Hard-A → Hard-B being the switch that a slow upward drift would work against. `SwitchResult.normative_from`;
    `switches.block_table`; `meta.json` records `criterion_shape: phase`.
  - `compute_switch(shape=…)` is now `expert_shape=…` (the Uniform phase's shape); the switch report's
    `sessions.csv` drops `pse_fixed` (the bias check's column lives in `bias.csv`).
  - The blocked before/after page counts only the blocks whose PSEs lie inside ±1, as `block_convergence` does
    (the others drawn dotted and named), and puts each number on its own title line (they ran into each other).
    Blocks are unchanged by the shape (whole-block fits do not use it).
  - Notebook 13 (Fig 3.6) shows days by `convergence_100_300` and blocks by `block_convergence`; its curve panel
    shows the days alone (the blocked curve swings widely and hid them); notebook 21, START_HERE and the notebooks
    README reword the claim to match.
  - `reports/summary.py` skips header-only CSVs when gathering tables (pandas' FutureWarning on empty frames).

- **One adaptation measure for both Hard designs; the timescale analysis removed** (agreed 18 November 2026).
  `behaviour/adaptation.py` measures how fast the criterion follows the distribution one way for the switch
  report and the battery: the criterion is the 50 % point with slope and lapses fixed at the expert-Uniform fit
  (`pinned_pse`; a fit that ends at the ±1 edge of the stimulus range is missing), its curve in running 50-trial
  windows every 10 trials (`criterion_curve`), convergence from the criterion over the last 250 trials before the
  switch (0) to the normative one at the expert-Uniform sigma (1), unclipped, and one number per switch,
  `convergence_100_300` (windows centred on trials 100-300, inside the first day). A mouse's switches of one kind
  are combined weighted by |normative − before| (`pool_convergence`); in simulation the plain mean of the ratios
  read a half shift as 0.42 and no shift as −0.13, this gives 0.49 and 0.01.
  - Fixed: the switch report's shape-fixed methods (`pinned`, `pinned_running`) set the fitted location parameter
    of each window against a 50 % point before the switch; with unequal lapses no change then did not read as 0.
    Both sides are now 50 % points with one shape per animal (the expert-Uniform fit,
    no longer a 250-trial pre-switch fit, whose upper lapse reached its 0.5 bound in some mice).
  - Fixed: `toward_pre` (overnight) was signed by the end-of-session value it is measured from, so noise alone
    made it positive (+0.06 to +0.20 in simulation at these mice's noise).
    It is now signed by the direction of the switch, and pairs at the edge are missing. Notebook 12's overnight
    panel counted the sum of the values as a number of pairs; it counts pairs.
  - The switch report handles the daily alternation: `hard_design` per animal (median run of days on one
    distribution ≥ 3 → blocked); in the daily design each day of ≥ 100 trials is a switch, masking days kept, a
    laser day measured on laser-off trials (its own and the day before's); `switch_kind` = first / novel / return
    for blocks, first day / laser day / masking day / mixed day for days. New tables `animals.csv` (one number per
    animal and kind) and `bias.csv`; a speed page per design (the curve with 95 % t intervals over mice, the number
    per mouse, and for blocks where the Hard-A → Hard-B block ends, the switch a slow upward drift would work
    against). The manuscript recipe stays for comparison, with the normative criterion at the expert-Uniform sigma.
  - One bias check, `bias_sessions` (every Hard session on laser-off trials, `BiasRule`), used by the switch
    report and the battery (`compute_trajectory(bias=True)`, `Trajectory.bias`); each report used to apply the rule
    to its own sessions, and mice near its 50 % line came out differently.
  - Battery trajectory on the same measure: curves in 50-trial windows with the shape fixed (they were 100-trial
    free fits measured from the previous session's whole-session PSE); `baseline_pse` is the criterion over the
    previous session's last 250 trials; new columns `pse_pinned`, `pse_last250`, `convergence_100_300`, `span`;
    `convergence_final` is over the session's last 250 trials. The per-animal trajectory page shows
    `convergence_100_300`, summary row 6 the 50 % point.
  - Removed: `behaviour/timescale.py`, `plotting/timescale.py`, `reports/timescale.py`, `sc-reports timescale` and
    its tests (the session-level memory model could not pin the memory down). Notebook `13_timescale`
    is replaced by `13_adaptation_speed` (Fig 3.6 from one switch run per cohort). The synthetic switch run holds
    the blocked and the daily animals.
- **Training sets saved beside the networks** (agreed 17 November 2026). `sc-sbi-train` writes each network's
  simulations to `snpe_<rep>_<model>_<dist>_training.npz` (`inference/training_sets.py`: plain numpy, `theta` in
  the parameters' own units, `x` as simulated, and a JSON `meta` with the configuration, draws and passes) as soon
  as they are done, before the density estimator trains. Run again with the same settings, a task reads them back
  instead of simulating (`AmortisedSBI.train(training_set=...)`; the network records `training_set_reused`): the
  checkpoint training lacked. A set made with other settings (model, prior and its bounds, accuracy rule,
  schedule, N, T, burn-in, representation, statistics, design features, number kept, seed) is refused before
  anything is simulated; `--overwrite` simulates afresh and replaces it. A set that cannot be written is a
  warning, not a failure. The sets also give the model classifier the networks' own training distribution
  without simulating again. `sc-smoke` checks every set and retrains one network from its set. Archive a network
  with its set (`snpe_*`).
- **Training structure for the retrain** (agreed 16 November 2026). What changes for the networks:
  - *Prior:* every model fit uses one prior variant, `settings.SBI_PRIOR = 'learning'`: the networks, the grid
    search grid, synthetic cohorts, calibration draws. A network records its variant (`prior` in the file; a file
    without one is a `manuscript` network) and is conditioned, calibrated and checked on its own ranges.
  - *Flat space:* BE's two rates are log-uniform under `learning`. The density estimator is trained on their
    logarithms (`models/priors.py`: `to_flat` / `from_flat` / `flat_bounds`); samples and estimates come out in
    the parameters' own units. Calibration results and the recovery tables are in flat space (new `scale` column).
  - *Accuracy rule:* the pooled network trains only on simulations whose every session reaches the session
    filter's minimum accuracy (`accuracy_rule` in `SBI_REPRESENTATIONS`), as every selected real session does.
    Prior draws are simulated until `n_simulations` are kept (BE: about one in seven passes), a draw is given up
    at its first failing session, and calibration draws are filtered the same way. Why: under `manuscript` only
    about 4 % of BE's training simulations were where the animals are.
  - *Representations:* `SBI_TRAIN_REPS = ('pooled', 'single')`. Pooled: 2–5 sessions (was 2–6; no animal has 6)
    of 250–600 trials (was 250–500; two animals average more than 500 a session), 100,000 kept. Single: one
    session of 100–600 trials (its held-out test conditions on half-sessions), 200,000, no accuracy rule (for one
    session the rule is readable from the accuracy statistic, and half-sessions are not selected by it).
    Moments is no longer trained: its between-session variances rest on 2–5 sessions, and under `learning` it
    covered fewer animals than pooled.
  - *Consensus:* grid search and pooled SBI vote; the single-session network is listed beside them
    (`SBI-single-UM_be` / `_sc` / `_lower` / `_lower_pvalue`) without a vote, and the summary prints every
    method's mean held-out error. `sc-sbi-sbc` covers pooled at 5 / 3 / 2 sessions and single at 1 (8 tasks).
  - *Grid search:* the full grid spans the prior in use (`grid_from_prior`: same 8,000 points per model,
    log-spaced for BE's rates, `sigma_percep` to 0.5); `--grid manuscript` keeps the old grid.
  - *Training loop:* `AmortisedSBI.simulate_training_set` draws and simulates in rounds with one thread per
    worker (the job's thread count used to reach every worker), shuts the worker pool down before the density
    estimator trains, and the log gives draws, passed, kept and the simulation and training times separately.
    The training set does not depend on the number of workers.
- `slurm/sbi_train.sh`: time limit 4 days (was 2; the partition allows 10). The pooled BE network's upper
  estimate is 30 h.
- **`sc-smoke` / `sbatch slurm/smoke.sh`** (`cli/smoke.py`): the whole chain, small, in a scratch folder (its own
  data and results roots), with a check after each stage; ends with `SMOKE PASSED` or the failed check. For use
  after a change to the fitting code and before submitting real jobs.
- `sc-make-synthetic-cohort`: truths come from the prior in use (`--prior` names another), recorded in
  `generation`; the candidate limit per animal under the accuracy rule went from 50 to 1,000 (BE passes rarely).
- `sc-sbi-range`: the default prior is the one in use; acceptance rates are read only from posteriors of networks
  trained on the prior being shown.
- `preset_min_accuracy` moved to `data/cohort.py`; `accuracy_rule(rep, distribution)` is in
  `inference/simulator.py`.
- **Prior variants** (`models/priors.py`, `docs/prior_variants.md`): `manuscript` (the ranges the first networks
  were trained on) and `learning` (the same four parameters with wider learning ranges: BE `eta_learning` 0.005
  to 0.9 and `eta_relax` 0.001 to 0.4, drawn uniformly in the logarithm; SC `gamma` 0.30 to 0.999). The wider
  ranges come from a scan of the simulator, recorded in the doc.
  Why: under the trained ranges `sc-sbi-range` found expert mice that neither model covers (Uniform, pooled).
- **`sc-sbi-range --prior {manuscript,learning,all}`**: the range tables under a prior variant, written to
  `<run>/range/<D>/<prior>/` (a table made before the variants is in `<run>/range/<D>/`: move it into
  `manuscript/`). New per prior: `recognised.csv`, the share of each model's draws that a classifier trained on
  other draws of both models calls that model (every draw; draws passing the accuracy rule). `comparison.csv`
  and `comparison_animals.csv` beside the variants put them side by side: how many animals each prior covers
  per model, how well each model's draws are recognised, and which models cover each animal.
  When added (Uniform, pooled; `learning` from 1,000 draws per model, `manuscript` from 2,000), `learning` covered
  more of the expert mice under both models; BE's passing draws were recognised 0.92 under `manuscript` and 0.59 under
  `learning`: where the animals are, a slowly learning BE and SC give the same statistics.
- **Tried and removed: a side bias and a lapse** shared by both models
  (`P(B) = (1 - lapse) * P_model(B at s_hat - bias) + lapse / 2`), with the prior variants `nuisance` and `wide`.
  They did not bring more animals inside the models, and the lapse cost BE accuracy it cannot spare.
  `docs/prior_variants.md` keeps a table. The models are unchanged from before; `tests/unit/test_models.py` now pins their choices.
- **`sc-sbi-range`** (`inference/prior_range.py`, `cli/sbi_range.py`): where each animal's statistics fall in
  what BE and SC simulate at the training configuration. Per representation and model it draws parameters from
  the prior (2,000 by default), simulates them exactly as the training simulator does (a test keeps the two
  equal), and writes `<run>/range/<D>/<prior>/`: `simulated.csv` (quantiles per feature), `animals.csv` (each animal's
  value, its percentile, outside the central 99 % or not) and `summary.csv` (features outside, the worst one,
  `nearest_percentile`, and the saved posterior's acceptance rate when the run has it). Two reference sets: every
  prior draw, and the draws whose every session reaches the session filter's minimum accuracy. No torch and no
  network needed: results saved on the cluster are read on a machine without torch (their torch objects are
  skipped; the acceptance rate is a plain number).
  Why: on Uniform, about 4 % of BE prior draws reach a pooled accuracy above 0.70 and none above 0.80 (150
  draws), while the animals are selected at accuracy above 0.70; the table shows, per animal, whether the
  networks were trained near it.
- **Equivalence in the pipeline**: `sc-reports opto-contrasts` writes `equivalence.csv` per animal: the `within`
  contrast (trials unit) against margins set in advance (`settings.EQUIVALENCE_MARGINS`, recorded in `meta.json`
  under `settings.margins`), with the verdict within margin / effect / unclear
  (`behaviour.contrasts.equivalence_verdict`). Notebook 20 §4b reads the table (`nb_setup.load_equivalence`)
  where it used to compute the verdicts itself. The margins and the rule are unchanged; a run made before this
  has no table, and the notebook says so.
- **Every run records its environment**: `paths.start_run` writes `<run>/environment.txt`, each installed package
  with its version, when it creates a run. SETUP §7 says how to commit the cluster environment for final runs.
- **CI runs the SBI tests**: a second job installs CPU-only torch and sbi and runs `tests/fit`, which the first
  job could only skip. `features/feature_diagnostics.py` gets a small test (`tests/unit/test_feature_diagnostics.py`).
- **Session intervals described as rough**: the generated results README and `behaviour/contrasts.py` no longer
  call the session-unit interval the honest one. It is the right unit for anything that varies by session, but
  with three to six sessions per set an interval meant to cover 95 % covers roughly 80 to 90 % (simulated with
  no true difference: the interval excluded zero in 18 % of runs at three sessions per set, 10 % at six, 8 % at
  ten). No number changes.

- **behav_utils 1.1.0** (pyproject: `behav_utils[store] @ …@v1.1.0`). One change moves numbers: the session
  bootstrap now draws the sessions two phases share once for both, so a contrast within the same sessions is
  paired.
  - `within` and `within_masking` (laser-on − laser-off in the same sessions) and the light-artefact contrasts:
    the session-unit interval is narrower, because session-to-session variation common to both trial sets now
    cancels. `dod` and the site interaction are differences of those, so their session-unit intervals narrow too.
  - `between`, `compensation` and `vs_ppc` compare different sessions: still drawn separately, from a different
    random stream, so their session-unit intervals move by resampling noise only.
  - Trial-unit intervals, permutation p-values and every observed value are unchanged.
  - From fewer than about ten sessions a session-unit interval is too narrow (behav_utils docs, *Resampling
    units*); the session sets here are small (the Hard phase has three sessions per distribution and session
    type), so read those intervals as rough.
  - `tests/e2e/reference/e2e_contrasts.csv` regenerated: its ten session-unit rows changed, the ten trial-unit
    rows did not. Runs made before this have the old session-unit intervals; rerun `sc-reports battery` for
    current ones.
  - behav_utils 1.1.0 needs pandas 2.1 or later and numpy 1.24.1 or later.

- **Every contrast resamples with its own seed** (`behaviour/contrasts.py`: `SEED` + `SEED_OFFSET`; the
  light-artefact sets: `CONTRAST_SEED` + the set's position). Until now `within` and `within_masking` used the
  same seed, so when the laser and masking sets had the same number of sessions (three and three on each Hard
  distribution) every draw took the same session positions in both, and `dod` paired the k-th laser session with
  the k-th masking session. The light-artefact site interaction (`ppc_sham − alm`) had the same coupling.
  - `within` and the first light-artefact set (`ppc_opto`) keep their seed and their numbers. `within_masking`,
    `between`, `compensation`, `vs_ppc` and the other light-artefact sets get new seeds: their intervals and p-values
    move by resampling noise, and `dod` and the site interaction move with them. Observed values do not change.
  - `ppc_contrasts` and `alm_contrasts` take `seed=`.
  - The e2e reference is regenerated for this too.

- **Docs for behav_utils 1.0**: SETUP (the `store` extra, and troubleshooting for what the move ran into:
  an environment without 1.0, `python` resolving to the shared miniconda, a session filed under the wrong
  animal, a drained `cpu` partition, `sbatch --wrap` running `sh`), START_HERE (strict loading; the rig's
  `Correct` in the early stages), LLM_CONTEXT (1.0's traps: public imports, session ids and trial keys, the
  task's score, the store, the BE/SC models' draws), DAILY_TRACKER, README, runs.md.

- **BE and SC as behav_utils models** (`models/simulate.py`): `BoundaryEstimation` and
  `StatisticalCategorisation` subclass `behav_utils.models.Model`, so behav_utils' `simulate`,
  `simulate_responses` and synthetic generators run them; `make_model('be' | 'sc' | ModelType, params)` builds
  one. They stay in this project (behav_utils is model-agnostic) and wrap the unchanged cores. A run draws one
  seed from its rng and is then `simulate_choices` with it, so every simulation is what it was: the same SBI
  training sets, synthetic cohorts and calibration runs, and the trained networks stay valid (checked value
  for value; tests pin it).
  `laser_blocks_update=True` stops learning on laser trials (off by default: the laser is ignored, as before).
  - `inference.simulator.simulate_sessions` runs each session through behav_utils' `simulate` on a `Design`.
  - `data.stimuli.RigDistribution('Uniform' | 'Hard-A' | 'Hard-B')`: the rig's distributions as a behav_utils
    `StimulusDistribution`, for `make_design` and the synthetic generators.
  - The cores' `make_simulator`, written for 0.10's `generate_synthetic_animal(simulator=...)`, is gone.
- **The snapshot is a behav_utils store** (format 4): `<data root>/behaviour/snapshots/sound_cat_store/`, a folder
  of Parquet tables and JSON, written by `sc-export-snapshot` and copied by `sc-fetch snapshot`. Pickles
  (formats 2 and 3) are refused: export again on the cluster.
  - The store keeps every loaded trial with its stimulus check (`trials.extra['stimulus_check']`), and
    `load_snapshot` removes the trials whose sound was never sent. Removal waits until loading because a store
    rebuilds the lag-1 view from the trials it holds: removed at export, the trial after a silent one would get
    the trial before it as its predecessor instead of no history. A loaded store gives the same trials and history
    as the CSV path (`load_experiment_any` without a snapshot); a test checks this.
  - `snapshot.attach_stimulus_check` / `apply_stimulus_check` split what `remove_silent_trials` does (it still does
    both, for the CSV path); `read_snapshot_metadata` reads what the export recorded without loading trials.
  - The export prints, and records as `changes_since_0_10`, where behav_utils 1.0 can give another number than
    0.10 did on these data: sessions found but not loaded, trials on the boundary or with a NaN stimulus, trials
    after one without a score, and trials whose recorded Correct disagrees with the task's score.
- **behav_utils 1.0** (pyproject: `behav_utils[store] @ …@v1.0.0`, Python ≥ 3.11; CI on 3.11 and 3.12).
  - `config.yaml`: `reader:` (csv_folders) replaces `file_structure:` (`animal_pattern`, `session_pattern`,
    `date_format` gone; `merge_files` and `min_trials_per_file` now written out); `task.b_side: positive` replaces
    `category_rule`, and `inputs`, `outputs`, `n_categories` are gone; the tracker's settings moved to
    `custom.daily_tracker` (1.0 refuses unknown top-level keys).
  - Every import from a behav_utils module path now comes from the public sub-package (`behav_utils.data`,
    `.stats`, `.readouts`, …). Names 1.0 removed or made private are replaced: `contrast_key` (a local helper, same
    keys), `parse_date_from_path` (`raw_mirror.folder_date`), `sample_stimuli` (`data.stimuli.sample_distribution`),
    `list_producers` (`features.feature_diagnostics.list_producers`, built from the public tuples; the same 26
    producers), `get_preset` (`preset_from_spec` on the config's preset).
  - Update matrices take the task's score: `fit_update_matrix(..., correct=)` gets `pool_arrays`' `correct` for
    data and `grid_search.score_choices` for simulated choices; grid search and model selection pass the task on.
  - Daily tracker: no-response and early-lick counts read the rig's labels from `outcome_recorded` (1.0's
    `outcome` holds codes, and the old reading counted zero); `correct` is the task's score; the session folder is
    `source` (1.0's name for it; `csv_path` was a file inside it); the file time is the folder's newest CSV.
    Sessions whose only file has fewer than `min_trials_per_file` rows are no longer loaded (1.0), so the tracker
    no longer lists them.
  - Snapshot (still a pickle): format 3. A snapshot exported with behav_utils 0.10 is refused (its objects
    unpickle under 1.0 without the new fields): re-export. The stimulus check reads the session folder from
    `source` and follows 1.0's file rules; loading no longer re-applies `session_types` (1.0 applies them when
    the data are loaded, and keeps that step private): edit them, then re-export.
  - Feature diagnostics draw their fixed stimulus sequence with the project's sampler (notebook 90's numbers can
    move at Monte-Carlo level; `SBI_STATS` does not change).

- `slurm/submit.sh` keeps only the last line of `--print-array` and stops if it is not an array range. Grid
  search on a real cohort prints the snapshot and cohort lines first, and all of it went into `--array`
  (sbatch: invalid job array specification).
- SBI networks see how much data they are given: `to_stat_vector` appends the number of sessions and valid trials
  (`SBI_DESIGN_FEATURES`) and the networks train on 2–6 sessions (was 4–6), so the CV halves (2–3 sessions) the model
  comparison conditions on are inside the training design (100k pooled / 150k moments simulations). Networks saved
  before this have no design features and still condition as they were trained. **The October 2026 networks are
  superseded; retrain (move them to `snpe_networks/2026-10/` first) and redo the all-mice run.**
- `AmortisedSBI` saves its design features and trained prior bounds; `load` raises when the saved parameter order
  differs from the model's; conditioning warns when the design features differ from settings and reports
  `budget_hit`. `sc-sbi-train` refuses to replace a network trained with a different representation (`--overwrite`).
- `sc-sbi-check` (new, `inference/network_check.py`, `slurm/sbi_check.sh`, `submit.sh sbi-check`): saved networks
  against the current settings and code, and a past run's sessions against the current selection.
- SBC: one task per (rep, model, session count) (`SBC_GRID`: 5, 3 and 2 sessions; 1,000 / 500 / 500 draws); each draw
  keeps the posterior mean, SD, quantiles and acceptance; output under `sbc/<D>/n<N>/`; seeds from `VALIDATION_SEED`
  (SBC draws used to share numpy seeds, and so stimulus streams, with training simulations).
- `sc-make-synthetic-cohort --shape-from <cohort>/<run> --accuracy-rule`: synthetic animals copy real session counts
  and lengths and pass the model-ID accuracy threshold; seeds from `VALIDATION_SEED` + 1,000,000; the cohort records
  how many draws were rejected.
- Grid search uses 16 seeds for synthetic cohorts too (`SYNTH_GS_N_SEEDS` removed). Grid search and SBI keep each
  repeat's per-fold errors (`fold_errors`).
- Consensus: `n_sig_BE`, `n_sig_SC` and `contested` (a call made with a significant vote against it).
- `sc-validation-tables` (new, `inference/validation.py`): the thesis tables of a validation run. Notebook `91`
  (appendix) draws them; `11` points to it and shows both consensus rules. SBC and recovery plotters are single-panel
  (`plot_sbc_ecdf_diff`, `plot_coverage`, `plot_recovery_scatter`, `plot_contraction`; the multi-panel ones and the
  recovery plotters without a producer are gone); `plot_confusion` shows a no-call column.
- `sc-daily-tracker`: a daily HTML report of every animal with a session in the last 14 days, read from the
  session files on ceph without the snapshot or the cluster. Per day: trials, responded, correct,
  no-responses, early-lick aborts, accuracy (overall, hard, easy), right choices − 0.5, accuracy right − left,
  PSE and lapses (trials without light), preset, stage, distribution, rig. Per condition (preset), the last
  five sessions pooled and as mean ± SD with the individual sessions, light trials separately. Flags: side
  bias (BiasRule per session, free-fit PSE), low trials, accuracy drop, missing day. Move-on marks from
  behaviour_rig/TRAINING.md. Every number is in the new `config.yaml` block `daily_tracker`.
  The page opens on an overview sorted by urgency (with 14-day trends and session numbers); each
  animal has its own view (#<animal>, arrow keys to step through); expected animals with no session on
  ceph are listed (`daily_tracker.expected_cohorts`); `daily_tracker_latest.html` for a bookmark.
- `data/raw_mirror.py`: the tracker's local copy, from the local folder (rig PC, cluster) or over ssh
  (`find` + `tar`, one connection); only `Trial_Summary` and `Session_Parameters`, never videos.
- `adaptation.session_bias_checks`: the per-session part of `BiasRule`, naming the test that failed;
  `flag_biased_sessions` uses it (no number changes).
- `behav_utils` pinned to v0.10.0 (adds `accuracy_b_minus_a`).
- `sc-daily-tracker --no-copy`: rebuild the page from the local copy, without contacting ceph; the page
  says so at the top. A `--cohort` run no longer deletes the other animals from the local copy.
- `DAILY_TRACKER.md`: setting up and reading the daily tracker without knowing the code (whose data,
  who logs in, where the copy and the pages go, what to do when it fails); linked from README and
  START_HERE.
- `SWC_NODE`: the login node `sc-fetch` and `sc-daily-tracker` go through (default `hpc-gw2`), e.g.
  `hpc-gw1` when `hpc-gw2` does not answer. A failed ssh listing now suggests it.

- Notebooks follow the argument: `10` expert behaviour without light (computes point estimates from the
  snapshot, the same sessions model identification fits), `11` model identification (was `31`; the all-mice
  run first, descriptive), `12` switches (was `11`), `20`, `21`, `90` SBI feature selection (was `30`).
- `12`: switches without a fit (a PSE missing or beyond ±1) are left out instead of counted as reverse; the
  expected direction is the switch's; animals the bias check drops are not tallied; §6 compares the Hard-A −
  Hard-B criterion difference with the ideal observer's.
- `20`, §4b: equivalence — per animal and statistic, is the 95 % interval inside a margin set in advance
  (`mu`, `sigma` ±0.10; the rest ±0.05).
- `21`: what the post-shift prediction needs, and how far either design can test it.
- START_HERE and LLM_CONTEXT brought up to November 2026, with the size of the silent-trial residue (about 1 % of
  Hard trials) in the caveats.

- `sc-reports opto-contrasts` / `battery --jobs N`: N animals computed at once (separate processes). Same
  numbers as one at a time, since every resampling is seeded; writing and plotting stay in the main process.
  `joblib>=1.3`.
- Reports: a cohort member with no data (SS03) is left out with a warning instead of stopping the run; an
  animal named with `--animals` that has no data still stops it.
- START_HERE.md: "New animals" (rig row, cohort, genotype in `animal_metadata.json`, session types, re-export).

- Pin `behav_utils` v0.9.1: empty `Trial_Summary` files (a run stopped before writing anything) are skipped
  as if absent; the export used to stop on them (`SS01/SOUND_CAT_SS01_2026_1_22`). The silent-trial check
  ignores them the same way. A session whose real data sat next to an empty file was dropped whole by
  `behav_utils` < 0.8 and so missing from older snapshots; it is in now.

Docs. No code changes.

- `START_HERE.md` is the way in: the three repositories, your data folder, the everyday routines, where
  things are, who to ask, the caveats in the data.
- README, SETUP, `docs/runs.md`, ARCHITECTURE, the notebooks README and LLM_CONTEXT rewritten to match it,
  in plain language; command blocks carry no inline comments.

Everyday commands. No report numbers change.

- On the cluster every path now hangs off `BEHAV_DATA_DIR` (your folder on ceph): raw data in `Raw`,
  snapshot and networks in `Processed`, results in `Processed/results`. It stops with a message if
  `BEHAV_DATA_DIR` is not set, instead of falling back to `/ceph/akrami/Serkan/...`.
- One `config.yaml` on every machine: a `config_slurm.yaml` next to it on the cluster is no longer read
  (its only job was the raw-data path, which `BEHAV_DATA_DIR` now gives).
- `slurm/env.sh`: the cluster environment in one file (module, conda env, thread settings). The Slurm
  jobs source it; the `load-env` alias in START_HERE.md does too.
- `sc-update`: `git pull` + `pip install -e .`; `--keep-behav-utils` installs every dependency except
  `behav_utils`, so an editable copy stays (plain `pip --no-deps` would also skip new dependencies).
- `sc-fetch snapshot | networks | synthetic | results <report>/<cohort>`: copies from ceph to the same
  place on a laptop (rsync over ssh, as `$SWC_USER`).

Handover review, batch 3. Report numbers change (▲). Needs `behav_utils` 0.9.0.

- ▲ Hard-A/B stimulus density now matches the rig: a truncated exponential with rate 2.15329 (mean distance
  from the boundary 1/3). The old density was not what the rig played. Normative PSEs are about a third
  larger, so convergence values drop by about a quarter.
- ▲ `post_opto` is compared with the other laser-off trials. Before, the post-opto trials were also in the
  reference, which diluted the effect.
- ▲ `compensation` compares laser-off trials with the unflagged masking trials (was: all masking trials).
- ▲ Bias QC: an animal counts as biased only if its flagged sessions lean the same way on both Hard-A and
  Hard-B. The rule's settings are in `adaptation.BiasRule`.
- ▲ The trajectory baseline can shift slightly: `behav_utils` 0.9.0 drops excluded sessions before taking
  the last N. Its settings are `Settings.baseline_*`; the report README says how it is chosen.
- Pin `behav_utils` v0.9.0. The pinned e2e reference was regenerated; only the four `compensation` rows moved.

Handover review, batch 1. No report numbers change.

- `compare_models` pairs BE and SC by seed. It used to pair them by position after dropping NaNs, which could
  misalign the pairs.
- `sc-consensus` with ground truth reports how many animals were called and how many of those were right;
  Unclear and Split no longer count as wrong.
- `snapshot_dir()` follows `SC_DATA_ROOT` on every machine (it ignored it on any Linux machine).
- Loading without a snapshot now also removes the trials whose sound was never sent.
- `remove_silent_trials` compares against the raw stimulus column (same result for this config).
- Grid search defaults to 16 seeds (was 32); `--n-seeds` changes it.
- `ssm` removed from `.[fit]`. The version is set in one place, `sound_categorisation/__init__.py`.
- Docs: corrected paths and network counts; the model-ID call is documented as the manuscript's recipe.

- `behav_utils` 0.8.0 (pin moved from 0.7.1). Call sites changed: `SessionData.summary()` is a
  `SessionSummary` (`.accuracy`, not `['perf']`) in `data/cohort.py`; `compare_groups` returns a
  `GroupComparison` whose `.table()` feeds `group_tests.csv` in `reports/compute.py` and
  `reports/light_artefact.py` (same `p` / `min_p` columns; the unread `test` / `paired` columns are gone);
  `reports/figures.py` uses `plot_stat_comparison` / `plot_interaction` (the single-panel plotters,
  formerly `*_single`). Numbers unchanged: `tests/e2e/reference/e2e_contrasts.csv` matches to 1e-9.
  Behaviour to know about: `load_experiment` now raises on a session it used to skip with a warning
  (`strict=False` restores the skip); `ExperimentData.load` warns on a snapshot written by another
  library version — re-export the snapshot rather than carry it forward; `animal.session_table` is
  counts + accuracy only (per-session statistics come from `compute_phase_stats(per_session=True)`);
  `TrialArrays.trial_key` is available for aligning per-trial neural data.
- Tests: the two grid-search unit tests were vacuous (a `hasattr` guard that never held; a smoke
  test that passed the dict of both grids, caught the resulting exception and skipped). They now
  check `FAST < COARSE < DEFAULT` per model and run `compute_grid_search_cv` on `FAST_GRID['BE']`
  with no try/except. `test_run_id_shape` accepts `nogit` so it passes from a tarball.


- `data/stimulus_check.py`: `check_stimulus_delivery(trial_summary_csv)` reads a run's Trial_Epochs and
  Long_Form_Timestamps logs and says, per trial, whether the sound was sent (True / False / NA when the logs cannot
  tell). numpy and pandas only, so the file can be shared on its own.
- `export_snapshot` removes trials whose sound was never sent (the rig's Asym sampler fault: about 6 % of trials in
  Asym_Left / Asym_Right sessions run before 5 Oct 2026, all on the hard side, each carrying the previous trial's
  Stim_Relative). The trial after a removed one loses its lag-1 history; trials that cannot be checked (the
  cut-off end of runs that ended with Bonsai being killed) are kept, with the result in
  `trials.extra['stimulus_check']`. Counts are in the snapshot metadata under `stimulus_check`. Sessions whose
  files do not line up with the loaded trials are left as loaded, with a warning.
- Snapshot format version 2: version-1 snapshots still contain those trials, so `load_snapshot` refuses them.
  Re-export (`sc-export-snapshot`) and re-run the reports; Hard-session numbers move slightly, Uniform does not,
  and the synthetic e2e reference is unchanged.

## 0.7.0 — 2026-10

- Model identification for the talk run. `sc-feature-selection` (tables, plots, forward-selection
  curve, saved cohort). Training/conditioning grids come from `settings.SBI_TRAIN_REPS` /
  `SBI_TRAIN_DISTRIBUTIONS` (4 networks now). Real animals: the snapshot, the `model_id_<dist>`
  presets (`last_n_qualifying`, `behav_utils` 0.7.1), `MODEL_ID_MIN_SESSIONS`, a `sessions/<dist>.csv`
  per run. `sc-sbi-condition` saves 1,000 posterior samples per animal (`posterior`); its CV
  `best_params` is that posterior's median. New `sc-sbi-sbc` + `inference/calibration.py`
  (`compute_sbc_ranks`, coverage). Consensus voters: GS-UM, SBI-pooled-UM, SBI-moments-UM.
  Local `sc-grid-search` writes partials as the cluster does; seeds by cohort kind. Synthetic
  cohort default 10 + 10; parameter truths drawn from one stream per model. `simulate_sessions`
  factored out of the simulator (bit-exact). Stale-network warning when a net's stat vector
  differs from `SBI_STATS`. `SBI_TRAIN_T` is now a per-session range `(250, 500)` matching real
  Uniform sessions (`simulate_sessions`/`draw_T`; the synthetic cohort and SBC draw from it too);
  `model_id_*` presets use `min_trials: 250`. A skipped conditioning now warns with the reason.
  Training simulations run in parallel (`wrap_for_sbi`, joblib, per-row seeds so n_jobs does not
  change results); the local grid-search runner takes `--n-jobs`. Slurm: `sbi_sbc.sh`, resources
  sized for the `cpu` partition, grid-search arrays throttled (`GS_ARRAY_THROTTLE`), thread caps.
  `AmortisedSBI.condition` samples the flow with a proposal budget instead of sbi's unbudgeted
  rejection loop (an observation the net puts ~0 prior-box mass on -- typically the other
  model's data -- used to run for hours); results carry `acceptance_rate`. Jobs run unbuffered.
  **Numbers change:** `split_folds_by_block` now makes contiguous folds balanced by session count
  (4 -> 2/2, 5 -> 3/2) instead of the trial-balanced greedy merge, which could put a single
  session in a fold and starve the moments net. Grid search and SBI share the same folds as before.

## 0.6.1 — 2026-10

- `behav_utils` v0.7.0 (its `analysis/` reorganised; public names unchanged): the four submodule imports
  the project made follow the new paths. CI tolerates pytest's "nothing collected" on `tests/fit`.

## 0.6.0 — 2026-10 (library externalised)

- `behav_utils` is no longer vendored: the project depends on
  `behav_utils @ git+https://github.com/serkanshentyurk/behav_utils.git@v0.6.0`. Bump that tag when the
  project needs a newer library; for parallel development install a local checkout editable on top.

## 0.5.1 — 2026-10

- Run ids carry the time (`YYYY-MM-DD_HHMM_<sha7>`): two runs of the same kind on the same day at the same
  commit no longer collide. Older, date-only ids are still recognised.
- `sc-reports battery` runs `check → opto-contrasts --all → light-artefact → summary`, one run per stage,
  with `--fast` (pipe-clean), `--skip` and `--only` (resume a crashed battery).

## 0.5.0 — 2026-10 (light-artefact report)

- `sc-reports light-artefact`: light-on − light-off on every light-carrying session set (`ppc_opto`,
  `ppc_sham`, `alm_uni`, `alm_bi`) with `side_bias accuracy mu sigma dprime criterion`, P(B) per stimulus
  bin on vs off, the `ppc_sham − alm` site interaction, and the WT-vs-HET fold; `behaviour/light_artefact.py`
  + `reports/light_artefact.py`; results under `light_artefact/<cohort>/<run_id>/<distribution>/`.
    Notebook `20` §3 reads it. `behav_utils` 0.6.0 adds the `sdt` fitter (`dprime`, `criterion`).
- CLIs echo the options on a wrong input: unknown cohort → the cohorts in `config.yaml` (and synthetic
  cohorts on disk), unknown animal → the animals in the experiment, unknown run id → the runs under that
  cohort, missing report → the cohorts that have runs.
- `behav_utils` packaging metadata (classifiers, URLs, keywords) and, inside `behav_utils/`, its own
  `.github/workflows/{ci,release}.yml` and `.gitignore` so the folder is a complete repository when copied
  out; a `v*` tag there builds, checks and tests the wheel and attaches it to a GitHub release.

## 0.4.1 — 2026-10 (naming pass + levels)

- Names say what they are: `sc-reports opto-contrasts | switch-adaptation | summary | battery` (subcommands =
  report folders); `--trial-class opto|post_opto` (was `--toi`); one `--site ppc|alm_uni|alm_bi` (was
  `--design` + `--site`) and one `site` column in every table (`reports.tables.normalise_site` reads older
  runs); `sc-grid-search`, `sc-sbi-condition`, `sc-sbi-train` (were `sc-run-gs`, `sc-run-sbi`,
  `sc-train-sbi`); `slurm/submit.sh grid-search|sbi-condition|sbi-train`; the model-identification runners
  take `--cohort` only (a synthetic cohort or a config cohort, detected from the name; `--source`/`--label`
  gone) and restrict real runs to the cohort's animals; the synthetic cohort is `synthetic` (was `selftest`).
- `levels.csv` per animal in opto-contrasts runs: the observed value of every stat in every condition the
  contrasts were built from.
- Notebooks: `10` reads levels; `11` classifies each switch as toward / none / reverse and lists the odd
  adapters.

## 0.4.0 — 2026-10 (the cleanup pass)

- Package laid out by aims: `settings.py`, `data/`, `behaviour/`, `models/`, `inference/`, `features/`,
  `reports/`, `plotting/`, `cli/`. `paths.py` split into locations (`data/paths.py`) and constants
  (`settings.py`). `BE_core`/`SC_core` → `be_core`/`sc_core`.
- Entry points replace `scripts/`: `sc-reports`, `sc-export-snapshot`, `sc-make-synthetic-cohort`,
  `sc-new-run`, `sc-sbi-train`, `sc-sbi-condition`, `sc-grid-search`, `sc-consensus`.
- Results: one root (`paths.results_root()`), one layout `<report>/<cohort>/<run_id>/`, run id =
  date + git sha (+ `_fast`), `latest` symlink + `latest.txt`, `meta.json` stamped with run id, argv and
  git state. `run_reports.sh` replaced by `sc-reports battery`. `slurm/submit.sh` creates and shares the
  run id across array tasks and sends logs to `<run>/logs/`.
- `sc-reports` subcommands are report types (`opto`, `switches`, `summary`, `battery`); `--level`
  replaces `animal`/`group`; `synthetic` removed in favour of `pytest tests/e2e`.
- Model identification writes `grid_search/`, `sbi/` and `consensus/` into one run; fixes the
  consensus reading a path the runners never wrote (missing distribution level). `--run quick|full`
  and `--smoke-test` → `--fast` / `--coarse`; `SMOKE_*` → `FAST_*`.
- Tests split into `tests/{unit,e2e,fit}`; pinned reference at `tests/e2e/reference/e2e_contrasts.csv`
  (`--regen-reference`); `test_simulator` back in CI; new `test_paths`.
- Removed dead code: `plotting/overview.py`, `plot_delta_paired`, `plot_stat_trajectory`,
  `apply_smoke_test_overrides`, `load_animal_data`, `list_animal_ids`; `reports/selftest.py` (generator
  now `data/synthetic.py`).
- Docs: `docs/runs.md` (every command, inputs, outputs), README/ARCHITECTURE/SETUP/LLM_CONTEXT
  rewritten for the layout; `behav_utils` 0.5.0 (see its CHANGELOG).
- Notebooks rewritten: `00` data/task, `10` expert behaviour, `11` switch adaptation, `20` opto experts,
  `21` opto Hard, `31` model identification; each reads a run's tables (`notebooks/nb_setup.py`) and
  documents the command that produced them. `sc-make-synthetic-run` builds synthetic runs so CI executes
  the notebooks (`nbmake`, `SC_NB_SYNTHETIC=1`). `behav_utils/notebooks/example_workflow.ipynb` shows the
  library end to end on synthetic data. `dev/` notebooks kept, not maintained.

## 0.3.0 — 2026-09

- Report pipeline, typed contrasts, switch-adaptation report, task grids, CI.
