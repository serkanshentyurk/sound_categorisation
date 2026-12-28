# Notebooks

Each notebook does two things: it says what produced its data and how to run that (the `sc-*` commands,
what they write), and it shows the results — one animal through the library pipeline first, then the
cohort. Notebooks read the tables an analysis run wrote and do not resample. Two exceptions: `10` computes point
estimates from the snapshot, and `01` fits any animals with the pretrained networks. `nb_setup.py` holds the loaders
and the cohort/run switches (`01` stands alone: it asks for its two paths in its first code cell).

They follow the argument: the data and the task, how expert animals behave, which strategy explains their
updates, whether they adapt when the distribution changes, and then what silencing PPC does — in experts and
on the Hard phases.

| notebook | story | reads |
|---|---|---|
| `00_data_and_task` | what is in the snapshot; the task from the trials | the snapshot (no run) |
| `01_pretrained_networks` | how to load the pretrained BE and SC networks and run them on your animals: the sessions they can use, each model's best parameters, the update-matrix error and the winning model, for one animal step by step and then for all (what `sc-sbi-pretrained` does in one line) | the two networks and your data: a lab CSV or a behav_utils store (needs torch and sbi) |
| `10_expert_behaviour` | expert Uniform behaviour without light: psychometrics, history effects, update matrices, all mice | the snapshot (computes point estimates) |
| `11_model_identification` | BE or SC per animal (descriptive): the all-mice run, synthetic recovery as the check; each model's held-out error over the noise floor, beside a no-history reference (absolute fit); which fitted model predicts the Hard sessions (blocks and the daily alternation) | `model_identification/<cohort>/latest`, `noise_floor/<cohort>/latest`, `hard_predictions/<cohort>/latest` for both cohorts |
| `12_switch_adaptation` | the criterion after a distribution switch (blocks): shift, convergence (Fig. 5C), overnight, did it follow the distribution | `switch_adaptation/<cohort>/latest` |
| `13_adaptation_speed` | whether and how fast the criterion follows the distribution in both designs (beside chapter 3's Fig 3.6): the steadied Fig. 5C curve for days, one number per mouse (days: trials 100–300; blocks: the whole block's share of the normative shift, by direction), the blocks switch by switch, overnight | `switch_adaptation/<cohort>/latest` for both cohorts |
| `14_disrnn` | what the mice carry from trial to trial (analysis 5): the disRNN and GRU sweep and the strengths chosen; their scores beside BE and SC (error over the noise floor, held-out likelihood); the all-mice network's latents as Miller et al. (2023) read them: per copy what feeds them (the sigmas), their update rules in the paper's format with their split into choice, category and outcome, across strengths, and each mouse's choice rule, timescale and choice weight per fold (the one-mouse disRNNs for fit only); the update matrices side by side; after errors, whether the next choice leans towards the previous choice or the previous category, beside BE, SC and the networks | `disrnn/<cohort>/latest/session/` (`curves.csv`, `chosen.csv`, `summary.csv`, `matrices.csv`, `after_errors.csv`, `matrices_post_error.csv`, `latents/`) |
| `15_disrnn_synthetic` | analysis 5's synthetic check (step 7) on 20 BE and 20 SC synthetic mice: training length, fit and open bottlenecks against the strength by true model (Miller et al. 2023, Fig. A3), the scores beside the true model's, the latents against the true model's log-odds at the boundary, beside how far the previous trial alone gives it, the all-mice network's latents read as in 14, by true model; after errors by true model; what round 1 settled and round 2 decides | `disrnn/synthetic_uniform_learning_k100_first20/latest/session/` (as 14), `noise_floor/<that cohort>/latest/`; the cohort's truths |
| `20_opto_expert` | PPC inactivation in experts, the light itself (light-artefact report), ALM specificity, WT vs HET, equivalence; whether a silenced trial is remembered on the next one (each animal's fitted models with learning blocked on laser trials, against the observed post-laser effect) | `opto_contrasts/…/latest`, `light_artefact/…/latest`, `blocked_update/…/latest` |
| `21_opto_hard` | opto on the Hard phases and the per-session trajectory | `opto_contrasts/<cohort>/latest` |
| `90_sbi_feature_selection` | appendix: choosing the SBI summary-statistic vector (simulates; slow; cached) | nothing |
| `91_sbi_validation` | appendix: SBI networks against the current code, calibration and coverage, parameter and model recovery (synthetic cohort, both consensus rules), the real animals' σ and calls | `model_identification/synthetic_uniform_learning_k100/latest` (`tables/`, `network_check/`) |
| `dev/models_be_vs_sc` | the two models on made-up sounds, step by step: what each learns, its psychometric curve and update matrix, what each parameter does | nothing (simulates, under a minute) |
| `dev/model_explorer` | the same models with sliders | nothing (needs ipywidgets, in the `dev` extra) |

## Running them

On real data: fetch the snapshot, run the reports, open the notebooks. For `11` and the last section of `20`,
fetch the model-identification run from the cluster first.

```bash
sc-fetch snapshot
sc-reports battery
sc-reports switch-adaptation --cohort behaviour1-cohort
sc-reports switch-adaptation --cohort opto1-cohort
sc-fetch results model_identification/all-mice
sc-noise-floor --cohort all-mice
sc-blocked-update --fits all-mice/<run id> --jobs 4
sc-hard-predictions --fits all-mice/<run id> --cohort behaviour1-cohort --jobs 8
sc-hard-predictions --fits all-mice/<run id> --cohort opto1-cohort --jobs 8
jupyter lab notebooks/
```

Without data, or to see them on known-good synthetic input (this is what CI does):

```bash
sc-make-synthetic-run --results /tmp/sc_results --data /tmp/sc_data
SC_NB_SYNTHETIC=1 SC_RESULTS_ROOT=/tmp/sc_results SC_DATA_ROOT=/tmp/sc_data jupyter lab notebooks/
```

To execute them all, as CI does:

```bash
SC_NB_SYNTHETIC=1 SC_RESULTS_ROOT=/tmp/sc_results SC_DATA_ROOT=/tmp/sc_data pytest --nbmake notebooks/00_*.ipynb notebooks/1[0-3]_*.ipynb notebooks/2*.ipynb notebooks/dev/*.ipynb -q
```

`01_pretrained_networks` is run by `pytest tests/fit`, with tiny networks trained there. `14_disrnn` needs a disRNN run, which the synthetic runs do not include (training needs JAX, in `sound_cat_disrnn`);
like `91`, it is not run by CI. It runs on any disRNN run's tables, a fast one included (`docs/runs.md`).
`15_disrnn_synthetic` needs the synthetic check's disRNN run and runs the networks, so it runs in
`sound_cat_disrnn`; not run by CI either. The thesis figures are in `figures/` (`figures/README.md`), not here:
notebook 40's figures moved there on 20 December 2026.

Runs made before 24 December 2026 still hold SS12, which every analysis leaves out since (`config.yaml`,
`custom.excluded_animals`): `11` and `91` show its row; the thesis figures drop it.

`SC_NB_RUN=<run_id>` pins a run instead of `latest`. Outputs are not committed: they carry the real numbers, and the
repository is public (strip before commit: `jupyter nbconvert --clear-output --inplace notebooks/*.ipynb`, or
`nbstripout`). A unit test fails if git holds one with outputs.
