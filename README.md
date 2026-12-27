# Sound categorisation: PPC and statistical model updating

PhD project, Akrami Lab (Sainsbury Wellcome Centre, UCL). Head-fixed mice categorise sounds (2-AFC); the
stimulus distribution is switched between Uniform, Hard-A and Hard-B; posterior parietal cortex (PPC) is
silenced optogenetically (VGAT-ChR2-EYFP, 30 % of trials, bilateral). The question is whether PPC is needed
while the animal updates its statistical model of the sounds, and not once that model fits.

**New here? Read [START_HERE.md](START_HERE.md) first.** It covers the three repositories, your data
folder, the everyday routines and who to ask.

**Only want to see how the animals are doing?** [DAILY_TRACKER.md](DAILY_TRACKER.md) sets up one command,
`sc-daily-tracker`, that shows every animal's last 14 days in the browser, straight from ceph; no coding
needed.

**Want to fit the BE and SC models to your own mice?** One line runs the networks that are already trained and gives
each animal's best parameters, update-matrix errors and winning model:
[START_HERE.md, "Run the pretrained networks"](START_HERE.md#run-the-pretrained-networks-laptop-or-cluster).

This repository is the analysis. It builds on [`behav_utils`](https://github.com/serkanshentyurk/behav_utils),
a general 2-AFC library installed from a tagged release; the experiments run from the `behaviour_rig`
repository.

## Layout

```
sound_categorisation/                 ← repo root (pyproject.toml, config.yaml)
├── sound_categorisation/             the project package, one folder per stage of the pipeline
├── slurm/                            env.sh (the cluster environment), job scripts, submit.sh
├── notebooks/                        the story, one notebook per chapter (notebooks/README.md); nb_setup.py
├── figures/                          the thesis figures, one folder per figure (figures/README.md)
├── tests/                            unit/ (fast) · e2e/ (report pipeline on synthetic data) · fit/ (torch) · disrnn/ (JAX)
├── docs/                             runs.md (every command and where it writes), results_guide.md
└── config.yaml                       cohorts, column mappings, session_presets, session_types
```

What each module of the package does: [ARCHITECTURE.md](ARCHITECTURE.md) (the project layer).

## Quick start

Install: [SETUP.md](SETUP.md). Then, on the laptop:

```bash
sc-fetch snapshot
sc-reports switch-adaptation --cohort behaviour1-cohort
sc-reports switch-adaptation --cohort opto1-cohort
sc-reports battery
```

Every run writes to `results/<report>/<cohort>/<run_id>/`: tidy CSV tables, `meta.json`, PDFs and a
`README.md` that explains every column and page. `latest` points at the newest run.

## Checking the animals each day

```bash
sc-daily-tracker
```

This copies the new session files from ceph (only `Trial_Summary` and `Session_Parameters`) and opens a page
with every animal's last 14 days: an overview sorted by what needs a look, and a page per animal. It needs
`BEHAV_DATA_DIR` (whose data on ceph) and, on a laptop, `SWC_USER` (your SWC username). `--no-copy` rebuilds
the page from the last copy without contacting ceph, and `results/daily_tracker/daily_tracker_latest.html`
is always the newest page. Setting it up from scratch, reading the page, and what to do when it fails:
[DAILY_TRACKER.md](DAILY_TRACKER.md).

## Read next

- [START_HERE.md](START_HERE.md): the whole project, from the rig to the results.
- [DAILY_TRACKER.md](DAILY_TRACKER.md): checking the animals each day, without the code.
- [SETUP.md](SETUP.md): installing, settings, tests.
- [docs/runs.md](docs/runs.md): every command, what it computes, where it writes.
- [docs/results_guide.md](docs/results_guide.md): how to read a results folder.
- [ARCHITECTURE.md](ARCHITECTURE.md): how the code is built.
- [CHANGELOG.md](CHANGELOG.md): what changed when.
- [LLM_CONTEXT.md](LLM_CONTEXT.md): orientation for an AI assistant.

## Licence

[Apache-2.0](LICENSE), as behav_utils: you may use, change and share the code if you keep the licence and its
copyright notice. The BE and SC models and the way they are compared come from the lab's manuscript (August 2025,
unpublished): credit it when you use them. The results are not published yet, so they are not in the files here.
