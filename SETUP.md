# Setup

Install on the cluster and on your laptop; the routines that use them are in
[START_HERE.md](START_HERE.md).

## 1. Install

You need conda and Python 3.11 or newer (behav_utils 1.0 needs it). The conda environment is called `sound_cat`.

On the cluster (SWC HPC: `ssh <SWC username>@ssh.swc.ucl.ac.uk`, then `ssh hpc-gw2`):

```bash
module load miniconda
conda create -n sound_cat python=3.11
conda activate sound_cat
mkdir -p ~/repos
cd ~/repos
git clone https://github.com/serkanshentyurk/sound_categorisation.git
cd sound_categorisation
pip install -e ".[dev,fit]"
```

On the laptop, clone into a `repos` folder too: the local data then sits next to it, in `<X>/data`.

```bash
conda create -n sound_cat python=3.11
conda activate sound_cat
mkdir -p <X>/repos
cd <X>/repos
git clone https://github.com/serkanshentyurk/sound_categorisation.git
cd sound_categorisation
pip install -e ".[dev]"
```

`[dev]` adds pytest, ruff and Jupyter; `[fit]` adds torch and sbi, at the versions the thesis networks were trained with. The
cluster needs them for model identification; a laptop only to run the pretrained networks there (then
`pip install -e ".[dev,fit]"` on it too). The rest is whatever is newest; to
rebuild the environment of the thesis's final runs package for package, use the lock files instead
([section 7](#7-which-environment-made-a-result)). `pip install -e .` installs the `sc-*` commands and `behav_utils` at the tag pinned in
`pyproject.toml`, with its `store` extra (pyarrow), which the snapshot needs. Keep the `-e`: the code finds
`config.yaml`, the data and the results from the repository.

### The disRNN environment (thesis analysis 5)

disRNN and the GRU run in a second environment, `sound_cat_disrnn`, with JAX, Haiku and DeepMind's
`disentangled-rnns` and no torch. The `[disrnn]` extra pins all three, unlike the rest of `pyproject.toml`: networks
trained on one machine are read on the other, and `disentangled-rnns` 0.2.0 renamed the saved parameters. `graphviz`
gives the `dot` program that draws the library's bottleneck graphs. JAX's Linux build needs glibc 2.27 or newer.

On the laptop, after `conda activate sound_cat` and the tests of §4 in the main environment:

```bash
conda create -n sound_cat_disrnn -c conda-forge python=3.11 graphviz
conda activate sound_cat_disrnn
cd <X>/repos/sound_categorisation
pip install -e ".[dev,disrnn]"
pip install -e "<path to your behav_utils checkout>[store]"
pytest tests/disrnn -q
```

On the cluster, after `load-env` and `sc-update`:

```bash
conda create -n sound_cat_disrnn -c conda-forge python=3.11 graphviz
load-env disrnn
pip install -e ".[dev,disrnn]"
taskset -c 0 pytest tests/disrnn -q
```

`load-env disrnn` (`source slurm/env.sh disrnn`) loads this environment as `load-env` loads `sound_cat`. `sc-update`
works in either, and installs a new command (such as `sc-disrnn-train`) only in the environment it runs in, so run
it in both; after a change to the `[disrnn]` pins, run `pip install -e ".[dev,disrnn]"` again. On the login
node, run anything that computes with JAX on one core, as above: the node caps the threads one user can start, JAX
starts one per core the first time it computes, and Python aborts ("Aborted (core dumped)"). Training only runs as
Slurm jobs, which see their own cores.

## 2. One-time settings

Add the lines in [START_HERE.md, "Your own data folder"](START_HERE.md#your-own-data-folder) to
`~/.bashrc` on the cluster and `~/.zshrc` on the laptop, then open a new terminal. On the cluster that gives
you `load-env`, which goes to the repository and loads the environment (`slurm/env.sh`).

## 3. Check

```bash
python -c "import behav_utils, sound_categorisation; print(behav_utils.__version__, sound_categorisation.__version__)"
echo $BEHAV_DATA_DIR
```

## 4. Tests

```bash
pytest tests/unit -q
pytest tests/e2e -q
ruff check .
```

`tests/unit` takes seconds and `tests/e2e` minutes (the report pipeline on synthetic data, compared with
pinned numbers). `pytest tests/fit -q` needs torch and sbi and skips itself without them; `pytest tests/disrnn -q`
needs the disRNN environment (§1) and skips itself elsewhere. Tests only write to temporary folders.

If a change moves the pinned numbers on purpose, regenerate them and say so in the commit:

```bash
pytest tests/e2e -q --regen-reference
```

## 5. Working on behav_utils at the same time

Install your local copy of the library on top, with its `store` extra; an editable install wins over the
pinned one:

```bash
pip install -e "<path to your behav_utils checkout>[store]"
```

Then update the project with `sc-update --keep-behav-utils`, so your copy stays. When the project needs a library
change, tag a release of `behav_utils` and move the tag in `pyproject.toml`.

## 6. Notebooks

[notebooks/README.md](notebooks/README.md). They read the newest run of each report. To try them without
data:

```bash
sc-make-synthetic-run --results /tmp/sc_results --data /tmp/sc_data
SC_NB_SYNTHETIC=1 SC_RESULTS_ROOT=/tmp/sc_results SC_DATA_ROOT=/tmp/sc_data jupyter lab notebooks/
```

## 7. Which environment made a result

Every run folder holds `environment.txt`, the installed packages and their versions at the time the run was
created, and every network file the commit and the torch and sbi that trained it; nothing needs doing for either.
`pyproject.toml` pins only torch and sbi (to the versions the thesis networks were trained with) and the disRNN stack,
so the cluster environment of the thesis's final runs is committed as `environment.lock.yml`: the export of 26
November 2026, at 2e52ece. Its header
says what was edited so that it rebuilds: the `prefix:` line removed, behav_utils pinned to its git tag (v1.3.0; the
export had v1.1.0, and the versions between change no number), the sound-categorisation line removed (this checkout
is installed instead) and ssm kept as a comment (no final run uses it, and it builds only with
`pip install --no-build-isolation`). It rebuilds on Linux x86-64 only: its conda packages and torch's CUDA wheels
have no macOS builds.

```bash
conda env create -f environment.lock.yml
conda activate sound_cat
pip install -e . --no-deps
```

For a later set of final runs, export again and make the same edits:

```bash
conda env export -n sound_cat --no-builds > environment.lock.yml
```

The disRNN environment has its own lock, `environment.disrnn.lock.yml`, exported from the cluster's
`sound_cat_disrnn` after analysis 5's final runs, with the same edits and one more: conda exports `python-graphviz`
among the pip packages, where its name is `graphviz`. It rebuilds the same way:

```bash
conda env create -f environment.disrnn.lock.yml
conda activate sound_cat_disrnn
pip install -e . --no-deps
```

Both were rebuilt from nothing on 27 December 2026, and this repository's tests passed in them.

## Troubleshooting

| symptom | fix |
|---|---|
| `BEHAV_DATA_DIR is not set` | add it to `~/.bashrc` / `~/.zshrc` (START_HERE.md) and open a new terminal |
| `SWC_USER is not set` (sc-fetch) | add `export SWC_USER=<your SWC username>` to `~/.zshrc` |
| `ModuleNotFoundError: behav_utils` | `pip install -e .` in this environment |
| `sc-update` stops at `git pull` | your checkout has commits that are not on GitHub; sort it out with git by hand |
| `KeyError: preset 'expert_uniform'` | presets come from `config.yaml`: load the snapshot first, or call `sound_categorisation.data.cohort.ensure_presets()` |
| warning "config has changed" on loading the snapshot | column mappings, `session_types` or `sessions_to_ignore` changed: run `sc-export-snapshot` again (they are applied when the data are loaded); editing presets alone is fine |
| "Snapshot format N, this code reads 4", or "is a pickle snapshot" | run `sc-export-snapshot` again on the cluster, then `sc-fetch snapshot` |
| `ImportError: cannot import name … from 'behav_utils.data'` | this environment has behav_utils older than 1.0: `pip install -e .`, or `python -m pip install --upgrade "behav_utils[store] @ git+https://github.com/serkanshentyurk/behav_utils.git@v1.3.0"` |
| "the store needs pyarrow" | `pip install -e .` (it brings behav_utils' `store` extra), or `pip install pyarrow` |
| `which python` is the shared miniconda, not `~/.conda/envs/sound_cat/bin/python` (pip then fails with "Permission denied") | `source slurm/env.sh`, which puts the environment first; if `~/.bashrc` activates it too, wrap those lines in `if [[ $- == *i* ]]; then … fi` |
| export stops: "the animal_id column says 'X' but the reader says 'Y'" | a session folder filed under the wrong animal: move it to the right animal's folder, or list its date under `sessions_to_ignore` |
| Slurm job pending with `ReqNodeNotAvail` | the `cpu` partition's nodes are down (`sinfo -p cpu`): `scontrol update JobId=<id> Partition=cpu_backfill`, or submit with `-p cpu_backfill` |
| `sbatch --wrap` job fails with "source: not found" | `--wrap` runs `sh`: wrap the command in `bash -lc '…'` |
| `compare_groups: need two groups` | only one genotype selected (e.g. `--limit 1`); the rows are still written |
