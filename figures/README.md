# Thesis figures

One folder per figure: the code that draws it, as a script and a notebook holding the same cells. The code is in
git; each figure's numbers (`data/`) and its PDF stay on your machine (the repository is public).

```
figures/
  README.md          this file
  runs.yaml          the run register: every run id a figure reads
  common.py          page width (150 mm), print style, data/ and meta.json, saving, panel letters
  model_runs.py      chapters 4-5: model identification, floors, disRNN and GRU runs as runs.yaml pins them
  behaviour_runs.py  chapter 3: the snapshot's expert mice and the switch runs as runs.yaml pins them
  opto_runs.py       chapter 6: the opto-contrast, light-artefact and blocked-update runs as runs.yaml pins them
  make.py            sync the pairs, run the figures headless, collect the PDFs for Overleaf
  chapter4/
    fig4_1/
      fig4_1.py      the figure, as cells (jupytext percent format)
      fig4_1.ipynb   the same cells
      data/          not in git: the numbers drawn (CSV) and meta.json (runs, commit, versions)
      fig4_1_CDE.pdf not in git
  chapter1/  chapter2/  chapter3/  chapter5/  chapter6/  appendix/  ...
  _overleaf/         not in git: every PDF and table in one folder, to upload
```

## The cells of a figure

1. **Setup**: imports, `REBUILD = False`, the figure's settings.
2. **Build**: only when `data/` is missing or `REBUILD` is set. Reads the runs that `runs.yaml` names (and the
   snapshot where needed), computes what no run wrote (seeded), writes `data/*.csv` and, last, `data/meta.json`.
3. **Checks**: the numbers the text quotes, intermediate tables and plots.
4. **Figure**: drawn from `data/` only, with the package's single-panel plotters; panel letters.
5. **Save**: the PDF, at the 150 mm text width (it prints its size, and says so if it is wider).

So a change of style never needs a run or the cluster: edit the figure cell and run the figure again. A change of
content that needs other numbers goes in the build cell (or the package), then `--rebuild`.

## Commands

From the repository, in `sound_cat` (or `sound_cat_disrnn`, which every figure runs in):

```bash
python figures/make.py --list                # each figure, when its data/ was built, its PDFs
python figures/make.py fig4_5                # one figure (draws from data/, builds it if missing)
python figures/make.py --chapter 4           # one chapter; A is the appendix
python figures/make.py --rebuild fig5_2      # read the runs again (after changing runs.yaml)
python figures/make.py --collect             # every PDF and .tex into figures/_overleaf/, to upload
python figures/make.py --strip               # clear the notebooks' outputs before a commit
```

`make.py` syncs each script with its notebook (jupytext; the newer file wins) before it runs them, and writes each
figure's output to `<name>.log` in its folder. To work on a figure interactively, open its notebook in Jupyter
(`jupyter lab figures/`): with jupytext installed, saving the notebook updates the script too. Editing a notebook
where jupytext is not installed lets the pair drift until the next `make.py` run, which keeps the newer one.

Building needs the runs on this machine (`sc-fetch results ...`). Figs 4.1 and 5.3 build in `sound_cat_disrnn`
(they simulate the models, and 5.3 runs a network); every figure draws in either environment.

## Rules

- The figure cell reads `data/` only.
- Analysis lives in the package; a figure holds which runs, which package calls, the checks and the layout.
- Run ids live in `runs.yaml`, nowhere else; `meta.json` records the ones each `data/` was built from.
- Commit the notebooks without outputs (`make.py --strip`): outputs carry the real numbers, and the repository is
  public. A unit test fails on a notebook with outputs or a pair out of step.
- The caption notes say how to read a figure, not what the mice did: the checks print that, and it belongs in
  `RESULTS.md`, outside git (START_HERE.md, "Status").
- `SC_NB_SYNTHETIC=1` reads the synthetic runs (`sc-make-synthetic-run`) and writes `data_synthetic/` and
  `<name>.synthetic.pdf`, which `--collect` skips: a synthetic figure never reaches Overleaf. That command trains no
  networks, so the figures that read their runs stop and say which one they miss: Figs 4.1-4.5, 5.2 and 5.3, table 4.1,
  and the appendix's conditional, overfitting, parameters and sweep.

## The figures here

| figure | shows | builds in |
|---|---|---|
| `chapter1/fig1_1` | the coded panels beside the task drawing: the three distributions as the rig draws them and the ideal observer's choice curves at σ = 0.2, in the manuscript's Fig 1 B-C style (no runs: `data/stimuli.py`) | either |
| `chapter2/fig2_1` | the coded panel beside the rig drawing: the normative midpoint against perceptual noise (no runs) | either |
| `chapter2/tab2_1` | the mice per cohort and genotype, and how many each analysis used (LaTeX): the snapshot, the switch runs and the opto-contrast and blocked-update runs | either |
| `chapter3/fig3_1` | expert behaviour on Uniform: each mouse's curve and their mean, the midpoints with 95 % intervals, width and lapses (the snapshot) | either |
| `chapter3/fig3_2` | trial history in the experts: recency, win-stay, lose-shift per mouse; the mean update matrix after correct trials (the snapshot) | either |
| `chapter3/fig3_3` | the bias check: every Hard session's criterion per mouse, the flagged sessions, the biased mice, both designs (the switch runs) | either |
| `chapter3/fig3_4` | blocks of days: one example mouse's choices and curves under each distribution, the PSE across phases, Hard-A − Hard-B against normative, each switch towards / none / away (the switch runs and, for the example, the snapshot) | either |
| `chapter3/fig3_5` | inside the blocks: the drift session by session, convergence measured as in the lab manuscript, overnight | either |
| `chapter3/fig3_6` | the daily alternation: the midpoint day by day, Hard-A − Hard-B per mouse for blocks, laser days and masking days against the ideal | either |
| `chapter4/fig4_1` | C–E: BE and SC on one trial, their update matrices at the median fits (A–B are drawings) | `sound_cat_disrnn` or `sound_cat` |
| `chapter4/fig4_2` | the range check: the mice against what BE and SC simulate with the first and the final ranges, and what the wider ranges cost (`sc-sbi-range` on the split-1 run) | either |
| `chapter4/fig4_3` | the pooled network's calibration (SBC) and coverage (the validation run's tables) | either |
| `chapter4/fig4_4` | parameter recovery and the confusion matrices of the voters and the consensus (the validation run's tables) | either |
| `chapter4/fig4_5` | the calls: each call's matrices, the shares on both splits; `fig4_5_split2` | either |
| `chapter4/tab4_1` | each mouse's errors, p-values and calls, a table per split (LaTeX) | either |
| `chapter4/fig4_6` | the Hard phases predicted from the Uniform fits | either |
| `chapter5/fig5_2` | absolute fit on both splits, the sweep, held-out likelihoods | either |
| `chapter5/fig5_3` | the all-mice network's latents (ABCD, E), the synthetic check (F), after errors (G) | `sound_cat_disrnn` |
| `chapter6/fig6_1` | expert Uniform, laser-on − laser-off trials per mouse with the equivalence margins; the HET verdict counts (the opto-contrasts run) | either |
| `chapter6/fig6_2` | laser sessions − masking sessions: between and compensation, WT beside HET (the opto-contrasts run) | either |
| `chapter6/fig6_3` | the light itself: criterion and d′ on every light-carrying session set, WT beside HET; WT's P(B) shift per stimulus bin (the light-artefact run) | either |
| `chapter6/fig6_4` | the trial after a laser trial against complete blocking under BE and SC (the blocked-update run) | either |
| `chapter6/fig6_5` | Hard-A and Hard-B days, laser-on − laser-off trials per mouse with the margins (the opto-contrasts run) | either |
| `appendix/figA_sweep` | the sweep: fit and open bottlenecks against the strength | either |
| `appendix/figA_overfitting` | held-back likelihood of five one-mouse networks against the bottleneck strength | either |
| `appendix/figA_conditional` | conditional psychometric curves by call | either |
| `appendix/figA_parameters` | BE and SC parameters per mouse, by call | either |
| `appendix/figA_per_mouse` | Appendix F, a page each: every expert mouse's binned choices and psychometric fit (`_psychometrics`), its update matrix after correct trials (`_matrices`) (the snapshot) | either |
| `appendix/figA_equivalence` | Appendix G: every mouse's equivalence verdicts, Uniform, Hard-A, Hard-B (the opto-contrasts run) | either |

Drawings (4.1 A–B, 5.1 and the others the plan lists) go in their figure's folder as their source (SVG or .drawio)
and the PDF exported from it; `--collect` takes those PDFs too. Figs 1.1 and 2.1 are drawings around a coded part:
their scripts draw only the panels with axes, lettered for the drawing's layout (`LETTERS` and `LETTER` in their
first cell), to be set beside the drawing.
