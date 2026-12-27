#!/usr/bin/env bash
# Submit one stage of the model-identification chain. The array size is derived from the code (so
# the job count can never disagree with the task grid) and the run id is created once here, so every
# array task writes into the same run directory and its logs land in that run's logs/ folder.
#
#   bash slurm/submit.sh sbi-train    [sc-sbi-train args]                     # networks → <data root>/snpe_networks
#   bash slurm/submit.sh grid-search  --cohort C --distribution uniform --fit-target update_matrix [--run-id ID]
#   bash slurm/submit.sh sbi-condition --cohort C --distribution uniform [--run-id ID]
#   bash slurm/submit.sh sbi-sbc      --cohort C --distribution uniform --run-id ID   # calibration, into the same run
#   bash slurm/submit.sh sbi-check    --cohort C --run-id ID [--networks-dir DIR]      # networks vs current code, one job
#   bash slurm/submit.sh disrnn-train --cohort C --split session --round choose|score --run-id ID   # analysis 5,
#                                     after load-env disrnn; the run is under disrnn/<cohort> (docs/runs.md)
#
# Grid-search arrays are throttled to GS_ARRAY_THROTTLE concurrent tasks (default 150), disrnn-train arrays to
# DISRNN_ARRAY_THROTTLE (default 150):
#   GS_ARRAY_THROTTLE=100 bash slurm/submit.sh grid-search ...
#
# Tasks of a grid-search or disrnn-train run that left no output (a time limit, a node failure) are resubmitted
# with --missing, once none of that run's tasks is still queued or running (they would run twice):
#   bash slurm/submit.sh grid-search --cohort C --distribution uniform --fit-target update_matrix --run-id ID --missing
#
# C is a synthetic cohort or a cohort name from config.yaml (e.g. opto1-cohort). grid-search / sbi-condition:
# without --run-id a new run is created under model_identification/<cohort> and its id is printed; pass that
# id to the other stages and to --gather / sc-consensus so they share the run (an id that is not there is refused):
#
#   RUN=$(sc-new-run --report model_identification --cohort opto1-cohort)
#   bash slurm/submit.sh grid-search   --cohort opto1-cohort --distribution uniform --fit-target update_matrix --run-id $RUN
#   bash slurm/submit.sh sbi-condition --cohort opto1-cohort --distribution uniform --run-id $RUN
#   bash slurm/submit.sh sbi-sbc       --cohort opto1-cohort --distribution uniform --run-id $RUN
#   sc-grid-search --cohort opto1-cohort --distribution uniform --fit-target update_matrix --run-id $RUN --gather
#   sc-consensus --cohort opto1-cohort --distribution uniform --run-id $RUN
#
# After a change to the fitting code, check the whole chain small before any of the above:
#   sbatch slurm/smoke.sh
#
# Run it after load-env (or `source slurm/env.sh`), from anywhere in the repo.
set -euo pipefail
cd "$(dirname "$0")/.."
stage="${1:?sbi-train|sbi-condition|sbi-sbc|sbi-check|grid-search|disrnn-train}"; shift
missing=0
args=()
for a in "$@"; do
  if [ "$a" = --missing ]; then missing=1; else args+=("$a"); fi
done
set -- ${args[@]+"${args[@]}"}
if [ "$missing" = 1 ] && ! { { [ "$stage" = grid-search ] || [ "$stage" = disrnn-train ]; } \
                               && printf '%s\n' "$@" | grep -qx -- '--run-id'; }; then
  echo "--missing resubmits the unfinished tasks of an existing grid-search or disrnn-train run: give --run-id" >&2
  exit 1
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   # the login node caps threads
case "$stage" in
  sbi-train)     cmd=sc-sbi-train;     sh=slurm/sbi_train.sh ;;
  sbi-condition) cmd=sc-sbi-condition; sh=slurm/sbi_condition.sh ;;
  sbi-sbc)       cmd=sc-sbi-sbc;       sh=slurm/sbi_sbc.sh ;;
  sbi-check)     cmd=sc-sbi-check;     sh=slurm/sbi_check.sh ;;
  grid-search)   cmd=sc-grid-search;   sh=slurm/grid_search.sh ;;
  disrnn-train)  cmd=sc-disrnn-train;  sh=slurm/disrnn_train.sh ;;
  *) echo "unknown stage $stage"; exit 1 ;;
esac
report=model_identification
if [ "$stage" = disrnn-train ]; then report=disrnn; fi

# --- where do the logs go?
if [ "$stage" = sbi-train ]; then
  logdir="$(python -c 'from sound_categorisation.data.paths import data_root; print(data_root() / "snpe_networks" / "logs")')"
  mkdir -p "$logdir"
  extra=()
else
  cohort="$(python - "$@" <<'PY'
import sys; a = sys.argv[1:]; print(a[a.index('--cohort') + 1])
PY
)"
  if printf '%s\n' "$@" | grep -qx -- '--run-id'; then
    run_id="$(python - "$@" <<'PY'
import sys; a = sys.argv[1:]; print(a[a.index('--run-id') + 1])
PY
)"
    extra=()
  else
    run_id="$(sc-new-run --report "$report" --cohort "$cohort")"
    echo "new run: $report/$cohort/$run_id"
    extra=(--run-id "$run_id")
  fi
  run_path="$(python -c "from sound_categorisation.data.paths import run_dir; print(run_dir('$report', '$cohort', '$run_id'))")"
  if [ ! -d "$run_path" ]; then
    echo "no run $run_path: check --cohort and --run-id (without --run-id a new run is made)" >&2
    exit 1
  fi
  logdir="$run_path/logs"
  mkdir -p "$logdir"
fi

# --print-array and --print-missing may print progress first (grid search loads the cohort: snapshot and cohort
# lines), so keep only the last line, and stop if that is not an array range or list
if [ "$missing" = 1 ]; then
  range="$("$cmd" --print-missing "$@" | tail -n 1)"
  if [ "$range" = none ]; then
    echo "nothing to resubmit: every task of this run has its partial"
    exit 0
  fi
  pattern='^[0-9][0-9,-]*$'
else
  range="$("$cmd" --print-array "$@" ${extra[@]+"${extra[@]}"} | tail -n 1)"
  pattern='^[0-9]+-[0-9]+$'
fi
if ! [[ "$range" =~ $pattern ]]; then
  echo "could not read the array from $cmd (last line: '$range')" >&2
  exit 1
fi
if [ "$stage" = grid-search ]; then range="${range}%${GS_ARRAY_THROTTLE:-150}"; fi
if [ "$stage" = disrnn-train ]; then range="${range}%${DISRNN_ARRAY_THROTTLE:-150}"; fi
echo "sbatch --array=$range --output=$logdir/${stage}_%A_%a.out --error=$logdir/${stage}_%A_%a.err $sh $* ${extra[*]+"${extra[*]}"}"
sbatch --array="$range" --job-name="$stage" --output="$logdir/${stage}_%A_%a.out" --error="$logdir/${stage}_%A_%a.err" \
       "$sh" "$@" ${extra[@]+"${extra[@]}"}
