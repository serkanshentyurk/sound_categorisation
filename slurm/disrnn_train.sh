#!/bin/bash
#SBATCH -p cpu,cpu_backfill
#SBATCH -N 1
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
# One network of the disRNN and GRU sweep per array task (thesis analysis 5; sound_categorisation/disrnn/sweep.py),
# in the sound_cat_disrnn environment, on one CPU thread. Upper estimates at 10^5 steps (timed in the sandbox,
# 29 November, at the paper's sizes): about 1 h for a one-mouse network, 7 h for an all-mice one; the GRUs less.
# A task saves a checkpoint at each of the plan's steps and continues from the last one, so a task stopped by the
# time limit or by cpu_backfill carries on when resubmitted with submit.sh ... --run-id ID --missing.
# Submit via:  bash slurm/submit.sh disrnn-train --cohort C --split session --round choose --run-id ID
set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
source slurm/env.sh disrnn
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

echo "=== disrnn_train task ${SLURM_ARRAY_TASK_ID} on $(hostname) $(date) ==="
sc-disrnn-train --task-id "${SLURM_ARRAY_TASK_ID}" "$@"
echo "=== done $(date) ==="
