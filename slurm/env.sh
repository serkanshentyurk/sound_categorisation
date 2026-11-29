# The cluster environment for this repo. Source it, don't run it:
#
#   source slurm/env.sh            sound_cat: everything but thesis analysis 5
#   source slurm/env.sh disrnn     sound_cat_disrnn: analysis 5, disRNN and the GRU (SETUP.md)
#
# The Slurm jobs source it, and so does the load-env alias (START_HERE.md, "On the cluster"), so `load-env disrnn`
# works too. Only the exact word `disrnn` switches: a job script that sources this file without arguments passes
# its own first argument on, and none of them is `disrnn`.
module load miniconda
if [ "${1:-}" = "disrnn" ]; then
  conda activate sound_cat_disrnn
else
  conda activate sound_cat
fi
# If sound_cat was already active (from ~/.bashrc, or a job inheriting the submitting shell), `module load`
# has just put the shared miniconda's bin ahead of it and `conda activate` changes nothing, so `python` and
# `pip` would be the shared ones. Put the environment first again.
export PATH="$CONDA_PREFIX/bin:$PATH"
export PYTHONNOUSERSITE=1      # ignore packages in ~/.local: they would be imported instead of the env's
export PYTHONUNBUFFERED=1      # progress lines reach Slurm's .out files as they happen
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ -z "${BEHAV_DATA_DIR:-}" ]; then
  echo "BEHAV_DATA_DIR is not set. Add to ~/.bashrc: export BEHAV_DATA_DIR=/ceph/akrami/<Name>/Head_Fixed_Behavior/Data" >&2
fi
