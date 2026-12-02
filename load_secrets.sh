#!/bin/bash
# Sourced by the launchers (never run it): loads secrets.env and makes `sbatch` carry the notification address.
# secrets.env is untracked; copy secrets.env.example to secrets.env and fill it in:
#   HF_TOKEN        Hugging Face token (gated datasets, downloads)
#   WANDB_API_KEY   Weights & Biases key (logging)
#   MAIL_USER       address for SLURM job notifications
#   PROJECT_DIR     this repository on the cluster (default: the folder the job was submitted from)
#   CONDA_ENVS      the folder that holds the training environment (the launchers stop with a message if it is needed and missing)
#   CLUSTER_SCRATCH scratch space for datasets and caches (the same)
# #SBATCH lines inside a script cannot read variables, so the address is passed on the command line: the function below adds
# --mail-user to every `sbatch` run from a shell that has sourced this file. To get it in your interactive shell, add one line to
# ~/.bashrc (use your project path):   . /path/to/mul_research/load_secrets.sh
# A value already set in the environment wins over secrets.env. SECRETS_FILE=/other/path overrides the location of secrets.env.
_ls_dir="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
_ls_file="${SECRETS_FILE:-$_ls_dir/secrets.env}"
if [ -f "$_ls_file" ]; then
    # a value that is already in the environment wins over the file (so `CLUSTER_SCRATCH=/other sbatch x.sh` and a test's sandbox can override it)
    _ls_keys="$(grep -oE '^[A-Za-z_][A-Za-z0-9_]*=' "$_ls_file" | tr -d '=')"
    for _ls_k in $_ls_keys; do eval "_ls_pre_$_ls_k=\"\${$_ls_k-__unset__}\""; done
    set -a
    . "$_ls_file"
    set +a
    for _ls_k in $_ls_keys; do
        eval "_ls_v=\"\$_ls_pre_$_ls_k\""
        if [ "$_ls_v" != "__unset__" ]; then export "$_ls_k=$_ls_v"; fi
        unset "_ls_pre_$_ls_k"
    done
    unset _ls_keys _ls_k _ls_v
fi
sbatch() { command sbatch ${MAIL_USER:+--mail-user="$MAIL_USER"} "$@"; }
unset _ls_dir _ls_file
