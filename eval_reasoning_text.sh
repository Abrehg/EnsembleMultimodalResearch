#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=eval_reasoning_text
#SBATCH --output=eval_reasoning_text_slurm-%j.out
#SBATCH --error=eval_reasoning_text_slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --qos=dcs-48hr

# The matched evaluation of the two text arms (eval_reasoning_text.py, CHANGELOG_reasoning_to_text.md Round 10): cb (the decoder alone), TRM and TRM + guided VAE on the same
# held-out problems, the same greedy generation and the same reward as the stage; the readings are in the script's docstring (written before the results). It writes
# Logs/results/eval_reasoning_text.json and the gate 'reasoning_text' (reasoning helps; the record names the chosen architecture and the weights the later phases load).
#
#   sbatch eval_reasoning_text.sh                          # 150 problems per source (about 1,800 per model), about an hour
#   sbatch eval_reasoning_text.sh --n-per-source 300       # tighter intervals
#   sbatch eval_reasoning_text.sh --arms cb,trm            # before arm B has finished
# Run it when both arms have finished their train stage (or on their 'best' checkpoints at the same step count: a mid-run evaluation of one arm against the end of the other is not
# a matched comparison). Read-only on weights/ and scratch.
# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
ENV_BIN="${ENV_BIN:-${CONDA_ENVS:?CONDA_ENVS is not set (copy secrets.env.example to secrets.env)}/mulEnv/bin}"
if [ ! -f "$PROJECT_DIR/eval_reasoning_text.py" ]; then
    echo "Error: $PROJECT_DIR/eval_reasoning_text.py does not exist."
    exit 1
fi
if type module > /dev/null 2>&1; then
    module purge
    module load gcc
fi
export OMP_NUM_THREADS=4
export PATH="$ENV_BIN:$PATH"
export R2T_MIX=v3
export R2T_PHASE=trm_text
export R2T_INIT_PREFIX="${R2T_INIT_PREFIX:-t2t_stage2_wide-bal_cb}"
export R2T_SELECTOR="${R2T_SELECTOR:-fixed}"
export R2T_TEXT_REPLAY_TAG="${R2T_TEXT_REPLAY_TAG:-wide-bal}"
cd "$PROJECT_DIR" || exit 1
echo "[eval_reasoning_text] start weights $R2T_INIT_PREFIX | selector $R2T_SELECTOR | args: $*"
python -u eval_reasoning_text.py "$@"
status=$?
echo "[eval_reasoning_text] exit status $status"
exit $status
