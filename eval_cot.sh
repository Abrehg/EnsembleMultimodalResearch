#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=eval_cot
#SBATCH --output=eval_cot_slurm-%j.out
#SBATCH --error=eval_cot_slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --qos=dcs-48hr

# Evaluation of the chain-of-thought arm and its gate cot_readout (eval_cot.py; the readings C1 to C5 are in Logs/REASONING_COT_DESIGN.md and were written before any result).
#   sbatch eval_cot.sh                                 # writes Logs/results/eval_cot.json and the gate record
#   sbatch eval_cot.sh --tag latest --no-gate --out Logs/results/eval_cot_latest.json
#   sbatch eval_cot.sh --after-rl                      # the weights after text-only RL; Logs/results/eval_cot_after_rl.json, no gate record
# Read-only on weights/ and scratch.
# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
ENV_BIN="${ENV_BIN:-${CONDA_ENVS:?CONDA_ENVS is not set (copy secrets.env.example to secrets.env)}/mulEnv/bin}"
if [ ! -f "$PROJECT_DIR/eval_cot.py" ]; then
    echo "Error: $PROJECT_DIR/eval_cot.py does not exist."
    exit 1
fi
if type module > /dev/null 2>&1; then
    module purge
    module load gcc
fi
export OMP_NUM_THREADS=4
export PATH="$ENV_BIN:$PATH"
export R2T_MIX=v3
export R2T_PHASE=cot_text
export R2T_INIT_PREFIX="${R2T_INIT_PREFIX:-t2t_stage2_wide-bal_cb}"
export R2T_SELECTOR="${R2T_SELECTOR:-fixed}"
export R2T_TEXT_REPLAY_TAG="${R2T_TEXT_REPLAY_TAG:-wide-bal}"
export R2T_COT_STEPS="${R2T_COT_STEPS:-4}"
export R2T_COT_THOUGHT_TOKENS="${R2T_COT_THOUGHT_TOKENS:-48}"
cd "$PROJECT_DIR" || exit 1
echo "[eval_cot] steps $R2T_COT_STEPS | start weights $R2T_INIT_PREFIX | selector $R2T_SELECTOR | args: $*"
python -u eval_cot.py "$@"
status=$?
echo "[eval_cot] exit status $status"
exit $status
