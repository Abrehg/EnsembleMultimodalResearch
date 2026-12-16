#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=cot_trace
#SBATCH --output=cot_trace_slurm-%j.out
#SBATCH --error=cot_trace_slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --qos=dcs-48hr

# Read and steer the chain of thought of the trained arm on your own questions (cot_trace.py, Logs/REASONING_COT_DESIGN.md).
#   sbatch cot_trace.sh --question "Tim rides 20 miles to work and back on 5 days. At 25 mph, how many hours is that?"
#   sbatch cot_trace.sh --question "..." --guide 1="Find the total distance per week."          # the trained way of steering a thought step
#   sbatch cot_trace.sh --question "..." --nudge 2="Divide the distance by the speed." --strength 0.1     # the untrained way
#   sbatch cot_trace.sh --after-rl --question "..."                                                  # the weights after the text-only RL stage
# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
ENV_BIN="${ENV_BIN:-${CONDA_ENVS:?CONDA_ENVS is not set (copy secrets.env.example to secrets.env)}/mulEnv/bin}"
if [ ! -f "$PROJECT_DIR/cot_trace.py" ]; then
    echo "Error: $PROJECT_DIR/cot_trace.py does not exist."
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
echo "[cot_trace] steps $R2T_COT_STEPS | start weights $R2T_INIT_PREFIX | selector $R2T_SELECTOR | args: $*"
python -u cot_trace.py "$@"
status=$?
echo "[cot_trace] exit status $status"
exit $status
