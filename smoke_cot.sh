#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=smoke_cot
#SBATCH --output=smoke_cot_slurm-%j.out
#SBATCH --error=smoke_cot_slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --qos=dcs-48hr

# GPU smoke test and FIT TEST of the chain-of-thought arm before its long job (smoke_cot.py, Logs/REASONING_COT_DESIGN.md): plumbing on the device, speed, and whether a dozen real rows can be
# fitted so that each step reads as its own thought and follows a guide. Writes nothing. About 20 minutes on one GPU.
#   sbatch smoke_cot.sh
# Only when its last line says ALL CHECKS OK: SUBMIT=1 ./reasoning_text_arms.sh cot
# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
ENV_BIN="${ENV_BIN:-${CONDA_ENVS:?CONDA_ENVS is not set (copy secrets.env.example to secrets.env)}/mulEnv/bin}"
if [ ! -f "$PROJECT_DIR/smoke_cot.py" ]; then
    echo "Error: $PROJECT_DIR/smoke_cot.py does not exist."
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
export R2T_COT_COUNTER_PROB="${R2T_COT_COUNTER_PROB:-0.5}"
# the arm's own overrides (reasoning_text_arms.sh cot), so that the fit trains with the arm's decoder rate
if [ -z "${R2T_OVERRIDES:-}" ]; then export R2T_OVERRIDES='{"epochs": 3, "decoder_lr_scale": 0.1}'; fi
cd "$PROJECT_DIR" || exit 1
echo "[smoke_cot] steps $R2T_COT_STEPS | start weights $R2T_INIT_PREFIX | selector $R2T_SELECTOR | args: $*"
python -u smoke_cot.py --device cuda "$@"
status=$?
echo "[smoke_cot] exit status $status"
exit $status
