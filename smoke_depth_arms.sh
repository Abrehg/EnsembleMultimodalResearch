#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=smoke_depth_arms
#SBATCH --output=smoke_depth_arms_slurm-%j.out
#SBATCH --error=smoke_depth_arms_slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --qos=dcs-48hr

# GPU smoke test of a depth-trained arm BEFORE its 15-hour training job (smoke_depth_arms.py, Logs/CHANGELOG_reasoning_to_text.md Round 16). It builds the real model on the GPU for the
# phase, runs the first thing a training job does (the device and dtype of every parameter, broadcast_parameters' precondition, a few real rows through forward, loss, backward and an
# optimizer step, a validation generation) and prints ALL CHECKS OK or FAILED: [...]. It writes nothing (weights/ and the gate records are only read); one GPU, a few minutes. It holds no
# credentials. Job 4938228 (trm3_text) died one minute after it started on a CPU/GPU mismatch that no CPU test could see; this is the check that would have caught it.
#
#   sbatch smoke_depth_arms.sh trm3_text          # the phase is the first argument: trm2_text, trm3_text or trm3p_text
#   sbatch smoke_depth_arms.sh trm3_text --rows 12
# Read the last line of its .out file; only when it says ALL CHECKS OK submit the arm (SUBMIT=1 ./reasoning_text_arms.sh trm3).
# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
ENV_BIN="${ENV_BIN:-${CONDA_ENVS:?CONDA_ENVS is not set (copy secrets.env.example to secrets.env)}/mulEnv/bin}"
PHASE="${1:-trm3_text}"
shift
if [ ! -f "$PROJECT_DIR/smoke_depth_arms.py" ]; then
    echo "Error: $PROJECT_DIR/smoke_depth_arms.py does not exist."
    exit 1
fi
if type module > /dev/null 2>&1; then
    module purge
    module load gcc
fi
export OMP_NUM_THREADS=4
export PATH="$ENV_BIN:$PATH"
export R2T_MIX=v3
export R2T_PHASE="$PHASE"
export R2T_INIT_PREFIX="${R2T_INIT_PREFIX:-t2t_stage2_wide-bal_cb}"
export R2T_SELECTOR="${R2T_SELECTOR:-fixed}"
export R2T_TEXT_REPLAY_TAG="${R2T_TEXT_REPLAY_TAG:-wide-bal}"
export R2T_TRM_DEPTH="${R2T_TRM_DEPTH:-2-6}"
export R2T_TRM_EVAL_DEPTH="${R2T_TRM_EVAL_DEPTH:-4}"
export R2T_TRM_DEEP_SUP="${R2T_TRM_DEEP_SUP:-0.5}"
cd "$PROJECT_DIR" || exit 1
echo "[smoke_depth_arms] phase $R2T_PHASE | start weights $R2T_INIT_PREFIX | selector $R2T_SELECTOR | args: $*"
python -u smoke_depth_arms.py --device cuda "$@"
status=$?
echo "[smoke_depth_arms] exit status $status"
exit $status
