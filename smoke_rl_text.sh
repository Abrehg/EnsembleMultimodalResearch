#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=smoke_rl_text
#SBATCH --output=smoke_rl_text_slurm-%j.out
#SBATCH --error=smoke_rl_text_slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --qos=dcs-48hr

# GPU smoke test of the TEXT-ONLY RL phase BEFORE its job (smoke_rl_text.py, Logs/CHANGELOG_reasoning_to_text.md Round 17). The RL stage has never run on a GPU. This builds the real model on
# the GPU for the phase (the stage gates ENFORCED, as in the real run), checks the setup (the phase continues from the text arm, no OCR encoder, the block's form, every parameter on the
# device) and runs two REINFORCE iterations on real RL rows (reward, log-probability, loss, backward, optimizer step). It writes nothing; one GPU, a few minutes; no credentials.
#
#   sbatch smoke_rl_text.sh                 # architecture trm (R2T_ARCH=trm), from the text arm, no OCR
#   R2T_ARCH=cot sbatch smoke_rl_text.sh    # on the chain of thought (its gate cot_readout must have passed); also runs the supervised thought rows RL keeps
# Read the last line of its .out file; only when it says ALL CHECKS OK submit the stage:   SUBMIT=1 ./reasoning_text_arms.sh rl_text   (with the same R2T_ARCH)
# It needs the RL text sets built first (R2T_MIX=v3 R2T_PHASE=rl_text sbatch reasoning_prepare_data.sh) and says so if they are not.
# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
ENV_BIN="${ENV_BIN:-${CONDA_ENVS:?CONDA_ENVS is not set (copy secrets.env.example to secrets.env)}/mulEnv/bin}"
if [ ! -f "$PROJECT_DIR/smoke_rl_text.py" ]; then
    echo "Error: $PROJECT_DIR/smoke_rl_text.py does not exist."
    exit 1
fi
if type module > /dev/null 2>&1; then
    module purge
    module load gcc
fi
export OMP_NUM_THREADS=4
export PATH="$ENV_BIN:$PATH"
export R2T_MIX=v3
export R2T_PHASE=rl_text
export R2T_ARCH="${R2T_ARCH:-trm}"
export R2T_RL_TEXT_FROM=arm
export R2T_SELECTOR="${R2T_SELECTOR:-fixed}"
export R2T_TEXT_REPLAY_TAG="${R2T_TEXT_REPLAY_TAG:-wide-bal}"
cd "$PROJECT_DIR" || exit 1
echo "[smoke_rl_text] phase $R2T_PHASE | architecture $R2T_ARCH | from the text arm | selector $R2T_SELECTOR | args: $*"
python -u smoke_rl_text.py --device cuda "$@"
status=$?
echo "[smoke_rl_text] exit status $status"
exit $status
