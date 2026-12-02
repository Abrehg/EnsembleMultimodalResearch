#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=analyze_reasoning_module
#SBATCH --output=analyze_reasoning_module_slurm-%j.out
#SBATCH --error=analyze_reasoning_module_slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --qos=dcs-48hr

# What does the reasoning module (TRM) do in the trained arm? (analyze_reasoning_module.py, Logs/CHANGELOG_analyze_reasoning_module.md Round 1.) How many of its 4 steps it runs, how much
# it changes the state, whether more or fewer steps change what the decoder can read, whether the decoder's answer depends on the module's output, and the generation reward by number of
# steps. The readings are in the script's docstring (written before the results). Read-only on weights/, scratch and the gate records; one GPU; about 30 minutes.
#
#   sbatch analyze_reasoning_module.sh                         # 100 rows per source for the cross-entropy measurements, 60 for the reward by depth
#   sbatch analyze_reasoning_module.sh --n-per-source 200      # tighter intervals
#   sbatch analyze_reasoning_module.sh --n-reward-per-source 0 # skip the generation part
# It needs the weights of the control (reasoning_dec_text_*) and of the TRM arm (reasoning_trm_text_*), as the matched evaluation does; it holds no credentials.
# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
ENV_BIN="${ENV_BIN:-${CONDA_ENVS:?CONDA_ENVS is not set (copy secrets.env.example to secrets.env)}/mulEnv/bin}"
if [ ! -f "$PROJECT_DIR/analyze_reasoning_module.py" ]; then
    echo "Error: $PROJECT_DIR/analyze_reasoning_module.py does not exist."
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
echo "[analyze_reasoning_module] start weights $R2T_INIT_PREFIX | selector $R2T_SELECTOR | args: $*"
python -u analyze_reasoning_module.py "$@"
status=$?
echo "[analyze_reasoning_module] exit status $status"
exit $status
