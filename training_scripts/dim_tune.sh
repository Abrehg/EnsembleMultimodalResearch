#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=dim_tuning
#SBATCH --output=slurm-%A.%a.out
#SBATCH --error=slurm-%A.%a.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --qos=dcs-48hr

# --- User-configurable ---
# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
PYTHON_SCRIPT_NAME="dim_tune.py"
VENV_NAME="mulEnv"
HF_TOKEN="${HF_TOKEN:-_}"                    # "_" = no token (the Python side then skips the Hub login)

# Optuna dimension-tuning knobs.
N_TRIALS=10
MAX_OPT_STEPS=5000
TRAIN_EXAMPLES=20000
EVAL_EXAMPLES=2000
EVAL_SAMPLES=500

# --- Sanity Checks ---
if [ -z "$HF_TOKEN" ]; then
    echo "Error: Hugging Face token not provided."
    echo "Put HF_TOKEN in secrets.env (copy secrets.env.example) or export it, then run: sbatch $0"
    exit 1
fi

if [ ! -d "$PROJECT_DIR" ]; then
    echo "Error: Project directory $PROJECT_DIR does not exist."
    exit 1
fi

PYTHON_SCRIPT_PATH="$PROJECT_DIR/$PYTHON_SCRIPT_NAME"
if [ ! -f "$PYTHON_SCRIPT_PATH" ]; then
    echo "Error: Python script $PYTHON_SCRIPT_PATH does not exist."
    exit 1
fi

# --- Environment Setup ---
echo "Loading modules..."
module purge
module load gcc

export http_proxy=http://proxy:8888
export https_proxy=http://proxy:8888
export HTTP_PROXY=http://proxy:8888
export HTTPS_PROXY=http://proxy:8888
export WANDB_CORE=false

export OMP_NUM_THREADS=4

ENV_BIN="${CONDA_ENVS:?CONDA_ENVS is not set (copy secrets.env.example to secrets.env)}/$VENV_NAME/bin"
export PATH="$ENV_BIN:$PATH"

# Verify Python and pip are from the venv
echo "Python executable: $(which python)"

# Navigate to the project directory
echo "Changing to project directory: $PROJECT_DIR"
cd "$PROJECT_DIR"

# --- Networking / HF settings ---
# The Optuna dimension search is a single-process job (no distributed
# training), so we skip the torchrun rendezvous setup used by the other jobs.
export HF_HUB_HTTP_TIMEOUT=300
export REQUESTS_TIMEOUT=300

# --- One-time dataset preparation ---
# Compile + split the shared multi-task CSVs (text_to_text.py's data
# pipeline: Minerva Math, DeepMind Mathematics, Logi-Glue, TriviaQA, NQ Open,
# ASQA) onto scratch so they persist for future runs, including
# text_to_text.py's own runs. On subsequent jobs this is a no-op that just
# loads the CSVs already on disk.
echo "Ensuring the shared multi-task dataset is compiled locally..."
python "$PYTHON_SCRIPT_PATH" \
    --token "$HF_TOKEN" \
    --prepare_data_only

# --- Running the dimension-tuning study ---
echo "Starting Optuna dimension tuning..."
python "$PYTHON_SCRIPT_PATH" \
    --token "$HF_TOKEN" \
    --n_trials "$N_TRIALS" \
    --max_opt_steps "$MAX_OPT_STEPS" \
    --train_examples "$TRAIN_EXAMPLES" \
    --eval_examples "$EVAL_EXAMPLES" \
    --eval_samples "$EVAL_SAMPLES"


EXIT_CODE=$?
if [ $EXIT_CODE -eq 0 ]; then
    echo "Python script completed successfully."
else
    echo "Python script exited with error code $EXIT_CODE."
fi

echo "Job finished."