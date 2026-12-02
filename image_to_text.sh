#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=image_to_text_training
#SBATCH --output=image_to_text_slurm-%A.%a.out
#SBATCH --error=image_to_text_slurm-%A.%a.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:6
#SBATCH --time=48:00:00
#SBATCH --qos=dcs-48hr

# --- User-configurable ---
# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
PYTHON_SCRIPT_NAME="image_to_text.py"
VENV_NAME="mulEnv"
HF_TOKEN="${HF_TOKEN:-_}"                    # "_" = no token (the Python side then skips the Hub login)
WANDB_API_KEY="${WANDB_API_KEY:-_}"          # "_" = Weights & Biases logging off

# The staged pipeline (tune -> train) stops after the tuning stage for
# review; just resubmit this job to continue. Progress is tracked on
# scratch, so finished stages are skipped. This script expects a frozen
# text encoder (enc_pre.py's text_train stage) AND a frozen vision encoder
# (enc_pre.py's image_train stage) already present in the shared weights/
# directory -- if either is missing it falls back to a randomly initialised
# encoder for that modality, with a warning. Run this *after* training_scripts/text_to_text.py,
# once both frozen encoders it depends on exist.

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

# geoqa (Geometry3K) is Google-Drive-hosted, not a HF/direct-HTTP source --
# needs gdown, not in mulEnv by default. Pure-Python package (no C
# extensions to compile, unlike h5py's ppc64le build issues) so plain pip
# install is reliable here; idempotent, cheap no-op on repeat runs.
pip install --quiet gdown

# Navigate to the project directory
echo "Changing to project directory: $PROJECT_DIR"
cd "$PROJECT_DIR"

# --- Networking / HF settings ---
export HF_HUB_HTTP_TIMEOUT=300
# Checkpoint guards (CHANGELOG_text_to_text.md Round 36; the f1 run of text_to_text lost 18 hours to checkpoint writes that failed silently): the job stops at
# the 3rd checkpoint save in a row that fails, and writes and deletes 12 GB in weights/ before training to see a full quota in the first minute.
# IMG2T_CKPT_MAX_FAILS=0 / IMG2T_CKPT_PREFLIGHT_GB=0 switch them off.
export IMG2T_CKPT_MAX_FAILS="${IMG2T_CKPT_MAX_FAILS:-3}"
export IMG2T_CKPT_PREFLIGHT_GB="${IMG2T_CKPT_PREFLIGHT_GB:-12}"
export REQUESTS_TIMEOUT=300
# Matches image_to_text.py's own HF_CACHE (= DATA_DIR/hf_cache, always
# passed explicitly as cache_dir= to every load_dataset() call, so these
# env vars don't change any code behavior) -- set here purely so a manual
# `huggingface-cli download` from a login node lands in the same place the
# training job already looks.
export HF_HOME="${CLUSTER_SCRATCH:?CLUSTER_SCRATCH is not set (copy secrets.env.example to secrets.env)}/image_to_text_data/hf_cache"
export HF_DATASETS_CACHE="$HF_HOME"

# --- One-time dataset preparation ---
# Download + normalise all five source tasks (ChartQA, GeoQA, CLEVR, AI2D,
# ScienceQA) into a single compiled arrow dataset on scratch (shuffled, then
# split into train/val per source), so it persists for future runs. On
# later jobs this just loads what's already on disk. Plain single-process
# invocation -- data prep doesn't touch the GPU and gains nothing from being
# launched across multiple ranks.
echo "Ensuring image_to_text dataset is compiled locally..."
python "$PYTHON_SCRIPT_PATH" \
    --token "$HF_TOKEN" \
    --wandb_key "$WANDB_API_KEY" \
    --prepare_data_only

# --- Running the staged tune -> train pipeline ---
# Distributed across every GPU this job was allocated on this one node (see
# image_to_text.py's dist_utils.py for how train() uses this; the tuning
# stage stays single-process regardless of world size -- see that same
# module docstring for why). NPROC defaults to the node's actual allocated
# GPU count (SLURM_GPUS_ON_NODE) rather than a hardcoded number, so it
# can't drift out of sync with the #SBATCH --gres line above.
NPROC="${SLURM_GPUS_ON_NODE:-1}"
echo "Starting image_to_text tuning/training across $NPROC GPU(s) (stops after the tuning stage)..."
if [ "$NPROC" -gt 1 ]; then
    torchrun --standalone --nproc_per_node="$NPROC" "$PYTHON_SCRIPT_PATH" \
        --token "$HF_TOKEN" \
        --wandb_key "$WANDB_API_KEY"
else
    python "$PYTHON_SCRIPT_PATH" \
        --token "$HF_TOKEN" \
        --wandb_key "$WANDB_API_KEY"
fi


EXIT_CODE=$?
if [ $EXIT_CODE -eq 0 ]; then
    echo "Python script completed successfully."
else
    echo "Python script exited with error code $EXIT_CODE."
fi

echo "Job finished."
