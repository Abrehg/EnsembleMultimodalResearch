#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=reasoning_to_text_training
#SBATCH --output=reasoning_to_text_slurm-%A.%a.out
#SBATCH --error=reasoning_to_text_slurm-%A.%a.err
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
PYTHON_SCRIPT_NAME="reasoning_to_text.py"
VENV_NAME="mulEnv"

# PHASES (CHANGELOG_reasoning_to_text.md, Round 1). The reasoning expert is trained in four phases plus a small RL stage, chosen per
# submission with R2T_PHASE; each phase continues from the previous one's finished weights and stops after EVERY stage for review,
# so resubmit with the same R2T_PHASE to run its next stage. Progress is kept per phase on barn.
#
#   R2T_PHASE=trm_text    (default) TRM only, text rows            stages: traj_gen, tune, train
#   R2T_PHASE=trm_ocr     TRM only, OCR page + text rows           stages: traj_gen, train      needs ocr_encoder_* (enc_pre ocr_train)
#   R2T_PHASE=vae_text    VAE attached (the added module), text    stages: train
#   R2T_PHASE=vae_image   VAE attached, image + text rows          stages: traj_gen, train      needs image_encoder_* (enc_pre image_train)
#   R2T_PHASE=rl          the small REINFORCE stage                stages: train
#
# Order of the whole model (CHANGELOG_ocr_to_text.md): text_to_text -> ocr_to_text -> reasoning_to_text. The model learns to read a page together
# with a question BEFORE the reasoning expert is trained, so the first reasoning phase starts from the OCR stage's weights (prefix ocr2t).
# Examples (the first phase starts from the ocr_to_text run; set it once):
#   R2T_INIT_PREFIX=ocr2t R2T_PHASE=trm_text sbatch reasoning_to_text.sh     # run three times: traj_gen, tune, train
#   (without the OCR stage the first phase can start from the text_to_text run instead: R2T_INIT_PREFIX=t2t_stage2_long_p1)
#   R2T_PHASE=trm_ocr sbatch reasoning_to_text.sh                                          # after trm_text finished
# Options: R2T_REPLAY=0.25 (share of earlier-phase rows mixed into a later phase; 0 = none), R2T_SELECTOR=fixed (the educational
# agent's reasoning-then-text selector: every row goes through reasoning, selection loss off; use the same value in every phase),
# R2T_COLD_START=1 (allow a phase without its predecessor), T2T_DECODER_LAYERS / T2T_DECODER_TOKEN_MEMORY (as in training_scripts/text_to_text.sh; they
# must match the text_to_text weights in R2T_INIT_PREFIX or the extra parts start fresh). The stage-0 winner's decoder configuration
# (stage0_winner.json) is applied automatically so the decoder matches the text_to_text weights.
# Round 5 options (CHANGELOG_reasoning_to_text.md; all off unless set; details in reasoning_to_text.py's docstring):
#   R2T_TEXT_REPLAY=0.25 R2T_TEXT_REPLAY_TAG=wide-full   long-form text rows of the text_to_text data in every epoch, so the decoder keeps writing worked
#                                                        solutions (sources: R2T_TEXT_REPLAY_SOURCES, default the six base sources plus the license-clean
#                                                        wide ones; R2T_TEXT_REPLAY_POOL=20000 rows per source kept in memory)
#   R2T_OVERRIDES='{"reward.trajectory_decoder_coef": 0.5}'   the decoder also writes the worked solution from the reasoning state
#   R2T_OVERRIDES='{"decoder_lr_scale": 0.1}'            the decoder trains at 0.1 x the learning rate (do not change it between a run and its resume)
#   The character space of the text layer (the escape marker) is followed from the weights the phase starts from; R2T_TEXT_ESCAPE=0/1 only to state it.
# Round 7 options (CHANGELOG_reasoning_to_text.md; off unless set; details in reasoning_to_text.py's docstring and reasoning_prepare_data.sh):
#   R2T_MIX=v2   the mixes of 2026-11-10 (one dataset per modality, tiers base / extra, no Qwen trajectories: fewer stages per phase; build the data first with
#                reasoning_prepare_data.sh using the same variables). R2T_FULL_RES=1 feeds images at their own size. R2T_CKPT_EVERY=100 R2T_EVAL_EVERY=1000 make the
#                checkpoints and evaluations less frequent (the default is a ~1 GB checkpoint after every optimizer step).
#
# The pipeline in the order of the phases above stops after EVERY stage for review;
# just resubmit this job to continue to the next one. Progress is tracked
# on barn, so finished stages are skipped. This script expects a frozen
# text encoder (enc_pre.py's text_train stage) AND a frozen vision encoder
# (enc_pre.py's image_train stage) already present in the shared weights/
# directory -- if either is missing it falls back to a randomly initialised
# encoder for that modality, with a warning. Run this *after* training_scripts/text_to_text.py
# (and, for the best text_output warm start, after image_to_text.py too).
#
# The traj_gen stage additionally loads Qwen2.5-VL-7B-Instruct via
# transformers to generate reasoning trajectories -- needs a transformers
# version with Qwen2.5-VL support (Qwen2_5_VLForConditionalGeneration). It
# runs single-process (like the tune stage) and releases the model before
# returning, so it never coexists in memory with the training model in any
# later stage.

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
# R2T_CKPT_MAX_FAILS=0 / R2T_CKPT_PREFLIGHT_GB=0 switch them off.
export R2T_CKPT_MAX_FAILS="${R2T_CKPT_MAX_FAILS:-3}"
export R2T_CKPT_PREFLIGHT_GB="${R2T_CKPT_PREFLIGHT_GB:-12}"
export REQUESTS_TIMEOUT=300

# --- One-time dataset preparation ---
# Download + normalise the source tasks of the selected phase (R2T_PHASE; text: logi_glue, NuminaMath-CoT (capped), GSM8K, TruthfulQA,
# CommonsenseQA; OCR: DocVQA and rendered pages; image: Geometry3K, AI2D, ScienceQA, ChartQA) into a compiled arrow dataset on
# scratch (shuffled, then split into train/val per source), so it persists
# for future runs. On later jobs this just loads what's already on disk.
# Plain single-process invocation -- data prep doesn't touch the GPU and
# gains nothing from being launched across multiple ranks.
echo "Ensuring reasoning_to_text dataset is compiled locally..."
python "$PYTHON_SCRIPT_PATH" \
    --token "$HF_TOKEN" \
    --wandb_key "$WANDB_API_KEY" \
    --prepare_data_only

# --- Running the staged pipeline ---
# Distributed across every GPU this job was allocated on this one node (see
# reasoning_to_text.py's dist_utils.py for how train()/reasoning_rl() use
# this; the traj_gen and tune stages stay single-process regardless of
# world size -- see that same module docstring for why). NPROC defaults to
# the node's actual allocated GPU count (SLURM_GPUS_ON_NODE) rather than a
# hardcoded number, so it can't drift out of sync with the #SBATCH --gres
# line above.
NPROC="${SLURM_GPUS_ON_NODE:-1}"
echo "Starting reasoning_to_text pipeline across $NPROC GPU(s) (stops after each stage)..."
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
exit $EXIT_CODE   # so SLURM records a failed run as failed (dependencies and the fail mail rely on it)
