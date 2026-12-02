#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=ocr_to_text_training
#SBATCH --output=ocr_to_text_slurm-%A.%a.out
#SBATCH --error=ocr_to_text_slurm-%A.%a.err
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
PYTHON_SCRIPT_NAME="ocr_to_text.py"
VENV_NAME="mulEnv"
HF_TOKEN="${HF_TOKEN:-_}"                    # "_" = no token (the Python side then skips the Hub login)
WANDB_API_KEY="${WANDB_API_KEY:-_}"          # "_" = Weights & Biases logging off

# The staged pipeline (tune -> train) stops after the tuning stage for
# review; just resubmit this job to continue. Progress is tracked on
# scratch, so finished stages are skipped. This script expects a frozen
# text encoder (enc_pre.py's text_train stage) AND a frozen OCR encoder
# (enc_pre.py's ocr_train stage) already present in the shared weights/
# directory -- if either is missing it falls back to a randomly initialised
# encoder for that modality, with a warning. Run this *after*
# training_scripts/text_to_text.py, once both frozen encoders it depends on exist.

# --- Position in the pipeline (CHANGELOG_ocr_to_text.md, Round 1) ---
# text_to_text (stage 1, stage 2)  ->  ocr_to_text  ->  reasoning_to_text (trm_text, trm_ocr, vae_text, vae_image, rl).
# Run as the second step, start from the finished text_to_text weights and keep the text answers (all opt-in, see ocr_to_text.py's docstring):
#   OCR2T_INIT_PREFIX=t2t_stage2_long_p1 OCR2T_REPLAY=0.5 sbatch ocr_to_text.sh        # run twice: 'tune' (stops for review), then 'train'
#   OCR2T_INIT_PREFIX=...  OCR2T_OVERRIDES='{"epochs": 3, "hp.learning_rate": 1e-4}' sbatch ocr_to_text.sh   # fix the learning rate yourself
# Round 4 options (CHANGELOG_ocr_to_text.md; all off unless set; details in ocr_to_text.py's docstring):
#   OCR2T_REPLAY_TAG=wide-full OCR2T_REPLAY_SOURCES=old,wide OCR2T_REPLAY_POOL=20000   replay the long-form rows of the wide-full text data (worked solutions,
#                                       explanations) with their own target caps, not only the six base sources
#   OCR2T_OVERRIDES='{"reward.koleo_coef": 1.0}'   the state-diversity (KoLeo) term of the text stage, on each batch's pooled states
#   The character space of the text layer (the escape marker beside t2t_stage2_wide-full_cf_*) is followed from OCR2T_INIT_PREFIX's weights; OCR2T_TEXT_ESCAPE=0/1 only to state it.
# Round 6 options (CHANGELOG_ocr_to_text.md; all off unless set; details in ocr_to_text.py's docstring). They put more data in front of the stage and build it by
# streaming parquet shards into arrow in a folder of their own (ocr_to_text_data/ext_<options>/), so run the data step once before the first stage:
#   OCR2T_DOCVQA_TRAIN=1      add the 39,463 DocVQA training questions (the official validation split becomes the validation set)
#   OCR2T_CORD=1              add receipts (naver-clova-ix/cord-v2) with up to 5 generated questions each (total, subtotal, tax, first item, an item's price)
#   OCR2T_RENDERED=2000       add that many rendered passages per source (a text row's passage printed on a page, its question as text);
#                             OCR2T_RENDERED_SOURCES (default squad_v2,hotpot_qa,ruletaker) from the OCR2T_REPLAY_TAG text dataset
#   OCR2T_FONT=<file.ttf>     the font of the rendered pages (default: Pillow's own, else DejaVuSans.ttf from the environment's fonts/ folder)
#   OCR2T_DATA_MAX_SHARDS=1   only the first shard of each split: a quick check that the data build works, in a folder of its own
#   Build the data first, as its own SLURM job (a login node can kill a long download): OCR2T_... the same options sbatch ocr_prepare_data.sh  (see its header);
#   this launcher also builds it if DONE.json is missing, but that spends this job's 6 GPUs on a download, and two builds in one folder would collide.
#   From cb, with everything on (the progress file records the options; another mix needs --reset_progress):
#     OCR2T_INIT_PREFIX=t2t_stage2_wide-bal_cb OCR2T_REPLAY=0.5 OCR2T_REPLAY_TAG=wide-bal OCR2T_REPLAY_SOURCES=old,wide OCR2T_REPLAY_POOL=20000 \
#       OCR2T_DOCVQA_TRAIN=1 OCR2T_CORD=1 OCR2T_RENDERED=2000 sbatch ocr_to_text.sh       # run twice: 'tune' (stops for review), then 'train'
# It needs the frozen text and OCR encoders in weights/ (ocr_encoder_best_epoch_0006 exists). The weights it writes are ocr2t_*; the reasoning
# stage starts from them:   R2T_INIT_PREFIX=ocr2t R2T_PHASE=trm_text sbatch reasoning_to_text.sh
# The job's exit status is now the script's (it used to be 0 after a failure, which hid errors from dependent jobs and the fail mail).
# Round 11 (2026-11-16; CHANGELOG_ocr_to_text.md): THE NEW OCR RUN. The first run (ocr2t_*, job 4913808) trained on an OCR encoder whose output was the same for every page, and its DocVQA
# evaluation showed the page had no effect. The encoder is repaired (ocr_read_pretrain.sh, gate in Logs/gates/ocr_encoder.json) and this stage now (1) loads ONLY the repaired encoder
# (ocr_read_encoder_*) and only with a passed gate for that exact file, (2) measures at every evaluation how much the answers cost less with the page than with a white page and STOPS
# (exit code 4, "[TRIPWIRE]") when that gap is still below 0.05 nats at the third evaluation (OCR2T_MIN_PAGE_GAP, OCR2T_GAP_CHECK_AFTER), (3) uses its own weight prefix, progress
# file and study (OCR2T_STAGE_PREFIX) so that it cannot resume from the first run's files. The order of the pipeline is now
#   text arms (reasoning_text_arms.sh)  ->  pick the architecture  ->  THIS STAGE from the picked architecture's weights  ->  eval_ocr_docvqa.sh (gate 'ocr_stage')  ->  ocr_reason  ->  rl_text.
# Pilot (while the arms train; confirms that the page gap opens): from cb, one epoch, a prefix of its own:
#   STAGE_GATES unset  OCR2T_STAGE_PREFIX=ocrpilot OCR2T_INIT_PREFIX=t2t_stage2_wide-bal_cb OCR2T_REPLAY=0.5 OCR2T_REPLAY_TAG=wide-bal OCR2T_REPLAY_SOURCES=old,wide OCR2T_REPLAY_POOL=20000 \
#       OCR2T_DOCVQA_TRAIN=1 OCR2T_CORD=1 OCR2T_RENDERED=2000 OCR2T_OVERRIDES='{"epochs": 1, "global.checkpoint_every_batches": 100, "global.eval_every_batches": 300}' sbatch ocr_to_text.sh
# The real run: the same with OCR2T_STAGE_PREFIX=ocr3t and OCR2T_INIT_PREFIX=reasoning_trm_text (or reasoning_trmvae_text), epochs 3. Then the acceptance and the next phase:
#   OCR2T_STAGE_PREFIX=ocr3t OCR2T_INIT_PREFIX=... (the same variables) sbatch eval_ocr_docvqa.sh --stage-prefix ocr3t
#   R2T_MIX=v3 R2T_ARCH=trm R2T_ALIGNED_PREFIX=ocr3t R2T_PHASE=ocr_reason ...  sbatch reasoning_to_text.sh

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
export HF_HUB_HTTP_TIMEOUT=300
# Checkpoint guards (CHANGELOG_text_to_text.md Round 36; the f1 run of text_to_text lost 18 hours to checkpoint writes that failed silently): the job stops at
# the 3rd checkpoint save in a row that fails, and writes and deletes 12 GB in weights/ before training to see a full quota in the first minute.
# OCR2T_CKPT_MAX_FAILS=0 / OCR2T_CKPT_PREFLIGHT_GB=0 switch them off.
export OCR2T_CKPT_MAX_FAILS="${OCR2T_CKPT_MAX_FAILS:-3}"
export OCR2T_CKPT_PREFLIGHT_GB="${OCR2T_CKPT_PREFLIGHT_GB:-12}"
export REQUESTS_TIMEOUT=300

# --- One-time dataset preparation ---
# Download + normalise the DocVQA source into a compiled arrow dataset on
# scratch (shuffled, then split into train/val), so it persists for future
# runs. On later jobs this just loads what's already on disk. Plain
# single-process invocation -- data prep doesn't touch the GPU and gains
# nothing from being launched across multiple ranks.
echo "Ensuring ocr_to_text dataset is compiled locally..."
python "$PYTHON_SCRIPT_PATH" \
    --token "$HF_TOKEN" \
    --wandb_key "$WANDB_API_KEY" \
    --prepare_data_only

# --- Running the staged tune -> train pipeline ---
# Distributed across every GPU this job was allocated on this one node (see
# ocr_to_text.py's dist_utils.py for how train() uses this; the tuning
# stage stays single-process regardless of world size -- see that same
# module docstring for why). NPROC defaults to the node's actual allocated
# GPU count (SLURM_GPUS_ON_NODE) rather than a hardcoded number, so it
# can't drift out of sync with the #SBATCH --gres line above.
NPROC="${SLURM_GPUS_ON_NODE:-1}"
echo "Starting ocr_to_text tuning/training across $NPROC GPU(s) (stops after the tuning stage)..."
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
exit $EXIT_CODE
