#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=text_to_text_training
#SBATCH --output=text_to_text_slurm-%A.%a.out
#SBATCH --error=text_to_text_slurm-%A.%a.err
#SBATCH --nodes=5
#SBATCH --gres=gpu:6
#SBATCH --time=48:00:00
#SBATCH --qos=dcs-48hr

# --- User-configurable ---
# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
PYTHON_SCRIPT_NAME="training_scripts/text_to_text.py"
VENV_NAME="mulEnv"
HF_TOKEN="${HF_TOKEN:-_}"                    # "_" = no token (the Python side then skips the Hub login)
WANDB_API_KEY="${WANDB_API_KEY:-_}"          # "_" = Weights & Biases logging off

# The staged pipeline (tune -> train) stops after the tuning stage for
# review; just resubmit this job to continue. Progress is tracked on
# scratch, so finished stages are skipped. This script expects a frozen
# text encoder already trained by enc_pre.py (text_train stage) to be
# present in the shared weights/ directory -- if none is found it falls
# back to a randomly initialised text encoder with a warning.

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

# --- Hedged stage-1 settings (CHANGELOG_text_to_text.md, Round 18) ---
# Each is an overridable default (sbatch --export=ALL,NAME=value, or export it before sbatch).
#   T2T_DECODER_EMB_INIT=scaled  tied token embedding starts at N(0, d^-0.5) instead of N(0, 1). The default init
#                                gave initial logits with std ~24 and CE ~465; this was the cause of the 35 to 100
#                                nat CE in every offline decoder arm. Applies when a new decoder is built; a
#                                loaded checkpoint overwrites it.
#   T2T_GRAD_CLIP=1.0            global gradient-norm clip. Offline gradient norms were 10 to 120 with spikes past 2000,
#                                and the one unclipped arm that ended with a 24,000 spike lost all accuracy. Set 0 to turn off.
#   T2T_EVAL_PER_SOURCE=1        at every eval, log [per-source] first-token accuracy against the majority baseline and
#                                the state-use gap, and print [WATCHDOG] lines if the free-run output collapses
#                                (unique_pred_fraction under 0.03 for 3 evals). The watchdog only logs; it never stops the job.
#   T2T_DECODER_LR_SCALE=1.0     decoder learning-rate multiplier (1.0 = off). Offline, 0.1 and 0.03 did not clearly help.
# --- Separate run on longer prompts (CHANGELOG_text_to_text.md, Round 22; both unset by default = nothing changes) ---
#   T2T_INPUT_LEN_OVERRIDES='{"logi_glue": 384}'  word cap per source (the global cap is 96, which cuts the statement, question and options
#                                                 off most logi_glue prompts). Needs T2T_RUN_TAG as well, because an existing CSV built with
#                                                 other caps is refused rather than silently reused.
#   T2T_RUN_TAG=long                              own CSVs, progress file and t2t_stage1_long / t2t_stage2_long weights; the untagged files and
#                                                 weights are never touched. Example, 20 epochs with 100-batch checkpoints:
#     T2T_RUN_TAG=long T2T_INPUT_LEN_OVERRIDES='{"logi_glue": 384}' \
#       T2T_OVERRIDES='{"epochs_stage1": 20, "global.checkpoint_every_batches": 100}' sbatch training_scripts/text_to_text.sh
# --- Stage 2 on the tagged run, and decoder variants (CHANGELOG_text_to_text.md Round 23, CHANGELOG_TextOutput.md Round 5) ---
#   Rerunning this script with the same T2T_RUN_TAG runs the next unfinished stage, so after stage 1 it runs stage 2:
#     T2T_RUN_TAG=long T2T_OVERRIDES='{"epochs_stage2": 15, "global.checkpoint_every_batches": 100}' sbatch training_scripts/text_to_text.sh
#   T2T_STAGE2_TAG=<name>       a branch of stage 2 with its own weights and progress, warm-started from the shared stage 1. One per variant:
#     T2T_RUN_TAG=long T2T_STAGE2_TAG=l4 T2T_DECODER_LAYERS=4 T2T_OVERRIDES='{"epochs_stage2": 15}' sbatch training_scripts/text_to_text.sh
#   T2T_DECODER_LAYERS=<n>      n decoder layers; layers 2..n are bolted on behind ReZero scales (identity at start, so the stage-1 weights load
#                               unchanged). Default 1.
#   T2T_DECODER_TOKEN_MEMORY=1  gated cross-attention to the encoder's token-level output (exact numbers and names). Default off.
#   T2T_DECODER_KV_CACHE=auto   (default) cache keys/values when more than 48 tokens are generated; 1 forces it, 0 turns it off.
#   Use the same values for a stage-2 variant's later evaluation, since they change the model's parameters.
# --- Stage-2 layer variants and the stage-1 extension (CHANGELOG_text_to_text.md, Round 24) ---
#   ./submit_stage2_variants.sh        (login node; DRY_RUN=1 first) submits the stage-2 variants l1 / l2 / l4 / l4tm of the run in T2T_RUN_TAG
#                                      and compare_stage2_variants.py --jobs <file> compares them afterwards.
#   Extending a finished stage 1 by 10 to 15 epochs without rewarding memorization: a branch of stage 1 that starts from the finished weights,
#   chooses its best checkpoint on validation questions that never occur in training, measures the starting weights first and stops when
#   three epochs in a row bring no improvement:
#     T2T_RUN_TAG=long T2T_STAGE1_TAG=x T2T_STAGE1_INIT_PREFIX=t2t_stage1_long T2T_VAL_MODE=clean T2T_EARLY_STOP_PATIENCE=3 \
#       T2T_OVERRIDES='{"epochs_stage1": 12, "hp.learning_rate": 8e-5, "hp.warmup_steps": 100, "global.checkpoint_every_batches": 100}' \
#       sbatch --time=10:00:00 training_scripts/text_to_text.sh
#   (--time: an epoch of the 'long' run took about 39 minutes, so 12 epochs are about 7.8 hours; the script's own 48 h request delays scheduling.
#    Running the same command again resumes from the latest checkpoint if the limit is hit.)
#   T2T_STAGE1_TAG=<name>          weights t2t_stage1<run tag>_<name>, own progress file; a later stage 2 with the same T2T_STAGE1_TAG continues from it
#   T2T_STAGE1_INIT_PREFIX=<p>     start stage 1 from <p> (needs <p>_expert_registry_(best|latest)) instead of stage 0
#   T2T_VAL_MODE=clean             validation, 'best' and early stopping use only validation rows whose question is not in the training rows
#   T2T_EARLY_STOP_PATIENCE=n      stop after n epochs without an improvement of at least T2T_EARLY_STOP_MIN_DELTA (0.002); 0 = off (default)
#   T2T_VAL_BASELINE=1             measure the starting weights first (implied by the two above) so 'best' only records a real improvement
#   T2T_OVERRIDES keys now win over the stage-0 winner's values (hp.learning_rate, ...); before, the winner's replaced them silently.
#   T2T_STATE_DIR / T2T_WEIGHTS_DIR move the progress files and the weights (mock runs use them; python mock_runs.py --help).
# --- Stage 2 with a small share of stage-1 QA rows (CHANGELOG_text_to_text.md, Round 26; both unset by default = nothing changes) ---
#   T2T_STAGE2_REPLAY=0.1            every stage-2 epoch also trains on 10% x (the stage-2 rows) rows of stage-1 sources, a new window of their training
#                                    rows each epoch, and validation gets the same share of clean (not in stage-1 training) rows of them. The rewards
#                                    of those sources then appear next to asqa / deepmind_math / minerva_math in every [epoch] line.
#   T2T_STAGE2_REPLAY_SOURCES=trivia_qa,nq_open   which stage-1 sources (default these two QA datasets; logi_glue is allowed)
#   Production-like stage 2 (the first four variants had their best epoch at 4 of 40, so cap the epochs and stop early):
#     EPOCHS=12 PATIENCE=3 REPLAY=0.1 VARIANTS="p1:1" ./submit_stage2_variants.sh      (a new tag: reusing l1 would skip stage 2)
# --- Later stages on a tagged dataset (CHANGELOG_text_to_text.md, Round 25) ---
#   A tagged run (T2T_RUN_TAG) uses the word caps recorded beside its dataset when T2T_INPUT_LEN_OVERRIDES is not set, so stage 2, the stage-1
#   extension and the stage-2 variants of run "long" need no T2T_INPUT_LEN_OVERRIDES typed again (without it, jobs 4878683 to 4878687 stopped at
#   "was built with caps ..."). A variable that is set and differs from the recorded caps still stops the job, as before.
# --- The wider stage 2 and the text layer (CHANGELOG_text_to_text.md Round 28, CHANGELOG_text_escape.md; all unset by default = nothing changes) ---
#   build_wide_dataset.sh           builds the dataset (tag wide / wide-raw / wide-dig) once, BEFORE any training job; see its header for the license
#                                   decisions (sciq is non-commercial, esnli_expl and xsum have no license on their cards) that are yours to make.
#   T2T_EXTEND_FROM=<tag>           (used by the build) the tagged dataset copies <tag>'s train/val rows with their split intact and adds the new sources.
#   T2T_TEXT_ESCAPE=1               the text layer: characters the tokenizer lacks (* \ ^ _ # < > { } | ~ and some symbols) are written with ones it has
#   T2T_TEXT_ESCAPE_DIGITS=1        and one token per digit (the A/B arm). Both are RECORDED in the dataset's meta and adopted by every later stage, so
#                                   a stage-2 job on the tag needs neither (a contradicting setting stops the run).
#   T2T_STAGE2_SET=wide             stage 2 also trains on the wide sources (also adopted from the meta).
#   T2T_RL_MAX_TARGET_TOKENS=48     rows with a longer target (worked solutions) skip the sampled-generation term and train supervised only.
#   T2T_WIDE_FULL=1                 (used by the build; ARM=full of build_wide_dataset.sh) every row that fits: no row caps, longer target caps (orca 512,
#                                   gsm8k 256, math 384, dolly/ecqa 256, xsum 64) and MATH levels 1 to 5 (T2T_MATH_LEVELS=1,2,3,4,5). The caps are RECORDED in the
#                                   dataset's meta and adopted by every later stage (Round 29).
#   T2T_EPOCH_WINDOWS='{"xsum": 60000}'   a source with more rows than its window contributes only that many rows to each epoch, a new window each epoch
#                                   (every row is used before any repeats); its validation rows stay whole. WINDOWS= of submit_stage2_variants.sh.
#   T2T_CKPT_MAX_FAILS=3            (Round 31) the 3rd checkpoint save in a row that fails stops the job (default off; submit_stage2_variants.sh sets 3). Without
#                                   it a full quota is survived silently: job 4889111 trained 12 epochs in 18 hours and kept nothing after its first checkpoint.
#   T2T_CKPT_PREFLIGHT_GB=12        before training, rank 0 writes and removes this many GB in weights/, so a full quota stops the job in its first minute.
#   A stage 2 on the wide dataset (the depth trials; submit_stage2_variants.sh sets everything below, dry run first):
#     RUN_TAG=wide STAGE1_FROM=long EPOCHS=12 PATIENCE=3 REPLAY=0.1 RL_MAX_TOKENS=48 VARIANTS="w1:1 w2:2 w4:4 w4tm:4:tm" ./submit_stage2_variants.sh
#   It starts from t2t_stage1_long (the dataset records that it extends 'long'), never retrains stage 1 on the new tag, and writes
#   t2t_stage2_wide_<variant>_* weights plus a t2t_stage2_wide_<variant>_text_escape.json marker beside them.
#   Evaluate: T2T_RUN_TAG=wide T2T_DECODER_LAYERS=<n> sbatch eval_clean_val.sh --ckpt w1=t2t_stage2_wide_w1:best --free-run 60 --n-per-source 200
export T2T_DECODER_EMB_INIT="${T2T_DECODER_EMB_INIT:-scaled}"
export T2T_GRAD_CLIP="${T2T_GRAD_CLIP:-1.0}"
export T2T_EVAL_PER_SOURCE="${T2T_EVAL_PER_SOURCE:-1}"
export T2T_DECODER_LR_SCALE="${T2T_DECODER_LR_SCALE:-1.0}"

ENV_BIN="${CONDA_ENVS:?CONDA_ENVS is not set (copy secrets.env.example to secrets.env)}/$VENV_NAME/bin"
export PATH="$ENV_BIN:$PATH"

# Verify Python and pip are from the venv
echo "Python executable: $(which python)"

# Navigate to the project directory
echo "Changing to project directory: $PROJECT_DIR"
cd "$PROJECT_DIR"

# --- Networking / HF settings ---
export HF_HUB_HTTP_TIMEOUT=300
export REQUESTS_TIMEOUT=300

# --- One-time dataset preparation ---
# Download + normalise every source task into a single compiled CSV on
# scratch (shuffled, then split into train/val), so it persists for future
# runs. On later jobs this just loads the CSVs already on disk. Plain
# single-process invocation -- data prep doesn't touch the GPU and gains
# nothing from being launched across multiple ranks.
echo "Ensuring text_to_text datasets are compiled locally..."
python "$PYTHON_SCRIPT_PATH" \
    --token "$HF_TOKEN" \
    --wandb_key "$WANDB_API_KEY" \
    --prepare_data_only

# --- Running the staged tune -> train pipeline ---
# Distributed across every node/GPU this job was allocated (see
# training_scripts/text_to_text.py's dist_utils.py for how train() uses this; the tuning
# stage stays single-process regardless of world size -- see that same
# module docstring for why). NNODES/NPROC default to the job's actual
# allocation (SLURM_NNODES / SLURM_GPUS_ON_NODE) rather than a hardcoded
# number, so they can't drift out of sync with the #SBATCH lines above.
# Multi-node needs a real rendezvous (srun + torchrun's c10d backend,
# MASTER_ADDR resolved from the node list) -- --standalone only covers the
# single-node case.
NNODES="${SLURM_NNODES:-1}"
NPROC="${SLURM_GPUS_ON_NODE:-1}"
echo "Starting text_to_text tuning/training across $NNODES node(s) x $NPROC GPU(s) (stops after the tuning stage)..."
if [ "$NNODES" -gt 1 ]; then
    MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
    MASTER_PORT=29500
    srun --nodes="$NNODES" --ntasks-per-node=1 torchrun \
        --nnodes="$NNODES" \
        --nproc_per_node="$NPROC" \
        --rdzv_id="$SLURM_JOB_ID" \
        --rdzv_backend=c10d \
        --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
        "$PYTHON_SCRIPT_PATH" \
        --token "$HF_TOKEN" \
        --wandb_key "$WANDB_API_KEY"
elif [ "$NPROC" -gt 1 ]; then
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
exit $EXIT_CODE   # so SLURM records a failed run as failed (job dependencies and the fail mail rely on it)
