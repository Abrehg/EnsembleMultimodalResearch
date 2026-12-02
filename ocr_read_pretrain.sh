#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=ocr_read_pretrain
#SBATCH --output=ocr_read_pretrain_slurm-%j.out
#SBATCH --error=ocr_read_pretrain_slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:6
#SBATCH --mem=0
#SBATCH --time=48:00:00
#SBATCH --qos=dcs-48hr

# Reading pretraining of the OCR encoder (ocr_read_pretrain.py, CHANGELOG_ocr_to_text.md Rounds 11 to 13): the repair of the encoder whose output did not depend on the page. Synthetic pages
# rendered on the fly (no download), in-training tripwires, and at the end THE GATE (Logs/gates/ocr_encoder.json) that the OCR stage and the reasoning stage require. The job is
# resumable: when it stops at the wall time, submit the same command again.
#
# THE OBJECTIVE (Round 13, the default of this launcher; OCRREAD_OBJECTIVE=reader brings back the old one, which never left the character prior in jobs 4923342 and 4923717):
# every patch of the page is asked which characters lie in it, and every output token which characters lie in each of its 4 sub-runs of patches (dense supervision, no alignment to
# learn). The reading head is switched on later (OCRREAD_READER_START, default step 3000) and passes only a tenth of its gradient to the encoder until it has learned something.
#
#   FIRST, a bounded run (about 1.5 to 2 hours): the long schedule, stopped at step 6000, gate at the end (it will most likely FAIL the reading checks; the numbers are the product):
#       OCRREAD_STOP_AFTER=6000 sbatch ocr_read_pretrain.sh
#     what to read in the log every 1,000 steps:  `[eval N] ... dense F1 patches P output tokens O`  (P and O should climb from 0; the run stops itself with [STALLED], exit code 5,
#     if O is still below 0.02 at step 2000), `vs another page` (must stay far above 0.02; below it the run stops with COLLAPSE), and from step 3000 on the reading CE against `with a blank page`.
#   THEN, if the dense F1 climbs and the reading CE leaves its prior, the same command without OCRREAD_STOP_AFTER continues the same schedule (no restart) to 60,000 steps:
#       sbatch ocr_read_pretrain.sh
#   sbatch ocr_read_pretrain.sh --gate-only           # only the gate, on the best saved weights
#   Move any older ocr_read_* weights and the old gate record aside before the first run (the resume file of another objective is refused with a message).
# Exit codes: 0 gate passed, 1 gate failed, 2 nothing to judge, 3 tripwire (no page dependence, or COLLAPSE), 4 NaN loss, 5 dense objective not learning (STALLED).

# --- User-configurable ---
# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
ENV_BIN="${ENV_BIN:-${CONDA_ENVS:?CONDA_ENVS is not set (copy secrets.env.example to secrets.env)}/mulEnv/bin}"
SCRATCH="${SCRATCH_DIR:-${CLUSTER_SCRATCH:?CLUSTER_SCRATCH is not set (copy secrets.env.example to secrets.env)}}"

if [ ! -f "$PROJECT_DIR/ocr_read_pretrain.py" ]; then
    echo "Error: $PROJECT_DIR/ocr_read_pretrain.py does not exist."
    exit 1
fi

echo "Loading modules..."
if type module > /dev/null 2>&1; then
    module purge
    module load gcc
fi
export OMP_NUM_THREADS=4
export PATH="$ENV_BIN:$PATH"
export OCRREAD_FONT_DIR="${OCRREAD_FONT_DIR:-$ENV_BIN/../fonts}"
# text for the pages: the text_to_text data (sentences of its inputs and targets); names, amounts, dates, codes and scrambled words come from generators
export OCRREAD_CORPUS="${OCRREAD_CORPUS:-$SCRATCH/text_to_text_data/train_wide-bal.csv}"
# the OCR stage's validation pages (DocVQA, CORD, rendered passages): the gate also checks that REAL pages move the output tokens
export OCRREAD_REAL_VAL_DIR="${OCRREAD_REAL_VAL_DIR:-$SCRATCH/ocr_to_text_data/ext_dvqa-train_cord_render-2000-squad_v2+hotpot_qa+ruletaker-wide-bal/val}"
export OCRREAD_WORKERS="${OCRREAD_WORKERS:-4}"
export OCRREAD_STEPS="${OCRREAD_STEPS:-60000}"
# the dense objective and its guesses (nothing here has run at full size yet): the stage-1 local and global layers are fine-tuned gently, the new heads and bridge parts at 6 times that
export OCRREAD_OBJECTIVE="${OCRREAD_OBJECTIVE:-dense}"
export OCRREAD_LR_ENCODER="${OCRREAD_LR_ENCODER:-5e-5}"
export OCRREAD_LR_HEAD="${OCRREAD_LR_HEAD:-3e-4}"
export OCRREAD_READER_START="${OCRREAD_READER_START:-3000}"
SANITY_AT="${OCRREAD_SANITY_AT:-8000}"

echo "Python executable: $(which python)"
cd "$PROJECT_DIR" || exit 1
echo "[ocr_read_pretrain] steps $OCRREAD_STEPS | corpus $OCRREAD_CORPUS | fonts $OCRREAD_FONT_DIR | real pages $OCRREAD_REAL_VAL_DIR | args: $*"
python - <<'PYEOF'
import ocr_read_pretrain as O
fonts = O.FontBank()
print("[ocr_read_pretrain] fonts found:", [f.split('/')[-1] for f in fonts.paths])
print("[ocr_read_pretrain] corpus sentences:", len(O.load_corpus(__import__('os').environ.get('OCRREAD_CORPUS'), 2000)), "(first 2000 read)")
PYEOF

NPROC="${SLURM_GPUS_ON_NODE:-1}"
if [ "$1" = "--gate-only" ]; then
    python -u ocr_read_pretrain.py "$@"
elif [ "$NPROC" -gt 1 ]; then
    torchrun --standalone --nproc_per_node="$NPROC" ocr_read_pretrain.py --sanity-at "$SANITY_AT" "$@"
else
    python -u ocr_read_pretrain.py --sanity-at "$SANITY_AT" "$@"
fi
status=$?
echo "[ocr_read_pretrain] exit status $status"
exit $status
